"""Stage 2 GPT-2 (124M) Reproduction smoke test & trainer for Google Colab.

Implements Karpathy's Video 9 GPT-2 124M architecture and training recipe:
- 12 layers, 12 heads, 768 embd, vocab_size=50304 (124.48M params), tied wte/lm_head
- NANOGPT_SCALE_INIT residual scaling, tanh GELU, FlashAttention (SDPA)
- TF32 matmul precision, bfloat16 autocast, torch.compile
- Fused AdamW (2D decay 0.1 / 1D no-decay), cosine LR with warmup
- Gradient accumulation to 524,288 tokens/step + clip_grad_norm_(1.0)
- FineWeb10B binary shards (reuses /content/modded-nanogpt/data/fineweb10B if present)

Default VERIFY_MAX_STEPS=10 runs a fast, low-cost smoke test and reports
steady-state tok/sec, peak VRAM, val_loss drop, and full 10B-token ETA.
"""

from dataclasses import dataclass
import inspect
import math
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn as nn
from torch.nn import functional as F

os.environ["PYTHONUNBUFFERED"] = "1"
VERIFY_MAX_STEPS = int(os.environ.get("VERIFY_MAX_STEPS", "10"))
MICRO_BATCH = int(os.environ.get("MICRO_BATCH", "32"))
SEQ_LEN = 1024
TOTAL_BATCH_TOKENS = 524288  # 2**19 tokens/step (GPT-2 124M standard)
FULL_RUN_STEPS = 19073       # ~10B tokens at 524,288 tok/step
VAL_MICROBATCHES = int(os.environ.get("VAL_MICROBATCHES", "20"))


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "NANOGPT_SCALE_INIT"):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            std = 0.01 if module is self.transformer.wpe else 0.02
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        _, T = idx.size()
        assert T <= self.config.block_size
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def configure_optimizers(self, weight_decay: float, learning_rate: float):
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        decay_params = [p for p in param_dict.values() if p.dim() >= 2]
        nodecay_params = [p for p in param_dict.values() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and torch.cuda.is_available()
        return torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=use_fused
        )


def _load_fineweb_shard(path: Path) -> torch.Tensor:
    header = torch.from_file(str(path), False, 256, dtype=torch.int32)
    assert int(header[0]) == 20240520, f"bad magic in {path}"
    assert int(header[1]) == 1, f"bad version in {path}"
    num_tokens = int(header[2])
    with path.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16)
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy())
        assert nbytes == 2 * num_tokens
    return tokens


def ensure_fineweb_shards() -> tuple[Path, Path]:
    candidates = [
        Path("/content/modded-nanogpt/data/fineweb10B"),
        Path("/content/fineweb10B"),
    ]
    data_dir = next((d for d in candidates if (d / "fineweb_val_000000.bin").is_file()), candidates[-1])
    data_dir.mkdir(parents=True, exist_ok=True)
    val_p = data_dir / "fineweb_val_000000.bin"
    trn_p = data_dir / "fineweb_train_000001.bin"
    if not val_p.is_file() or not trn_p.is_file():
        from huggingface_hub import hf_hub_download
        for fname in ("fineweb_val_000000.bin", "fineweb_train_000001.bin"):
            if not (data_dir / fname).is_file():
                hf_hub_download(
                    repo_id="kjj0/fineweb10B-gpt2",
                    filename=fname,
                    repo_type="dataset",
                    local_dir=str(data_dir),
                )
    return val_p, trn_p


class ShardLoader:
    def __init__(self, tokens: torch.Tensor, B: int, T: int):
        self.tokens = tokens
        self.B = B
        self.T = T
        self.pos = 0

    def reset(self) -> None:
        self.pos = 0

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = self.B, self.T
        if self.pos + B * T + 1 > len(self.tokens):
            self.pos = 0
        buf = self.tokens[self.pos : self.pos + B * T + 1].to(torch.long)
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        self.pos += B * T
        return x, y


def get_lr(step: int, max_lr: float = 6e-4, min_lr: float = 6e-5,
           warmup_steps: int = 715, max_steps: int = FULL_RUN_STEPS) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def eval_val(model: nn.Module, val_loader: ShardLoader, device: str) -> float:
    model.eval()
    val_loader.reset()
    val_loss_accum = 0.0
    for _ in range(VAL_MICROBATCHES):
        x, y = val_loader.next_batch()
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        val_loss_accum += (loss / VAL_MICROBATCHES).item()
    model.train()
    return val_loss_accum


def main() -> None:
    t_start = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = "cuda"
    print(f"=== Stage 2 GPT-2 (124M) Colab Smoke Test ===", flush=True)
    print(f"Torch: {torch.__version__} | CUDA: {torch.version.cuda} | GPU: {torch.cuda.get_device_name(0)}", flush=True)

    torch.manual_seed(1337)
    torch.cuda.manual_seed(1337)
    torch.set_float32_matmul_precision("high")

    val_p, trn_p = ensure_fineweb_shards()
    print(f"Using FineWeb shards: {val_p.parent}", flush=True)
    val_tokens = _load_fineweb_shard(val_p)
    trn_tokens = _load_fineweb_shard(trn_p)

    assert TOTAL_BATCH_TOKENS % (MICRO_BATCH * SEQ_LEN) == 0
    grad_accum_steps = TOTAL_BATCH_TOKENS // (MICRO_BATCH * SEQ_LEN)
    print(f"Batch: {TOTAL_BATCH_TOKENS:,} tok/step (B={MICRO_BATCH}, T={SEQ_LEN}, grad_accum={grad_accum_steps})", flush=True)

    train_loader = ShardLoader(trn_tokens, MICRO_BATCH, SEQ_LEN)
    val_loader = ShardLoader(val_tokens, MICRO_BATCH, SEQ_LEN)

    raw_model = GPT(GPTConfig()).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    print(f"Model params: {n_params:,} (unique, tied wte/lm_head)", flush=True)

    model = torch.compile(raw_model)
    optimizer = raw_model.configure_optimizers(weight_decay=0.1, learning_rate=6e-4)

    torch.cuda.reset_peak_memory_stats()
    val0 = eval_val(model, val_loader, device)
    print(f"step:0/{VERIFY_MAX_STEPS} val_loss:{val0:.5f}", flush=True)

    step_times: list[float] = []
    for step in range(VERIFY_MAX_STEPS):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(grad_accum_steps):
            x, y = train_loader.next_batch()
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            loss = loss / grad_accum_steps
            loss_accum += loss.detach().item()
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        step_times.append(dt)
        tok_s = TOTAL_BATCH_TOKENS / dt
        print(
            f"step:{step+1:2d}/{VERIFY_MAX_STEPS} | loss:{loss_accum:.4f} | lr:{lr:.2e} "
            f"| norm:{norm:.3f} | dt:{dt*1000:.1f}ms | tok/s:{tok_s:,.0f}",
            flush=True,
        )

    val_end = eval_val(model, val_loader, device)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    steady = step_times[2:] if len(step_times) > 2 else step_times
    avg_dt = sum(steady) / len(steady)
    steady_tok_s = TOTAL_BATCH_TOKENS / avg_dt
    est_10b_hr = (avg_dt * FULL_RUN_STEPS) / 3600.0

    print("\n=== Stage 2 Smoke Summary ===", flush=True)
    print(f"Val loss: {val0:.5f} -> {val_end:.5f} (drop {val0 - val_end:.5f})", flush=True)
    print(f"Steady-state (steps 3..{VERIFY_MAX_STEPS}): {avg_dt*1000:.1f} ms/step | {steady_tok_s:,.0f} tok/s", flush=True)
    print(f"Peak VRAM: {peak_gb:.2f} GiB", flush=True)
    print(f"Estimated full 10B-token run ({FULL_RUN_STEPS} steps): {est_10b_hr:.2f} hr", flush=True)
    print(f"Total script wallclock: {time.perf_counter() - t_start:.1f}s", flush=True)

    assert math.isfinite(val0) and math.isfinite(val_end), "Non-finite val loss"
    assert val_end < val0, f"Val loss did not decrease: {val0} -> {val_end}"
    print("PASS: Stage 2 GPT-2 (124M) smoke test succeeded.", flush=True)


if __name__ == "__main__":
    main()
