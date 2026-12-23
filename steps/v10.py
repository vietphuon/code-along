"""Video 10: NanoChat 1 — Base, Mid-Training & SFT.

15 self-contained, deterministic, CPU-runnable steps (5 here, 10 mac) across 3 Parts (A-C):
- Part A: Pretraining Recap & Modern NanoChat Base (a1..a5) [live: v10_arch_pipeline]
- Part B: Post-Training: Conversation Protocol & SFT (b1..b5) [live: v10_sft_mask]
- Part C: Mid-Training History, Masking Ablation & Forgetting (c1..c5)

Grounded directly in:
- karpathy/nanochat HEAD 92d63d4 + git history (43c29dd~1 mid_train.py, 1ddaad1 fold,
  83dccc2 PR #582 loss-mask restore, origin/experiment_refactor 437943b uint16 .bin shards).
- Andrej Karpathy, "Deep Dive into LLMs like ChatGPT" (Feb 5, 2025, 7xTGNNLPyMI, 3:31:23).
  Verified Karpathy timestamps appear on conceptual steps; nanochat-only code steps use at=''.
"""
from ca_lib import Video, cut

V = Video(
    n=10,
    vid='7xTGNNLPyMI',
    title='NanoChat 1: Base, Mid-Training & SFT',
    folder='10-nanochat-sft',
    track='curriculum',
)
V.part('A', 'Pretraining Recap & Modern NanoChat Base', 'part_a_nanochat_base.py', '0:01:00', visual={'live': 'v10_arch_pipeline'})
V.part('B', 'Conversation Protocol & Assistant-Only SFT', 'part_b_sft_masking.py', '0:59:23', visual={'live': 'v10_sft_mask'})
V.part('C', 'Mid-Training History, PR #582 & Forgetting', 'part_c_midtrain_history.py', '1:16:33')

HEAD = '''import math
import torch
import torch.nn as nn
import torch.nn.functional as F
'''

SPECIAL_TOKENS_DEF = '''SPECIAL_TOKENS = [
    "<|bos|>",
    "<|user_start|>",
    "<|user_end|>",
    "<|assistant_start|>",
    "<|assistant_end|>",
    "<|python_start|>",
    "<|python_end|>",
    "<|output_start|>",
    "<|output_end|>",
]
'''

TINY_TOK_DEF = SPECIAL_TOKENS_DEF + '''
class MiniTokenizer:
    """Tiny word/punctuation tokenizer exposing nanochat RustBPETokenizer's exact methods."""
    def __init__(self, vocab_words=None):
        words = vocab_words or [
            " ", "\\n", "Hello", "world", "hi", "2", "+", "3", "=", "5", "12", "/", "60",
            "0.2", "50", "*", "10", "####", "answer", "is", "Yes", "No", "A", "B", "C", "D",
            "What", "?", "Weng", "earns", "per", "min", "System", "rule", "Be", "concise",
            "The", "sky", "blue", "r", "s", "strawberry", "count", "done", "3.0", "1", "4",
        ]
        self.tok2id = {}
        self.id2tok = {}
        for w in words:
            if w not in self.tok2id:
                i = len(self.tok2id)
                self.tok2id[w] = i
                self.id2tok[i] = w
        self.special = {}
        for st in SPECIAL_TOKENS:
            i = len(self.tok2id)
            self.tok2id[st] = i
            self.id2tok[i] = st
            self.special[st] = i
        self.bos_token_id = self.special["<|bos|>"]

    def get_bos_token_id(self):
        return self.bos_token_id

    def encode_special(self, text):
        return self.special[text]

    def encode(self, text, prepend=None):
        import re as _t_re
        ids = []
        if prepend is not None:
            ids.append(prepend if isinstance(prepend, int) else self.encode_special(prepend))
        for tok in _t_re.findall(r"[A-Za-z]+|[0-9]+(?:\\.[0-9]+)?|####|[^\\sA-Za-z0-9]|\\n", text):
            if tok not in self.tok2id:
                i = len(self.tok2id)
                self.tok2id[tok] = i
                self.id2tok[i] = tok
            ids.append(self.tok2id[tok])
        return ids

    def decode(self, ids):
        parts = []
        for i in ids:
            t = self.id2tok.get(int(i), "")
            if parts and t not in ("?", ".", ",", ":", ";", "!", ")", "\\n") and not parts[-1].endswith(("(", "\\n")) and t not in SPECIAL_TOKENS and parts[-1] not in SPECIAL_TOKENS:
                parts.append(" ")
            parts.append(t)
        return "".join(parts)
'''

# =============================================================================
# PART A — Pretraining Recap & Modern NanoChat Base (a1..a5)
# =============================================================================

A1_ANS = '''    base_dim = depth * aspect_ratio
    model_dim = ((base_dim + head_dim - 1) // head_dim) * head_dim
    num_heads = model_dim // head_dim
    # Rough non-embedding matrix params per layer: 4 attn (Q,K,V,O) + 8 mlp (4d*d*2) = 12 * d^2
    non_emb_params = depth * 12 * model_dim * model_dim
    target_tokens = int(round(non_emb_params * target_param_data_ratio))
    total_batch = max(1, total_batch_size)
    num_iterations = math.ceil(target_tokens / total_batch)
    return {
        'depth': depth,
        'model_dim': model_dim,
        'num_heads': num_heads,
        'head_dim': head_dim,
        'non_emb_params': non_emb_params,
        'target_tokens': target_tokens,
        'num_iterations': num_iterations,
    }'''
A1_M = '    # your code: compute head_dim-aligned model_dim, num_heads, non_emb_params, target_tokens, num_iterations\n    return None'
A1_CODE = '''def build_model_meta(depth, aspect_ratio=64, head_dim=128, target_param_data_ratio=12.0, total_batch_size=524288):
''' + A1_ANS + '\n'
V.step(
  kind='mac', id='a1', part='A', at='0:01:00',
  title='Depth dial & compute-optimal scaling (ClimbMix speedrun)',
  say='In Karpathy\'s <a href="obsidian://open?vault=ml-wiki&file=wiki/entities/nanochat">nanochat</a> (<code>scripts/base_train.py:L129-L143</code>), one knob — <code>--depth</code> — determines width, heads, and training horizon automatically so the run stays compute-optimal. Switching pretraining data from FineWeb-Edu to <strong>NVIDIA ClimbMix</strong> (<code>fbb50ad</code>, <code>324e69c</code>) cut GPT-2 time from <code>2.76h → 2.02h</code> (<code>val_bpb 0.74645 → 0.71854</code>), and autoresearch rounds reached <strong><code>1.65h</code></strong> (<code>CORE 0.2626</code>). Implement <code>build_model_meta</code> rounding <code>depth * aspect_ratio</code> up to a multiple of <code>head_dim</code> (FA3 requires divisible head dims). See <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/training-stages">training-stages</a> &amp; <a href="obsidian://open?vault=ml-wiki&file=wiki/sources/src-2026-nanochat-repo">nanochat repo</a>.',
  given=HEAD,
  box=cut(A1_CODE, A1_ANS, A1_M),
  blanks=[(A1_M, A1_ANS)],
  hint='Use integer ceiling division: <code>model_dim = ((base_dim + head_dim - 1) // head_dim) * head_dim</code>, then <code>num_heads = model_dim // head_dim</code>, <code>non_emb_params = depth * 12 * model_dim * model_dim</code>, and <code>math.ceil(target_tokens / total_batch_size)</code>.',
  holes='''    base_dim = depth * aspect_ratio
    model_dim = ((base_dim + ____ - 1) // ____) * ____
    num_heads = model_dim // head_dim
    non_emb_params = depth * ____ * model_dim * model_dim
    target_tokens = int(round(non_emb_params * target_param_data_ratio))
    num_iterations = math.ceil(target_tokens / max(1, total_batch_size))''',
  checks='''
import json as _ab_json
_d12 = build_model_meta(12)
_d24 = build_model_meta(24, target_param_data_ratio=8.0)
_d26 = build_model_meta(26, target_param_data_ratio=8.25, total_batch_size=1048576)
_d20_odd = build_model_meta(20)
_chk('d12 gives model_dim=768, 6 heads, non_emb=84,934,656', lambda: _d12 is not None and _d12['model_dim'] == 768 and _d12['num_heads'] == 6 and _d12['non_emb_params'] == 12 * 12 * 768 * 768)
_chk('d24 speedrun (ratio=8) aligns model_dim=1536, 12 heads, target_tokens=8*non_emb', lambda: _d24 is not None and _d24['model_dim'] == 1536 and _d24['num_heads'] == 12 and _d24['target_tokens'] == 8 * _d24['non_emb_params'])
_chk('d26 (26*64=1664) rounds UP to multiple of 128 -> 1664 already aligned; d20 (1280) -> 1280', lambda: _d26 is not None and _d26['model_dim'] == 1664 and _d26['num_heads'] == 13 and _d20_odd['model_dim'] == 1280 and _d20_odd['num_heads'] == 10)
_d25 = build_model_meta(25)
_d12_500k = build_model_meta(12, total_batch_size=500000)
_chk('d25 (25*64=1600) rounds UP to 1664 (divisible by head_dim=128)', lambda: _d25 is not None and _d25['model_dim'] == 1664 and _d25['model_dim'] % 128 == 0)
_chk('num_iterations uses ceiling division over arbitrary total_batch_size (not hardcoded 524288 or floor)', lambda: _d24['num_iterations'] == math.ceil(_d24['target_tokens'] / 524288) and _d26['num_iterations'] == math.ceil(_d26['target_tokens'] / 1048576) and _d12_500k['num_iterations'] == math.ceil(_d12_500k['target_tokens'] / 500000) and _d12_500k['num_iterations'] != _d12_500k['target_tokens'] // 500000)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "NanoChat Time-to-GPT-2 Leaderboard (8×H100, CORE ≥ 0.256525)",
        "subtitle": "README.md:L14-L22 — 7 years of progress from OpenAI GPT-2 (168h, ~$43k)",
        "metrics": [
            {"label": "FineWeb-Edu vs ClimbMix", "broken": 2.76, "fixed": 2.02, "unit": "h", "better": "low", "broken_label": "d26 + fp8 (1M bs)", "fixed_label": "ClimbMix-400B"},
            {"label": "Baseline vs Autoresearch #2", "broken": 3.04, "fixed": 1.65, "unit": "h", "better": "low", "broken_label": "d24 baseline", "fixed_label": "autoresearch r2"},
            {"label": "Validation BPB", "broken": 0.74833, "fixed": 0.71800, "unit": "bpb", "better": "low", "broken_label": "d24 baseline", "fixed_label": "autoresearch r2"},
        ],
        "note": "d24-d26 matches GPT-2 (1.6B) CORE in ~1.65h on 8×H100 (~$48 on-demand, ~$15 spot).",
    }, allow_nan=False))
''')

A2_ANS = '''    vocab_size_no_special = vocab_size - len(SPECIAL_TOKENS)
    if vocab_size_no_special < 256:
        raise ValueError("vocab_size_no_special must be >= 256")
    special_map = {name: vocab_size_no_special + i for i, name in enumerate(SPECIAL_TOKENS)}
    chunks = re.findall(pattern, text)
    return vocab_size_no_special, special_map, chunks'''
A2_M = '    # your code: reserve len(SPECIAL_TOKENS) IDs at the end of vocab, validate >=256 base tokens, and pre-tokenize with pattern\n    return None'
A2_CODE = '''import re

''' + SPECIAL_TOKENS_DEF + '''
SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"""
# Pure-Python stdlib equivalent (no unicode \\p{} classes needed for ASCII tests)
PY_SPLIT_PATTERN = r"'(?:[sdmtSDMT]|[lL]{2}|[vV][eE]|[rR][eE])| ?[A-Za-z]+|[0-9]{1,2}| ?[^\\sA-Za-z0-9]+\\n*|\\s*\\n|\\s+(?!\\S)|\\s+"

def build_vocab_and_split(vocab_size, text, pattern=PY_SPLIT_PATTERN):
''' + A2_ANS + '\n'
V.step(
  kind='here', id='a2', part='A', at='0:07:47',
  title='NanoChat split pattern (\\p{N}{1,2}) & 9 special tokens',
  say='In <code>nanochat/tokenizer.py:L9-L26</code>, Karpathy trains a 32K BPE tokenizer with <a href="obsidian://open?vault=ml-wiki&file=wiki/sources/karpathy-repo-rustbpe">rustbpe</a> and runs inference with <code>tiktoken</code>. Two surgical choices matter: (1) <strong>9 <code>SPECIAL_TOKENS</code></strong> are appended <em>after</em> <code>vocab_size - 9</code> trained merges (never learned from raw text), and (2) <code>SPLIT_PATTERN</code> splits numbers with <strong><code>\\p{N}{1,2}</code></strong> instead of GPT-4\'s <code>\\p{N}{1,3}</code> so a 32K vocab doesn\'t waste merges on 3-digit numbers. See <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/bpe-tokenization">bpe-tokenization</a> &amp; <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/special-tokens">special-tokens</a>.',
  box=cut(A2_CODE, A2_ANS, A2_M),
  blanks=[(A2_M, A2_ANS)],
  hint='Compute <code>vocab_size_no_special = vocab_size - len(SPECIAL_TOKENS)</code>, raise <code>ValueError</code> if <code>&lt; 256</code>, build <code>{name: vocab_size_no_special + i for i, name in enumerate(SPECIAL_TOKENS)}</code>, and split with <code>re.findall(pattern, text)</code>.',
  holes='''    vocab_size_no_special = vocab_size - len(____)
    if vocab_size_no_special < 256:
        raise ValueError("vocab_size_no_special must be >= 256")
    special_map = {name: ____ + i for i, name in enumerate(SPECIAL_TOKENS)}
    chunks = re.findall(pattern, text)
    return vocab_size_no_special, special_map, chunks''',
  checks='''
_base, _smap, _chunks = build_vocab_and_split(32768, "Hello world! 12345 2026 I'm ready")
_too_small = False
try:
    build_vocab_and_split(264, "hi")
except ValueError:
    _too_small = True
_chk('32768 reserves 32759 trained merges + 9 special tokens (32759..32767)', lambda: _base == 32759 and len(_smap) == 9 and _smap['<|bos|>'] == 32759 and _smap['<|output_end|>'] == 32767)
_chk('contains all 4 chat & 4 tool special tokens plus <|bos|>', lambda: set(_smap.keys()) == set(SPECIAL_TOKENS))
_chk('digit regex chunks 12345 as [12, 34, 5] (\\p{N}{1,2}, NOT GPT-4 {1,3})', lambda: [c for c in _chunks if c.isdigit()] == ['12', '34', '5', '20', '26'])
_chk('vocab_size < 256 + 9 raises ValueError', lambda: _too_small)
''')

A3_ANS = '''    token_bytes = []
    for tid in range(vocab_size):
        if tid in special_ids:
            token_bytes.append(0)
        else:
            token_bytes.append(len(raw_token_bytes[tid]))
    return torch.tensor(token_bytes, dtype=torch.int32)'''
A3_A2 = '''    loss2d = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction='none')
    y = targets.view(-1)
    valid = y >= 0
    y_safe = torch.where(valid, y, torch.zeros_like(y))
    num_bytes = torch.where(valid, token_bytes[y_safe], torch.zeros_like(y, dtype=token_bytes.dtype))
    total_nats = (loss2d * (num_bytes > 0)).sum().item()
    total_bytes = num_bytes.sum().item()
    if total_bytes == 0:
        return float('inf')
    return total_nats / (math.log(2.0) * total_bytes)'''
A3_M1 = '    # your code: map each tid to 0 if special else len(raw_token_bytes[tid])\n    return None'
A3_M2 = '    # your code: mask ignore_index=-1 safely, skip 0-byte special tokens, return nats / (ln(2) * total_bytes)\n    return None'
A3_CODE = '''def build_token_bytes(vocab_size, raw_token_bytes, special_ids):
''' + A3_ANS + '''

def compute_bpb(logits, targets, token_bytes):
''' + A3_A2 + '\n'
V.step(
  kind='mac', id='a3', part='A', at='',
  title='Raw token_bytes (fix 2ce972a) & bits-per-byte (BPB)',
  say='Mean cross-entropy per token depends on vocab size — bigger vocabs pack more bytes per token. NanoChat reports <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/bits-per-byte">bits-per-byte</a> (<code>nanochat/loss_eval.py:L9-L65</code>), dividing total nats by <code>ln(2) * total_bytes</code> while excluding special tokens (<code>0</code> bytes) and <code>ignore_index=-1</code>. Notice commit <strong><code>2ce972a</code></strong>: decoding a lone UTF-8 continuation byte (e.g. <code>b"\\x80"</code>) to <code>str</code> silently corrupts it into 3-byte <code>U+FFFD</code> — affecting 193/32,768 tokens! Always measure <code>len(raw_token_bytes[tid])</code>.',
  given=HEAD,
  box=cut(cut(A3_CODE, A3_ANS, A3_M1), A3_A2, A3_M2),
  blanks=[(A3_M1, A3_ANS), (A3_M2, A3_A2)],
  hint='For <code>compute_bpb</code>, use <code>y_safe = torch.where(valid, y, torch.zeros_like(y))</code> before indexing <code>token_bytes[y_safe]</code> (negative targets crash MPS/indexing!). Multiply <code>loss2d * (num_bytes &gt; 0)</code> so 0-byte special tokens contribute 0 nats.',
  holes='''    token_bytes = [0 if tid in ____ else len(raw_token_bytes[tid]) for tid in range(vocab_size)]
    ...
    valid = y >= 0
    y_safe = torch.where(valid, y, torch.zeros_like(y))
    num_bytes = torch.where(valid, token_bytes[____], torch.zeros_like(y, dtype=token_bytes.dtype))
    total_nats = (loss2d * (num_bytes > 0)).sum().item()
    return total_nats / (math.log(2.0) * total_bytes)''',
  checks='''
import json as _ab_json
_raw = [b"a", b"the", b"\\x80", b"\\xff", b" world", b"<|bos|>", b"<|user_start|>"]
_tb = build_token_bytes(len(_raw), _raw, special_ids={5, 6})
_tb_buggy = torch.tensor([len(x.decode("utf-8", errors="replace").encode("utf-8")) if i not in {5, 6} else 0 for i, x in enumerate(_raw)], dtype=torch.int32)
torch.manual_seed(7)
_logits = torch.randn(2, 4, len(_raw))
_targets = torch.tensor([[1, 2, 5, -1], [0, 4, 6, 3]], dtype=torch.long)
_bpb = compute_bpb(_logits, _targets, _tb)
_bpb_buggy = compute_bpb(_logits, _targets, _tb_buggy)
_ce = F.cross_entropy(_logits.view(-1, 7), _targets.view(-1), ignore_index=-1, reduction='none')
_ref_nats = (_ce[0] + _ce[1] + _ce[4] + _ce[5] + _ce[7]).item()
_ref_bytes = 3 + 1 + 1 + 6 + 1
_ref_bpb = _ref_nats / (math.log(2.0) * _ref_bytes)
_all_masked = compute_bpb(_logits, torch.full_like(_targets, -1), _tb)
_chk('token_bytes uses raw byte lengths (b"\\x80" -> 1 byte, NOT 3-byte U+FFFD)', lambda: _tb is not None and _tb.tolist() == [1, 3, 1, 1, 6, 0, 0])
_chk('compute_bpb ignores both -1 targets and 0-byte special tokens', lambda: _bpb is not None and _close(_bpb, _ref_bpb, 1e-5))
_chk('raw bytes vs buggy UTF-8 replacement differ substantially on partial bytes', lambda: abs(_bpb - _bpb_buggy) > 0.2)
_chk('all-masked batch returns inf instead of dividing by zero', lambda: math.isinf(_all_masked))
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "token_bytes Fix (Commit 2ce972a): Raw Bytes vs UTF-8 Round-Trip",
        "subtitle": "Corrupted U+FFFD inflates byte denominator on 193/32,768 partial-byte tokens",
        "metrics": [
            {"label": "Partial byte b'\\x80' count", "broken": 3, "fixed": 1, "unit": "bytes", "better": "low", "broken_label": "decode->encode U+FFFD", "fixed_label": "decode_single_token_bytes"},
            {"label": "Tiny-batch BPB", "broken": round(_bpb_buggy, 4), "fixed": round(_bpb, 4), "unit": "bpb", "better": "low", "broken_label": "Buggy str round-trip", "fixed_label": "Exact raw bytes"},
        ],
        "note": "Fixing 193/32,768 tokens shifts real nanochat val_bpb by ~+0.05% (more honest accounting).",
    }, allow_nan=False))
''')

A4_ANS = '''def norm(x):
    return F.rms_norm(x, (x.size(-1),))

def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], dim=3)

def compute_window_sizes(n_layer, sequence_len, window_pattern="SSSL"):
    pat = window_pattern.upper()
    long_w = sequence_len
    short_w = -(-long_w // 4 // 128) * 128
    m = {"L": (long_w, 0), "S": (short_w, 0)}
    wins = [m[pat[i % len(pat)]] for i in range(n_layer)]
    wins[-1] = (long_w, 0)
    return wins

def nanochat_qk_mlp_softcap(q, k, cos, sin, h, c_fc, c_proj, lm_head, softcap=15.0):
    q = norm(apply_rotary_emb(q, cos, sin)) * 1.2
    k = norm(apply_rotary_emb(k, cos, sin)) * 1.2
    mlp_out = c_proj(F.relu(c_fc(norm(h))).square())
    logits = lm_head(norm(h)).float()
    logits = softcap * torch.tanh(logits / softcap)
    return q, k, mlp_out, logits'''
A4_M = '# your code: implement norm, apply_rotary_emb (-theta), compute_window_sizes (last layer L), and nanochat_qk_mlp_softcap\npass'
A4_CODE = A4_ANS + '\n'
V.step(
  kind='mac', id='a4', part='A', at='0:20:11',
  title='Modern NanoChat block: RoPE, QK-Norm, ReLU², SSSL & Softcap 15',
  say='Compare GPT-2 (Lesson 9) with <code>nanochat/gpt.py:L42-L153, L287-L314, L511-L515</code>: zero biases, parameter-free <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/rmsnorm">RMSNorm</a>, <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/rope">RoPE</a> (note commit <code>3616a02</code>: rotates by <code>-theta</code>, transpose of textbook), <strong>QK-Norm × 1.2</strong> sharpening, <strong><code>ReLU²</code></strong> MLP, tiled <code>window_pattern="SSSL"</code> <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/attention-sinks-and-sliding-window">sliding windows</a> (final layer always <code>L</code>), and fp32 <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/logit-softcapping">logit softcapping</a> at <code>15</code>.',
  given=HEAD,
  box=cut(A4_CODE, A4_ANS, A4_M),
  blanks=[(A4_M, A4_ANS)],
  hint='Rotate pairs with <code>y1 = x1 * cos + x2 * sin</code>, <code>y2 = x1 * (-sin) + x2 * cos</code>. Short window rounds up to 128-token FA3 tiles: <code>-(-long_w // 4 // 128) * 128</code> (512 for 2048). MLP is <code>F.relu(c_fc(norm(h))).square()</code>.',
  holes='''    q = norm(apply_rotary_emb(q, cos, sin)) * ____
    k = norm(apply_rotary_emb(k, cos, sin)) * ____
    mlp_out = c_proj(F.relu(c_fc(norm(h))).____())
    logits = softcap * torch.tanh(logits / ____)''',
  checks='''
torch.manual_seed(0)
_q = torch.randn(1, 4, 2, 8)
_k = torch.randn(1, 4, 2, 8)
_t = torch.arange(4, dtype=torch.float32)
_inv = 1.0 / (100000 ** (torch.arange(0, 8, 2, dtype=torch.float32) / 8))
_fr = torch.outer(_t, _inv)
_cos, _sin = _fr.cos()[None, :, None, :], _fr.sin()[None, :, None, :]
_qr = apply_rotary_emb(_q, _cos, _sin)
_q1, _q2_half = _q[..., :4], _q[..., 4:]
_qr_ref = torch.cat([_q1 * _cos + _q2_half * _sin, _q1 * (-_sin) + _q2_half * _cos], dim=3)
_h = torch.randn(1, 4, 16)
_cfc = nn.Linear(16, 32, bias=False)
_cpr = nn.Linear(32, 16, bias=False)
_lm = nn.Linear(16, 20, bias=False)
with torch.no_grad():
    _lm.weight.mul_(50.0)
_q2, _k2, _mo, _lg = nanochat_qk_mlp_softcap(_q, _k, _cos, _sin, _h, _cfc, _cpr, _lm, softcap=15.0)
_wins = compute_window_sizes(6, 2048, "SSSL")
_chk('RoPE matches exact -theta rotation (non-identity, preserves norm, exact sign)', lambda: torch.allclose(_qr, _qr_ref, atol=1e-5) and not torch.allclose(_qr, _q, atol=1e-3) and torch.allclose(_qr.norm(dim=-1), _q.norm(dim=-1), atol=1e-5))
_chk('QK-Norm * 1.2 yields RMS = 1.2 per head vector', lambda: torch.allclose(_q2.pow(2).mean(-1).sqrt(), torch.full((1, 4, 2), 1.2), atol=1e-5) and torch.allclose(_k2.pow(2).mean(-1).sqrt(), torch.full((1, 4, 2), 1.2), atol=1e-5))
_chk('window_pattern="SSSL" at seq_len=2048 gives short=512 (ceil to 128) and forces final layer L=2048', lambda: _wins == [(512, 0), (512, 0), (512, 0), (2048, 0), (512, 0), (2048, 0)])
_chk('softcap=15 squashes huge logits strictly into (-15, 15)', lambda: _lg.abs().max().item() < 15.0 and _lg.abs().max().item() > 14.0)
_chk('ReLU^2 MLP output matches c_proj(relu(c_fc(norm(h)))^2)', lambda: torch.allclose(_mo, _cpr(F.relu(_cfc(norm(_h))).square()), atol=1e-6))
''')

A5_ANS = '''def has_ve(layer_idx, n_layer):
    return layer_idx % 2 == (n_layer - 1) % 2

def mix_value_embed(v, ve, x, ve_gate):
    gate = 3.0 * torch.sigmoid(ve_gate(x[..., :12]))
    return v + gate.unsqueeze(-1) * ve

def apply_smear(x, smear_gate, smear_lambda):
    gate = smear_lambda * torch.sigmoid(smear_gate(x[:, 1:, :24]))
    return torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)

def muoneq_polar_muonplus_step(G, W, coeffs, lr=0.02, wd=0.0):
    X = G.float()
    target_row = X.norm(dim=(-2, -1), keepdim=True) / (X.size(-2) ** 0.5)
    row_norm = X.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    X = X * (target_row / row_norm)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    tall = X.size(-2) > X.size(-1)
    for a, b, c in coeffs:
        if tall:
            A = X.mT @ X
            X = a * X + X @ (b * A + c * (A @ A))
        else:
            A = X @ X.mT
            X = a * X + (b * A + c * (A @ A)) @ X
    t_norm = min(X.size(-2), X.size(-1)) ** 0.5
    X = X * (t_norm / X.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6))
    mask = (X * W) >= 0
    return W - lr * X - lr * wd * W * mask'''
A5_M = '# your code: implement has_ve, mix_value_embed (3*sigmoid), apply_smear (prev token bigram), and muoneq_polar_muonplus_step\npass'
A5_CODE = A5_ANS + '\n'
V.step(
  kind='mac', id='a5', part='A', at='',
  title='Value Embeds, Smear & unified MuonAdamW (MuonEq + Polar + Muon+)',
  say='The rest of NanoChat\'s speed secret lives in <code>nanochat/gpt.py:L53-L97, L475-L508</code> and <code>nanochat/optim.py:L102-L180</code> (unified in <code>a9d0a86</code>): alternating <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/unet-skips-and-value-embeddings">Value Embeddings</a> (last layer always on, gate in <code>(0, 3)</code>), <strong>Smear</strong> bigram residual, mid-layer <strong>Backout</strong>, and <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/muon-optimizer">Muon</a> upgraded with <strong>MuonEq</strong> row equilibration, <strong>5-step Polar Express</strong>, <strong>Muon+</strong> norm snap to <code>√min(m,n)</code>, and <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/normuon-and-cautious-weight-decay">cautious weight decay</a>. Embeddings/lm_head/scalars stay in AdamW!',
  given=HEAD + '''POLAR_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]
''',
  box=cut(A5_CODE, A5_ANS, A5_M),
  blanks=[(A5_M, A5_ANS)],
  hint='Use <code>layer_idx % 2 == (n_layer - 1) % 2</code> for <code>has_ve</code>. In <code>muoneq_polar_muonplus_step</code>, snap Frobenius norm to <code>min(m, n) ** 0.5</code> and mask decay with <code>(X * W) >= 0</code>.',
  holes='''def has_ve(layer_idx, n_layer):
    return layer_idx % 2 == ____ % 2
...
    gate = 3.0 * torch.sigmoid(ve_gate(x[..., :12]))
    return v + gate.unsqueeze(-1) * ve
...
    t_norm = min(X.size(-2), X.size(-1)) ** 0.5
    X = X * (t_norm / X.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6))
    mask = (X * W) >= 0
    return W - lr * X - lr * wd * W * ____''',
  checks='''
torch.manual_seed(3)
_ve_layers_4 = [i for i in range(4) if has_ve(i, 4)]
_ve_layers_5 = [i for i in range(5) if has_ve(i, 5)]
_x = torch.randn(2, 5, 24)
_v = torch.randn(2, 5, 2, 8)
_ve = torch.randn(2, 5, 2, 8)
_vg = nn.Linear(12, 2, bias=False)
_vm = mix_value_embed(_v, _ve, _x, _vg)
_sg = nn.Linear(24, 1, bias=False)
_xs0 = apply_smear(_x, _sg, torch.tensor(0.0))
_xs1 = apply_smear(_x, _sg, torch.tensor(0.5))
_G = torch.randn(16, 32)
_G[0] *= 50.0
_W = torch.randn(16, 32)
_W_new = muoneq_polar_muonplus_step(_G, _W, POLAR_COEFFS, lr=0.05, wd=0.2)
_W_nowd = muoneq_polar_muonplus_step(_G, _W, POLAR_COEFFS, lr=0.05, wd=0.0)
_u_nowd = (_W - _W_nowd) / 0.05
_svals = torch.linalg.svdvals(_u_nowd)
_chk('has_ve alternates and always includes final layer (n=4 -> [1,3], n=5 -> [0,2,4])', lambda: _ve_layers_4 == [1, 3] and _ve_layers_5 == [0, 2, 4])
_chk('smear is identity when lambda=0 and leaves position 0 untouched when lambda>0', lambda: torch.allclose(_xs0, _x) and torch.allclose(_xs1[:, 0], _x[:, 0]) and not torch.allclose(_xs1[:, 1:], _x[:, 1:]))
_vm_ref = _v + (3.0 * torch.sigmoid(_vg(_x[..., :12]))).unsqueeze(-1) * _ve
_chk('value embed mixing matches v + 3*sigmoid(ve_gate(x[...,:12])) * ve exactly', lambda: _vm.shape == _v.shape and torch.allclose(_vm, _vm_ref, atol=1e-5) and not torch.allclose(_vm, _v))
_chk('Muon+ snaps orthogonalized update Frobenius norm to sqrt(min(16,32)) = 4.0', lambda: _close(_u_nowd.norm().item(), 4.0, 1e-4))
_cwd_ref = _W_nowd - 0.05 * 0.2 * _W * ((_u_nowd * _W) >= 0)
_chk('cautious weight decay matches (W - lr*X) - lr*wd*W*((X*W)>=0) exactly', lambda: torch.allclose(_W_new, _cwd_ref, atol=1e-5) and not torch.allclose(_W_new, _W_nowd))
_chk('MuonEq + Polar Express tightens singular values around 1.0 even with 50x row outlier', lambda: _svals.min().item() > 0.6 and _svals.max().item() < 1.35)
''')

# =============================================================================
# PART B — Conversation Protocol & Assistant-Only SFT (b1..b5)
# =============================================================================

B1_ANS = '''    import copy
    msgs = copy.deepcopy(conversation["messages"])
    if msgs and msgs[0]["role"] == "system":
        assert len(msgs) >= 2 and msgs[1]["role"] == "user", "System message must be followed by a user message"
        msgs[1]["content"] = msgs[0]["content"] + "\\n\\n" + msgs[1]["content"]
        msgs = msgs[1:]
    assert len(msgs) >= 1, "Conversation must have at least 1 message"
    for i, m in enumerate(msgs):
        expected = "user" if i % 2 == 0 else "assistant"
        assert m["role"] == expected, f"Message {i} is {m['role']}, expected {expected}"
    return msgs'''
B1_M = '    # your code: deep-copy, merge optional system message into first user message with "\\n\\n", assert user/assistant alternation\n    return None'
B1_CODE = '''def normalize_messages(conversation):
''' + B1_ANS + '\n'
V.step(
  kind='here', id='b1', part='B', at='1:01:06',
  title='System-message surgery & strict role alternation',
  say='At <code>1:01:06</code> of <a href="obsidian://open?vault=ml-wiki&file=wiki/sources/src-2025-deep-dive-llms">Deep Dive into LLMs</a>, we switch from a <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/base-vs-assistant-model">base document simulator to an assistant</a>. NanoChat has <em>no</em> <code>&lt;|system_start|&gt;</code> token! In <code>nanochat/tokenizer.py:L157-L182</code>, <code>render_conversation</code> deep-copies the conversation (so callers aren\'t mutated), merges a leading <code>system</code> message into the first <code>user</code> message with <code>"\\n\\n"</code>, and asserts strict <code>user, assistant, user, ...</code> alternation. See <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/chat-templates">chat-templates</a>.',
  box=cut(B1_CODE, B1_ANS, B1_M),
  blanks=[(B1_M, B1_ANS)],
  hint='Call <code>copy.deepcopy(conversation["messages"])</code> first. If <code>msgs[0]["role"] == "system"</code>, assert <code>msgs[1]["role"] == "user"</code>, prepend <code>msgs[0]["content"] + "\\n\\n"</code>, and slice <code>msgs = msgs[1:]</code>.',
  holes='''    msgs = copy.deepcopy(conversation["messages"])
    if msgs and msgs[0]["role"] == "system":
        assert len(msgs) >= 2 and msgs[1]["role"] == "user"
        msgs[1]["content"] = msgs[0]["content"] + ____ + msgs[1]["content"]
        msgs = msgs[1:]
    for i, m in enumerate(msgs):
        expected = ____ if i % 2 == 0 else "assistant"
        assert m["role"] == expected
    return msgs''',
  checks='''
_orig = {"messages": [
    {"role": "system", "content": "Be concise."},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello!"},
]}
_norm = normalize_messages(_orig)
_bad_sys = False
try:
    normalize_messages({"messages": [{"role": "system", "content": "x"}, {"role": "assistant", "content": "y"}]})
except AssertionError:
    _bad_sys = True
_bad_alt = False
try:
    normalize_messages({"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]})
except AssertionError:
    _bad_alt = True
_chk('merges system into first user message with "\\n\\n"', lambda: _norm is not None and len(_norm) == 2 and _norm[0] == {"role": "user", "content": "Be concise.\\n\\nHi"})
_chk('does NOT mutate caller conversation dict (deep copy)', lambda: _norm is not None and len(_orig["messages"]) == 3 and _orig["messages"][1]["content"] == "Hi")
_chk('asserts system must be followed by user', lambda: _bad_sys)
_chk('asserts strict user/assistant alternation', lambda: _bad_alt)
''')

B2_ANS = '''    import copy
    ids, mask = [], []
    def add(toks, mval):
        if isinstance(toks, int):
            toks = [toks]
        ids.extend(toks)
        mask.extend([mval] * len(toks))

    messages = copy.deepcopy(conversation["messages"])
    if messages[0]["role"] == "system":
        assert messages[1]["role"] == "user"
        messages[1]["content"] = messages[0]["content"] + "\\n\\n" + messages[1]["content"]
        messages = messages[1:]

    bos = tokenizer.get_bos_token_id()
    u_s, u_e = tokenizer.encode_special("<|user_start|>"), tokenizer.encode_special("<|user_end|>")
    a_s, a_e = tokenizer.encode_special("<|assistant_start|>"), tokenizer.encode_special("<|assistant_end|>")
    p_s, p_e = tokenizer.encode_special("<|python_start|>"), tokenizer.encode_special("<|python_end|>")
    o_s, o_e = tokenizer.encode_special("<|output_start|>"), tokenizer.encode_special("<|output_end|>")

    add(bos, 0)
    for i, msg in enumerate(messages):
        must = "user" if i % 2 == 0 else "assistant"
        assert msg["role"] == must
        content = msg["content"]
        if msg["role"] == "user":
            add(u_s, 0)
            add(tokenizer.encode(content), 0)
            add(u_e, 0)
        else:
            add(a_s, 0)
            if isinstance(content, str):
                add(tokenizer.encode(content), 1)
            else:
                for part in content:
                    vids = tokenizer.encode(part["text"])
                    if part["type"] == "text":
                        add(vids, 1)
                    elif part["type"] == "python":
                        add(p_s, 1); add(vids, 1); add(p_e, 1)
                    elif part["type"] == "python_output":
                        add(o_s, 0); add(vids, 0); add(o_e, 0)
                    else:
                        raise ValueError(f"Unknown part type: {part['type']}")
            add(a_e, 1)
    return ids[:max_tokens], mask[:max_tokens]'''
B2_M = '    # your code: render conversation into (ids, mask) matching nanochat/tokenizer.py:L140-L224\n    return None'
B2_CODE = TINY_TOK_DEF + '''
def render_conversation(tokenizer, conversation, max_tokens=2048):
''' + B2_ANS + '\n'
V.step(
  kind='here', id='b2', part='B', at='1:06:36',
  title='render_conversation & assistant-only loss mask (tool outputs = 0!)',
  say='The heart of SFT is <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/completion-only-loss-masking">completion-only loss masking</a> (<code>nanochat/tokenizer.py:L140-L224</code>). Every token gets a loss mask: <strong><code>0</code></strong> for <code>&lt;|bos|&gt;</code>, user turns, <code>&lt;|assistant_start|&gt;</code>, and <strong><code>&lt;|output_start|&gt;...&lt;|output_end|&gt;</code></strong> (Python REPL outputs come from Python, never the model!); <strong><code>1</code></strong> for assistant text, <code>&lt;|python_start|&gt;...&lt;|python_end|&gt;</code>, and <code>&lt;|assistant_end|&gt;</code> (teaches when to call tools &amp; when to stop!).',
  box=cut(B2_CODE, B2_ANS, B2_M),
  blanks=[(B2_M, B2_ANS)],
  hint='Only supervise tokens the assistant generates: text (<code>1</code>), python tool call + delimiters (<code>1</code>), and <code>&lt;|assistant_end|&gt;</code> (<code>1</code>). Mask <code>&lt;|output_start|&gt;</code>, its tokens, and <code>&lt;|output_end|&gt;</code> with <code>0</code>.',
  holes='''    add(a_s, ____)
    ...
    elif part["type"] == "python":
        add(p_s, ____); add(vids, ____); add(p_e, ____)
    elif part["type"] == "python_output":
        add(o_s, ____); add(vids, ____); add(o_e, ____)
    add(a_e, ____)''',
  checks='''
_tok = MiniTokenizer()
_conv = {"messages": [
    {"role": "user", "content": "What is 12 / 60?"},
    {"role": "assistant", "content": [
        {"type": "text", "text": "Compute "},
        {"type": "python", "text": "12/60"},
        {"type": "python_output", "text": "0.2"},
        {"type": "text", "text": "answer is 0.2"},
    ]},
]}
_ids, _mask = render_conversation(_tok, _conv)
_as = _tok.encode_special("<|assistant_start|>")
_ae = _tok.encode_special("<|assistant_end|>")
_ps = _tok.encode_special("<|python_start|>")
_pe = _tok.encode_special("<|python_end|>")
_os = _tok.encode_special("<|output_start|>")
_oe = _tok.encode_special("<|output_end|>")
_idx_os = _ids.index(_os)
_idx_oe = _ids.index(_oe)
_idx_ps = _ids.index(_ps)
_idx_pe = _ids.index(_pe)
_chk('BOS, ALL user tokens, and <|assistant_start|> have mask=0', lambda: _ids[0] == _tok.get_bos_token_id() and all(m == 0 for m in _mask[:_ids.index(_as) + 1]))
_chk('python tool call tokens (<|python_start|>...<|python_end|>) have mask=1', lambda: all(m == 1 for m in _mask[_idx_ps:_idx_pe+1]))
_chk('python_output tokens (<|output_start|>...<|output_end|>) have mask=0', lambda: all(m == 0 for m in _mask[_idx_os:_idx_oe+1]))
_chk('<|assistant_end|> has mask=1 (teaches model when to stop)', lambda: _ids[-1] == _ae and _mask[-1] == 1)
_chk('truncates cleanly to max_tokens', lambda: len(render_conversation(_tok, _conv, max_tokens=7)[0]) == 7 and len(render_conversation(_tok, _conv, max_tokens=7)[1]) == 7)
''')

B3_ANS = '''    import copy
    conv = copy.deepcopy(conversation)
    messages = conv["messages"]
    assert messages[-1]["role"] == "assistant", "Last message must be from the Assistant"
    messages.pop()
    ids, _ = render_conversation(tokenizer, conv)
    ids.append(tokenizer.encode_special("<|assistant_start|>"))
    return ids'''
B3_M = '    # your code: pop final assistant message, render prefix, append <|assistant_start|>\n    return None'
B3_CODE = TINY_TOK_DEF + '''
def render_conversation(tokenizer, conversation, max_tokens=2048):
    import copy
    ids, mask = [], []
    def add(toks, mval):
        if isinstance(toks, int):
            toks = [toks]
        ids.extend(toks); mask.extend([mval] * len(toks))
    messages = copy.deepcopy(conversation["messages"])
    if messages[0]["role"] == "system":
        messages[1]["content"] = messages[0]["content"] + "\\n\\n" + messages[1]["content"]
        messages = messages[1:]
    add(tokenizer.get_bos_token_id(), 0)
    u_s, u_e = tokenizer.encode_special("<|user_start|>"), tokenizer.encode_special("<|user_end|>")
    a_s, a_e = tokenizer.encode_special("<|assistant_start|>"), tokenizer.encode_special("<|assistant_end|>")
    for msg in messages:
        if msg["role"] == "user":
            add(u_s, 0); add(tokenizer.encode(msg["content"]), 0); add(u_e, 0)
        else:
            add(a_s, 0); add(tokenizer.encode(msg["content"]), 1); add(a_e, 1)
    return ids[:max_tokens], mask[:max_tokens]

def render_for_completion(tokenizer, conversation):
''' + B3_ANS + '\n'
V.step(
  kind='here', id='b3', part='B', at='',
  title='render_for_completion (priming RL rollouts & evals)',
  say='During RL (<code>scripts/chat_rl.py:L96</code>) and eval (<code>scripts/chat_eval.py:L41, L106</code>), we want to feed the entire conversation <em>up to</em> the assistant\'s next turn and let the model generate. <code>render_for_completion</code> (<code>nanochat/tokenizer.py:L241-L259</code>) deep-copies the dict, asserts the last message is <code>"assistant"</code>, pops it, renders the prefix, and appends <code>&lt;|assistant_start|&gt;</code>.',
  box=cut(B3_CODE, B3_ANS, B3_M),
  blanks=[(B3_M, B3_ANS)],
  hint='Deep-copy <code>conversation</code> before calling <code>messages.pop()</code>, call <code>ids, _ = render_conversation(tokenizer, conv)</code>, then append <code>tokenizer.encode_special("&lt;|assistant_start|&gt;")</code>.',
  holes='''    conv = copy.deepcopy(conversation)
    messages = conv["messages"]
    assert messages[-1]["role"] == "assistant"
    messages.____()
    ids, _ = render_conversation(tokenizer, conv)
    ids.append(tokenizer.encode_special(____))
    return ids''',
  checks='''
_tok = MiniTokenizer()
_conv = {"messages": [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "Hello"},
    {"role": "user", "content": "2 + 3"},
    {"role": "assistant", "content": "5"},
]}
_prompt = render_for_completion(_tok, _conv)
_bad = False
try:
    render_for_completion(_tok, {"messages": [{"role": "user", "content": "hi"}]})
except AssertionError:
    _bad = True
_chk('ends with <|assistant_start|> token', lambda: _prompt is not None and _prompt[-1] == _tok.encode_special("<|assistant_start|>"))
_chk('removes final assistant answer but preserves earlier turns', lambda: len(_conv["messages"]) == 4 and _tok.encode_special("<|assistant_end|>") in _prompt and _prompt.count(_tok.encode_special("<|user_start|>")) == 2)
_chk('raises AssertionError if last message is not assistant', lambda: _bad)
''')

B4_ANS = '''    row_capacity = max_seq_len + 1
    buf = list(conversations)
    rows, mask_rows, row_lengths = [], [], []
    while buf:
        row, mrow = [], []
        padded = False
        while len(row) < row_capacity:
            remaining = row_capacity - len(row)
            best_idx, best_len = -1, 0
            for i, (cid, _) in enumerate(buf):
                if len(cid) <= remaining and len(cid) > best_len:
                    best_idx, best_len = i, len(cid)
            if best_idx >= 0:
                cid, cmask = buf.pop(best_idx)
                row.extend(cid)
                mrow.extend(cmask)
            else:
                content_len = len(row)
                row.extend([bos_token] * remaining)
                mrow.extend([0] * remaining)
                padded = True
                break
        row_lengths.append(content_len if padded else row_capacity)
        rows.append(row[:row_capacity])
        mask_rows.append(mrow[:row_capacity])
    return rows, mask_rows, row_lengths'''
B4_M = '    # your code: pack largest fitting conversation into row_capacity=max_seq_len+1; pad remainder with bos_token & mask=0\n    return None'
B4_CODE = '''def pack_bos_bestfit(conversations, max_seq_len, bos_token=0):
''' + B4_ANS + '\n'
V.step(
  kind='mac', id='b4', part='B', at='',
  title='BOS-aligned best-fit packing (zero cropped tokens)',
  say='Naive <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/sequence-packing">sequence packing</a> crops conversations mid-sentence, throwing away answers! <code>sft_data_generator_bos_bestfit</code> (<code>scripts/chat_sft.py:L180-L262</code>) starts every row on a <code>&lt;|bos|&gt;</code>, greedily pops the <strong>largest</strong> conversation from the buffer that fits <code>remaining = (max_seq_len + 1) - len(row)</code>, and when nothing fits, pads with <code>bos_token</code> + <code>mask=0</code>. Zero tokens discarded!',
  given=HEAD,
  box=cut(B4_CODE, B4_ANS, B4_M),
  blanks=[(B4_M, B4_ANS)],
  hint='Track <code>best_idx</code> and <code>best_len</code> scanning <code>buf</code> for <code>len(cid) &lt;= remaining and len(cid) &gt; best_len</code>. If none fits, set <code>content_len = len(row)</code>, extend with <code>[bos_token]*remaining</code> and <code>[0]*remaining</code>, and break.',
  holes='''        if best_idx >= 0:
            cid, cmask = buf.pop(best_idx)
            row.extend(cid); mrow.extend(cmask)
        else:
            content_len = len(row)
            row.extend([____] * remaining)
            mrow.extend([____] * remaining)
            padded = True
            break''',
  checks='''
import json as _ab_json
_convs = [
    ([0, 1, 2, 3, 4, 5, 6], [0, 0, 0, 1, 1, 1, 1]),
    ([0, 10, 11, 12, 13], [0, 0, 1, 1, 1]),
    ([0, 20, 21, 22, 23, 24], [0, 0, 0, 1, 1, 1]),
    ([0, 30, 31, 32], [0, 0, 1, 1]),
]
_rows, _mrows, _lens = pack_bos_bestfit(_convs, max_seq_len=10, bos_token=99)
_pad_rows, _pad_mrows, _pad_lens = pack_bos_bestfit([([0, 1, 2, 3, 4], [0, 0, 1, 1, 1])], max_seq_len=8, bos_token=99)
_bf_util = sum(sum(1 for t in r if t != 99) for r in _rows) / (len(_rows) * 11)
_chk('best-fit packs (7+4) and (6+5) into 2 full rows of length 11 with zero padding', lambda: len(_rows) == 2 and _lens == [11, 11] and all(99 not in r for r in _rows))
_chk('all 22 original tokens preserved (no cropping/loss)', lambda: sum(len(c[0]) for c in _convs) == sum(_lens))
_chk('unfillable remainder pads with bos_token=99 and mask=0', lambda: _pad_lens == [5] and _pad_rows[0][5:] == [99, 99, 99, 99] and _pad_mrows[0][5:] == [0, 0, 0, 0])
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "BOS Best-Fit Packing vs Unpacked Single-Conv Padding",
        "subtitle": "Packing 4 conversations (len 7, 5, 6, 4) into max_seq_len+1 = 11 rows",
        "metrics": [
            {"label": "Rows required", "broken": 4, "fixed": len(_rows), "unit": "rows", "better": "low", "broken_label": "1 conv/row (naive)", "fixed_label": "BOS best-fit"},
            {"label": "Token utilization", "broken": 50.0, "fixed": round(100 * _bf_util, 1), "unit": "%", "better": "high", "broken_label": "1 conv/row (naive)", "fixed_label": "BOS best-fit"},
        ],
        "note": "Zero tokens are truncated or dropped while cutting padded compute in half.",
    }, allow_nan=False))
''')

B5_ANS = '''def shift_and_mask_sft(batch_ids, mask_rows, row_lengths):
    inputs = batch_ids[:, :-1].contiguous()
    targets = batch_ids[:, 1:].clone().contiguous()
    mask_targets = mask_rows[:, 1:]
    targets[mask_targets == 0] = -1
    row_capacity = batch_ids.size(1)
    for i, clen in enumerate(row_lengths):
        if clen < row_capacity:
            targets[i, clen - 1:] = -1
    return inputs, targets

def get_lr_multiplier(progress, warmup_ratio=0.0, warmdown_ratio=0.5, final_lr_frac=0.0):
    if warmup_ratio > 0 and progress < warmup_ratio:
        return (progress + 1e-8) / warmup_ratio
    if progress <= 1.0 - warmdown_ratio:
        return 1.0
    decay = (progress - (1.0 - warmdown_ratio)) / warmdown_ratio
    return (1.0 - decay) * 1.0 + decay * final_lr_frac

def get_muon_momentum(it):
    frac = min(it / 300.0, 1.0)
    return (1.0 - frac) * 0.85 + frac * 0.95'''
B5_M = '# your code: shift inputs/targets by 1, apply mask_rows[:, 1:] == 0 -> -1, mask padding, plus LR & Muon momentum schedules\npass'
B5_CODE = B5_ANS + '\n'
V.step(
  kind='mac', id='b5', part='B', at='',
  title='Shifted mask alignment & zero prompt-gradient SFT step',
  say='The #1 silent SFT bug is off-by-one masking! In <code>scripts/chat_sft.py:L282-L296</code>, autoregressive next-token prediction shifts by 1: <code>inputs = batch[:, :-1]</code>, <code>targets = batch[:, 1:]</code>, so the mask MUST shift too: <strong><code>mask_targets = mask_rows[:, 1:]</code></strong>, setting <code>targets[mask_targets == 0] = -1</code>. Also implement NanoChat\'s progress-based <code>get_lr_multiplier</code> and <code>get_muon_momentum</code> (<code>0.85 → 0.95</code> over 300 steps). See <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/padding-side-and-batch-alignment">padding-side-and-batch-alignment</a>.',
  given=HEAD,
  box=cut(B5_CODE, B5_ANS, B5_M),
  blanks=[(B5_M, B5_ANS)],
  hint='Remember to <code>.clone()</code> <code>targets</code> before writing <code>-1</code> in-place so you don\'t mutate <code>batch_ids</code>. Mask padding positions <code>clen - 1:</code> for every row with <code>clen &lt; row_capacity</code>.',
  holes='''    inputs = batch_ids[:, :-1].contiguous()
    targets = batch_ids[:, 1:].clone().contiguous()
    mask_targets = mask_rows[:, ____]
    targets[mask_targets == 0] = ____
    for i, clen in enumerate(row_lengths):
        if clen < row_capacity:
            targets[i, clen - 1:] = -1''',
  checks='''
torch.manual_seed(1)
_b = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [0, 8, 9, 10, 0, 0, 0, 0]], dtype=torch.long)
_m = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 1, 1, 0, 0, 0, 0]], dtype=torch.int8)
_b_orig = _b.clone()
_inp, _tgt = shift_and_mask_sft(_b, _m, row_lengths=[8, 4])
_lg = torch.randn(2, 7, 16, requires_grad=True)
_loss = F.cross_entropy(_lg.view(-1, 16), _tgt.view(-1), ignore_index=-1)
_loss.backward()
_masked_pos = (_tgt == -1)
_chk('did not mutate input batch_ids tensor', lambda: torch.equal(_b, _b_orig))
_chk('exact +1 shift aligns targets [1,2,3,4,5,6,7] with mask_rows[:, 1:]', lambda: _tgt[0].tolist() == [-1, -1, 3, 4, 5, 6, 7] and _tgt[1].tolist() == [-1, 9, 10, -1, -1, -1, -1])
_chk('zero gradient flows from masked prompt & pad positions', lambda: _lg.grad[_masked_pos].abs().max().item() == 0.0 and _lg.grad[~_masked_pos].abs().max().item() > 0.0)
_chk('progress LR schedule handles warmup, constant, warmdown, and final_lr_frac', lambda: _close(get_lr_multiplier(0.05, warmup_ratio=0.1), 0.5, 1e-4) and _close(get_lr_multiplier(0.25), 1.0) and _close(get_lr_multiplier(0.5), 1.0) and _close(get_lr_multiplier(0.75), 0.5) and _close(get_lr_multiplier(1.0), 0.0) and _close(get_lr_multiplier(1.0, final_lr_frac=0.2), 0.2, 1e-6))
_chk('Muon momentum ramps 0.85 -> 0.90 -> 0.95 over 300 steps', lambda: _close(get_muon_momentum(0), 0.85) and _close(get_muon_momentum(150), 0.90) and _close(get_muon_momentum(500), 0.95))
''')

# =============================================================================
# PART C — Mid-Training History, PR #582 & Forgetting (c1..c5)
# =============================================================================

C1_ANS = '''def pack_deque_stream(conversations, seq_len, bos_token=0):
    from collections import deque
    buf = deque()
    for ids in conversations:
        buf.extend(ids)
    row_cap = seq_len + 1
    rows = []
    while len(buf) >= row_cap:
        rows.append([buf.popleft() for _ in range(row_cap)])
    bos_aligned = sum(1 for r in rows if r[0] == bos_token)
    dropped_tail = len(buf)
    return {
        'rows': rows,
        'bos_aligned_frac': bos_aligned / max(1, len(rows)),
        'dropped_tail': dropped_tail,
        'utilization': 1.0 if rows else 0.0,
    }'''
C1_M = '    # your code: stream all conversation IDs into a deque, slice contiguous (seq_len+1) rows, report bos_aligned_frac and dropped_tail\n    return None'
C1_CODE = C1_ANS + '\n'
V.step(
  kind='mac', id='c1', part='C', at='',
  title='Mid-training deque stream packing vs. BOS best-fit (43c29dd~1 → 1ddaad1)',
  say='Before commit <strong><code>1ddaad1</code></strong> (2026-01-31) folded <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/mid-training">mid-training</a> into <code>chat_sft.py</code>, <code>scripts/mid_train.py</code> (<code>43c29dd~1</code>) streamed conversations into one <code>deque</code> and sliced fixed <code>(B, T+1)</code> chunks — 100% token utilization, zero padding, <em>unmasked</em> loss! The catch: most rows start mid-conversation (no leading <code>&lt;|bos|&gt;</code>), leaking context across unrelated dialogues and dropping any trailing partial window. Once BOS best-fit packing arrived, Karpathy deleted <code>mid_train.py</code> (<a href="obsidian://open?vault=ml-wiki&file=wiki/sources/src-2026-nanochat-discussions">Discussion #497</a>).',
  given=HEAD,
  box=cut(C1_CODE, C1_ANS, C1_M),
  blanks=[(C1_M, C1_ANS)],
  hint='Extend a <code>collections.deque</code> with every list in <code>conversations</code>. While <code>len(buf) &gt;= seq_len + 1</code>, pop <code>seq_len + 1</code> tokens into <code>rows</code>. Check <code>r[0] == bos_token</code> for alignment.',
  holes='''    buf = deque()
    for ids in conversations:
        buf.extend(ids)
    while len(buf) >= seq_len + 1:
        rows.append([buf.____() for _ in range(seq_len + 1)])
    bos_aligned = sum(1 for r in rows if r[0] == ____)''',
  checks='''
import json as _ab_json
_convs = [
    [0, 11, 12, 13, 14, 15],      # len 6
    [0, 21, 22, 23, 24],          # len 5
    [0, 31, 32, 33, 34, 35, 36],  # len 7
    [0, 41, 42, 43],              # len 4
]  # total 22 tokens
_res = pack_deque_stream(_convs, seq_len=7, bos_token=0)  # row_cap=8 -> 2 rows (16 tok), 6 tail dropped
_res_exact = pack_deque_stream([[0, 1, 2, 3], [0, 4, 5, 6]], seq_len=3, bos_token=0)  # row_cap=4 -> 2 aligned rows
_chk('packs 22 tokens into 2 contiguous 8-token rows with 6 tail tokens dropped', lambda: _res is not None and len(_res['rows']) == 2 and _res['dropped_tail'] == 6 and _res['rows'][0] == [0, 11, 12, 13, 14, 15, 0, 21] and _res['rows'][1] == [22, 23, 24, 0, 31, 32, 33, 34])
_chk('row 1 starts mid-conversation (bos_aligned_frac = 0.5, NOT 1.0)', lambda: _close(_res['bos_aligned_frac'], 0.5, 1e-6) and _close(_res['utilization'], 1.0, 1e-6))
_chk('exact-multiple conversations achieve bos_aligned_frac=1.0 and dropped_tail=0', lambda: _close(_res_exact['bos_aligned_frac'], 1.0, 1e-6) and _res_exact['dropped_tail'] == 0)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "mid_train.py Deque Stream (43c29dd~1) vs BOS Best-Fit (1ddaad1)",
        "subtitle": "Why Karpathy folded mid_train.py into BOS-aligned chat_sft.py (Discussion #497)",
        "metrics": [
            {"label": "BOS-aligned rows", "broken": round(_res['bos_aligned_frac']*100, 1), "fixed": 100.0, "unit": "%", "better": "high", "broken_label": "deque stream (cuts convs)", "fixed_label": "BOS best-fit (clean starts)"},
            {"label": "Tail tokens discarded", "broken": _res['dropped_tail'], "fixed": 0, "unit": "tok", "better": "low", "broken_label": "deque stream", "fixed_label": "BOS best-fit (padded)"},
        ],
        "note": "Deque packing hits 100% fill but starts rows mid-dialogue; BOS best-fit preserves clean boundaries.",
    }, allow_nan=False))
''')

C2_ANS = '''def compare_pr582_masking(steps=35, lr=0.05):
    torch.manual_seed(0)
    # Vocab=24: 0=<bos>, 1..15=high-entropy user vocab, 16=<asst_s>, 17..22=answers, 23=<asst_e>
    V = 24
    # 12 conversations: 10 noisy user tokens whose topic token at pos 1 determines answer = 17 + (k % 6)
    convs, masks = [], []
    for k in range(12):
        topic = 1 + (k % 6)
        noise = torch.randint(7, 16, (9,)).tolist()
        convs.append([0, topic] + noise + [16, 17 + (k % 6), 23])
        masks.append([0] * 12 + [1, 1])
    convs_t = torch.tensor(convs, dtype=torch.long)
    masks_t = torch.tensor(masks, dtype=torch.int8)

    def train_one(use_mask):
        torch.manual_seed(7)
        # Tiny capacity-bottlenecked model (d=6) so wasting 84.6% of gradient on user prompts hurts assistant NLL
        emb = nn.Embedding(V, 6)
        pos = nn.Embedding(14, 6)
        w_q = nn.Linear(6, 6, bias=False)
        w_k = nn.Linear(6, 6, bias=False)
        w_v = nn.Linear(6, 6, bias=False)
        head = nn.Linear(6, V, bias=False)
        params = [emb.weight, pos.weight, w_q.weight, w_k.weight, w_v.weight, head.weight]
        opt = torch.optim.Adam(params, lr=lr)

        def fwd(x):
            B, T = x.shape
            h = emb(x) + pos(torch.arange(T))
            s = (w_q(h) @ w_k(h).transpose(-2, -1)) / math.sqrt(6.0)
            s = s.masked_fill(torch.tril(torch.ones(T, T)) == 0, float('-inf'))
            return head(h + F.softmax(s, dim=-1) @ w_v(h))

        tgt = convs_t[:, 1:].clone()
        if use_mask:
            tgt[masks_t[:, 1:] == 0] = -1
        for _ in range(steps):
            lg = fwd(convs_t[:, :-1])
            loss = F.cross_entropy(lg.reshape(-1, V), tgt.reshape(-1), ignore_index=-1)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            lg = fwd(convs_t[:, :-1])
            asst_tgt = convs_t[:, 1:].clone()
            asst_tgt[masks_t[:, 1:] == 0] = -1
            asst_nll = F.cross_entropy(lg.reshape(-1, V), asst_tgt.reshape(-1), ignore_index=-1).item()
            asst_acc = (lg[:, 11:, :].argmax(-1) == convs_t[:, 12:]).float().mean().item()
            prompt_grad_frac = 0.0 if use_mask else (masks_t[:, 1:] == 0).float().mean().item()
        return asst_nll, asst_acc, prompt_grad_frac

    unmasked_nll, unmasked_acc, unmasked_pfrac = train_one(False)
    masked_nll, masked_acc, masked_pfrac = train_one(True)
    return {
        'unmasked_asst_nll': round(unmasked_nll, 4),
        'masked_asst_nll': round(masked_nll, 4),
        'unmasked_asst_acc': unmasked_acc,
        'masked_asst_acc': masked_acc,
        'unmasked_prompt_grad_frac': unmasked_pfrac,
        'masked_prompt_grad_frac': masked_pfrac,
    }'''
C2_M = '    # your code: train capacity-limited tiny model with use_mask=False (commit 1ddaad1 bug) vs use_mask=True (PR #582 fix)\n    return None'
C2_CODE = C2_ANS + '\n'
V.step(
  kind='mac', id='c2', part='C', at='',
  title='PR #582 loss-masking ablation (commit 1ddaad1 bug → 83dccc2 fix)',
  say='When Karpathy deleted <code>mid_train.py</code> in <code>1ddaad1</code>, he accidentally copied <code>ids, _ = render_conversation(...)</code> into <code>chat_sft.py</code> — silently dropping <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/completion-only-loss-masking">completion-only loss masking</a>! One month later, <strong>PR #582</strong> (<code>83dccc2</code>) restored <code>targets[mask_targets == 0] = -1</code>. On the same run (<a href="obsidian://open?vault=ml-wiki&file=wiki/sources/src-2026-nanochat-discussions">Discussion #497</a>), <strong>HumanEval jumped 3.8× (<code>3.05% → 11.59%</code>)</strong>, GSM8K rose <code>7.88% → 9.63%</code>, and ARC-Easy rose <code>55.01% → 58.04%</code>. Prove on CPU why wasting a small model\'s capacity predicting user prompts hurts assistant NLL.',
  given=HEAD,
  box=cut(C2_CODE, C2_ANS, C2_M),
  blanks=[(C2_M, C2_ANS)],
  hint='Only set <code>tgt[masks_t[:, 1:] == 0] = -1</code> when <code>use_mask=True</code>, and evaluate BOTH models strictly on the assistant positions <code>masks_t[:, 1:] == 1</code>.',
  holes='''        tgt = convs_t[:, 1:].clone()
        if use_mask:
            tgt[masks_t[:, 1:] == 0] = ____
        ...
        asst_nll = F.cross_entropy(lg.reshape(-1, V), asst_tgt.reshape(-1), ignore_index=-1).item()''',
  checks='''
import json as _ab_json
_r = compare_pr582_masking(steps=35, lr=0.05)
_r0 = compare_pr582_masking(steps=0, lr=0.05)
_chk('at steps=0 both models start identical (sanity check)', lambda: _r0 is not None and _close(_r0['unmasked_asst_nll'], _r0['masked_asst_nll'], 1e-5))
_chk('masked SFT (PR #582) achieves much lower assistant NLL and higher accuracy than unmasked (1ddaad1 bug)', lambda: _r is not None and _r['masked_asst_nll'] < _r['unmasked_asst_nll'] - 0.15 and _r['masked_asst_acc'] >= _r['unmasked_asst_acc'])
_chk('prompt gradient share drops from >80% (unmasked) to exactly 0.0% (masked)', lambda: _r['unmasked_prompt_grad_frac'] > 0.80 and _r['masked_prompt_grad_frac'] == 0.0)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "PR #582 (83dccc2) Loss Masking Ablation: Unmasked vs Masked SFT",
        "subtitle": "Local tiny-capacity proof + live nanochat Discussion #497 HumanEval jump (3.05% → 11.59%)",
        "metrics": [
            {"label": "Assistant NLL (local tiny)", "broken": _r['unmasked_asst_nll'], "fixed": _r['masked_asst_nll'], "unit": "nats", "better": "low", "broken_label": "1ddaad1 unmasked", "fixed_label": "PR #582 masked"},
            {"label": "nanochat HumanEval (d20)", "broken": 3.05, "fixed": 11.59, "unit": "%", "better": "high", "broken_label": "Unmasked SFT", "fixed_label": "Masked SFT (3.8×)"},
        ],
        "note": "Unmasked SFT spends >70% of gradient budget modeling user prompts instead of assistant replies.",
    }, allow_nan=False))
''')

C3_ANS = '''def simulate_catastrophic_forgetting(sft_steps=10, lr=0.12):
    import copy
    torch.manual_seed(0)
    # 8 prompts sharing common chat-template framing (+0.8) plus unique query axis (eye)
    X_all = torch.eye(8) + 0.8
    y_all = torch.arange(8)
    base = nn.Sequential(nn.Linear(8, 12), nn.Tanh(), nn.Linear(12, 8))
    opt = torch.optim.Adam(base.parameters(), lr=0.05)
    for _ in range(120):
        loss = F.cross_entropy(base(X_all), y_all)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pre_acc = (base(X_all).argmax(-1) == y_all).float().mean().item()

    # Branch 1 (Signal vs Hype bug): 10 SFT steps on ONE single Q&A pair (prompt 0 -> new answer 7)
    m_narrow = copy.deepcopy(base)
    opt_n = torch.optim.Adam(m_narrow.parameters(), lr=lr)
    for _ in range(sft_steps):
        loss = F.cross_entropy(m_narrow(X_all[0:1]), torch.tensor([7]))
        opt_n.zero_grad(); loss.backward(); opt_n.step()

    # Branch 2 (Mixture fix): mix new Q&A (0 -> 7) with diverse anchor examples (1..7)
    m_mix = copy.deepcopy(base)
    opt_m = torch.optim.Adam(m_mix.parameters(), lr=lr)
    y_mix = torch.tensor([7, 1, 2, 3, 4, 5, 6, 7])
    for _ in range(sft_steps):
        loss = F.cross_entropy(m_mix(X_all), y_mix)
        opt_m.zero_grad(); loss.backward(); opt_m.step()

    with torch.no_grad():
        held_x, held_y = X_all[1:], y_all[1:]
        narrow_held_acc = (m_narrow(held_x).argmax(-1) == held_y).float().mean().item()
        narrow_collapse_frac = (m_narrow(held_x).argmax(-1) == 7).float().mean().item()
        mix_held_acc = (m_mix(held_x).argmax(-1) == held_y).float().mean().item()
        mix_new_ok = int(m_mix(X_all[0:1]).argmax(-1).item() == 7)
        narrow_new_ok = int(m_narrow(X_all[0:1]).argmax(-1).item() == 7)
    return {
        'pre_acc': pre_acc,
        'narrow_held_acc': narrow_held_acc,
        'narrow_collapse_frac': narrow_collapse_frac,
        'narrow_new_ok': narrow_new_ok,
        'mix_held_acc': mix_held_acc,
        'mix_new_ok': mix_new_ok,
    }'''
C3_M = '    # your code: pretrain base on 8 prompts, then compare narrow 1-example SFT vs mixture-anchored SFT on held-out prompts 1..7\n    return None'
C3_CODE = C3_ANS + '\n'
V.step(
  kind='mac', id='c3', part='C', at='',
  title='Catastrophic forgetting in 10 SFT steps (narrow vs. mixture)',
  say='In <a href="obsidian://open?vault=ml-wiki&file=wiki/sources/src-2025-signalvshype-nanochat">Signal vs Hype\'s Mac nanochat demo</a>, just <strong>10 SFT steps</strong> on one single Q&amp;A ("Why is the sky blue?") caused the model to answer all 7 held-out prompts — including "Hello!" — with that exact memorized sentence! Why? Shared output-layer biases and weights drift steeply toward the single target unless SFT mixes diverse anchors (like <code>SmolTalk + MMLU + GSM8K</code>). Reproduce that collapse and fix it live on CPU.',
  given=HEAD,
  box=cut(C3_CODE, C3_ANS, C3_M),
  blanks=[(C3_M, C3_ANS)],
  hint='Train <code>base</code> on <code>X_all = torch.eye(8) + 0.8</code> (shared chat-template framing + unique query features), <code>copy.deepcopy</code> twice, run 10 steps on <code>X_all[0:1] → [7]</code> for <code>m_narrow</code> vs full <code>X_all → [7,1,2,3,4,5,6,7]</code> for <code>m_mix</code>.',
  holes='''    for _ in range(sft_steps):
        loss = F.cross_entropy(m_narrow(X_all[0:1]), torch.tensor([7]))
        opt_n.zero_grad(); loss.backward(); opt_n.step()
    ...
    narrow_held_acc = (m_narrow(held_x).argmax(-1) == held_y).float().mean().item()
    mix_held_acc = (m_mix(held_x).argmax(-1) == held_y).float().mean().item()''',
  checks='''
import json as _ab_json
_r = simulate_catastrophic_forgetting(sft_steps=10, lr=0.12)
_r0 = simulate_catastrophic_forgetting(sft_steps=0, lr=0.12)
_chk('base model starts at 100% accuracy before SFT (pre_acc == 1.0)', lambda: _r is not None and _r0 is not None and _r['pre_acc'] == 1.0 and _r0['narrow_held_acc'] == 1.0)
_chk('narrow 1-Q&A SFT learns new answer 7 but collapses held-out prompts (narrow_held_acc < 0.30, collapse > 0.75)', lambda: _r['narrow_new_ok'] == 1 and _r['narrow_held_acc'] < 0.30 and _r['narrow_collapse_frac'] > 0.75)
_chk('diverse mixture SFT learns new answer 7 while keeping 100% held-out accuracy', lambda: _r['mix_new_ok'] == 1 and _r['mix_held_acc'] == 1.0)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Catastrophic Forgetting: 1-Example Narrow SFT vs Anchored Mixture",
        "subtitle": "Reproducing Signal vs Hype's 10-step SFT collapse on held-out prompts",
        "metrics": [
            {"label": "Held-out prompt accuracy", "broken": round(_r['narrow_held_acc']*100, 1), "fixed": round(_r['mix_held_acc']*100, 1), "unit": "%", "better": "high", "broken_label": "1-Q&A narrow SFT", "fixed_label": "Anchored mixture SFT"},
            {"label": "Collapse to memorized class", "broken": round(_r['narrow_collapse_frac']*100, 1), "fixed": 0.0, "unit": "%", "better": "low", "broken_label": "1-Q&A narrow SFT", "fixed_label": "Anchored mixture SFT"},
        ],
        "note": "That is why nanochat mixes SmolTalk + MMLU + GSM8K + SpellingBee in every SFT batch.",
    }, allow_nan=False))
''')

C4_ANS = '''def build_task_mixture_index(lengths, seed=42):
    import random
    index_map = []
    for task_idx, n in enumerate(lengths):
        for local_idx in range(n):
            index_map.append((task_idx, local_idx))
    random.Random(seed).shuffle(index_map)
    return index_map

def warm_start_optimizer_reset_lrs(optimizer, state_dict, init_lr_frac=0.8):
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    optimizer.load_state_dict(state_dict)
    for g, blr in zip(optimizer.param_groups, base_lrs):
        new_lr = blr * init_lr_frac
        g["lr"] = new_lr
        g["initial_lr"] = new_lr
    return [g["lr"] for g in optimizer.param_groups]'''
C4_M = '# your code: build deterministically shuffled TaskMixture index map and warm-start optimizer while resetting LRs\npass'
C4_CODE = C4_ANS + '\n'
V.step(
  kind='mac', id='c4', part='C', at='1:16:33',
  title='TaskMixture & SFT warm-start optimizer LR reset',
  say='Two subtle bugs prevented in <code>tasks/common.py</code> and <code>scripts/chat_sft.py:L139-L159</code>! First, <code>TaskMixture</code> deterministically shuffles <code>(task_idx, local_idx)</code> pairs across <code>SmolTalk</code> + <code>MMLU×3</code> + <code>GSM8K×4</code> so epochs stay balanced and prevent forgetting. Second, warm-starting AdamW/Muon momentum from the pretrained checkpoint via <code>load_state_dict</code> <strong>silently overwrites your LRs with ~0</strong> (because pretrain warmdown ended at ~0)! Save and restore <code>base_lrs * init_lr_frac</code> immediately after loading.',
  given=HEAD,
  box=cut(C4_CODE, C4_ANS, C4_M),
  blanks=[(C4_M, C4_ANS)],
  hint='Build <code>[(task_idx, local_idx) ...]</code> and shuffle with <code>random.Random(seed).shuffle(index_map)</code>. In <code>warm_start_optimizer_reset_lrs</code>, snapshot <code>base_lrs = [g["lr"] for g in optimizer.param_groups]</code> <em>before</em> <code>load_state_dict</code>.',
  holes='''    base_lrs = [g["lr"] for g in optimizer.param_groups]
    optimizer.load_state_dict(state_dict)
    for g, blr in zip(optimizer.param_groups, base_lrs):
        g["lr"] = blr * ____
        g["initial_lr"] = g["lr"]''',
  checks='''
_m1 = build_task_mixture_index([3, 2, 4], seed=42)
_m2 = build_task_mixture_index([3, 2, 4], seed=42)
_m3 = build_task_mixture_index([3, 2, 4], seed=7)
_p1 = nn.Parameter(torch.randn(4, 4))
_p2 = nn.Parameter(torch.randn(4))
_pre_opt = torch.optim.AdamW([{'params': [_p1], 'lr': 0.02}, {'params': [_p2], 'lr': 0.2}])
_p1.grad = torch.ones_like(_p1); _p2.grad = torch.ones_like(_p2)
_pre_opt.step()
for _g in _pre_opt.param_groups:
    _g['lr'] = 0.0
_saved_sd = _pre_opt.state_dict()
_sft_opt = torch.optim.AdamW([{'params': [_p1], 'lr': 0.01}, {'params': [_p2], 'lr': 0.1}])
_lrs = warm_start_optimizer_reset_lrs(_sft_opt, _saved_sd, init_lr_frac=0.8)
_chk('TaskMixture is deterministic for fixed seed and covers every (task, local) pair', lambda: _m1 == _m2 and _m1 != _m3 and len(_m1) == 9 and len(set(_m1)) == 9)
_chk('warm-start preserves momentum buffers (exp_avg != 0) from pretrain', lambda: _sft_opt.state[_p1]['exp_avg'].abs().sum().item() > 0)
_chk('warm-start resets LRs to 0.8 * base_lr instead of inheriting 0.0', lambda: _close(_lrs[0], 0.008, 1e-6) and _close(_lrs[1], 0.08, 1e-6) and _sft_opt.param_groups[0]['initial_lr'] == _lrs[0])
''')

C5_ANS = '''import struct

IGNORE_UINT16 = 65535

def encode_sft_uint16_shard(rows_ids, rows_masks):
    # Each row produces T input tokens + T target tokens (masked targets stored as 65535)
    assert len(rows_ids) == len(rows_masks) and len(rows_ids) > 0
    row_cap = len(rows_ids[0])
    seq_len = row_cap - 1
    out = bytearray()
    for ids, mask in zip(rows_ids, rows_masks):
        assert len(ids) == row_cap and len(mask) == row_cap
        inps = ids[:-1]
        tgts = [t if m == 1 else IGNORE_UINT16 for t, m in zip(ids[1:], mask[1:])]
        for v in inps:
            assert 0 <= v < IGNORE_UINT16
        out.extend(struct.pack(f'<{seq_len}H', *inps))
        out.extend(struct.pack(f'<{seq_len}H', *tgts))
    return bytes(out)

def decode_sft_uint16_shard(blob, seq_len):
    stride_bytes = 2 * seq_len * 2  # uint16 = 2 bytes, (inputs + targets) per row
    assert len(blob) % stride_bytes == 0
    n_rows = len(blob) // stride_bytes
    inputs, targets = [], []
    for i in range(n_rows):
        off = i * stride_bytes
        inps = list(struct.unpack_from(f'<{seq_len}H', blob, off))
        raw_tgts = list(struct.unpack_from(f'<{seq_len}H', blob, off + seq_len * 2))
        tgts = [-1 if t == IGNORE_UINT16 else t for t in raw_tgts]
        inputs.append(inps)
        targets.append(tgts)
    return inputs, targets'''
C5_M = '# your code: pack shifted (inputs, targets) into little-endian uint16 .bin bytes with 65535=ignore, and decode back to -1\npass'
C5_CODE = C5_ANS + '\n'
V.step(
  kind='here', id='c5', part='C', at='',
  title='experiment_refactor pre-packed uint16 .bin shards (65535 = ignore)',
  say='In Karpathy\'s September 2026 branch <code>origin/experiment_refactor</code> (<code>437943b</code>, <a href="obsidian://open?vault=ml-wiki&file=wiki/sources/src-2026-nanochat-repo">nanochat repo</a>), <code>chat_prepare.py</code> moves BOS best-fit packing offline into flat <strong><code>uint16 .bin</code></strong> shards where unsigned <strong><code>65535</code></strong> encodes <code>ignore_index</code> (shrinking <code>chat_train.py</code> to 216 LOC with zero runtime tokenization). Pack and unpack a mini binary shard using <code>struct</code> — and guard against colliding vocab ID <code>65535</code>!',
  box=cut(C5_CODE, C5_ANS, C5_M),
  blanks=[(C5_M, C5_ANS)],
  hint='For each row of length <code>seq_len + 1</code>, pack <code>ids[:-1]</code> as <code>&lt;{seq_len}H</code> and pack shifted targets <code>[t if m == 1 else 65535 for t, m in zip(ids[1:], mask[1:])]</code>. When decoding, convert <code>65535 → -1</code>.',
  holes='''        inps = ids[:-1]
        tgts = [t if m == 1 else ____ for t, m in zip(ids[1:], mask[1:])]
        out.extend(struct.pack(f'<{seq_len}H', *inps))
        out.extend(struct.pack(f'<{seq_len}H', *tgts))
    ...
        tgts = [____ if t == IGNORE_UINT16 else t for t in raw_tgts]''',
  checks='''
_rows = [[0, 10, 20, 30, 40, 50], [0, 5, 6, 7, 0, 0]]
_masks = [[0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 0, 0]]
_blob = encode_sft_uint16_shard(_rows, _masks)
_inps, _tgts = decode_sft_uint16_shard(_blob, seq_len=5)
_bad_id = False
try:
    encode_sft_uint16_shard([[0, 65535, 1]], [[0, 1, 1]])
except AssertionError:
    _bad_id = True
_chk('uint16 shard takes exactly 4 bytes per (input, target) token slot (2 rows * 5 * 4 = 40 bytes)', lambda: isinstance(_blob, (bytes, bytearray)) and len(_blob) == 40)
_chk('round-trip recovers exact inputs and maps 65535 sentinel back to ignore_index=-1', lambda: _inps == [[0, 10, 20, 30, 40], [0, 5, 6, 7, 0]] and _tgts == [[-1, -1, 30, 40, 50], [-1, 6, 7, -1, -1]])
_chk('rejects input token ID 65535 that would collide with IGNORE_UINT16 sentinel', lambda: _bad_id)
''')
