"""Track 1 (n=13), NanoGPT Short Speedrun (45m -> 39.9s): 35 code-along steps across 6 Parts (A-F).

Covers all 5 eras of Keller Jordan's modded-nanogpt Track 1 speedrun (#1 llm.c 45.0m -> #92 ANVIL2 39.9s)
plus the Track 3 min-steps optimizer arena and official Track 1 statistical p < 0.01 acceptance rules.
Every step is self-contained, runs locally on CPU in <= 4s, and uses tiny PyTorch dimensions.
The step ids a1 ... f2 are keys in the owner's saved code: do not rename them.
"""
from ca_lib import Video, cut

V = Video(n=13, vid='', title='Track 1 · NanoGPT Short (45m → 39.9s)', folder='11-speedrun-track1', track='speedrun', badge='T1')
V.part('A', 'Era 1: Modern Architecture & Muon (#1–#11, 45.0m → 7.2m)', 'era1_arch_muon.py', '0:01:00', visual={'live': 'v13_rope_window'})
V.part('B', 'Era 2: FlexAttention, Value Embeds & FP8 (#12–#21, 7.2m → 2.93m)', 'era2_flex_ve_fp8.py', '0:07:00', visual={'live': 'v13_unet_ve'})
V.part('C', 'Era 3: Systems, YaRN, NorMuon & CWD (#22–#48, 2.99m → 2.17m)', 'era3_systems_normuon.py', '0:13:00', visual={'live': 'v13_muon_polar'})
V.part('D', 'Era 4: Multi-Token, Paired Heads & Bigram Hash (#49–#80, 2.15m → 1.41m)', 'era4_mtp_paired_bigram.py', '0:21:00')
V.part('E', 'Era 5: MUDD, XSA, Canonical BPE & ANVIL2 (#81–#92, 1.36m → 39.9s)', 'era5_mudd_xsa_anvil2.py', '0:28:00', visual={'live': 'v13_anvil2'})
V.part('F', 'Arena Launch & Official Timing Rules', 'arena_rules_tracks.py', '0:34:00')

HEAD = '''import math
import torch
import torch.nn as nn
import torch.nn.functional as F
'''

NS5_HELPER = '''def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X = X / (X.norm() + eps)
    if G.size(0) > G.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype)
'''

# =============================================================================
# PART A — Era 1: Modern Architecture & Muon (#1–#11, 45.0m -> 7.2m)
# =============================================================================

A1_ANS = '''    x1 = x[..., :D // 2]
    x2 = x[..., D // 2:]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.cat([y1, y2], dim=-1)'''
A1_CODE = '''def apply_rotary_emb(x, cos, sin):
    # x: (B, T, H, D); cos, sin: (1, T, 1, D // 2)
    D = x.size(-1)
''' + A1_ANS + '\n'
A1_M = '    # your code: split x into halves x1, x2, rotate with (cos, sin), and concat on dim=-1\n    return None'
V.step(
  kind='mac', id='a1', part='A', at='0:01:00',
  title='Rotary Position Embeddings (RoPE)',
  say='Record #2 (<code>45.0m → 31.4m</code>, <code>@kellerjordan0</code>) replaced learned GPT-2 absolute position embeddings with <strong>RoPE</strong>. Split the head vector <code>x</code> along its last dimension into two halves <code>x1, x2</code>, rotate each 2D pair by <code>(cos, sin)</code>, and concatenate them back. Inner products <code>&lt;R_m q, R_n k&gt;</code> then depend purely on relative distance <code>m - n</code>.',
  given=HEAD + '''
def make_rope_cache(T, D, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    t = torch.arange(T, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos()[None, :, None, :], freqs.sin()[None, :, None, :]''',
  box=cut(A1_CODE, A1_ANS, A1_M),
  blanks=[(A1_M, A1_ANS)],
  hint='Slice <code>x[..., :D // 2]</code> and <code>x[..., D // 2:]</code>. The 2D rotation is <code>y1 = x1 * cos - x2 * sin</code> and <code>y2 = x1 * sin + x2 * cos</code>.',
  holes='''    x1 = x[..., :D // 2]
    x2 = x[..., ____:]
    y1 = x1 * cos - x2 * ____
    y2 = x1 * ____ + x2 * cos
    return torch.cat([____, ____], dim=-1)''',
  checks='''
import json as _ab_json
torch.manual_seed(0)
_B, _T, _H, _D = 2, 16, 4, 16
_cos, _sin = make_rope_cache(_T, _D)
_q = torch.randn(_B, _T, _H, _D)
_k = torch.randn(_B, _T, _H, _D)
_qr = apply_rotary_emb(_q, _cos, _sin)
_kr = apply_rotary_emb(_k, _cos, _sin)
_chk('output shape matches (B, T, H, D)', lambda: _qr is not None and tuple(_qr.shape) == (_B, _T, _H, _D))
_chk('rotation preserves vector L2 norms', lambda: torch.allclose(_qr.norm(dim=-1), _q.norm(dim=-1), atol=1e-5))
# Relative-offset invariance: identical vectors at (m, n) vs (m+s, n+s) share the exact dot product
_q0 = torch.randn(1, 1, 1, _D).expand(1, _T, 1, _D).clone()
_k0 = torch.randn(1, 1, 1, _D).expand(1, _T, 1, _D).clone()
_qr0 = apply_rotary_emb(_q0, _cos, _sin)
_kr0 = apply_rotary_emb(_k0, _cos, _sin)
_dot_a = (_qr0[0, 3, 0] * _kr0[0, 1, 0]).sum().item()
_dot_b = (_qr0[0, 10, 0] * _kr0[0, 8, 0]).sum().item()
_dot_diff_dist = (_qr0[0, 10, 0] * _kr0[0, 2, 0]).sum().item()
_chk('dot product depends strictly on relative distance m - n', lambda: _close(_dot_a, _dot_b, 1e-4) and abs(_dot_a - _dot_diff_dist) > 0.1)
if all(_c[1] for _c in _out):
    # Ablation: relative-offset sensitivity (spread across lags 0..15) RoPE vs no-PE
    _dots_rope = [(_qr0[0, _t, 0] * _kr0[0, 0, 0]).sum().item() for _t in range(_T)]
    _dots_nope = [(_q0[0, _t, 0] * _k0[0, 0, 0]).sum().item() for _t in range(_T)]
    _std_rope = float(torch.tensor(_dots_rope).std().item())
    _std_nope = float(torch.tensor(_dots_nope).std().item())
    _shift_err = abs(_dot_a - _dot_b)
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "RoPE Relative-Position Geometry (Record #2: 45m -> 31.4m)",
        "subtitle": "Identical query/key probes across distances lag = 0..15",
        "metrics": [
            {"label": "Lag-discriminating dot-product std", "broken": round(_std_nope, 4), "fixed": round(_std_rope, 4), "unit": "", "better": "high", "broken_label": "No PE", "fixed_label": "RoPE"},
            {"label": "Shift invariance error |dot(3,1)-dot(10,8)|", "broken": round(abs(_dot_a - _dot_diff_dist), 3), "fixed": round(_shift_err, 6), "unit": "", "better": "low", "broken_label": "Different lag", "fixed_label": "Same lag (+7 shift)"},
        ],
        "note": "RoPE gives attention exact relative-distance sensitivity while keeping norms and shift-invariance exact.",
    }, allow_nan=False))
''')

A2_A1 = '    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)'
A2_A2 = '    return F.relu(x).square()'
A2_A3 = '    q, k = rmsnorm(q), rmsnorm(k)'
A2_A4 = '    nn.init.zeros_(c_proj.weight)'
A2_M1 = '    # your code: parameter-free RMSNorm on last dim\n    return None'
A2_M2 = '    # your code: ReLU^2 activation\n    return None'
A2_M3 = '    # your code: apply QK-Norm to q and k\n    pass'
A2_M4 = '    # your code: zero-initialize c_proj.weight\n    pass'
A2_CODE = '''def rmsnorm(x, eps=1e-6):
''' + A2_A1 + '''

def relu_squared(x):
''' + A2_A2 + '''

def qk_norm_attention_scores(q, k):
''' + A2_A3 + '''
    return (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))

def init_residual_proj(c_proj):
''' + A2_A4 + '''
    return c_proj
'''
V.step(
  kind='mac', id='a2', part='A', at='0:02:00',
  title='RMSNorm, ReLU², QK-Norm & Zero-Init c_proj',
  say='Record #5 (<code>22.3m → 15.2m</code>, <code>@Grad62304977</code> &amp; <code>@kellerjordan0</code>) modernized the Transformer block in one sweep: parameter-free <strong>RMSNorm</strong>, sharper <strong>ReLU²</strong> MLP activations, <strong>QK-Norm</strong> to stop attention logit blowup under high learning rates, and <strong>zero-initialized <code>c_proj</code></strong> so every residual block starts as the identity map.',
  given=HEAD,
  box=cut(cut(cut(cut(A2_CODE, A2_A1, A2_M1), A2_A2, A2_M2), A2_A3, A2_M3), A2_A4, A2_M4),
  blanks=[(A2_M1, A2_A1), (A2_M2, A2_A2), (A2_M3, A2_A3), (A2_M4, A2_A4)],
  hint='RMSNorm divides <code>x</code> by <code>sqrt(mean(x^2) + eps)</code> via <code>torch.rsqrt</code>. ReLU² is <code>F.relu(x).square()</code>. Zero-init uses <code>nn.init.zeros_(c_proj.weight)</code>.',
  holes='''    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=____) + eps)
    return F.relu(x).____()
    q, k = ____(q), ____(k)
    nn.init.____(c_proj.weight)''',
  checks='''
import json as _ab_json
torch.manual_seed(1)
_x = torch.randn(2, 8, 32) * 5.0
_xn = rmsnorm(_x)
_chk('rmsnorm produces unit RMS along last dim', lambda: _xn is not None and torch.allclose(_xn.pow(2).mean(dim=-1), torch.ones(2, 8), atol=1e-4))
_r = relu_squared(torch.tensor([-2.0, 0.0, 3.0]))
_chk('relu_squared zeros negatives and squares positives', lambda: _r is not None and torch.allclose(_r, torch.tensor([0.0, 0.0, 9.0])))
_q = torch.randn(1, 2, 8, 16) * 12.0
_k = torch.randn(1, 2, 8, 16) * 12.0
_raw_scores = (_q @ _k.transpose(-2, -1)) / math.sqrt(16)
_norm_scores = qk_norm_attention_scores(_q, _k)
_chk('QK-Norm prevents extreme attention logits under 12x input scale', lambda: _norm_scores is not None and _norm_scores.abs().max().item() < 4.5 and _raw_scores.abs().max().item() > 50.0)
_proj = nn.Linear(32, 32, bias=False)
init_residual_proj(_proj)
_chk('QK-Norm scores are invariant to rescaling q and k', lambda: torch.allclose(qk_norm_attention_scores(_q * 7.0, _k * 0.1), _norm_scores, atol=1e-3))
_chk('zero-init c_proj outputs exact zeros at step 0', lambda: _proj.weight.abs().max().item() == 0.0)
if all(_c[1] for _c in _out):
    _raw_max = float(_raw_scores.abs().max().item())
    _qk_max = float(_norm_scores.abs().max().item())
    _raw_ent = float(-(F.softmax(_raw_scores, -1) * F.log_softmax(_raw_scores, -1)).sum(-1).mean().item())
    _qk_ent = float(-(F.softmax(_norm_scores, -1) * F.log_softmax(_norm_scores, -1)).sum(-1).mean().item())
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "ModernArch QK-Norm Stability (Record #5: 22.3m -> 15.2m)",
        "subtitle": "High-norm Q/K inputs (12x scale) with vs without QK-Norm",
        "metrics": [
            {"label": "Max |attention logit|", "broken": round(_raw_max, 1), "fixed": round(_qk_max, 2), "unit": "", "better": "low", "broken_label": "Unnormed QK", "fixed_label": "QK-Norm"},
            {"label": "Mean attention entropy", "broken": round(_raw_ent, 3), "fixed": round(_qk_ent, 3), "unit": "nats", "better": "high", "broken_label": "Collapsed", "fixed_label": "Healthy"},
        ],
        "note": "QK-Norm keeps softmax out of saturation while zero-init c_proj makes deep residual stacks start cleanly as identity.",
    }, allow_nan=False))
''')

A3_ANS = '    return cap * torch.tanh(logits / cap)'
A3_CODE = '''def softcap_logits(logits, cap=15.0):
''' + A3_ANS + '\n'
A3_M = '    # your code: apply tanh softcap bounded in (-cap, cap)\n    return None'
V.step(
  kind='mac', id='a3', part='A', at='0:03:00',
  title='Logit Softcapping (15 * tanh(logits / 15))',
  say='Record #9 (<code>10.8m → 8.2m</code>, <code>@Grad62304977</code>) introduced Gemma-2 logit softcapping at 30, and Record #18 (<code>3.57m → 3.4m</code>, <code>@KoszarskyB</code>) tightened it to <code>15.0</code>. Implement <code>cap * torch.tanh(logits / cap)</code> so extreme logits saturate smoothly without blowing up cross-entropy gradients.',
  given=HEAD,
  box=cut(A3_CODE, A3_ANS, A3_M),
  blanks=[(A3_M, A3_ANS)],
  hint='Divide <code>logits</code> by <code>cap</code>, apply <code>torch.tanh</code>, then multiply by <code>cap</code>.',
  holes='''    return ____ * torch.tanh(logits / ____)''',
  checks='''
import json as _ab_json
_z = torch.tensor([-200.0, -0.5, 0.0, 0.5, 200.0], requires_grad=True)
_out_z = softcap_logits(_z, cap=15.0)
_chk('all outputs stay strictly inside (-15, 15)', lambda: _out_z is not None and _out_z.abs().max().item() <= 15.0 + 1e-6 and _out_z[0].item() < -14.99 and _out_z[-1].item() > 14.99)
_chk('near-identity slope for small logits (|z| <= 0.5)', lambda: _close(_out_z[3].item(), 0.5, 5e-3) and _close(_out_z[2].item(), 0.0, 1e-6))
_chk('smooth tanh saturation that honors cap: f(15; 15) = 15 tanh(1), f(30; 30) = 30 tanh(1)', lambda: _close(softcap_logits(torch.tensor([15.0]), cap=15.0).item(), 15.0 * math.tanh(1.0), 1e-4) and _close(softcap_logits(torch.tensor([30.0]), cap=30.0).item(), 30.0 * math.tanh(1.0), 1e-4))
# Extreme-logit cross-entropy gradient stability ablation
_raw = torch.tensor([[60.0, 0.0, 0.0, 0.0]], requires_grad=True)
_tgt = torch.tensor([1])
_loss_raw = F.cross_entropy(_raw, _tgt)
_loss_raw.backward()
_cap_in = torch.tensor([[60.0, 0.0, 0.0, 0.0]], requires_grad=True)
_loss_cap = F.cross_entropy(softcap_logits(_cap_in, 15.0), _tgt)
_loss_cap.backward()
_chk('softcap dramatically reduces wrong-peak cross-entropy loss and gradient shock', lambda: _loss_cap.item() < _loss_raw.item() * 0.35 and _cap_in.grad[0, 0].abs().item() < 0.05)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Logit Softcap 15*tanh(z/15) (Records #9 & #18)",
        "subtitle": "Outlier logit peak z=60 on a wrong token class",
        "metrics": [
            {"label": "Peak wrong-class CE loss", "broken": round(_loss_raw.item(), 2), "fixed": round(_loss_cap.item(), 2), "unit": "nats", "better": "low", "broken_label": "Uncapped", "fixed_label": "Softcap 15"},
            {"label": "Peak logit |dL/dz|", "broken": round(_raw.grad[0, 0].abs().item(), 4), "fixed": round(_cap_in.grad[0, 0].abs().item(), 4), "unit": "", "better": "low", "broken_label": "Uncapped", "fixed_label": "Softcap 15"},
        ],
        "note": "Tightening the cap from 30 to 15 cut step count from 1490 to 1390 (7% wallclock speedup) in Record #18.",
    }, allow_nan=False))
''')

A4_ANS = '''    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X = X / (X.norm() + eps)
    if G.size(0) > G.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype)'''
A4_CODE = '''def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    assert G.ndim == 2
''' + A4_ANS + '\n'
A4_M = '    # your code: normalize G in bf16, transpose if tall, run 5 quintic NS steps, un-transpose\n    return None'
V.step(
  kind='mac', id='a4', part='A', at='0:04:00',
  title='Muon Optimizer (Newton-Schulz5 Orthogonalization)',
  say='Records #3–#4 (<code>31.4m → 22.3m</code>, <code>@kellerjordan0</code>, <code>@jxbz</code>, <code>@bozavlado</code>) introduced <strong>Muon</strong>: steepest descent in spectral norm via a 5-step quintic Newton-Schulz iteration <code>X ← aX + (bA + cA²)X</code> with <code>(a, b, c) = (3.4445, -4.7750, 2.0315)</code>. Transpose tall matrices so the Gram matrix <code>A = X @ X.T</code> stays small, run in <code>bfloat16</code>, then transpose back.',
  given=HEAD,
  box=cut(A4_CODE, A4_ANS, A4_M),
  blanks=[(A4_M, A4_ANS)],
  hint='Cast to <code>G.bfloat16()</code>, divide by <code>X.norm() + eps</code>, transpose when <code>G.size(0) > G.size(1)</code>, loop <code>steps</code> times with <code>A = X @ X.T</code>, <code>B = b * A + c * (A @ A)</code>, <code>X = a * X + B @ X</code>, then un-transpose.',
  holes='''    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X = X / (X.____() + eps)
    if G.size(0) > G.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ ____)
        X = a * X + B @ ____
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype)''',
  checks='''
import json as _ab_json
torch.manual_seed(42)
_Gw = torch.randn(16, 32)
_Gt = torch.randn(32, 16)
_Ow = zeropower_via_newtonschulz5(_Gw)
_Ot = zeropower_via_newtonschulz5(_Gt)
_chk('preserves both wide (16,32) and tall (32,16) shapes', lambda: _Ow is not None and tuple(_Ow.shape) == (16, 32) and tuple(_Ot.shape) == (32, 16))
_sw = torch.linalg.svdvals(_Ow.float())
_st = torch.linalg.svdvals(_Ot.float())
_chk('drives all singular values into the non-convergent target band [0.55, 1.35]', lambda: _sw.min().item() > 0.55 and _sw.max().item() < 1.35 and _st.min().item() > 0.55 and _st.max().item() < 1.35)
# Compare exact U @ V.T alignment
_U, _, _Vh = torch.linalg.svd(_Gw, full_matrices=False)
_cos = F.cosine_similarity(_Ow.reshape(1, -1), (_U @ _Vh).reshape(1, -1)).item()
_chk('closely aligns with exact polar factor U @ V^T (cos > 0.96)', lambda: _cos > 0.96)
_chk('honors steps (steps=1 differs from steps=5)', lambda: (zeropower_via_newtonschulz5(_Gw, steps=1).float() - _Ow.float()).abs().max().item() > 0.05)
if all(_c[1] for _c in _out):
    # Mini Muon vs AdamW ablation on a 2-layer tiny sequence model (25 steps)
    def _run_opt(use_muon):
        torch.manual_seed(7)
        _X = torch.randn(32, 24)
        _W_true = torch.randn(24, 24) / math.sqrt(24)
        _Y = (_X @ _W_true).argmax(dim=-1)
        _m = nn.Sequential(nn.Linear(24, 32, bias=False), nn.ReLU(), nn.Linear(32, 24, bias=False))
        _opt = torch.optim.AdamW(_m.parameters(), lr=0.03) if not use_muon else None
        _buf = [torch.zeros_like(p) for p in _m.parameters()]
        _curve = []
        for _step in range(25):
            _loss = F.cross_entropy(_m(_X), _Y)
            _curve.append(round(_loss.item(), 3))
            _m.zero_grad()
            _loss.backward()
            with torch.no_grad():
                if use_muon:
                    for _p, _b in zip(_m.parameters(), _buf):
                        _b.mul_(0.9).add_(_p.grad)
                        _g = _p.grad + 0.9 * _b
                        _p.add_(zeropower_via_newtonschulz5(_g), alpha=-0.08)
                else:
                    _opt.step()
        return _curve
    _c_adam = _run_opt(False)
    _c_muon = _run_opt(True)
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Muon vs AdamW on Tiny MLP (Records #3-#4: 31.4m -> 22.3m)",
        "subtitle": "25-step convergence on 24-class ill-conditioned synthetic task",
        "metrics": [
            {"label": "Final loss @ step 25", "broken": _c_adam[-1], "fixed": _c_muon[-1], "unit": "nats", "better": "low", "broken_label": "AdamW", "fixed_label": "Muon (NS5)"},
            {"label": "Polar factor alignment cos(O, U V^T)", "broken": round(F.cosine_similarity(_Gw.reshape(1, -1), (_U @ _Vh).reshape(1, -1)).item(), 3), "fixed": round(_cos, 3), "unit": "", "better": "high", "broken_label": "Raw grad", "fixed_label": "NS5 (5 steps)"},
        ],
        "curves": {
            "x": list(range(1, 26)),
            "series": [
                {"name": "AdamW", "role": "broken", "y": _c_adam},
                {"name": "Muon", "role": "fixed", "y": _c_muon},
            ],
        },
        "note": "Newton-Schulz5 equalizes singular values in bf16, giving Muon ~1.5x better sample efficiency on 2D hidden weights.",
    }, allow_nan=False))
''')

A5_ANS = '''    muon_params = []
    adam_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and 'wte' not in name and 'lm_head' not in name:
            muon_params.append(p)
        else:
            adam_params.append(p)
    return muon_params, adam_params'''
A5_CODE = '''def split_muon_adam_params(model):
''' + A5_ANS + '\n'
A5_M = '    # your code: route 2D hidden weights to muon_params, and wte/lm_head/1D params to adam_params\n    return [], []'
V.step(
  kind='mac', id='a5', part='A', at='0:05:00',
  title='Untied Embeddings & Dual Muon / AdamW Parameter Split',
  say='Record #8 (<code>12.0m → 10.8m</code>, <code>@Grad62304977</code> &amp; <code>@kellerjordan0</code>) untied <code>wte</code> and <code>lm_head</code> and split parameters cleanly between two optimizers: <strong>Muon</strong> updates 2D hidden transformer matrices (attention &amp; MLP), while <strong>AdamW</strong> updates <code>wte</code>, <code>lm_head</code>, and all 1D/scalar parameters.',
  given=HEAD + '''
class TinySpeedrunGPT(nn.Module):
    def __init__(self, vocab=64, dim=32):
        super().__init__()
        self.wte = nn.Embedding(vocab, dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_proj = nn.Linear(dim, dim, bias=False)
        self.mlp_fc = nn.Linear(dim, 4 * dim, bias=False)
        self.mlp_proj = nn.Linear(4 * dim, dim, bias=False)
        self.skip_scale = nn.Parameter(torch.ones(2))
        # Untied lm_head: separate parameter tensor from wte
        self.lm_head = nn.Linear(dim, vocab, bias=False)''',
  box=cut(A5_CODE, A5_ANS, A5_M),
  blanks=[(A5_M, A5_ANS)],
  hint='Loop over <code>model.named_parameters()</code>. Send <code>p</code> to <code>muon_params</code> if <code>p.ndim >= 2</code> and neither <code>"wte"</code> nor <code>"lm_head"</code> is in <code>name</code>; otherwise send it to <code>adam_params</code>.',
  holes='''    muon_params = []
    adam_params = []
    for name, p in model.____():
        if not p.requires_grad:
            continue
        if p.ndim >= ____ and 'wte' not in name and '____' not in name:
            muon_params.append(p)
        else:
            adam_params.append(p)
    return muon_params, adam_params''',
  checks='''
_m = TinySpeedrunGPT()
_muon, _adam = split_muon_adam_params(_m)
_chk('wte and lm_head are untied distinct tensors', lambda: _m.wte.weight is not _m.lm_head.weight and len(_muon) > 0)
_chk('exactly 4 hidden 2D matrices routed to Muon', lambda: len(_muon) == 4 and all(p.ndim == 2 for p in _muon))
_chk('wte, lm_head, and 1D skip_scale routed to AdamW', lambda: len(_adam) == 3 and any(p is _m.wte.weight for p in _adam) and any(p is _m.lm_head.weight for p in _adam) and any(p is _m.skip_scale for p in _adam))
_chk('partition is disjoint and covers 100% of parameters', lambda: len({id(p) for p in _muon} | {id(p) for p in _adam}) == len(list(_m.parameters())) and len({id(p) for p in _muon} & {id(p) for p in _adam}) == 0)
''')

A6_ANS = '''    skips = []
    n_enc = len(blocks) // 2
    for i, blk in enumerate(blocks):
        if i >= n_enc:
            x = x + skip_weights[i - n_enc] * skips.pop()
        x = blk(x)
        if i < n_enc:
            skips.append(x)
    return x'''
A6_CODE = '''def unet_forward(x, blocks, skip_weights):
    # blocks has even length 2 * n_enc; skip_weights has length n_enc
''' + A6_ANS + '\n'
A6_M = '    # your code: push encoder outputs onto skips, pop and add skip_weights[i - n_enc] * skips.pop() in decoder\n    return None'
V.step(
  kind='mac', id='a6', part='A', at='0:06:00',
  title='U-Net Residual Skip Connections',
  say='Record #11 (<code>7.8m → 7.2m</code>, <code>@brendanh0gan</code>) wired the transformer blocks in a symmetric <strong>U-Net</strong> pattern: encoder layers <code>0 .. n_enc-1</code> push their post-block activations onto a stack <code>skips</code>, and decoder layers <code>n_enc .. 2*n_enc-1</code> pop in LIFO order and add <code>skip_weights[i - n_enc] * skips.pop()</code> before running the block.',
  given=HEAD + '''
def make_blocks(n_layers=6, dim=16):
    torch.manual_seed(0)
    return nn.ModuleList([nn.Sequential(nn.Linear(dim, dim, bias=False), nn.Tanh()) for _ in range(n_layers)])''',
  box=cut(A6_CODE, A6_ANS, A6_M),
  blanks=[(A6_M, A6_ANS)],
  hint='Set <code>n_enc = len(blocks) // 2</code>. Before running <code>blk(x)</code> on decoder layers (<code>i >= n_enc</code>), add <code>skip_weights[i - n_enc] * skips.pop()</code>. After running encoder layers (<code>i < n_enc</code>), append <code>x</code> to <code>skips</code>.',
  holes='''    skips = []
    n_enc = len(blocks) // 2
    for i, blk in enumerate(blocks):
        if i >= n_enc:
            x = x + skip_weights[i - ____] * skips.____()
        x = blk(x)
        if i < ____:
            skips.append(x)
    return x''',
  checks='''
import json as _ab_json
torch.manual_seed(0)
_blks = make_blocks(6, 16)
_x = torch.randn(4, 16, requires_grad=True)
_sw_zero = torch.zeros(3)
_sw_one = torch.ones(3)
_y_plain = unet_forward(_x, _blks, _sw_zero)
_y_unet = unet_forward(_x, _blks, _sw_one)
# Reference sequential pass when skip_weights=0
_ref = _x
for _b in _blks:
    _ref = _b(_ref)
_chk('skip_weights=0 matches plain sequential stack exactly', lambda: _y_plain is not None and torch.allclose(_y_plain, _ref, atol=1e-5))
# Verify LIFO pairing: only skip_weights[2] = 1 should pair encoder 0 -> decoder 5
_sw_outer = torch.tensor([0.0, 0.0, 1.0])
_y_outer = unet_forward(_x, _blks, _sw_outer)
_h0 = _blks[0](_x)
_h = _h0
for _b in _blks[1:5]:
    _h = _b(_h)
_h = _blks[5](_h + _h0)
_chk('outer skip (index 2) pairs encoder layer 0 with final decoder layer 5', lambda: torch.allclose(_y_outer, _h, atol=1e-5))
# Gradient highway ablation into layer 0
_g_plain = torch.autograd.grad(_y_plain.pow(2).mean(), _blks[0][0].weight, retain_graph=True)[0].norm().item()
_g_unet = torch.autograd.grad(_y_unet.pow(2).mean(), _blks[0][0].weight, retain_graph=True)[0].norm().item()
_chk('U-Net skips amplify early-layer gradient flow vs plain stack', lambda: _g_unet > _g_plain * 1.5)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "U-Net Skip Gradient Highway (Record #11: 7.8m -> 7.2m)",
        "subtitle": "6-layer stack gradient magnitude reaching encoder layer 0",
        "metrics": [
            {"label": "Layer-0 weight ||grad||", "broken": round(_g_plain, 4), "fixed": round(_g_unet, 4), "unit": "", "better": "high", "broken_label": "No U-Net skips", "fixed_label": "U-Net skips"},
        ],
        "note": "LIFO skips route early features directly to late decoder layers, letting Record #11 double the learning rate safely.",
    }, allow_nan=False))
''')

# =============================================================================
# PART B — Era 2: FlexAttention, Value Embeds & FP8 (#12–#21, 7.2m -> 2.93m)
# =============================================================================

B1_ANS = '''    docs = (tokens == eos_id).cumsum(dim=0)
    T = tokens.size(0)
    idx = torch.arange(T, device=tokens.device)
    q_idx = idx[:, None]
    kv_idx = idx[None, :]
    causal = q_idx >= kv_idx
    same_doc = docs[:, None] == docs[None, :]
    in_window = (q_idx - kv_idx) < window_size
    return causal & same_doc & in_window'''
B1_CODE = '''def make_doc_window_mask(tokens, eos_id, window_size):
    # tokens: 1D LongTensor of length T; each document starts at eos_id
''' + B1_ANS + '\n'
B1_M = '    # your code: build (T, T) bool mask combining causal, same_doc, and sliding window < window_size\n    return None'
V.step(
  kind='mac', id='b1', part='B', at='0:07:00',
  title='Document-Boundary & Sliding-Window Causal Mask',
  say='Record #12 (<code>7.2m → 5.03m</code>, <code>@KoszarskyB</code>) jumped from 1024-ctx dense attention to 64K-ctx <strong>FlexAttention</strong> with document isolation and sliding windows. Given a 1D packed token stream where each document begins with <code>eos_id</code>, compute document IDs with <code>(tokens == eos_id).cumsum(0)</code> and return the <code>(T, T)</code> boolean mask <code>causal &amp; same_doc &amp; in_window</code>.',
  given=HEAD,
  box=cut(B1_CODE, B1_ANS, B1_M),
  blanks=[(B1_M, B1_ANS)],
  hint='Use broadcasting: <code>q_idx = idx[:, None]</code>, <code>kv_idx = idx[None, :]</code>. Check <code>q_idx &gt;= kv_idx</code>, <code>docs[:, None] == docs[None, :]</code>, and <code>(q_idx - kv_idx) &lt; window_size</code>.',
  holes='''    docs = (tokens == ____).cumsum(dim=0)
    T = tokens.size(0)
    idx = torch.arange(T, device=tokens.device)
    q_idx = idx[:, None]
    kv_idx = idx[None, :]
    causal = q_idx >= kv_idx
    same_doc = docs[:, None] == docs[____, :]
    in_window = (q_idx - kv_idx) < ____
    return causal & same_doc & in_window''',
  checks='''
_toks = torch.tensor([0, 5, 6, 7, 8, 9, 0, 11, 12, 13])
_m = make_doc_window_mask(_toks, eos_id=0, window_size=3)
_chk('mask has shape (T, T) and dtype bool', lambda: _m is not None and tuple(_m.shape) == (10, 10) and _m.dtype == torch.bool)
_chk('strictly causal: upper triangle is all False', lambda: not _m.triu(diagonal=1).any().item())
_chk('zero cross-document attention across the eos_id boundary at index 6', lambda: not _m[6:, :6].any().item() and _m[7, 6].item() and _m[8, 6].item())
_chk('sliding window of 3 blocks attention to lag >= 3 within same doc', lambda: _m[4, 2].item() and not _m[4, 1].item() and _m[5, 3].item() and not _m[5, 2].item())
''')

B2_ANS = '''    frac = min(max(step / max(total_steps, 1), 0.0), 1.0)
    raw = min_w + frac * (max_w - min_w)
    blocks = max(1, round(raw / block))
    return min(max_w, max(min_w, blocks * block))'''
B2_CODE = '''def attention_window_schedule(step, total_steps, min_w=128, max_w=1792, block=128):
''' + B2_ANS + '\n'
B2_M = '    # your code: linearly ramp min_w -> max_w over total_steps and round to multiples of block=128\n    return None'
V.step(
  kind='mac', id='b2', part='B', at='0:08:00',
  title='Attention Window Warmup Schedule (128 → 1792)',
  say='Record #13 (<code>5.03m → 4.66m</code>, <code>@fernbear.bsky.social</code>) discovered that early training only needs local context. Record #13 ramped the window linearly from 64 to 1792 tokens in steps of 64. Records #16+ snapped it to FlexAttention\'s 128-token blocks, which is the version you build here: <code>128</code> to <code>1792</code>, snapped to multiples of <code>block=128</code>.',
  given=HEAD,
  box=cut(B2_CODE, B2_ANS, B2_M),
  blanks=[(B2_M, B2_ANS)],
  hint='Compute <code>frac = min(max(step / max(total_steps, 1), 0.0), 1.0)</code>, interpolate <code>min_w + frac * (max_w - min_w)</code>, and snap to <code>round(raw / block) * block</code> clamped to <code>[min_w, max_w]</code>.',
  holes='''    frac = min(max(step / max(total_steps, 1), 0.0), 1.0)
    raw = min_w + frac * (____ - min_w)
    blocks = max(1, round(raw / ____))
    return min(max_w, max(min_w, blocks * ____))''',
  checks='''
_ws = [attention_window_schedule(s, 1000) for s in range(0, 1001, 50)]
_chk('starts at 128 and finishes at 1792', lambda: _ws[0] == 128 and _ws[-1] == 1792)
_chk('every window is a multiple of FlexAttention block size 128', lambda: all(w is not None and w % 128 == 0 for w in _ws))
_chk('schedule is monotonically non-decreasing', lambda: all(_ws[i] <= _ws[i + 1] for i in range(len(_ws) - 1)))
_chk('midpoint is near (128 + 1792) / 2 = 960 (snapped to 896 or 1024)', lambda: attention_window_schedule(500, 1000) in (896, 1024))
''')

B3_ANS = '''    ve_idx = min(layer_idx, n_layers - 1 - layer_idx)
    ve = ve_tables[ve_idx](idx)
    return v + ve_gate * ve'''
B3_CODE = '''def apply_unet_value_embed(v, idx, layer_idx, n_layers, ve_tables, ve_gate):
    # Share value embedding tables symmetrically: layer i shares with layer (n_layers - 1 - i)
''' + B3_ANS + '\n'
B3_M = '    # your code: pick symmetric table index min(i, L-1-i), look up ve(idx), return v + ve_gate * ve\n    return None'
V.step(
  kind='mac', id='b3', part='B', at='0:09:00',
  title='U-Net Value Embeddings (v = v + ve_gate * ve(idx))',
  say='Records #14–#15 (<code>4.66m → 3.95m</code>, <code>@KoszarskyB</code>, <code>@leloykun</code>, <code>@YouJiacheng</code>) injected raw token <strong>Value Embeddings</strong> directly into attention <code>v</code>, sharing the lookup tables symmetrically in a U-Net pattern so layer <code>i</code> and layer <code>n_layers - 1 - i</code> share the same table.',
  given=HEAD,
  box=cut(B3_CODE, B3_ANS, B3_M),
  blanks=[(B3_M, B3_ANS)],
  hint='Compute <code>ve_idx = min(layer_idx, n_layers - 1 - layer_idx)</code>, look up <code>ve_tables[ve_idx](idx)</code>, and return <code>v + ve_gate * ve</code>.',
  holes='''    ve_idx = min(layer_idx, ____ - 1 - layer_idx)
    ve = ve_tables[____](idx)
    return v + ____ * ve''',
  checks='''
import json as _ab_json
torch.manual_seed(3)
_L, _V, _D = 6, 32, 16
_tables = nn.ModuleList([nn.Embedding(_V, _D) for _ in range(_L // 2)])
_idx = torch.randint(0, _V, (2, 8))
_v = torch.randn(2, 8, _D)
_g = torch.tensor(0.5)
_v0 = apply_unet_value_embed(_v, _idx, 0, _L, _tables, _g)
_v5 = apply_unet_value_embed(_v, _idx, 5, _L, _tables, _g)
_v1 = apply_unet_value_embed(_v, _idx, 1, _L, _tables, _g)
_v4 = apply_unet_value_embed(_v, _idx, 4, _L, _tables, _g)
_chk('encoder layer 0 and decoder layer 5 share table 0 identically', lambda: _v0 is not None and torch.allclose(_v0, _v5))
_chk('encoder layer 1 and decoder layer 4 share table 1 identically', lambda: torch.allclose(_v1, _v4) and not torch.allclose(_v0, _v1))
_chk('gate=0 leaves v unchanged', lambda: torch.allclose(apply_unet_value_embed(_v, _idx, 0, _L, _tables, torch.tensor(0.0)), _v))
if all(_c[1] for _c in _out):
    # Tiny token-recall ablation: predict an earlier token attribute with vs without VE
    def _train_ve(use_ve):
        torch.manual_seed(11)
        _emb = nn.Embedding(24, 16)
        _ve_t = nn.ModuleList([nn.Embedding(24, 16)])
        _W = nn.Linear(16, 24, bias=False)
        _gate = nn.Parameter(torch.tensor(0.5 if use_ve else 0.0))
        _tok = torch.randint(0, 24, (32, 8))
        _tgt = (_tok[:, 0] * 7 + 3) % 24  # recall token 0 after noisy mixing
        _noise = torch.randn(32, 8, 16) * 0.8
        _params = list(_emb.parameters()) + list(_W.parameters()) + (list(_ve_t.parameters()) + [_gate] if use_ve else [])
        _opt = torch.optim.AdamW(_params, lr=0.05)
        for _ in range(30):
            _v_in = _emb(_tok) * 0.2 + _noise
            if use_ve:
                _v_in = apply_unet_value_embed(_v_in, _tok, 0, 2, _ve_t, _gate)
            _loss = F.cross_entropy(_W(_v_in[:, 0]), _tgt)
            _opt.zero_grad()
            _loss.backward()
            _opt.step()
        return round(_loss.item(), 3)
    _l_no = _train_ve(False)
    _l_ve = _train_ve(True)
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "U-Net Value Embeddings Recall (Records #14-#15: 4.66m -> 3.95m)",
        "subtitle": "30-step token-identity recall through noisy residual stream",
        "metrics": [
            {"label": "Recall cross-entropy loss", "broken": _l_no, "fixed": _l_ve, "unit": "nats", "better": "low", "broken_label": "No VE", "fixed_label": "With U-Net VE"},
        ],
        "note": "Direct token value embeddings let late decoder attention heads read clean lexical identity without burning residual bandwidth.",
    }, allow_nan=False))
''')

B4_ANS = '''    ve_map = []
    windows = []
    mid = n_layers // 2
    for i in range(n_layers):
        # Sparse VE: only outer 3 encoder and outer 3 decoder layers
        if i < 3:
            ve_map.append(i)
        elif i >= n_layers - 3:
            ve_map.append(i - (n_layers - 3))
        else:
            ve_map.append(None)
        # Drop middle attention layer; otherwise alternate short/long, final layer always long
        if i == mid:
            windows.append(0)
        elif i == n_layers - 1 or i % 2 == 1:
            windows.append(long_w)
        else:
            windows.append(short_w)
    return ve_map, windows'''
B4_CODE = '''def sparse_ve_and_window_plan(n_layers=12, short_w=512, long_w=1024):
''' + B4_ANS + '\n'
B4_M = '    # your code: build ve_map (0,1,2,...,0,1,2 with None in middle) and windows (0 at mid, alternating short/long, last long)\n    return None, None'
V.step(
  kind='mac', id='b4', part='B', at='0:10:00',
  title='Sparse Value Embeddings & Long-Short Alternating Windows',
  say='Record #17 (<code>3.80m → 3.57m</code>, <code>@YouJiacheng</code>) sparsified Value Embeddings to only the outer layers <code>[0,1,2]</code> and <code>[L-3,L-2,L-1]</code> and dropped one attention layer (layer 7 of 12 in the record; this step drops <code>n_layers // 2</code> to keep it simple). Record #20 (<code>3.14m → 2.99m</code>, <code>@leloykun</code> et al.) mixed short and long attention windows (the record used L S S S L S S L S S S L; this step uses a simpler alternating pattern, final layer long).',
  given=HEAD,
  box=cut(B4_CODE, B4_ANS, B4_M),
  blanks=[(B4_M, B4_ANS)],
  hint='For <code>i &lt; 3</code> append <code>i</code>; for <code>i &gt;= n_layers - 3</code> append <code>i - (n_layers - 3)</code>; else <code>None</code>. For windows: <code>0</code> if <code>i == n_layers // 2</code>, <code>long_w</code> if <code>i == n_layers - 1 or i % 2 == 1</code>, else <code>short_w</code>.',
  holes='''    ve_map = []
    windows = []
    mid = n_layers // 2
    for i in range(n_layers):
        if i < 3:
            ve_map.append(i)
        elif i >= n_layers - 3:
            ve_map.append(i - (____ - 3))
        else:
            ve_map.append(____)
        if i == mid:
            windows.append(0)
        elif i == n_layers - 1 or i % 2 == ____:
            windows.append(long_w)
        else:
            windows.append(short_w)
    return ve_map, windows''',
  checks='''
_ve, _win = sparse_ve_and_window_plan(12, short_w=512, long_w=1024)
_chk('sparse VE maps outer 3+3 layers to [0,1,2] and middle 6 to None', lambda: _ve == [0, 1, 2, None, None, None, None, None, None, 0, 1, 2])
_chk('middle layer 6 drops attention (window=0)', lambda: _win is not None and len(_win) == 12 and _win[6] == 0)
_chk('remaining layers alternate short/long and final layer is long', lambda: _win[0] == 512 and _win[1] == 1024 and _win[2] == 512 and _win[-1] == 1024 and _win.count(512) == 5)
''')

B5_A1 = '''    scale = fp8_max / amax.clamp(min=1e-12)
    q = torch.clamp(torch.round(x * scale), -fp8_max, fp8_max)
    return q / scale'''
B5_A2 = '    return logits - logits.mean(dim=-1, keepdim=True)'
B5_M1 = '    # your code: scale by fp8_max / amax, round, clamp to [-fp8_max, fp8_max], dequantize\n    return None'
B5_M2 = '    # your code: center logits along vocab dim=-1\n    return None'
B5_CODE = '''def fp8_delayed_quant_dequant(x, amax, fp8_max=448.0):
''' + B5_A1 + '''

def offset_logits(logits):
''' + B5_A2 + '\n'
V.step(
  kind='mac', id='b5', part='B', at='0:11:00',
  title='FP8 Delayed-Scale lm_head Quantization & Offset Logits',
  say='Record #19 (<code>3.40m → 3.142m</code>, <code>@YouJiacheng</code>) moved the giant <code>lm_head</code> matmul into <strong>FP8 E4M3</strong> (range <code>±448.0</code>) using fixed per-tensor scales (x_s=2, w_s=32, grad_s=2^29). It also shifted the softcap by +15: <code>30 * sigmoid(logits / 7.5) = 15 * tanh(logits / 15) + 15</code>. A constant shift leaves softmax unchanged. Here you build an amax-scaled quantizer and a mean-shift; both are simplified versions.',
  given=HEAD,
  box=cut(cut(B5_CODE, B5_A1, B5_M1), B5_A2, B5_M2),
  blanks=[(B5_M1, B5_A1), (B5_M2, B5_A2)],
  hint='Compute <code>scale = fp8_max / amax.clamp(min=1e-12)</code>, clamp <code>torch.round(x * scale)</code> to <code>[-fp8_max, fp8_max]</code>, and divide by <code>scale</code>. For offset logits subtract <code>logits.mean(dim=-1, keepdim=True)</code>.',
  holes='''    scale = fp8_max / amax.clamp(min=1e-12)
    q = torch.clamp(torch.____(x * scale), -____, fp8_max)
    return q / ____
    return logits - logits.____(dim=-1, keepdim=True)''',
  checks='''
torch.manual_seed(5)
_x = torch.randn(4, 32) * 3.0
_amax = _x.abs().max()
_xq = fp8_delayed_quant_dequant(_x, _amax, fp8_max=448.0)
_chk('quantized-dequantized tensor matches x within 1% relative L2 error', lambda: _xq is not None and ((_xq - _x).norm() / _x.norm()).item() < 0.01)
_s448 = 448.0 / _amax
_chk('values land on the quantization grid (round(x * scale) / scale)', lambda: (_xq - _x).abs().max().item() > 0 and torch.allclose(_xq * _s448, torch.round(_xq * _s448), atol=1e-3))
# Test delayed amax clamp: if a new outlier exceeds delayed amax, output clamps cleanly at +-amax
_x_out = torch.tensor([0.0, 2.0 * _amax.item(), -2.0 * _amax.item()])
_xq_out = fp8_delayed_quant_dequant(_x_out, _amax, fp8_max=448.0)
_chk('outliers beyond delayed amax clamp smoothly at +-amax', lambda: _close(_xq_out[1].item(), _amax.item(), 1e-4) and _close(_xq_out[2].item(), -_amax.item(), 1e-4))
_logits = torch.randn(2, 6, 50) + 15.0
_centered = offset_logits(_logits)
_chk('offset_logits centers mean to 0 while keeping softmax exact', lambda: _centered is not None and _centered.mean(dim=-1).abs().max().item() < 1e-5 and torch.allclose(F.softmax(_logits, -1), F.softmax(_centered, -1), atol=1e-6))
''')

B6_A1 = '''    w_qkv = torch.cat([w_q, w_k, w_v], dim=0)
    qkv = F.linear(x, w_qkv)
    return qkv.chunk(3, dim=-1)'''
B6_A2 = '''    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)'''
B6_M1 = '    # your code: concat w_q, w_k, w_v on dim=0, run one F.linear, and chunk(3, dim=-1)\n    return None, None, None'
B6_M2 = '    # your code: batched 3D Newton-Schulz5 using dim=(-2, -1) norm and .mT\n    return None'
B6_CODE = '''def merged_qkv_forward(x, w_q, w_k, w_v):
''' + B6_A1 + '''

def batched_newtonschulz5(G, steps=5, eps=1e-7):
    # G: (N, M, K) stacked gradient matrices
''' + B6_A2 + '\n'
V.step(
  kind='mac', id='b6', part='B', at='0:12:00',
  title='Merged QKV Projection & Batched Muon Orthogonalization',
  say='Record #20 (<code>3.142m → 2.992m</code>, breaking 3 minutes! <code>@leloykun</code> et al.) fused Q, K, and V weights into one contiguous <code>c_qkv</code> matrix for a single GEMM and stacked per-layer Muon gradients into a 3D tensor <code>(N, M, K)</code> so Newton-Schulz runs in a single batched matmul.',
  given=HEAD + NS5_HELPER,
  box=cut(cut(B6_CODE, B6_A1, B6_M1), B6_A2, B6_M2),
  blanks=[(B6_M1, B6_A1), (B6_M2, B6_A2)],
  hint='For QKV, <code>torch.cat([w_q, w_k, w_v], dim=0)</code> then <code>F.linear(x, w_qkv).chunk(3, dim=-1)</code>. For batched NS5, normalize with <code>X.norm(dim=(-2, -1), keepdim=True)</code> and use <code>.mT</code> instead of <code>.T</code>.',
  holes='''    w_qkv = torch.cat([w_q, w_k, w_v], dim=____)
    qkv = F.linear(x, w_qkv)
    return qkv.____(3, dim=-1)
    X = X / (X.norm(dim=(-2, -1), keepdim=____) + eps)
    if transposed:
        X = X.____
        A = X @ X.____''',
  checks='''
torch.manual_seed(6)
_x = torch.randn(2, 8, 16)
_wq, _wk, _wv = torch.randn(16, 16), torch.randn(16, 16), torch.randn(16, 16)
_q, _k, _v = merged_qkv_forward(_x, _wq, _wk, _wv)
_chk('merged QKV matches three separate linear projections exactly', lambda: _q is not None and torch.allclose(_q, F.linear(_x, _wq), atol=1e-5) and torch.allclose(_k, F.linear(_x, _wk), atol=1e-5) and torch.allclose(_v, F.linear(_x, _wv), atol=1e-5))
_G = torch.randn(4, 24, 16)
_Ob = batched_newtonschulz5(_G)
_Os = torch.stack([zeropower_via_newtonschulz5(_G[i]) for i in range(4)])
_chk('batched Newton-Schulz5 matches per-matrix loop on tall 3D batch', lambda: _Ob is not None and tuple(_Ob.shape) == (4, 24, 16) and torch.allclose(_Ob, _Os, atol=1e-4))
_Gw = torch.randn(3, 12, 20)
_chk('batched Newton-Schulz5 also matches on wide 3D batch', lambda: torch.allclose(batched_newtonschulz5(_Gw), torch.stack([zeropower_via_newtonschulz5(_Gw[i]) for i in range(3)]), atol=1e-4))
''')

# =============================================================================
# PART C — Era 3: Systems, YaRN, NorMuon & CWD (#22–#48, 2.99m -> 2.17m)
# =============================================================================

C1_ANS = '''    W = grads_per_rank.size(0)
    # reduce_scatter: rank r sums only shard r across all W ranks (mean)
    shards = []
    for r in range(W):
        shard_g = grads_per_rank[:, r].mean(dim=0)
        shards.append(weights[r] - lr * shard_g)
    # all_gather: reassemble full updated weights
    updated = torch.stack(shards, dim=0)
    # Comm bytes per rank: reduce_scatter = (W-1)/W * N vs all_reduce = 2*(W-1)/W * N
    rs_ratio = 0.5
    return updated, rs_ratio'''
C1_CODE = '''def reduce_scatter_step(weights, grads_per_rank, lr=0.1):
    # weights: (W, C, D); grads_per_rank: (W, W, C, D) -> [rank, shard, C, D]
''' + C1_ANS + '\n'
C1_M = '    # your code: each rank r reduces only shard r, updates weights[r], stacks (all_gather), returns (updated, 0.5)\n    return None, None'
V.step(
  kind='mac', id='c1', part='C', at='0:13:00',
  title='reduce_scatter vs all_reduce Sharded Gradient Sync',
  say='Record #24 (<code>2.979m → 2.966m</code>, <code>@vagrawal</code>) replaced full gradient <code>all_reduce</code> with ZeRO-style <strong><code>reduce_scatter</code></strong>: each of the <code>W=8</code> GPUs receives only its <code>1/W</code> shard of the averaged gradient (cutting gradient sync traffic by <code>2×</code>), updates its shard in parallel, and <code>all_gather</code>s the updated weights.',
  given=HEAD,
  box=cut(C1_CODE, C1_ANS, C1_M),
  blanks=[(C1_M, C1_ANS)],
  hint='Loop <code>for r in range(W)</code>: average <code>grads_per_rank[:, r]</code> over <code>dim=0</code>, subtract <code>lr * shard_g</code> from <code>weights[r]</code>, stack the shards, and return <code>(updated, 0.5)</code>.',
  holes='''    W = grads_per_rank.size(0)
    shards = []
    for r in range(W):
        shard_g = grads_per_rank[:, ____].mean(dim=0)
        shards.append(weights[r] - lr * ____)
    updated = torch.____(shards, dim=0)
    rs_ratio = 0.5
    return updated, rs_ratio''',
  checks='''
torch.manual_seed(8)
_W, _C, _D = 8, 4, 8
_w = torch.randn(_W, _C, _D)
_g = torch.randn(_W, _W, _C, _D)
_u_rs, _ratio = reduce_scatter_step(_w, _g, lr=0.1)
_u_ar = _w - 0.1 * _g.mean(dim=0)
_chk('sharded reduce_scatter + all_gather matches naive all_reduce exactly', lambda: _u_rs is not None and torch.allclose(_u_rs, _u_ar, atol=1e-6))
_chk('gradient sync bandwidth is cut by 2x (ratio == 0.5)', lambda: _close(_ratio, 0.5, 1e-6))
_chk('each rank updates only 1/W of total parameter shards', lambda: tuple(_u_rs.shape) == (_W, _C, _D))
''')

C2_ANS = '''    eos_pos = (stream == eos_id).nonzero(as_tuple=False).flatten().tolist()
    seqs = []
    cur = 0
    for _ in range(B):
        while cur < len(eos_pos) and eos_pos[cur] + T > stream.size(0):
            cur += 1
        start = eos_pos[cur]
        seqs.append(stream[start:start + T])
        cur += 1
    return torch.stack(seqs, dim=0)'''
C2_CODE = '''def pack_eos_aligned(stream, eos_id, B, T):
    # Pick B sequences of length T from 1D stream, each starting at an eos_id token
''' + C2_ANS + '\n'
C2_M = '    # your code: find eos_id indices in stream, slice B length-T sequences starting at eos_id, stack to (B, T)\n    return None'
V.step(
  kind='mac', id='c2', part='C', at='0:14:00',
  title='EoS-Aligned Document Packing',
  say='Record #26 (<code>2.896m → 2.863m</code>, <code>@classiclarryd</code>) eliminated wasted truncated prefixes by starting every training sequence on an <strong>EoS / BoS boundary</strong>. Find all indices where <code>stream == eos_id</code> and pack <code>B</code> length-<code>T</code> slices that each begin cleanly at <code>eos_id</code>.',
  given=HEAD,
  box=cut(C2_CODE, C2_ANS, C2_M),
  blanks=[(C2_M, C2_ANS)],
  hint='Locate boundaries with <code>(stream == eos_id).nonzero(as_tuple=False).flatten().tolist()</code>, take the first <code>B</code> valid start offsets with <code>start + T &lt;= len(stream)</code>, and stack.',
  holes='''    eos_pos = (stream == ____).nonzero(as_tuple=False).flatten().tolist()
    seqs = []
    cur = 0
    for _ in range(B):
        start = eos_pos[____]
        seqs.append(stream[start:start + ____])
        cur += 1
    return torch.stack(seqs, dim=0)''',
  checks='''
_stream = torch.tensor([9, 8, 7, 0, 1, 2, 3, 4, 0, 5, 6, 7, 0, 8, 9, 10, 11, 0, 12, 13, 14, 15, 16])
_batch = pack_eos_aligned(_stream, eos_id=0, B=3, T=5)
_chk('packed batch has shape (B, T) = (3, 5)', lambda: _batch is not None and tuple(_batch.shape) == (3, 5))
_chk('every sequence begins cleanly on eos_id=0 (zero orphan prefix waste)', lambda: (_batch[:, 0] == 0).all().item())
_chk('sequences are exact contiguous slices starting at offsets 3, 8, 12', lambda: torch.equal(_batch[0], _stream[3:8]) and torch.equal(_batch[1], _stream[8:13]) and torch.equal(_batch[2], _stream[12:17]))
''')

C3_ANS = '''    gate = torch.sigmoid(gate_proj(x[..., :gate_proj.in_features]))
    return y * gate.unsqueeze(-1)'''
C3_CODE = '''def apply_sparse_attn_gate(y, x, gate_proj):
    # y: (B, T, H, hd); x: (B, T, D); gate_proj: Linear(k, H)
''' + C3_ANS + '\n'
C3_M = '    # your code: project first k channels of x with gate_proj, apply sigmoid, multiply per-head output y\n    return None'
V.step(
  kind='mac', id='c3', part='C', at='0:15:00',
  title='Sparse Attention Gate',
  say='Record #28 (<code>2.817m → 2.812m</code>, <code>@classiclarryd</code>) added a tiny per-head <strong>Sparse Attention Gate</strong> reading just the first <code>k</code> channels of <code>x</code>: <code>gate = sigmoid(gate_proj(x[..., :k]))</code> multiplies each head output <code>y</code>, letting heads turn off cleanly without forcing attention sinks.',
  given=HEAD,
  box=cut(C3_CODE, C3_ANS, C3_M),
  blanks=[(C3_M, C3_ANS)],
  hint='Slice <code>x[..., :gate_proj.in_features]</code>, pass through <code>gate_proj</code> and <code>torch.sigmoid</code>, then multiply <code>y * gate.unsqueeze(-1)</code>.',
  holes='''    gate = torch.____(gate_proj(x[..., :gate_proj.____]))
    return y * gate.____(-1)''',
  checks='''
torch.manual_seed(9)
_B, _T, _H, _hd, _D, _k = 2, 8, 4, 8, 32, 12
_y = torch.randn(_B, _T, _H, _hd)
_x = torch.randn(_B, _T, _D)
_gp = nn.Linear(_k, _H, bias=True)
_out_y = apply_sparse_attn_gate(_y, _x, _gp)
_chk('output preserves attention shape (B, T, H, hd)', lambda: _out_y is not None and tuple(_out_y.shape) == (_B, _T, _H, _hd))
_chk('gate reads the first k channels of x', lambda: torch.allclose(_out_y, _y * torch.sigmoid(_gp(_x[..., :_k])).unsqueeze(-1), atol=1e-6))
with torch.no_grad():
    _gp.weight.zero_()
    _gp.bias.fill_(-20.0)
_chk('strong negative gate suppresses head output near zero', lambda: apply_sparse_attn_gate(_y, _x, _gp).abs().max().item() < 1e-6)
with torch.no_grad():
    _gp.bias.fill_(20.0)
_chk('strong positive gate passes head output unchanged', lambda: torch.allclose(apply_sparse_attn_gate(_y, _x, _gp), _y, atol=1e-5))
''')

C4_ANS = '''    rotations = old_window * angular_freq / (2.0 * math.pi)
    scaling_factor = old_window / new_window
    interp = torch.clamp((rotations - alpha) / (beta - alpha), 0.0, 1.0)
    new_freq = angular_freq * (scaling_factor + interp * (1.0 - scaling_factor))
    attn_scale_mult = 0.2 * math.log(new_window / old_window) + 1.0
    return new_freq, attn_scale_mult'''
C4_CODE = '''def yarn_scale_frequencies(angular_freq, old_window, new_window, alpha=1.0, beta=32.0):
''' + C4_ANS + '\n'
C4_M = '    # your code: compute rotations, smooth ramp interp in [0,1], blended new_freq, and attn_scale_mult\n    return None, None'
V.step(
  kind='mac', id='c4', part='C', at='0:16:00',
  title='Dynamic YaRN Frequency Scaling for Window Extension',
  say='Record #31 (<code>2.717m → 2.656m</code>, <code>@classiclarryd</code>) applied <strong>YaRN</strong> dynamically whenever the attention window grows during training or extends for validation. High-frequency dims (<code>rotations ≥ beta</code>) keep their exact frequencies, low-frequency dims (<code>rotations ≤ alpha</code>) scale by <code>old_window / new_window</code>, and attention temperature scales by <code>0.2 * ln(new / old) + 1</code>.',
  given=HEAD,
  box=cut(C4_CODE, C4_ANS, C4_M),
  blanks=[(C4_M, C4_ANS)],
  hint='Use <code>rotations = old_window * angular_freq / (2 * math.pi)</code>, <code>interp = torch.clamp((rotations - alpha) / (beta - alpha), 0.0, 1.0)</code>, and blend <code>scaling_factor + interp * (1 - scaling_factor)</code>.',
  holes='''    rotations = old_window * angular_freq / (2.0 * math.____)
    scaling_factor = old_window / ____
    interp = torch.clamp((rotations - alpha) / (____ - alpha), 0.0, 1.0)
    new_freq = angular_freq * (scaling_factor + ____ * (1.0 - scaling_factor))
    attn_scale_mult = 0.2 * math.log(new_window / old_window) + 1.0
    return new_freq, attn_scale_mult''',
  checks='''
_freq = (1.0 / 1024.0) ** torch.linspace(0, 1, steps=32)
_nf, _sm = yarn_scale_frequencies(_freq, old_window=512, new_window=1024, alpha=1.0, beta=32.0)
_chk('high-frequency dim 0 (rotations=81.5 > 32) stays completely unscaled', lambda: _nf is not None and _close(_nf[0].item(), _freq[0].item(), 1e-6))
_chk('low-frequency tail dim -1 (rotations=0.08 < 1) scales exactly by 0.5', lambda: _close(_nf[-1].item(), _freq[-1].item() * 0.5, 1e-6))
_chk('mid-band dims interpolate strictly between 0.5x and 1.0x', lambda: 0.5 < (_nf[12] / _freq[12]).item() < 1.0)
_chk('attention softmax scale boosts by 0.2 * ln(2) + 1', lambda: _close(_sm, 0.2 * math.log(2.0) + 1.0, 1e-6))
''')

C5_ANS = '''    x_prev = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
    return x + gate * x_prev'''
C5_CODE = '''def smear_embed(x, gate):
    # x: (B, T, D); shift x forward by 1 token with causal zero pad at t=0
''' + C5_ANS + '\n'
C5_M = '    # your code: build causal 1-step lagged x_prev (zeros at t=0) and return x + gate * x_prev\n    return None'
V.step(
  kind='mac', id='c5', part='C', at='0:17:00',
  title='1-Token Smear Embedding',
  say='Record #34 (<code>2.565m → 2.547m</code>, <code>@classiclarryd</code>) smeared each token embedding 1 position forward before layer 0: <code>x_t ← x_t + gate * x_{t-1}</code> (with zeros at <code>t=0</code>). Every token immediately sees its predecessor for free before spending a single attention head on bigram lookback.',
  given=HEAD,
  box=cut(C5_CODE, C5_ANS, C5_M),
  blanks=[(C5_M, C5_ANS)],
  hint='Concatenate <code>torch.zeros_like(x[:, :1])</code> with <code>x[:, :-1]</code> along <code>dim=1</code>, then return <code>x + gate * x_prev</code>.',
  holes='''    x_prev = torch.cat([torch.____(x[:, :1]), x[:, :-1]], dim=____)
    return x + ____ * x_prev''',
  checks='''
import json as _ab_json
torch.manual_seed(12)
_x = torch.randn(2, 10, 16)
_y = smear_embed(_x, gate=0.5)
_chk('position t=0 is unchanged (causal zero pad)', lambda: _y is not None and torch.allclose(_y[:, 0], _x[:, 0]))
_chk('position t>0 equals x[:, t] + gate * x[:, t-1]', lambda: torch.allclose(_y[:, 1:], _x[:, 1:] + 0.5 * _x[:, :-1], atol=1e-6))
_x2 = _x.clone()
_x2[:, -1] += 100.0
_chk('strictly causal: mutating final token never affects earlier positions', lambda: torch.allclose(smear_embed(_x2, 0.5)[:, :-1], _y[:, :-1]))
if all(_c[1] for _c in _out):
    # Bigram XOR/sum prediction task with a linear probe (0 attention layers!)
    def _probe(use_smear):
        torch.manual_seed(3)
        _V = 8
        _tok = torch.randint(0, _V, (64, 12))
        _tgt = (_tok[:, 1:] + 2 * _tok[:, :-1]) % _V  # depends on (x_t, x_{t-1})
        _emb = nn.Embedding(_V, 16)
        _head = nn.Linear(16, _V)
        _g = nn.Parameter(torch.tensor(0.5 if use_smear else 0.0))
        _opt = torch.optim.AdamW(list(_emb.parameters()) + list(_head.parameters()) + ([_g] if use_smear else []), lr=0.05)
        for _ in range(40):
            _h = _emb(_tok)
            if use_smear:
                _h = smear_embed(_h, torch.sigmoid(_g))
            _loss = F.cross_entropy(_head(_h[:, 1:]).reshape(-1, _V), _tgt.reshape(-1))
            _opt.zero_grad()
            _loss.backward()
            _opt.step()
        return round(_loss.item(), 3)
    _l_no, _l_sm = _probe(False), _probe(True)
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "1-Token Smear Embedding (Record #34: 2.565m -> 2.547m)",
        "subtitle": "Zero-attention linear probe predicting bigram function f(x_t, x_{t-1})",
        "metrics": [
            {"label": "Bigram probe loss (40 steps)", "broken": _l_no, "fixed": _l_sm, "unit": "nats", "better": "low", "broken_label": "No smear", "fixed_label": "1-token smear"},
        ],
        "note": "Smearing injects t-1 context at the embedding layer, freeing early attention heads for longer-range structure.",
    }, allow_nan=False))
''')

C6_ANS = '''    X = G.float()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    for a, b, c in POLAR_COEFFS:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)'''
C6_CODE = '''def polar_express(G):
''' + C6_ANS + '\n'
C6_M = '    # your code: normalize by 1.02 * ||X||_F + 1e-6, apply per-iter POLAR_COEFFS quintics, un-transpose\n    return None'
V.step(
  kind='mac', id='c6', part='C', at='0:18:00',
  title='Polar Express Optimal Polynomial Orthogonalization',
  say='Record #38 (<code>2.483m → 2.476m</code>, <code>@varunneal</code>, Amsel et al. 2025) replaced Muon\'s fixed Newton-Schulz polynomial with <strong>Polar Express</strong>: five minimax-optimal per-iteration degree-5 polynomials (<code>POLAR_COEFFS</code>) with a <code>1.02</code> safety margin on the Frobenius norm. In the same 5 iterations, singular values converge far tighter around <code>1.0</code>.',
  given=HEAD + NS5_HELPER + '''
# Exact 5-iteration Polar Express coefficients from modded-nanogpt Record #38
POLAR_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]''',
  box=cut(C6_CODE, C6_ANS, C6_M),
  blanks=[(C6_M, C6_ANS)],
  hint='Transpose if tall (<code>G.size(-2) &gt; G.size(-1)</code>), divide by <code>X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6</code>, then iterate <code>for a, b, c in POLAR_COEFFS:</code> with <code>A = X @ X.mT</code>, <code>B = b * A + c * (A @ A)</code>, <code>X = a * X + B @ X</code>.',
  holes='''    X = G.float()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * ____ + 1e-6)
    for a, b, c in ____:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)''',
  checks='''
import json as _ab_json
torch.manual_seed(14)
_U, _, _Vh = torch.linalg.svd(torch.randn(16, 24), full_matrices=False)
_s_init = torch.logspace(-2.0, 0.0, 16)
_G = 10.0 * (_U @ torch.diag(_s_init) @ _Vh)
_O_pe = polar_express(_G)
_O_ns = zeropower_via_newtonschulz5(_G.float(), steps=5)
_chk('preserves matrix shape on wide and tall inputs', lambda: _O_pe is not None and tuple(_O_pe.shape) == (16, 24) and tuple(polar_express(_G.T).shape) == (24, 16))
_err_pe = (torch.linalg.svdvals(_O_pe.float()) - 1.0).abs().max().item()
_err_ns = (torch.linalg.svdvals(_O_ns.float()) - 1.0).abs().max().item()
def _pe_ref(G):
    X = G.float()
    X = X / (X.norm() * 1.02 + 1e-6)
    for a, b, c in POLAR_COEFFS:
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return X
_chk('matches the reference Polar Express iteration (1.02 margin, per-iteration coeffs)', lambda: torch.allclose(_O_pe.float(), _pe_ref(_G), atol=1e-4))
_chk('Polar Express converges much closer to unit singular values than fixed NS5', lambda: _err_pe < 0.15 and _err_pe < _err_ns * 0.6)
if all(_c[1] for _c in _out):
    # Track max |sigma - 1| across iterations 1..5
    def _trace(coeffs, margin):
        _X = _G.float()
        _X = _X / (_X.norm() * margin + 1e-6)
        _errs = []
        for _a, _b, _c in coeffs:
            _A = _X @ _X.T
            _X = _a * _X + (_b * _A + _c * (_A @ _A)) @ _X
            _errs.append(round((torch.linalg.svdvals(_X) - 1.0).abs().max().item(), 3))
        return _errs
    _ns_curve = _trace([(3.4445, -4.7750, 2.0315)] * 5, 1.0)
    _pe_curve = _trace(POLAR_COEFFS, 1.02)
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Polar Express vs Fixed Newton-Schulz5 (Record #38: 2.483m -> 2.476m)",
        "subtitle": "Max |sigma_i - 1| across 5 iterations (condition number 100)",
        "metrics": [
            {"label": "Final max |sigma - 1| @ iter 5", "broken": _ns_curve[-1], "fixed": _pe_curve[-1], "unit": "", "better": "low", "broken_label": "Fixed NS5", "fixed_label": "Polar Express"},
        ],
        "curves": {
            "x": [1, 2, 3, 4, 5],
            "series": [
                {"name": "Fixed NS5", "role": "broken", "y": _ns_curve},
                {"name": "Polar Express", "role": "fixed", "y": _pe_curve},
            ],
        },
        "note": "Per-iteration minimax polynomials crush ill-conditioned singular values in 5 steps instead of oscillating in [0.68, 1.13].",
    }, allow_nan=False))
''')

C7_ANS = '''    backout_layer = (2 * len(blocks)) // 3
    x_backout = None
    for i, blk in enumerate(blocks):
        x = blk(x)
        if i == backout_layer:
            x_backout = x
    return x - backout_lambda * x_backout'''
C7_CODE = '''def forward_with_backout(x, blocks, backout_lambda):
''' + C7_ANS + '\n'
C7_M = '    # your code: capture x_backout after layer (2 * len(blocks)) // 3, then subtract backout_lambda * x_backout at the end\n    return None'
V.step(
  kind='mac', id='c7', part='C', at='0:19:00',
  title='Backout Skip (2/3-Depth Residual Subtraction)',
  say='Record #40 (<code>2.447m → 2.358m</code>, <code>@classiclarryd</code> — a 5.3 s drop!) added a <strong>Backout</strong> skip: save the residual stream after layer <code>(2 * n_layers) // 3</code> and subtract <code>backout_lambda * x_backout</code> right before <code>lm_head</code>, stripping out mid-network context features that hurt final token classification.',
  given=HEAD + '''
def make_res_blocks(n_layers=9, dim=16):
    torch.manual_seed(2)
    return nn.ModuleList([nn.Sequential(nn.Linear(dim, dim, bias=False), nn.ReLU()) for _ in range(n_layers)])''',
  box=cut(C7_CODE, C7_ANS, C7_M),
  blanks=[(C7_M, C7_ANS)],
  hint='Compute <code>backout_layer = (2 * len(blocks)) // 3</code>. Save <code>x_backout = x</code> when <code>i == backout_layer</code>, then return <code>x - backout_lambda * x_backout</code>.',
  holes='''    backout_layer = (2 * len(blocks)) // ____
    x_backout = None
    for i, blk in enumerate(blocks):
        x = blk(x)
        if i == ____:
            x_backout = x
    return x - ____ * x_backout''',
  checks='''
_blks = make_res_blocks(9, 16)
_x = torch.randn(2, 16)
_y0 = forward_with_backout(_x, _blks, backout_lambda=0.0)
_y1 = forward_with_backout(_x, _blks, backout_lambda=0.5)
_h = _x
_hb = None
for _i, _b in enumerate(_blks):
    _h = _b(_h)
    if _i == 6:
        _hb = _h
_chk('backout_lambda=0 matches plain forward pass', lambda: _y0 is not None and torch.allclose(_y0, _h, atol=1e-6))
_chk('backout_lambda=0.5 subtracts 0.5 * layer-6 residual stream', lambda: torch.allclose(_y1, _h - 0.5 * _hb, atol=1e-6))
_chk('backout subtracts rather than adds (y1 != h + 0.5 * hb)', lambda: not torch.allclose(_y1, _h + 0.5 * _hb, atol=1e-3))
''')

C8_A1 = '''    red_dim = -1 if O.size(-2) >= O.size(-1) else -2
    v_mean = (O * O).mean(dim=red_dim, keepdim=True)
    v_buf.lerp_(v_mean, 1.0 - beta2)
    step_size = v_buf.clamp_min(eps).rsqrt()
    O_norm = O * step_size
    # Preserve overall update RMS so learning rate stays calibrated
    O_norm = O_norm * (O.norm() / O_norm.norm().clamp_min(eps))
    return O_norm'''
C8_A2 = '''    mask = (update * param >= 0).to(param.dtype)
    param.add_(param * mask, alpha=-lr * wd)
    param.add_(update, alpha=-lr)'''
C8_A3 = '''    if frac < 1.0 / 3.0:
        return stages[0]
    if frac < 2.0 / 3.0:
        return stages[1]
    return stages[2]'''
C8_M1 = '    # your code: NorMuon lane EMA along longer dim, scale by rsqrt(v_buf), preserve overall Frobenius norm\n    return None'
C8_M2 = '    # your code: Cautious Weight Decay mask (update * param >= 0), apply masked decay then update step\n    pass'
C8_M3 = '    # your code: 3-stage batch size schedule (0..1/3 -> stages[0], 1/3..2/3 -> stages[1], else stages[2])\n    return None'
C8_CODE = '''def normuon_equalize(O, v_buf, beta2=0.95, eps=1e-10):
''' + C8_A1 + '''

def cautious_wd_update(param, update, lr, wd):
''' + C8_A2 + '''

def stage_batch_size(frac, stages=(8, 16, 24)):
''' + C8_A3 + '\n'
V.step(
  kind='mac', id='c8', part='C', at='0:20:00',
  title='NorMuon, Cautious Weight Decay & Batch-Size Schedule',
  say='Three Era-3 breakthroughs pushed Track 1 from <code>2.35m → 2.17m</code>: <strong>NorMuon</strong> (Record #41, <code>@li_zichong</code>) normalizes per-neuron update energy like Adafactor while preserving total norm; <strong>Cautious Weight Decay</strong> (Record #43, <code>@varunneal</code>) decays only coordinates where <code>update * param ≥ 0</code>; and the <strong>3-stage batch-size schedule</strong> (Record #46, <code>@varunneal</code>) ramps batch size across thirds of training.',
  given=HEAD + NS5_HELPER,
  box=cut(cut(cut(C8_CODE, C8_A1, C8_M1), C8_A2, C8_M2), C8_A3, C8_M3),
  blanks=[(C8_M1, C8_A1), (C8_M2, C8_A2), (C8_M3, C8_A3)],
  hint='Reduce along <code>-1</code> when tall/square (<code>rows &gt;= cols</code>) else <code>-2</code>; update <code>v_buf.lerp_(v_mean, 1 - beta2)</code>, multiply by <code>v_buf.clamp_min(eps).rsqrt()</code>, and rescale to <code>O.norm()</code>. CWD uses <code>mask = (update * param &gt;= 0).to(param.dtype)</code>.',
  holes='''    red_dim = -1 if O.size(-2) >= O.size(-1) else -2
    v_mean = (O * O).mean(dim=____, keepdim=True)
    v_buf.lerp_(v_mean, 1.0 - ____)
    step_size = v_buf.clamp_min(eps).____()
    O_norm = O * step_size
    O_norm = O_norm * (O.norm() / O_norm.norm().clamp_min(eps))
    return O_norm
    mask = (update * param >= ____).to(param.dtype)
    param.add_(param * ____, alpha=-lr * wd)
    param.add_(update, alpha=-lr)''',
  checks='''
import json as _ab_json
torch.manual_seed(15)
# 1. NorMuon equalizes imbalanced row scales while preserving total Frobenius norm
_O = torch.randn(16, 12)
_O[:8] *= 5.0
_O[8:] *= 0.2
_vbuf = torch.zeros(16, 1)
_On = normuon_equalize(_O, _vbuf, beta2=0.0)
_chk('NorMuon equalizes row RMS while preserving total Frobenius norm', lambda: _On is not None and _close(_On.norm().item(), _O.norm().item(), 1e-4) and (_On[:8].norm() / _On[8:].norm()).item() < 1.2)
def _ema_ok():
    _vb2 = torch.ones(16, 1)
    normuon_equalize(_O, _vb2, beta2=0.5)
    return torch.allclose(_vb2, 0.5 + 0.5 * (_O * _O).mean(dim=-1, keepdim=True), atol=1e-5)
_chk('v_buf is updated in place as an EMA: v_buf <- beta2 * v_buf + (1 - beta2) * mean(O^2)', _ema_ok)
def _wide_ratio():
    _Ow = torch.randn(8, 20)
    _Ow[:, :10] *= 5.0
    _Own = normuon_equalize(_Ow, torch.zeros(1, 20), beta2=0.0)
    return (_Own[:, :10].norm() / _Own[:, 10:].norm()).item()
_chk('wide matrices reduce over rows (per-column RMS)', lambda: _wide_ratio() < 1.2)
def _cwd_zero():
    _p0 = torch.tensor([2.0])
    cautious_wd_update(_p0, torch.tensor([0.0]), lr=0.1, wd=1.0)
    return _p0.item()
_chk('CWD also decays when update * param == 0 (mask uses >= 0)', lambda: _close(_cwd_zero(), 1.8, 1e-5))
# 2. Cautious WD decays aligned sign coords, spares opposing sign coords
_p = torch.tensor([2.0, -2.0, 2.0])
_u = torch.tensor([0.5, 0.5, -0.5])  # idx 0 aligned (+,+), idx 1 & 2 opposing
_p_orig = _p.clone()
cautious_wd_update(_p, _u, lr=0.1, wd=1.0)
_chk('CWD applies weight decay only when update * param >= 0', lambda: _close(_p[0].item(), 2.0 - 0.1 * 2.0 - 0.1 * 0.5, 1e-5) and _close(_p[1].item(), -2.0 - 0.1 * 0.5, 1e-5) and _close(_p[2].item(), 2.0 + 0.1 * 0.5, 1e-5))
# 3. Batch size schedule
_chk('batch size ramps 8 -> 16 -> 24 across thirds of training', lambda: stage_batch_size(0.1) == 8 and stage_batch_size(0.5) == 16 and stage_batch_size(0.9) == 24)
if all(_c[1] for _c in _out):
    # Ablation: imbalanced multi-scale regression with plain Muon+WD vs NorMuon+CWD
    def _run(use_normuon):
        torch.manual_seed(21)
        _scale = torch.cat([torch.ones(8) * 4.0, torch.ones(8) * 0.25])
        _X = torch.randn(48, 16) * _scale
        _W_star = torch.randn(16, 16) * 0.5
        _Y = _X @ _W_star
        _W = nn.Parameter(torch.randn(16, 16) * 0.2)
        _v = torch.zeros(16, 1)
        _curve = []
        for _ in range(30):
            _loss = F.mse_loss(_X @ _W, _Y)
            _curve.append(round(_loss.item(), 3))
            _loss.backward()
            with torch.no_grad():
                _O_step = zeropower_via_newtonschulz5(_W.grad)
                if use_normuon:
                    _O_step = normuon_equalize(_O_step, _v, beta2=0.8)
                    cautious_wd_update(_W, _O_step, lr=0.05, wd=0.2)
                else:
                    _W.mul_(1.0 - 0.05 * 0.2).add_(_O_step, alpha=-0.05)
                _W.grad.zero_()
        return _curve
    _c_plain = _run(False)
    _c_norm = _run(True)
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "NorMuon + Cautious WD vs Plain Muon (Records #41 & #43)",
        "subtitle": "30-step optimization on anisotropic 16:1 feature-scale problem",
        "metrics": [
            {"label": "Final MSE @ step 30", "broken": _c_plain[-1], "fixed": _c_norm[-1], "unit": "", "better": "low", "broken_label": "Muon + WD", "fixed_label": "NorMuon + CWD"},
            {"label": "Row-norm imbalance ratio", "broken": round((_O[:8].norm() / _O[8:].norm()).item(), 1), "fixed": round((_On[:8].norm() / _On[8:].norm()).item(), 2), "unit": "x", "better": "low", "broken_label": "Raw O", "fixed_label": "NorMuon"},
        ],
        "curves": {
            "x": list(range(1, 31)),
            "series": [
                {"name": "Muon + WD", "role": "broken", "y": _c_plain},
                {"name": "NorMuon + CWD", "role": "fixed", "y": _c_norm},
            ],
        },
        "note": "NorMuon balances per-row update energy and CWD avoids fighting useful gradient directions.",
    }, allow_nan=False))
''')

# =============================================================================
# PART D — Era 4: Multi-Token, Paired Heads & Bigram Hash (#49–#80, 2.15m -> 1.41m)
# =============================================================================

D1_ANS = '''    half = k.size(-1) // 2
    k_stay = k[..., :half]
    k_shift = torch.cat([torch.zeros_like(k[:, :1, :, half:]), k[:, :-1, :, half:]], dim=1)
    return torch.cat([k_stay, k_shift], dim=-1)'''
D1_CODE = '''def apply_partial_key_offset(k):
    # k: (B, T, H, D); keep first D//2 channels at t, shift second D//2 channels from t-1 (zero at t=0)
''' + D1_ANS + '\n'
D1_M = '    # your code: keep k[..., :D//2], causally shift k[..., D//2:] by 1 position along dim=1, concat\n    return None'
V.step(
  kind='mac', id='d1', part='D', at='0:21:00',
  title='Partial Key Offset',
  say='Record #49 (<code>2.170m → 2.146m</code>, <code>@classiclarryd</code>) shifted the second half of key channels forward by one token (<code>k_t[D/2:] ← k_{t-1}[D/2:]</code>, zero at <code>t=0</code>). Attention keys now encode both the current token and its immediate predecessor so queries match 2-token phrases in a single lookup.',
  given=HEAD,
  box=cut(D1_CODE, D1_ANS, D1_M),
  blanks=[(D1_M, D1_ANS)],
  hint='Split at <code>half = k.size(-1) // 2</code>. Shift the second half along <code>dim=1</code> by prepending <code>torch.zeros_like(k[:, :1, :, half:])</code> before <code>k[:, :-1, :, half:]</code>.',
  holes='''    half = k.size(-1) // 2
    k_stay = k[..., :half]
    k_shift = torch.cat([torch.zeros_like(k[:, :1, :, ____:]), k[:, :-1, :, half:]], dim=____)
    return torch.cat([k_stay, ____], dim=-1)''',
  checks='''
torch.manual_seed(16)
_k = torch.randn(2, 10, 4, 16)
_ko = apply_partial_key_offset(_k)
_chk('preserves shape (B, T, H, D) and leaves first half of channels untouched', lambda: _ko is not None and tuple(_ko.shape) == (2, 10, 4, 16) and torch.equal(_ko[..., :8], _k[..., :8]))
_chk('second half is zero at t=0 and equals k[:, t-1, :, 8:] for t >= 1', lambda: _ko[:, 0, :, 8:].abs().max().item() == 0.0 and torch.equal(_ko[:, 1:, :, 8:], _k[:, :-1, :, 8:]))
_k_mut = _k.clone()
_k_mut[:, -1] += 99.0
_chk('strictly causal: modifying last token never alters keys at t < T-1', lambda: torch.equal(apply_partial_key_offset(_k_mut)[:, :-1], _ko[:, :-1]))
''')

D2_A1 = '''    V = logits.size(-1)
    loss_ntp = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
    loss_t2 = F.cross_entropy(logits[:, :-1].reshape(-1, V), targets[:, 1:].reshape(-1))
    return loss_ntp + w_mtp * loss_t2'''
D2_A2 = '''    frac = step / max(total_steps, 1)
    return max(0.0, 0.5 * (1.0 - frac))'''
D2_A3 = '''    if step >= (2 * total_steps) // 3 and embed.weight is lm_head.weight:
        embed.weight = nn.Parameter(lm_head.weight.detach().clone())
        return True
    return False'''
D2_M1 = '    # your code: compute next-token CE + w_mtp * (t+2 CE using logits[:, :-1] vs targets[:, 1:])\n    return None'
D2_M2 = '    # your code: linearly decay MTP weight from 0.5 at step 0 to 0.0 at total_steps\n    return None'
D2_M3 = '    # your code: when step >= 2/3 of total_steps and weights are still tied, clone into a new nn.Parameter and return True\n    return False'
D2_CODE = '''def mtp_loss(logits, targets, w_mtp):
''' + D2_A1 + '''

def mtp_weight_schedule(step, total_steps):
''' + D2_A2 + '''

def maybe_untie_embed(embed, lm_head, step, total_steps):
''' + D2_A3 + '\n'
V.step(
  kind='mac', id='d2', part='D', at='0:22:00',
  title='Multi-Token Prediction (MTP) & 2/3-Step Embed Untying',
  say='Record #53 (<code>2.037m → 1.988m</code>, breaking 2 minutes! <code>@varunneal</code> feat. <code>@classiclarryd</code>) added a lightweight <strong>Multi-Token Prediction</strong> auxiliary loss on <code>t+2</code> (linearly decayed from <code>0.5 → 0.0</code>) using the same <code>lm_head</code>, and kept <code>embed</code> tied to <code>lm_head</code> for the first <code>2/3</code> of training before untying them cleanly.',
  given=HEAD,
  box=cut(cut(cut(D2_CODE, D2_A1, D2_M1), D2_A2, D2_M2), D2_A3, D2_M3),
  blanks=[(D2_M1, D2_A1), (D2_M2, D2_A2), (D2_M3, D2_A3)],
  hint='For <code>t+2</code>, compare <code>logits[:, :-1]</code> against <code>targets[:, 1:]</code>. Decay weight as <code>max(0.0, 0.5 * (1.0 - step / total_steps))</code>. Untie by assigning <code>embed.weight = nn.Parameter(lm_head.weight.detach().clone())</code>.',
  holes='''    loss_ntp = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
    loss_t2 = F.cross_entropy(logits[:, ____].reshape(-1, V), targets[:, ____].reshape(-1))
    return loss_ntp + w_mtp * loss_t2
    return max(0.0, 0.5 * (1.0 - step / max(total_steps, 1)))
    if step >= (2 * total_steps) // ____ and embed.weight is lm_head.weight:
        embed.weight = nn.Parameter(lm_head.weight.detach().____())
        return True''',
  checks='''
import json as _ab_json
torch.manual_seed(17)
_logits = torch.randn(2, 8, 16)
_targets = torch.randint(0, 16, (2, 8))
_l0 = mtp_loss(_logits, _targets, 0.0)
_l_mtp = mtp_loss(_logits, _targets, 0.5)
_ref_ntp = F.cross_entropy(_logits.reshape(-1, 16), _targets.reshape(-1))
_ref_t2 = F.cross_entropy(_logits[:, :-1].reshape(-1, 16), _targets[:, 1:].reshape(-1))
_chk('mtp_loss with w_mtp=0 matches standard NTP loss; w_mtp=0.5 adds 0.5 * t+2 CE', lambda: _l0 is not None and _close(_l0.item(), _ref_ntp.item(), 1e-5) and _close(_l_mtp.item(), (_ref_ntp + 0.5 * _ref_t2).item(), 1e-5))
_chk('mtp_weight_schedule decays linearly from 0.5 to 0.0', lambda: _close(mtp_weight_schedule(0, 100), 0.5, 1e-6) and _close(mtp_weight_schedule(50, 100), 0.25, 1e-6) and _close(mtp_weight_schedule(100, 100), 0.0, 1e-6))
_e = nn.Embedding(16, 8)
_h = nn.Linear(8, 16, bias=False)
_e.weight = _h.weight
_chk('stays tied before 2/3 step and unties into distinct equal-valued tensor at 2/3 step', lambda: (not maybe_untie_embed(_e, _h, 60, 100)) and (_e.weight is _h.weight) and maybe_untie_embed(_e, _h, 67, 100) and (_e.weight is not _h.weight) and torch.equal(_e.weight, _h.weight))
_e2, _h2 = nn.Embedding(16, 8), nn.Linear(8, 16, bias=False)
_e2.weight = _h2.weight
_r2 = maybe_untie_embed(_e2, _h2, 66, 99)
_w2_after = _e2.weight
_chk('unties exactly at step 2/3 into its own storage, and later calls return False without re-cloning', lambda: _r2 and _e2.weight.data_ptr() != _h2.weight.data_ptr() and (not maybe_untie_embed(_e2, _h2, 80, 99)) and _e2.weight is _w2_after)
if all(_c[1] for _c in _out):
    # Ablation: lookahead representation quality (linear t+2 probe after 30 steps NTP vs NTP+MTP)
    def _run_mtp(use_mtp):
        torch.manual_seed(4)
        _V = 12
        _seq = torch.arange(0, 48) % _V
        _X = torch.stack([torch.roll(_seq, -i)[:12] for i in range(32)])
        _Y = torch.stack([torch.roll(_seq, -(i + 1))[:12] for i in range(32)])
        _enc = nn.Sequential(nn.Embedding(_V, 24), nn.Linear(24, 24), nn.ReLU())
        _head = nn.Linear(24, _V, bias=False)
        _opt = torch.optim.AdamW(list(_enc.parameters()) + list(_head.parameters()), lr=0.05)
        for _s in range(35):
            _lg = _head(_enc(_X))
            _w = mtp_weight_schedule(_s, 35) if use_mtp else 0.0
            _loss = mtp_loss(_lg, _Y, _w)
            _opt.zero_grad()
            _loss.backward()
            _opt.step()
        with torch.no_grad():
            _lg = _head(_enc(_X))
            _ntp = F.cross_entropy(_lg.reshape(-1, _V), _Y.reshape(-1)).item()
            _t2 = F.cross_entropy(_lg[:, :-1].reshape(-1, _V), _Y[:, 1:].reshape(-1)).item()
        return round(_ntp, 3), round(_t2, 3)
    _ntp0, _t20 = _run_mtp(False)
    _ntp1, _t21 = _run_mtp(True)
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Multi-Token Prediction (Record #53: 2.037m -> 1.988m)",
        "subtitle": "35-step cyclic sequence task comparing NTP-only vs NTP + decaying t+2 MTP",
        "metrics": [
            {"label": "t+2 lookahead CE loss", "broken": _t20, "fixed": _t21, "unit": "nats", "better": "low", "broken_label": "NTP only", "fixed_label": "NTP + MTP"},
            {"label": "t+1 next-token CE loss", "broken": _ntp0, "fixed": _ntp1, "unit": "nats", "better": "low", "broken_label": "NTP only", "fixed_label": "NTP + MTP"},
        ],
        "note": "Auxiliary t+2 supervision forces hidden representations to plan ahead early, then decays to 0 so final loss targets pure t+1.",
    }, allow_nan=False))
''')

D3_A1 = '    return 23.0 * torch.sigmoid((logits + 5.0) / 7.5)'
D3_A2 = '''    ve_g = 2.0 * torch.sigmoid(ve_gate_proj(x[..., :ve_gate_proj.in_features]))
    skip_g = torch.sigmoid(skip_gate_logit)
    return v + ve_g.unsqueeze(-1) * ve, x + skip_g * x_skip'''
D3_M1 = '    # your code: exact Record #54 asymmetric logit rescale 23 * sigmoid((logits + 5) / 7.5)\n    return None'
D3_M2 = '    # your code: gated VE (2 * sigmoid) and gated U-Net skip (sigmoid)\n    return None, None'
D3_CODE = '''def asymmetric_logit_rescale(logits):
''' + D3_A1 + '''

def gated_ve_and_skip(x, x_skip, v, ve, ve_gate_proj, skip_gate_logit):
    # v, ve: (B, T, H, hd); ve_gate_proj: Linear(k, H)
''' + D3_A2 + '\n'
V.step(
  kind='mac', id='d3', part='D', at='0:23:00',
  title='Asymmetric Logit Rescaling & Gated VE / Skip Mixing',
  say='Record #54 (<code>1.988m → 1.940m</code>, <code>@classiclarryd</code>) replaced symmetric <code>15*tanh(z/15)</code> with <strong>Asymmetric Logit Rescaling</strong> <code>23 * sigmoid((logits + 5) / 7.5)</code>, which gives rare tokens sharper negative suppression while smoothly capping confident positives in <code>(0, 23)</code>. Record #55 (<code>1.940m → 1.918m</code>) added input-dependent <code>2 * sigmoid</code> gates on value embeds and sigmoid gates on skip connections.',
  given=HEAD,
  box=cut(cut(D3_CODE, D3_A1, D3_M1), D3_A2, D3_M2),
  blanks=[(D3_M1, D3_A1), (D3_M2, D3_A2)],
  hint='Compute <code>23.0 * torch.sigmoid((logits + 5.0) / 7.5)</code>. For gated mixing, <code>ve_g = 2.0 * torch.sigmoid(ve_gate_proj(x[..., :ve_gate_proj.in_features]))</code> and <code>skip_g = torch.sigmoid(skip_gate_logit)</code>.',
  holes='''    return 23.0 * torch.sigmoid((logits + ____) / ____)
    ve_g = 2.0 * torch.sigmoid(ve_gate_proj(x[..., :ve_gate_proj.____]))
    skip_g = torch.sigmoid(____)
    return v + ve_g.unsqueeze(-1) * ve, x + skip_g * x_skip''',
  checks='''
_z = torch.tensor([-100.0, -5.0, 0.0, 100.0])
_r = asymmetric_logit_rescale(_z)
_chk('asymmetric rescale stays in (0, 23) and hits midpoint 11.5 at logits=-5', lambda: _r is not None and _r[0].item() < 0.01 and _close(_r[1].item(), 11.5, 1e-4) and _r[3].item() > 22.99)
_chk('asymmetric around 0: f(0) > 11.5 due to +5 shift', lambda: _r[2].item() > 15.0)
torch.manual_seed(18)
_x = torch.randn(2, 6, 16)
_xs = torch.randn(2, 6, 16)
_v = torch.randn(2, 6, 4, 4)
_ve = torch.randn(2, 6, 4, 4)
_gp = nn.Linear(8, 4, bias=False)
nn.init.zeros_(_gp.weight)
_vo, _xo = gated_ve_and_skip(_x, _xs, _v, _ve, _gp, torch.tensor(0.0))
_chk('zero-init gates start cleanly at ve_gate=1.0 (2*0.5) and skip_gate=0.5', lambda: _vo is not None and torch.allclose(_vo, _v + _ve, atol=1e-5) and torch.allclose(_xo, _x + 0.5 * _xs, atol=1e-5))
torch.manual_seed(181)
_gp3 = nn.Linear(8, 3, bias=False)
_v3, _ve3 = torch.randn(2, 6, 3, 5), torch.randn(2, 6, 3, 5)
_vo3, _xo3 = gated_ve_and_skip(_x, _xs, _v3, _ve3, _gp3, torch.tensor(1.5))
_g3 = 2.0 * torch.sigmoid(_gp3(_x[..., :8]))
_chk('trained gates: per-head ve gate 2*sigmoid(proj(x[..., :k])) and skip gate sigmoid(logit)', lambda: torch.allclose(_vo3, _v3 + _g3[..., None] * _ve3, atol=1e-5) and torch.allclose(_xo3, _x + torch.sigmoid(torch.tensor(1.5)) * _xs, atol=1e-5))
''')

D4_ANS = '''    B, T, H, hd = q.shape
    assert H % 2 == 0
    # Interleave head pairs (k, k + H//2) along a 2*T sequence dimension
    q_p = q.reshape(B, 2 * T, H // 2, hd).transpose(1, 2)
    k_p = k.reshape(B, 2 * T, H // 2, hd).transpose(1, 2)
    v_p = v.reshape(B, 2 * T, H // 2, hd).transpose(1, 2)
    y_p = F.scaled_dot_product_attention(q_p, k_p, v_p, is_causal=True)
    return y_p.transpose(1, 2).reshape(B, T, H, hd)'''
D4_CODE = '''def paired_head_attention(q, k, v):
    # q, k, v: (B, T, H, hd) with even H
''' + D4_ANS + '\n'
D4_M = '    # your code: reshape (B, T, H, hd) -> (B, 2*T, H//2, hd), run causal SDPA, reshape back to (B, T, H, hd)\n    return None'
V.step(
  kind='mac', id='d4', part='D', at='0:24:00',
  title='Paired Head Attention',
  say='Record #58 (<code>1.878m → 1.820m</code>, <code>@classiclarryd</code>) introduced <strong>Paired Head Attention</strong>: reshape <code>(B, T, H, hd)</code> into <code>(B, 2*T, H//2, hd)</code> so paired heads <code>(k, k + H//2)</code> interleave on the sequence axis and attend across each other\'s keys and values within a single FlashAttention call, then fold back to <code>(B, T, H, hd)</code>.',
  given=HEAD,
  box=cut(D4_CODE, D4_ANS, D4_M),
  blanks=[(D4_M, D4_ANS)],
  hint='Reshape each of <code>q, k, v</code> to <code>(B, 2 * T, H // 2, hd)</code>, transpose dims 1 and 2 for <code>F.scaled_dot_product_attention(..., is_causal=True)</code>, transpose back, and reshape to <code>(B, T, H, hd)</code>.',
  holes='''    q_p = q.reshape(B, 2 * ____, H // 2, hd).transpose(1, 2)
    k_p = k.reshape(B, 2 * T, H // ____, hd).transpose(1, 2)
    v_p = v.reshape(B, 2 * T, H // 2, hd).transpose(1, 2)
    y_p = F.scaled_dot_product_attention(q_p, k_p, v_p, is_causal=____)
    return y_p.transpose(1, 2).reshape(B, T, H, hd)''',
  checks='''
torch.manual_seed(19)
_B, _T, _H, _hd = 2, 8, 4, 8
_q = torch.randn(_B, _T, _H, _hd)
_k = torch.randn(_B, _T, _H, _hd)
_v = torch.randn(_B, _T, _H, _hd)
_y = paired_head_attention(_q, _k, _v)
_chk('output restores original shape (B, T, H, hd)', lambda: _y is not None and tuple(_y.shape) == (_B, _T, _H, _hd))
# With zero-copy reshape (B, T, H, hd) -> (B, 2*T, H//2, hd), head k pairs with head k + H//2:
# so at t=0, head 2 (H//2) attends to head 0 at t=0 (cross-head interaction!), while head 0 only sees itself.
_chk('paired head H//2 at t=0 attends to head 0 at t=0 (differs from independent MHA)', lambda: not torch.allclose(_y[:, 0, _H // 2], _v[:, 0, _H // 2], atol=1e-3) and torch.allclose(_y[:, 0, 0], _v[:, 0, 0], atol=1e-5))
# Causality: mutating token T-1 never changes output at earlier positions
_q2, _k2, _v2 = _q.clone(), _k.clone(), _v.clone()
_k2[:, -1] += 50.0
_v2[:, -1] += 50.0
_chk('remains strictly causal across token positions', lambda: torch.allclose(paired_head_attention(_q2, _k2, _v2)[:, :-1], _y[:, :-1], atol=1e-5))
''')

D5_ANS = '''    prev = torch.cat([torch.zeros_like(tokens[:, :1]), tokens[:, :-1]], dim=1)
    h = (prev * 36313 + tokens * 27191) % table_size
    out = table(h)
    if sign_pool is not None:
        s_idx = (prev * 19381 + tokens * 42197) % sign_pool.size(0)
        out = out * sign_pool[s_idx]
    return out'''
D5_CODE = '''def bigram_hash_embed(tokens, table, sign_pool=None):
    # tokens: (B, T) LongTensor; table: nn.Embedding(table_size, D); sign_pool: optional (P, D) of +-1
    table_size = table.num_embeddings
''' + D5_ANS + '\n'
D5_M = '    # your code: form causal prev token, hash (prev, tokens) % table_size, lookup table, multiply by +-1 sign_pool if provided\n    return None'
V.step(
  kind='mac', id='d5', part='D', at='0:25:00',
  title='Bigram Hash Embedding + Sign Trick',
  say='Record #62 (<code>1.748m → 1.655m</code>, <code>@classiclarryd</code> — a 5.6 s drop!) hashed every adjacent token pair <code>(prev, cur)</code> into a learned embedding table. Record #83 (<code>1.353m → 1.328m</code>, <code>@TrianX</code>) added the <strong>Sign Trick</strong>: multiply each lookup by a deterministic <code>±1</code> vector from <code>sign_pool</code> so colliding bigrams cancel out with zero mean instead of constructively interfering.',
  given=HEAD,
  box=cut(D5_CODE, D5_ANS, D5_M),
  blanks=[(D5_M, D5_ANS)],
  hint='Build <code>prev</code> by prepending zeros on <code>dim=1</code>. Hash <code>h = (prev * 36313 + tokens * 27191) % table_size</code>, look up <code>table(h)</code>, and when <code>sign_pool is not None</code> multiply by <code>sign_pool[s_idx]</code> using a second independent hash.',
  holes='''    prev = torch.cat([torch.zeros_like(tokens[:, :1]), tokens[:, :-1]], dim=1)
    h = (prev * 36313 + tokens * 27191) % ____
    out = table(h)
    if sign_pool is not None:
        s_idx = (prev * 19381 + tokens * 42197) % sign_pool.size(0)
        out = out * ____[s_idx]
    return out''',
  checks='''
import json as _ab_json
torch.manual_seed(20)
_tbl = nn.Embedding(64, 16)
_signs = torch.randn(128, 16).sign()
_signs[_signs == 0] = 1.0
_tok = torch.randint(1, 50, (2, 12))
_e_plain = bigram_hash_embed(_tok, _tbl, sign_pool=None)
_e_sign = bigram_hash_embed(_tok, _tbl, sign_pool=_signs)
_chk('returns shape (B, T, D) and preserves per-token L2 norm under +-1 sign flip', lambda: _e_sign is not None and tuple(_e_sign.shape) == (2, 12, 16) and torch.allclose(_e_sign.norm(dim=-1), _e_plain.norm(dim=-1), atol=1e-5))
_chk('same bigram at different positions gets identical embedding', lambda: torch.equal(bigram_hash_embed(torch.tensor([[1, 7, 9, 7, 9]]), _tbl, _signs)[0, 2], bigram_hash_embed(torch.tensor([[1, 7, 9, 7, 9]]), _tbl, _signs)[0, 4]))
_tok_b = _tok.clone()
_tok_b[:, -1] = _tok_b[:, -1] % 49 + 1
_chk('causal: changing the last token leaves every earlier position unchanged (no wraparound at t=0)', lambda: torch.equal(bigram_hash_embed(_tok_b, _tbl, _signs)[:, :-1], _e_sign[:, :-1]))
if all(_c[1] for _c in _out):
    # Collision classification ablation: 64 distinct bigrams crammed into 16 colliding buckets (4x load factor)
    def _fit_bigrams(use_sign):
        torch.manual_seed(33)
        _N, _D, _M = 64, 32, 16
        _pairs = torch.stack([torch.arange(_N) // 8 + 1, torch.arange(_N) % 8 + 1], dim=1)  # (N, 2)
        _labels = torch.arange(_N) % 4
        _tab = nn.Embedding(_M, _D)
        _clf = nn.Linear(_D, 4)
        _sp = torch.randn(256, _D).sign()
        _sp[_sp == 0] = 1.0
        _opt = torch.optim.AdamW(list(_tab.parameters()) + list(_clf.parameters()), lr=0.08)
        for _ in range(45):
            _emb = bigram_hash_embed(_pairs, _tab, _sp if use_sign else None)[:, 1]
            _loss = F.cross_entropy(_clf(_emb), _labels)
            _opt.zero_grad()
            _loss.backward()
            _opt.step()
        return round(_loss.item(), 3)
    _ce_no, _ce_sign = _fit_bigrams(False), _fit_bigrams(True)
    _chk('Sign Trick separates colliding bigrams cleanly where unsigned hash stalls', lambda: _ce_sign < _ce_no * 0.25)
    if all(_c[1] for _c in _out):
        print("@@ABLATION@@" + _ab_json.dumps({
            "title": "Bigram Hash Sign Trick (Records #62 & #83)",
            "subtitle": "64 distinct bigrams hashed into 16 colliding buckets (4x load factor)",
            "metrics": [
                {"label": "Colliding-bigram probe CE", "broken": _ce_no, "fixed": _ce_sign, "unit": "nats", "better": "low", "broken_label": "Unsigned hash", "fixed_label": "+-1 Sign Trick"},
            ],
            "note": "Unsigned collisions map two bigrams to the identical vector; channel-wise +-1 flips make colliding bigrams nearly orthogonal.",
        }, allow_nan=False))
''')

D6_ANS = '''    x_saved = x
    mid = len(blocks) // 2
    for i, blk in enumerate(blocks):
        w_main, w_save = mix_weights[i, 0], mix_weights[i, 1]
        h_in = w_main * x + w_save * x_saved
        x = x + blk(h_in)
        if i == mid:
            x_saved = x
    return x, x_saved'''
D6_CODE = '''def single_saved_hc_forward(x, blocks, mix_weights):
    # mix_weights: (n_layers, 2); maintain ONE saved activation refreshed at mid-depth
''' + D6_ANS + '\n'
D6_M = '    # your code: keep single x_saved, mix h_in = w_main*x + w_save*x_saved, update x += blk(h_in), refresh x_saved at mid\n    return None, None'
V.step(
  kind='mac', id='d6', part='D', at='0:26:00',
  title='Partitioned Hyperconnections (Single Saved-Activation Residual)',
  say='Record #73 (<code>1.496m → 1.485m</code>, <code>@sisovicm</code>) introduced Partitioned Hyperconnections, and Record #77 (<code>1.446m → 1.435m</code>, <code>@classiclarryd</code>) simplified them to a <strong>single saved activation</strong> <code>x_saved</code> mixed with the main stream <code>x</code> via learned per-layer weights <code>(w_main, w_save)</code> and refreshed at mid-depth — keeping multi-stream expressivity with only <code>1×</code> extra memory.',
  given=HEAD + '''
def make_hc_blocks(n_layers=6, dim=16):
    torch.manual_seed(5)
    return nn.ModuleList([nn.Sequential(nn.Linear(dim, dim, bias=False), nn.Tanh()) for _ in range(n_layers)])''',
  box=cut(D6_CODE, D6_ANS, D6_M),
  blanks=[(D6_M, D6_ANS)],
  hint='Initialize <code>x_saved = x</code>. At each layer <code>i</code>, mix <code>h_in = mix_weights[i, 0] * x + mix_weights[i, 1] * x_saved</code>, apply <code>x = x + blk(h_in)</code>, and when <code>i == len(blocks) // 2</code> refresh <code>x_saved = x</code>.',
  holes='''    x_saved = x
    mid = len(blocks) // 2
    for i, blk in enumerate(blocks):
        w_main, w_save = mix_weights[i, 0], mix_weights[i, 1]
        h_in = w_main * x + w_save * ____
        x = x + blk(____)
        if i == ____:
            x_saved = x
    return x, x_saved''',
  checks='''
_blks = make_hc_blocks(6, 16)
_x = torch.randn(3, 16, requires_grad=True)
_mw_plain = torch.tensor([[1.0, 0.0]] * 6)
_y0, _s0 = single_saved_hc_forward(_x, _blks, _mw_plain)
_ref = _x
for _i, _b in enumerate(_blks):
    _ref = _ref + _b(_ref)
    if _i == 3:
        _ref_mid = _ref
_chk('mix_weights=[1,0] recovers standard residual stack and saves layer mid=3', lambda: _y0 is not None and torch.allclose(_y0, _ref, atol=1e-5) and torch.allclose(_s0, _ref_mid, atol=1e-5))
_mw_mix = torch.tensor([[0.7, 0.3]] * 6, requires_grad=True)
_ym, _sm = single_saved_hc_forward(_x, _blks, _mw_mix)
def _d6_ref_ok():
    _r, _s = _x, _x
    for _i, _b in enumerate(_blks):
        _r = _r + _b(0.7 * _r + 0.3 * _s)
        if _i == 3:
            _s = _r
    _ga = torch.autograd.grad(_ym.sum(), _x, retain_graph=True)[0]
    _gb = torch.autograd.grad(_r.sum(), _x)[0]
    return torch.allclose(_ym, _r, atol=1e-5) and torch.allclose(_sm, _s, atol=1e-5) and torch.allclose(_ga, _gb, atol=1e-5)
_chk('[0.7, 0.3] matches x += blk(0.7*x + 0.3*x_saved), gradient flows into x through x_saved', _d6_ref_ok)
_chk('active saved-stream mixing changes output and backpropagates into mix_weights', lambda: not torch.allclose(_ym, _y0, atol=1e-3) and torch.autograd.grad(_ym.pow(2).mean(), _mw_mix)[0].abs().sum().item() > 0.0)
''')

D7_ANS = '''    n_pairs = n_heads // 2
    pair_rows = 2 * head_dim
    G_pairs = G_qk.reshape(n_pairs, pair_rows, -1)
    O_pairs = torch.stack([zeropower_via_newtonschulz5(G_pairs[i]) for i in range(n_pairs)], dim=0)
    return O_pairs.reshape_as(G_qk)'''
D7_CODE = '''def paired_head_muon_orth(G_qk, n_heads, head_dim):
    # G_qk: (n_heads * head_dim, model_dim); orthogonalize each adjacent head pair (2 * head_dim, model_dim) independently
''' + D7_ANS + '\n'
D7_M = '    # your code: reshape G_qk into (n_heads//2, 2*head_dim, D), run zeropower per pair, reshape back\n    return None'
V.step(
  kind='mac', id='d7', part='D', at='0:27:00',
  title='Paired-Head Muon Orthogonalization',
  say='Record #80 (<code>1.411m → 1.406m</code>, <code>@samacqua</code>) matched Muon\'s orthogonalization geometry to Paired Head Attention: instead of orthogonalizing the full <code>(H * hd, D)</code> Q or K matrix across all heads, split it into <code>H // 2</code> head-pair slices of shape <code>(2 * hd, D)</code> and orthogonalize each pair independently.',
  given=HEAD + NS5_HELPER,
  box=cut(D7_CODE, D7_ANS, D7_M),
  blanks=[(D7_M, D7_ANS)],
  hint='Reshape <code>G_qk</code> to <code>(n_heads // 2, 2 * head_dim, -1)</code>, apply <code>zeropower_via_newtonschulz5</code> to each pair slice, stack along <code>dim=0</code>, and <code>reshape_as(G_qk)</code>.',
  holes='''    n_pairs = n_heads // 2
    pair_rows = 2 * head_dim
    G_pairs = G_qk.reshape(____, ____, -1)
    O_pairs = torch.stack([zeropower_via_newtonschulz5(G_pairs[i]) for i in range(n_pairs)], dim=0)
    return O_pairs.____(G_qk)''',
  checks='''
torch.manual_seed(22)
_H, _hd, _D = 6, 8, 48
_G = torch.randn(_H * _hd, _D)
# Make pair 0 10x larger than pair 1 to prove pair-level equalization
_G[:2 * _hd] *= 10.0
_O_pair = paired_head_muon_orth(_G, _H, _hd)
_O_full = zeropower_via_newtonschulz5(_G)
_chk('preserves shape (H * hd, D)', lambda: _O_pair is not None and tuple(_O_pair.shape) == (_H * _hd, _D))
_p0 = _O_pair[:2 * _hd]
_p1 = _O_pair[2 * _hd:4 * _hd]
_chk('each head pair is independently equalized in norm (unlike full-matrix orth)', lambda: abs(_p0.norm().item() - _p1.norm().item()) < 0.35 and not torch.allclose(_O_pair, _O_full, atol=1e-2))
_chk('each pair slice has near-unit singular values', lambda: torch.linalg.svdvals(_p0.float()).min().item() > 0.55 and torch.linalg.svdvals(_p1.float()).min().item() > 0.55)
''')

# =============================================================================
# PART E — Era 5: MUDD, XSA, Canonical BPE & ANVIL2 (#81–#92, 1.36m -> 39.9s)
# =============================================================================

E1_ANS = '''    h = F.gelu(F.linear(x, w1))
    coefs = (F.linear(h, w2) + b2) * scale  # (B, T, K)
    stacked = torch.stack(states, dim=-2)   # (B, T, K, D)
    return (coefs.unsqueeze(-1) * stacked).sum(dim=-2)'''
E1_CODE = '''def mudd_dynamic_mix(x, states, w1, w2, b2, scale=0.1):
    # x: (B, T, D); states: list of K tensors of shape (B, T, D)
    # w1: (mudd_dim, D), w2: (K, mudd_dim), b2: (K,)
''' + E1_ANS + '\n'
E1_M = '    # your code: compute per-token coefs = (F.linear(F.gelu(F.linear(x, w1)), w2) + b2) * scale and mix states\n    return None'
V.step(
  kind='mac', id='e1', part='E', at='0:28:00',
  title='MUDD Skip Connections & Dynamic Cross-Layer Mixing Gates',
  say='Records #81 &amp; #85 (<code>1.406m → 1.271m</code>, <code>@Lisennlp</code>) replaced static scalar skip weights with <strong>MUDD</strong> (Multiway Dynamic Dense) connections: a tiny 2-layer GELU MLP reads each token\'s hidden state <code>x</code> and emits per-token coefficients <code>mu_0..mu_{K-1}</code> that dynamically combine cached hidden streams from earlier layers.',
  given=HEAD,
  box=cut(E1_CODE, E1_ANS, E1_M),
  blanks=[(E1_M, E1_ANS)],
  hint='Compute <code>h = F.gelu(F.linear(x, w1))</code>, <code>coefs = (F.linear(h, w2) + b2) * scale</code>, stack <code>states</code> on <code>dim=-2</code>, and sum <code>coefs.unsqueeze(-1) * stacked</code> along <code>dim=-2</code>.',
  holes='''    h = F.gelu(F.linear(x, ____))
    coefs = (F.linear(h, ____) + b2) * scale
    stacked = torch.stack(states, dim=-2)
    return (coefs.unsqueeze(-1) * ____).sum(dim=-2)''',
  checks='''
import json as _ab_json
torch.manual_seed(23)
_B, _T, _D, _K, _md = 2, 6, 16, 3, 8
_x = torch.randn(_B, _T, _D)
_states = [torch.randn(_B, _T, _D) for _ in range(_K)]
_w1 = torch.randn(_md, _D) * 0.5
_w2 = torch.zeros(_K, _md)
_b2 = torch.tensor([0.0, 0.0, 10.0])  # * 0.1 -> [0, 0, 1]
_y_init = mudd_dynamic_mix(_x, _states, _w1, _w2, _b2, scale=0.1)
_chk('zero-init w2 with b2=[0,0,10]*0.1 reduces cleanly to states[2]', lambda: _y_init is not None and torch.allclose(_y_init, _states[2], atol=1e-5))
_w2_live = torch.randn(_K, _md)
_y_dyn = mudd_dynamic_mix(_x, _states, _w1, _w2_live, _b2, scale=0.1)
_chk('live w2 produces input-dependent per-token cross-layer mix', lambda: tuple(_y_dyn.shape) == (_B, _T, _D) and not torch.allclose(_y_dyn, _y_init, atol=1e-2))
_mu = (F.linear(F.gelu(F.linear(_x, _w1)), _w2_live) + _b2) * 0.1
_chk('live mix equals sum_k mu_k * states[k] with mu from the GELU MLP', lambda: torch.allclose(_y_dyn, sum(_mu[..., _j:_j + 1] * _states[_j] for _j in range(_K)), atol=1e-5))
if all(_c[1] for _c in _out):
    # Conditional routing ablation: token parity chooses whether to read state[0] or state[1]
    def _route_task(dynamic):
        torch.manual_seed(24)
        _N = 64
        _sel = torch.randint(0, 2, (_N, 1))
        _s0 = torch.randn(_N, 1, 12)
        _s1 = torch.randn(_N, 1, 12)
        _xin = torch.randn(_N, 1, 12) * 0.2
        _xin[:, :, 0] = (_sel.float() * 2.0 - 1.0) * 3.0  # routing cue in dim 0
        _target = torch.where(_sel.unsqueeze(-1) == 0, _s0, _s1)
        if dynamic:
            _mw1 = nn.Parameter(torch.randn(8, 12) * 0.3)
            _mw2 = nn.Parameter(torch.zeros(2, 8))
            _mb2 = nn.Parameter(torch.tensor([5.0, 5.0]))
            _opt = torch.optim.AdamW([_mw1, _mw2, _mb2], lr=0.08)
            for _ in range(45):
                _pred = mudd_dynamic_mix(_xin, [_s0, _s1], _mw1, _mw2, _mb2, scale=0.1)
                _loss = F.mse_loss(_pred, _target)
                _opt.zero_grad(); _loss.backward(); _opt.step()
        else:
            _static = nn.Parameter(torch.tensor([0.5, 0.5]))
            _opt = torch.optim.AdamW([_static], lr=0.08)
            for _ in range(45):
                _pred = _static[0] * _s0 + _static[1] * _s1
                _loss = F.mse_loss(_pred, _target)
                _opt.zero_grad(); _loss.backward(); _opt.step()
        return round(_loss.item(), 3)
    _l_stat, _l_mudd = _route_task(False), _route_task(True)
    _chk('MUDD dynamic gates vastly beat static scalar skips on conditional layer routing', lambda: _l_mudd < _l_stat * 0.3)
    if all(_c[1] for _c in _out):
        print("@@ABLATION@@" + _ab_json.dumps({
            "title": "MUDD Dynamic Skips vs Static Skips (Records #81 & #85)",
            "subtitle": "Per-token conditional depth routing MSE (45 steps)",
            "metrics": [
                {"label": "Conditional routing MSE", "broken": _l_stat, "fixed": _l_mudd, "unit": "", "better": "low", "broken_label": "Static scalar skip", "fixed_label": "MUDD dynamic gate"},
            ],
            "note": "Input-dependent per-token mixing lets factual vs structural tokens pull from completely different layer depths.",
        }, allow_nan=False))
''')

E2_A1 = '''    v_hat = v / v.norm(dim=-1, keepdim=True).clamp_min(eps)
    proj = (y * v_hat).sum(dim=-1, keepdim=True) * v_hat
    return y - torch.tanh(alpha) * proj'''
E2_A2 = '''    dot = (y * v).sum(dim=-1, keepdim=True)
    denom = v.square().sum(dim=-1, keepdim=True).clamp_min(eps)
    return y - torch.tanh(alpha) * (dot / denom) * v'''
E2_M1 = '    # your code: normalize v to unit v_hat and subtract tanh(alpha) * <y, v_hat> * v_hat\n    return None'
E2_M2 = '    # your code: algebraic rewrite without sqrt using dot=(y*v).sum and denom=v.square().sum\n    return None'
E2_CODE = '''def xsa_unit_vector(y, v, alpha, eps=1e-8):
''' + E2_A1 + '''

def xsa_algebraic_rewrite(y, v, alpha, eps=1e-8):
''' + E2_A2 + '\n'
V.step(
  kind='mac', id='e2', part='E', at='0:29:00',
  title='Learnable XSA (Exclusive Self-Attention) & Algebraic Rewrite',
  say='Record #82 (<code>1.363m → 1.353m</code>, <code>@_djdumpling</code>) added <strong>Learnable XSA</strong>, subtracting the fraction <code>tanh(α)</code> of attention output <code>y</code> aligned with its own value vector <code>v</code> to stop self-attention copying redundancy. Record #86 (<code>1.271m → 1.266m</code>, <code>@aryavohra</code>) rewrote <code>&lt;y, v̂&gt; v̂</code> algebraically as <code>(&lt;y, v&gt; / ||v||²) * v</code> — exact same math, zero square root!',
  given=HEAD,
  box=cut(cut(E2_CODE, E2_A1, E2_M1), E2_A2, E2_M2),
  blanks=[(E2_M1, E2_A1), (E2_M2, E2_A2)],
  hint='Unit-vector form: <code>v_hat = v / v.norm(dim=-1, keepdim=True).clamp_min(eps)</code>. Algebraic rewrite: <code>dot = (y * v).sum(dim=-1, keepdim=True)</code>, <code>denom = v.square().sum(dim=-1, keepdim=True).clamp_min(eps)</code>, then <code>y - torch.tanh(alpha) * (dot / denom) * v</code>.',
  holes='''    v_hat = v / v.norm(dim=-1, keepdim=True).clamp_min(eps)
    proj = (y * v_hat).sum(dim=-1, keepdim=True) * ____
    return y - torch.tanh(alpha) * proj
    dot = (y * v).sum(dim=-1, keepdim=True)
    denom = v.____().sum(dim=-1, keepdim=True).clamp_min(eps)
    return y - torch.tanh(alpha) * (dot / ____) * v''',
  checks='''
torch.manual_seed(25)
_y = torch.randn(2, 8, 4, 16)
_v = torch.randn(2, 8, 4, 16)
_alpha = torch.randn(1, 1, 4, 1)
_o1 = xsa_unit_vector(_y, _v, _alpha)
_o2 = xsa_algebraic_rewrite(_y, _v, _alpha)
_chk('algebraic rewrite matches unit-vector XSA to machine precision (atol=1e-6)', lambda: _o1 is not None and _o2 is not None and torch.allclose(_o1, _o2, atol=1e-6))
_chk('alpha=0 acts as exact identity map', lambda: torch.allclose(xsa_algebraic_rewrite(_y, _v, torch.zeros_like(_alpha)), _y, atol=1e-6))
# When alpha -> +inf (tanh(alpha) -> 1), output becomes strictly orthogonal to v!
_o_orth = xsa_algebraic_rewrite(_y, _v, torch.full_like(_alpha, 20.0))
_chk('at full strength (tanh(alpha)=1), output is strictly orthogonal to self-value v', lambda: (_o_orth * _v).sum(dim=-1).abs().max().item() < 1e-5)
''')

E3_ANS = '''        x_q = _q_e4m3(x, sx)
        w_q = _q_e4m3(w, sw)
        ctx.save_for_backward(x_q, w_q, sdy)
        return x_q @ w_q.T

    @staticmethod
    def backward(ctx, grad_out):
        x_q, w_q, sdy = ctx.saved_tensors
        dy_q = _q_e4m3(grad_out, sdy)
        grad_x = dy_q @ w_q
        grad_w = dy_q.T @ x_q
        return grad_x, grad_w, None, None, None'''
E3_CODE = '''class FP8LinearSim(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, sx, sw, sdy):
''' + E3_ANS + '\n'
E3_M = '        # your code: quantize x, w with _q_e4m3 for forward; in backward quantize grad_out with sdy for grad_x and grad_w\n        return None'
V.step(
  kind='mac', id='e3', part='E', at='0:30:00',
  title='Full-Stack FP8 MLP Forward/Backward Delayed-Scale Simulation',
  say='Records #84, #89 &amp; #90 (<code>1.328m → 1.13m</code>, <code>@sisovicm</code>, <code>@Mister-dev-oss</code> et al., <code>@theonlyglitch_</code>) moved the entire MLP and QKV forward <strong>and backward</strong> passes into FP8 (E4M3 activations and weights, E5M2 gradients) with static and delayed scaling factors <code>(sx, sw, sdy)</code>. Implement <code>FP8LinearSim</code> as a custom <code>torch.autograd.Function</code> quantizing <code>x</code>, <code>w</code>, and <code>grad_out</code>.',
  given=HEAD + '''
def _q_e4m3(t, amax, fp8_max=448.0):
    s = fp8_max / amax.clamp(min=1e-12)
    return torch.clamp(torch.round(t * s), -fp8_max, fp8_max) / s''',
  box=cut(E3_CODE, E3_ANS, E3_M),
  blanks=[(E3_M, E3_ANS)],
  hint='In <code>forward</code>, quantize <code>x_q = _q_e4m3(x, sx)</code> and <code>w_q = _q_e4m3(w, sw)</code>, save <code>(x_q, w_q, sdy)</code>, return <code>x_q @ w_q.T</code>. In <code>backward</code>, compute <code>dy_q = _q_e4m3(grad_out, sdy)</code>, <code>grad_x = dy_q @ w_q</code>, <code>grad_w = dy_q.T @ x_q</code>, and return 3 <code>None</code>s for the scale args.',
  holes='''        x_q = _q_e4m3(x, sx)
        w_q = _q_e4m3(w, sw)
        ctx.save_for_backward(x_q, w_q, sdy)
        return x_q @ w_q.T

    @staticmethod
    def backward(ctx, grad_out):
        x_q, w_q, sdy = ctx.saved_tensors
        dy_q = _q_e4m3(grad_out, ____)
        grad_x = dy_q @ ____
        grad_w = dy_q.T @ ____
        return grad_x, grad_w, None, None, None''',
  checks='''
torch.manual_seed(26)
_x = torch.randn(16, 32, requires_grad=True)
_w = torch.randn(24, 32, requires_grad=True)
_sx = _x.detach().abs().max()
_sw = _w.detach().abs().max()
_go = torch.randn(16, 24)
_sdy = _go.abs().max()
_y_fp8 = FP8LinearSim.apply(_x, _w, _sx, _sw, _sdy)
_y_fp8.backward(_go)
_gx_fp8, _gw_fp8 = _x.grad.clone(), _w.grad.clone()
_x2 = _x.detach().clone().requires_grad_(True)
_w2 = _w.detach().clone().requires_grad_(True)
_y_ref = _x2 @ _w2.T
_y_ref.backward(_go)
_chk('FP8 forward matches fp32 linear within 1% relative L2 error', lambda: _y_fp8 is not None and ((_y_fp8.detach() - _y_ref.detach()).norm() / _y_ref.detach().norm()).item() < 0.01)
_chk('FP8 backward grad_x matches fp32 within 1% relative L2 error', lambda: ((_gx_fp8 - _x2.grad).norm() / _x2.grad.norm()).item() < 0.01)
_chk('FP8 backward grad_w matches fp32 within 1% relative L2 error', lambda: ((_gw_fp8 - _w2.grad).norm() / _w2.grad.norm()).item() < 0.01)
_xq, _wq, _dyq = _q_e4m3(_x.detach(), _sx), _q_e4m3(_w.detach(), _sw), _q_e4m3(_go, _sdy)
_chk('forward and both grads use the quantized x_q, w_q, dy_q (not the fp32 tensors)', lambda: torch.allclose(_y_fp8.detach(), _xq @ _wq.T, atol=1e-5) and torch.allclose(_gx_fp8, _dyq @ _wq, atol=1e-5) and torch.allclose(_gw_fp8, _dyq.T @ _xq, atol=1e-5) and not torch.allclose(_gx_fp8, _x2.grad, atol=1e-5))
''')

E4_A1 = '''    table = [-1] * vocab_size
    stack = []
    for b, tid in sorted(byte_to_id.items()):
        while stack and not b.startswith(stack[-1][0]):
            stack.pop()
        if stack:
            table[tid] = stack[-1][1]
        stack.append((b, tid))
    return torch.tensor(table, dtype=torch.long)'''
E4_A2 = '''    V = logits.size(-1)
    main_loss = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
    prefix_targets = prefix_table[targets]
    aux_loss = F.cross_entropy(logits.reshape(-1, V), prefix_targets.reshape(-1), ignore_index=-1)
    return main_loss + w_prefix * aux_loss'''
E4_M1 = '    # your code: sort byte_to_id, maintain ancestor prefix stack, map each token to longest proper prefix id (or -1)\n    return None'
E4_M2 = '    # your code: compute main CE + w_prefix * CE(logits, prefix_table[targets], ignore_index=-1)\n    return None'
E4_CODE = '''def build_prefix_table(byte_to_id, vocab_size):
''' + E4_A1 + '''

def prefix_aux_loss(logits, targets, prefix_table, w_prefix=0.25):
''' + E4_A2 + '\n'
V.step(
  kind='mac', id='e4', part='E', at='0:31:00',
  title='Prefix Token Prediction Auxiliary Loss',
  say='Record #88 (<code>1.256m → 1.243m</code>, <code>@jvarho</code>) added a <strong>Prefix Token Prediction</strong> auxiliary loss derived purely from the static BPE vocabulary: map each multi-byte token to its longest proper prefix token (and 1-byte tokens to <code>-1</code>) using a sorted ancestor stack in <code>O(V log V)</code>, then add weighted cross-entropy with <code>ignore_index=-1</code>.',
  given=HEAD,
  box=cut(cut(E4_CODE, E4_A1, E4_M1), E4_A2, E4_M2),
  blanks=[(E4_M1, E4_A1), (E4_M2, E4_A2)],
  hint='Sort <code>byte_to_id.items()</code> lexicographically so every proper prefix appears right before its extensions. Pop the stack while <code>not b.startswith(stack[-1][0])</code>; if non-empty, <code>table[tid] = stack[-1][1]</code>. In the loss, pass <code>ignore_index=-1</code>.',
  holes='''    for b, tid in sorted(byte_to_id.items()):
        while stack and not b.____(stack[-1][0]):
            stack.pop()
        if stack:
            table[tid] = stack[-1][____]
        stack.append((b, tid))
    prefix_targets = prefix_table[targets]
    aux_loss = F.cross_entropy(logits.reshape(-1, V), prefix_targets.reshape(-1), ignore_index=____)
    return main_loss + w_prefix * aux_loss''',
  checks='''
_vocab = {b'a': 0, b'b': 1, b'ab': 2, b'abc': 3, b'abcd': 4, b'ba': 5}
_pt = build_prefix_table(_vocab, vocab_size=6)
_chk('1-byte tokens map to -1 and multi-byte tokens map to longest proper prefix', lambda: _pt is not None and _pt.tolist() == [-1, -1, 0, 2, 3, 1])
torch.manual_seed(27)
_lg = torch.randn(2, 4, 6)
_tg = torch.tensor([[0, 2, 3, 4], [1, 5, 0, 2]])
_l0 = prefix_aux_loss(_lg, _tg, _pt, w_prefix=0.0)
_lp = prefix_aux_loss(_lg, _tg, _pt, w_prefix=0.5)
_ref_m = F.cross_entropy(_lg.reshape(-1, 6), _tg.reshape(-1))
_ref_p = F.cross_entropy(_lg.reshape(-1, 6), _pt[_tg].reshape(-1), ignore_index=-1)
_chk('prefix_aux_loss combines main CE and ignore_index=-1 prefix CE accurately', lambda: _l0 is not None and _close(_l0.item(), _ref_m.item(), 1e-5) and _close(_lp.item(), (_ref_m + 0.5 * _ref_p).item(), 1e-5))
''')

E5_A1 = '''    V = len(id_to_bytes)
    non_canonical = torch.zeros((V, V), dtype=torch.bool)
    for p in range(V):
        for c in range(V):
            if bpe_encode(id_to_bytes[p] + id_to_bytes[c]) != [p, c]:
                non_canonical[p, c] = True
    return non_canonical'''
E5_A2 = '''    # prev_tokens: (B, T); logits: (B, T, V); targets: (B, T)
    bad = non_canonical[prev_tokens]
    masked_logits = logits.masked_fill(bad, float('-inf'))
    return F.cross_entropy(masked_logits.reshape(-1, logits.size(-1)), targets.reshape(-1))'''
E5_M1 = '    # your code: mark non_canonical[p, c] = True whenever bpe_encode(bytes[p] + bytes[c]) != [p, c]\n    return None'
E5_M2 = '    # your code: mask infeasible continuations in logits using non_canonical[prev_tokens] to -inf and return CE\n    return None'
E5_CODE = '''def build_mini_canonical_mask(id_to_bytes, bpe_encode):
''' + E5_A1 + '''

def canonical_masked_val_loss(logits, prev_tokens, targets, non_canonical):
''' + E5_A2 + '\n'
V.step(
  kind='mac', id='e5', part='E', at='0:32:00',
  title='Canonical BPE Validation Masking',
  say='Record #91 (<code>1.13m → 1.126m</code>, <code>@jvarho</code>) noticed that a BPE tokenizer can <em>never</em> emit certain pairs <code>(prev, cur)</code> because BPE would have merged them into a single token instead! Masking non-canonical continuations to <code>-inf</code> before softmax during validation renormalizes a strictly valid probability model over canonical BPE strings and lowers validation loss for free.',
  given=HEAD + '''
# Mini 8-token BPE vocabulary: bytes a, b, c, d + merges (a,b)->ab, (c,d)->cd, (ab,c)->abc, (a,a)->aa
ID_TO_BYTES = [b'a', b'b', b'c', b'd', b'ab', b'cd', b'abc', b'aa']
MERGE_RANKS = {(b'a', b'b'): 0, (b'c', b'd'): 1, (b'ab', b'c'): 2, (b'a', b'a'): 3}
BYTES_TO_ID = {b: i for i, b in enumerate(ID_TO_BYTES)}

def mini_bpe_encode(raw: bytes):
    pieces = [bytes([x]) for x in raw]
    while len(pieces) > 1:
        best_r, best_i = None, None
        for i in range(len(pieces) - 1):
            r = MERGE_RANKS.get((pieces[i], pieces[i + 1]))
            if r is not None and (best_r is None or r < best_r):
                best_r, best_i = r, i
        if best_r is None:
            break
        pieces[best_i:best_i + 2] = [pieces[best_i] + pieces[best_i + 1]]
    return [BYTES_TO_ID[p] for p in pieces]''',
  box=cut(cut(E5_CODE, E5_A1, E5_M1), E5_A2, E5_M2),
  blanks=[(E5_M1, E5_A1), (E5_M2, E5_A2)],
  hint='Check <code>bpe_encode(id_to_bytes[p] + id_to_bytes[c]) != [p, c]</code> for all pairs <code>(p, c)</code>. Then look up <code>bad = non_canonical[prev_tokens]</code> and call <code>logits.masked_fill(bad, float("-inf"))</code>.',
  holes='''    for p in range(V):
        for c in range(V):
            if bpe_encode(id_to_bytes[p] + id_to_bytes[c]) != [____, ____]:
                non_canonical[p, c] = True
    bad = non_canonical[____]
    masked_logits = logits.masked_fill(bad, float('____'))
    return F.cross_entropy(masked_logits.reshape(-1, logits.size(-1)), targets.reshape(-1))''',
  checks='''
import json as _ab_json
_mask = build_mini_canonical_mask(ID_TO_BYTES, mini_bpe_encode)
# (a, b) merges to ab -> non-canonical; (c, d) -> cd; (ab, c) -> abc; (a, a) -> aa; (b, a) stays [1, 0] -> canonical!
_chk('marks merged pairs (a,b), (c,d), (ab,c), (a,a) as non-canonical and keeps (b,a) canonical', lambda: _mask is not None and _mask[0, 1].item() and _mask[2, 3].item() and _mask[4, 2].item() and _mask[0, 0].item() and _mask[7, 1].item() and not _mask[1, 0].item())
# Build valid canonical BPE sequences from real byte strings
_raw_strings = [b'baabcdcba', b'dabcdbaac', b'cbdabbaab', b'aabcdbada']
_prevs, _tgts = [], []
for _s in _raw_strings:
    _ids = mini_bpe_encode(_s)
    for _i in range(len(_ids) - 1):
        _prevs.append(_ids[_i])
        _tgts.append(_ids[_i + 1])
_prev_t = torch.tensor([_prevs])
_tgt_t = torch.tensor([_tgts])
torch.manual_seed(28)
_logits = torch.randn(1, len(_prevs), len(ID_TO_BYTES))
_raw_ce = F.cross_entropy(_logits.reshape(-1, 8), _tgt_t.reshape(-1)).item()
_masked_ce = canonical_masked_val_loss(_logits, _prev_t, _tgt_t, _mask).item()
_probs = F.softmax(_logits.masked_fill(_mask[_prev_t], float('-inf')), dim=-1)
_chk('masked softmax assigns exact 0 probability to infeasible continuations and sums to 1', lambda: torch.allclose(_probs.sum(dim=-1), torch.ones_like(_probs.sum(dim=-1)), atol=1e-6) and _probs[_mask[_prev_t]].abs().max().item() == 0.0)
_chk('canonical masking strictly lowers validation cross-entropy without retraining', lambda: _masked_ce < _raw_ce - 0.05)
_chk('masked loss equals CE after filling infeasible logits with -inf', lambda: _close(_masked_ce, F.cross_entropy(_logits.masked_fill(_mask[_prev_t], float('-inf')).reshape(-1, 8), _tgt_t.reshape(-1)).item(), 1e-5))
if all(_c[1] for _c in _out):
    _frac_masked = float(_mask.float().mean().item() * 100.0)
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Canonical BPE Validation Masking (Record #91: 1.13m -> 1.126m)",
        "subtitle": "Zero-cost validation loss improvement on valid BPE token streams",
        "metrics": [
            {"label": "Validation cross-entropy", "broken": round(_raw_ce, 4), "fixed": round(_masked_ce, 4), "unit": "nats", "better": "low", "broken_label": "Unmasked", "fixed_label": "Canonical Mask"},
            {"label": "Infeasible (prev, cur) pairs masked", "broken": 0.0, "fixed": round(_frac_masked, 1), "unit": "%", "better": "note", "broken_label": "Unmasked", "fixed_label": "Pruned"},
        ],
        "note": "Reallocating probability mass away from tokens BPE can never emit improves log-likelihood on every valid document.",
    }, allow_nan=False))
''')

E6_A1 = '''    # 1. Sampled Softmax over positive targets + K negative candidates
    pos = targets.reshape(-1)
    uniq_pos = torch.unique(pos)
    neg = torch.randint(0, w_head.size(0), (num_neg,), device=w_head.device)
    cands = torch.unique(torch.cat([uniq_pos, neg]))
    # Map each target id to its index inside cands
    cand_idx = torch.searchsorted(cands, pos)
    sampled_logits = F.linear(hidden.reshape(-1, hidden.size(-1)), w_head[cands])
    return F.cross_entropy(sampled_logits, cand_idx)'''
E6_A2 = '''    # 2. Hashed bigram + trigram lookup
    t1 = torch.cat([torch.zeros_like(tokens[:, :1]), tokens[:, :-1]], dim=1)
    t2 = torch.cat([torch.zeros_like(tokens[:, :2]), tokens[:, :-2]], dim=1)
    h_bi = (t1 * 36313 + tokens * 27191) % table.num_embeddings
    h_tri = (t2 * 51827 + t1 * 36313 + tokens * 27191) % table.num_embeddings
    return table(h_bi) + table(h_tri)'''
E6_A3 = '''    # 3. Twin-rail momentum (fast beta=0.85, slow beta=0.98) + ANVIL whitening + slow-rail CWD
    v_fast.lerp_(grad, 1.0 - 0.85)
    v_slow.lerp_(grad, 1.0 - 0.98)
    blend = (0.4385 * v_fast + (1.0 - 0.4385) * v_slow) if engaged else v_fast
    g_nesterov = grad.lerp(blend, momentum)
    O = anvil_whiten(g_nesterov)
    cwd_mask = (v_slow * param >= 0).to(param.dtype)
    param.add_(param * cwd_mask, alpha=-lr * wd)
    param.add_(O, alpha=-lr)'''
E6_A4 = '''    # 4. Tail Weight Averaging EMA
    ema_param.lerp_(live_param, 1.0 - decay)'''
E6_M1 = '    # your code: build sorted unique candidates (targets + num_neg random), gather w_head[cands], compute CE\n    return None'
E6_M2 = '    # your code: hash (t-1, t) bigram and (t-2, t-1, t) trigram into table and return their sum\n    return None'
E6_M3 = '    # your code: update v_fast (0.85) & v_slow (0.98), blend if engaged, Nesterov, anvil_whiten, slow-rail CWD + step\n    pass'
E6_M4 = '    # your code: update ema_param toward live_param via lerp_(live_param, 1 - decay)\n    pass'
E6_CODE = '''def sampled_softmax_loss(hidden, targets, w_head, num_neg=32):
''' + E6_A1 + '''

def ngram_hash_lookup(tokens, table):
''' + E6_A2 + '''

def anvil_twin_rail_step(param, grad, v_fast, v_slow, lr, wd=0.05, momentum=0.9, engaged=True):
''' + E6_A3 + '''

def tail_ema_update(ema_param, live_param, decay=0.9):
''' + E6_A4 + '\n'
V.step(
  kind='mac', id='e6', part='E', at='0:33:00',
  title='ANVIL2 Stack (Sampled Softmax, N-Gram Table, Twin-Rail, Tail EMA)',
  say='Record #92 (<code>1.126m → 0.665m / 39.9s</code>! <code>@DevenPzak</code>) shattered the 1-minute barrier with the <strong>ANVIL2</strong> stack: (1) <strong>Sampled Softmax</strong> over active targets + random negatives during early stages, (2) a hashed <strong>Bigram + Trigram Table</strong>, (3) <strong>Twin-Rail</strong> fast (<code>0.85</code>) + slow (<code>0.98</code>) velocity with ANVIL 6-step whitening and slow-rail CWD, and (4) <strong>Tail Weight Averaging (EMA)</strong> over the final steps.',
  given=HEAD + '''
ANVIL_MAPS = [
    (3.923798038567, -6.095026865488, 3.905234618423),
    (3.278126713798, -3.328923386476, 0.989127286973),
    (3.505298394150, -5.137358782410, 1.968325560615),
    (2.815058591845, -3.685181239622, 1.417196497642),
    (2.245503932403, -2.443826979899, 0.963091710461),
    (2.256537145403, -2.166840097229, 0.929501253245),
]

def anvil_whiten(G):
    X = G.float()
    trans = X.size(0) > X.size(1)
    if trans:
        X = X.T
    X = X / (X.norm() * 1.05 + 1e-6)
    for a, b, c in ANVIL_MAPS:
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return (X.T if trans else X).to(G.dtype)''',
  box=cut(cut(cut(cut(E6_CODE, E6_A1, E6_M1), E6_A2, E6_M2), E6_A3, E6_M3), E6_A4, E6_M4),
  blanks=[(E6_M1, E6_A1), (E6_M2, E6_A2), (E6_M3, E6_A3), (E6_M4, E6_A4)],
  hint='1) <code>torch.unique</code> returns sorted candidate IDs so <code>torch.searchsorted(cands, pos)</code> maps every target in <code>O(log K)</code>. 2) Shift by 1 and 2 tokens with causal zero pads. 3) <code>v_fast.lerp_(grad, 0.15)</code>, <code>v_slow.lerp_(grad, 0.02)</code>, slow-rail CWD mask <code>(v_slow * param &gt;= 0)</code>. 4) <code>ema_param.lerp_(live_param, 1 - decay)</code>.',
  holes='''    cands = torch.unique(torch.cat([uniq_pos, neg]))
    cand_idx = torch.____(cands, pos)
    sampled_logits = F.linear(hidden.reshape(-1, hidden.size(-1)), w_head[____])
    return F.cross_entropy(sampled_logits, cand_idx)
    v_fast.lerp_(grad, 1.0 - ____)
    v_slow.lerp_(grad, 1.0 - ____)
    cwd_mask = (____ * param >= 0).to(param.dtype)
    ema_param.lerp_(live_param, 1.0 - ____)''',
  checks='''
import json as _ab_json
torch.manual_seed(29)
# 1. Sampled softmax check
_h = torch.randn(2, 8, 16)
_wh = torch.randn(256, 16)
_t = torch.randint(0, 256, (2, 8))
_sl = sampled_softmax_loss(_h, _t, _wh, num_neg=32)
_chk('sampled_softmax_loss runs on candidate subset (<< 256) and returns finite positive CE', lambda: _sl is not None and torch.isfinite(_sl).item() and _sl.item() > 0.0)
_u = torch.unique(_t)
_chk('num_neg=0: exact CE over the unique targets, each target remapped to its index in cands', lambda: _close(sampled_softmax_loss(_h, _t, _wh, num_neg=0).item(), F.cross_entropy(F.linear(_h.reshape(-1, 16), _wh[_u]), (_u[:, None] == _t.reshape(1, -1)).float().argmax(0)).item(), 1e-5))
# 2. Bigram+trigram lookup check
_ntab = nn.Embedding(128, 16)
_tok = torch.randint(1, 32, (2, 10))
_ng = ngram_hash_lookup(_tok, _ntab)
_chk('ngram_hash_lookup returns (B, T, D) combining bigram and trigram features', lambda: _ng is not None and tuple(_ng.shape) == (2, 10, 16))
_tk = torch.tensor([[5, 9, 3, 7, 2, 8]])
_tk_far, _tk_last = _tk.clone(), _tk.clone()
_tk_far[0, 1] = 11
_tk_last[0, 5] = 13
_n0 = ngram_hash_lookup(_tk, _ntab)
_chk('position t depends on token t-2 (trigram) and never on later tokens (causal, no wraparound)', lambda: not torch.allclose(ngram_hash_lookup(_tk_far, _ntab)[0, 3], _n0[0, 3]) and torch.equal(ngram_hash_lookup(_tk_last, _ntab)[0, :5], _n0[0, :5]))
# 3. Twin-rail + slow-rail CWD check
_p = torch.randn(16, 16)
_g = torch.randn(16, 16)
_vf, _vs = torch.zeros_like(_p), torch.zeros_like(_p)
_p0 = _p.clone()
anvil_twin_rail_step(_p, _g, _vf, _vs, lr=0.05, wd=0.1, engaged=True)
_chk('anvil_twin_rail_step updates both fast/slow rails and moves param', lambda: _vf.norm().item() > _vs.norm().item() > 0.0 and not torch.allclose(_p, _p0))
torch.manual_seed(291)
_p3, _g3, _vf3, _vs3 = torch.randn(16, 16), torch.randn(16, 16), torch.randn(16, 16), torch.randn(16, 16)
_P0, _VF, _VS = _p3.clone(), _vf3.lerp(_g3, 0.15), _vs3.lerp(_g3, 0.02)
anvil_twin_rail_step(_p3, _g3, _vf3, _vs3, lr=0.05, wd=0.1, engaged=True)
_exp3 = _P0 - 0.05 * 0.1 * _P0 * (_VS * _P0 >= 0).float() - 0.05 * anvil_whiten(_g3.lerp(0.4385 * _VF + 0.5615 * _VS, 0.9))
_chk('twin-rail step matches reference: 0.4385 blend, Nesterov lerp 0.9, anvil_whiten, CWD gated on slow rail', lambda: torch.allclose(_vf3, _VF, atol=1e-6) and torch.allclose(_vs3, _VS, atol=1e-6) and torch.allclose(_p3, _exp3, atol=1e-5))
# 4. Tail EMA check
_ema = torch.zeros(4)
tail_ema_update(_ema, torch.ones(4), decay=0.8)
_chk('tail_ema_update blends 0.2 of live_param when decay=0.8', lambda: torch.allclose(_ema, torch.full((4,), 0.2), atol=1e-6))
if all(_c[1] for _c in _out):
    # Mini ANVIL2 stack vs baseline AdamW ablation on a trigram-driven sequence LM (30 steps)
    def _run_lm(use_anvil2):
        torch.manual_seed(31)
        _V, _D = 24, 24
        _seq = torch.randint(1, _V, (32, 16))
        # Target depends strongly on (t-2, t-1, t) trigram
        _tgt = (_seq[:, :-1] * 3 + torch.cat([torch.zeros_like(_seq[:, :1]), _seq[:, :-2]], dim=1) * 5 + torch.cat([torch.zeros_like(_seq[:, :2]), _seq[:, :-3]], dim=1) * 7) % _V
        _inp = _seq[:, :-1]
        _emb = nn.Embedding(_V, _D)
        _ng_tab = nn.Embedding(128, _D)
        _w1 = nn.Parameter(torch.randn(_D, _D) / math.sqrt(_D))
        _wh = nn.Parameter(torch.randn(_V, _D) / math.sqrt(_D))
        _vf, _vs = torch.zeros_like(_w1), torch.zeros_like(_w1)
        _w1_ema, _wh_ema = _w1.detach().clone(), _wh.detach().clone()
        _opt_adam = torch.optim.AdamW([_emb.weight, _ng_tab.weight, _wh] if use_anvil2 else [_emb.weight, _w1, _wh], lr=0.06)
        _curve = []
        for _step in range(30):
            _x = _emb(_inp)
            if use_anvil2:
                _x = _x + ngram_hash_lookup(_inp, _ng_tab)
            _hid = F.relu(_x @ _w1.T).square()
            _full_loss = F.cross_entropy(F.linear(_hid, _wh).reshape(-1, _V), _tgt.reshape(-1))
            _curve.append(round(_full_loss.item(), 3))
            _loss = sampled_softmax_loss(_hid, _tgt, _wh, num_neg=12) if (use_anvil2 and _step < 15) else _full_loss
            _opt_adam.zero_grad()
            if _w1.grad is not None:
                _w1.grad.zero_()
            _loss.backward()
            _opt_adam.step()
            if use_anvil2:
                with torch.no_grad():
                    anvil_twin_rail_step(_w1, _w1.grad, _vf, _vs, lr=0.08, wd=0.02, engaged=(_step >= 10))
                    if _step >= 20:
                        tail_ema_update(_w1_ema, _w1, decay=0.8)
                        tail_ema_update(_wh_ema, _wh, decay=0.8)
                    else:
                        _w1_ema.copy_(_w1); _wh_ema.copy_(_wh)
        return _curve
    _c_base = _run_lm(False)
    _c_anv = _run_lm(True)
    _chk('ANVIL2 stack achieves much lower loss than baseline AdamW in 30 steps', lambda: _c_anv[-1] < _c_base[-1] - 0.3)
    if all(_c[1] for _c in _out):
        print("@@ABLATION@@" + _ab_json.dumps({
            "title": "ANVIL2 Full Stack vs Baseline AdamW (Record #92: 1.126m -> 39.9s)",
            "subtitle": "30-step trigram LM: Sampled Softmax + N-Gram Table + Twin-Rail + Tail EMA",
            "metrics": [
                {"label": "Full-vocab CE loss @ step 30", "broken": _c_base[-1], "fixed": _c_anv[-1], "unit": "nats", "better": "low", "broken_label": "Baseline AdamW", "fixed_label": "ANVIL2 Stack"},
            ],
            "curves": {
                "x": list(range(1, 31)),
                "series": [
                    {"name": "Baseline AdamW", "role": "broken", "y": _c_base},
                    {"name": "ANVIL2 Stack", "role": "fixed", "y": _c_anv},
                ],
            },
            "note": "Record #92 combined algorithmic (ANVIL2 + n-gram table + sampled softmax) and systems (CUDA graphs + full FP8) wins to hit 39.9s.",
        }, allow_nan=False))
''')

# =============================================================================
# PART F — Arena Launch & Official Timing Rules
# =============================================================================

F1_ANS = '''    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == expected_params, f'Fixed-arch violation: {n_params} != {expected_params}'
    hit_step = None
    losses = []
    for step in range(1, max_steps + 1):
        loss = step_fn(model, step)
        losses.append(round(float(loss), 4))
        if hit_step is None and float(loss) <= target_loss:
            hit_step = step
            break
    return {'passed': hit_step is not None, 'steps_to_target': hit_step, 'final_loss': losses[-1], 'curve': losses}'''
F1_CODE = '''def run_track3_budget(model, expected_params, step_fn, target_loss, max_steps=40):
''' + F1_ANS + '\n'
F1_M = '    # your code: verify sum(p.numel()) == expected_params, run up to max_steps, stop & record first step <= target_loss\n    return None'
V.step(
  kind='mac', id='f1', part='F', at='0:34:00',
  title='Track 3 Min-Steps Optimizer Harness (Fixed-Arch Budget Verifier)',
  say='The Track 3 optimizer arena (<code>train_gpt_simple.py</code>) freezes the model architecture and parameter count so optimizers compete purely on <strong>minimum steps to target loss</strong>. Assert the exact parameter budget <code>expected_params</code>, step up to <code>max_steps</code>, stop on the first step reaching <code>loss ≤ target_loss</code>, and compare Muon vs AdamW step counts.',
  given=HEAD + NS5_HELPER,
  box=cut(F1_CODE, F1_ANS, F1_M),
  blanks=[(F1_M, F1_ANS)],
  hint='Compute <code>n_params = sum(p.numel() for p in model.parameters())</code> and <code>assert n_params == expected_params</code>. Loop <code>for step in range(1, max_steps + 1)</code>, append <code>float(loss)</code>, and <code>break</code> as soon as <code>loss &lt;= target_loss</code>.',
  holes='''    n_params = sum(p.____() for p in model.parameters())
    assert n_params == expected_params
    hit_step = None
    losses = []
    for step in range(1, max_steps + 1):
        loss = step_fn(model, step)
        losses.append(round(float(loss), 4))
        if hit_step is None and float(loss) <= ____:
            hit_step = step
            break
    return {'passed': hit_step is not None, 'steps_to_target': hit_step, 'final_loss': losses[-1], 'curve': losses}''',
  checks='''
import json as _ab_json
def _make_fixed_gpt():
    torch.manual_seed(101)
    return nn.Sequential(nn.Linear(24, 32, bias=False), nn.ReLU(), nn.Linear(32, 16, bias=False))
_exp_p = sum(p.numel() for p in _make_fixed_gpt().parameters())
# Verify fixed-arch enforcement catches mismatched parameter count
_caught_mismatch = False
try:
    run_track3_budget(nn.Linear(10, 10), _exp_p, lambda m, s: 1.0, 0.5, max_steps=5)
except AssertionError:
    _caught_mismatch = True
_chk('enforces frozen architecture by rejecting mismatched parameter count', lambda: _caught_mismatch)
# Benchmark AdamW vs Muon on identical fixed model + rotated ill-conditioned task
torch.manual_seed(102)
_Q, _ = torch.linalg.qr(torch.randn(24, 24))
_scale = torch.logspace(-1.5, 1.5, 24)
_X = (torch.randn(64, 24) * _scale) @ _Q.T
_W_gt = torch.randn(24, 16)
_Y = (_X @ _W_gt).argmax(dim=-1)
_m_adam = _make_fixed_gpt()
_opt_a = torch.optim.AdamW(_m_adam.parameters(), lr=0.015)
def _step_adam(m, s):
    _l = F.cross_entropy(m(_X), _Y)
    _opt_a.zero_grad(); _l.backward(); _opt_a.step()
    return _l.item()
_m_muon = _make_fixed_gpt()
_bufs = [torch.zeros_like(p) for p in _m_muon.parameters()]
def _step_muon(m, s):
    _l = F.cross_entropy(m(_X), _Y)
    m.zero_grad(); _l.backward()
    with torch.no_grad():
        for _p, _b in zip(m.parameters(), _bufs):
            _b.mul_(0.9).add_(_p.grad)
            _p.add_(zeropower_via_newtonschulz5(_p.grad + 0.9 * _b), alpha=-0.12)
    return _l.item()
_target = 0.25
_r_adam = run_track3_budget(_m_adam, _exp_p, _step_adam, target_loss=_target, max_steps=40)
_r_muon = run_track3_budget(_m_muon, _exp_p, _step_muon, target_loss=_target, max_steps=40)
_chk('returns structured verdict dict with passed, steps_to_target, final_loss, curve', lambda: _r_muon is not None and _r_muon['passed'] and isinstance(_r_muon['steps_to_target'], int) and len(_r_muon['curve']) == _r_muon['steps_to_target'] and _r_muon['final_loss'] <= _target)
_chk('Muon reaches target loss in fewer steps than AdamW on the frozen architecture', lambda: _r_adam['steps_to_target'] is None or _r_muon['steps_to_target'] < _r_adam['steps_to_target'])
if all(_c[1] for _c in _out):
    _s_a = _r_adam['steps_to_target'] if _r_adam['steps_to_target'] is not None else 40
    _s_m = _r_muon['steps_to_target']
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Track 3 Min-Steps Arena: Muon vs AdamW (Fixed Architecture)",
        "subtitle": f"Frozen {_exp_p}-param model raced to target loss <= {_target}",
        "metrics": [
            {"label": f"Steps to loss <= {_target}", "broken": _s_a, "fixed": _s_m, "unit": "steps", "better": "low", "broken_label": "AdamW", "fixed_label": "Muon"},
            {"label": "Loss at stop", "broken": _r_adam['final_loss'], "fixed": _r_muon['final_loss'], "unit": "nats", "better": "low", "broken_label": "AdamW", "fixed_label": "Muon"},
        ],
        "curves": {
            "x": list(range(1, max(len(_r_adam['curve']), len(_r_muon['curve'])) + 1)),
            "series": [
                {"name": "AdamW", "role": "broken", "y": _r_adam['curve']},
                {"name": "Muon", "role": "fixed", "y": _r_muon['curve']},
            ],
        },
        "note": "Track 3 isolates optimizer sample efficiency cleanly by locking architecture, data stream, and parameter budget.",
    }, allow_nan=False))
''')

F2_ANS = '''    x = torch.tensor(val_losses, dtype=torch.float64)
    n = x.numel()
    assert n >= 2, 'Need at least 2 runs for a t-test'
    mean = float(x.mean().item())
    std = float(x.std(unbiased=True).item())
    se = std / math.sqrt(n)
    t_stat = (mean - target) / max(se, 1e-12)
    p_val = student_t_cdf(t_stat, df=n - 1)
    rules_ok = (not uses_banned_inductor_flags) and (timed_steps > 0) and (p_val < alpha) and (mean < target)
    return {
        'accepted': bool(rules_ok),
        'n': int(n),
        'mean': round(mean, 6),
        'std': round(std, 6),
        't_stat': round(t_stat, 4),
        'p_value': float(p_val),
    }'''
F2_CODE = '''def verify_track1_submission(val_losses, target=3.28, alpha=0.01, uses_banned_inductor_flags=False, timed_steps=1390):
''' + F2_ANS + '\n'
F2_M = '    # your code: compute sample mean, unbiased std, t_stat = (mean - target)/(std/sqrt(n)), one-sided p_val via student_t_cdf, and check all rules\n    return None'
V.step(
  kind='mac', id='f2', part='F', at='0:35:00',
  title='Track 1 8×H100 Speedrun Ruleset & p < 0.01 One-Sided t-Test Verifier',
  say='Official Track 1 submissions must achieve <code>mean val_loss ≤ 3.28</code> with statistical significance <strong><code>p &lt; 0.01</code></strong> on a one-sided one-sample Student <em>t</em>-test (<code>H0: μ ≥ 3.28</code> vs <code>H1: μ &lt; 3.28</code>), with <code>timed_steps &gt; 0</code> and zero banned <code>torch._inductor.config</code> flags. Verify your implementation directly against the real 80-run FineWeb log from Record #18 (<code>@KoszarskyB</code>)!',
  given=HEAD + '''
def student_t_cdf(t_val: float, df: int) -> float:
    """Exact one-sided Student-t CDF P(T <= t_val) via Simpson integration of the t PDF (zero scipy dep)."""
    if t_val == 0.0:
        return 0.5
    c = math.exp(math.lgamma(0.5 * (df + 1)) - math.lgamma(0.5 * df)) / math.sqrt(df * math.pi)
    def pdf(u):
        return c * (1.0 + (u * u) / df) ** (-0.5 * (df + 1))
    a = abs(t_val)
    n_steps = 400
    h = a / n_steps
    total = pdf(0.0) + pdf(a)
    for i in range(1, n_steps):
        total += (4.0 if i % 2 == 1 else 2.0) * pdf(i * h)
    area = total * h / 3.0
    return (0.5 - area) if t_val < 0.0 else (0.5 + area)

# Real 80-run FineWeb validation losses from modded-nanogpt Record #18 (2025-01-04_SoftCap)
RECORD18_LOSSES = [
    3.2798, 3.2804, 3.2837, 3.2808, 3.2782, 3.2801, 3.2830, 3.2825, 3.2777, 3.2769,
    3.2834, 3.2832, 3.2753, 3.2809, 3.2778, 3.2801, 3.2799, 3.2804, 3.2765, 3.2792,
    3.2786, 3.2792, 3.2801, 3.2762, 3.2803, 3.2784, 3.2792, 3.2791, 3.2769, 3.2790,
    3.2784, 3.2775, 3.2830, 3.2785, 3.2753, 3.2805, 3.2766, 3.2766, 3.2781, 3.2819,
    3.2754, 3.2827, 3.2803, 3.2784, 3.2802, 3.2794, 3.2765, 3.2780, 3.2782, 3.2780,
    3.2816, 3.2790, 3.2771, 3.2791, 3.2768, 3.2781, 3.2794, 3.2798, 3.2785, 3.2804,
    3.2777, 3.2765, 3.2796, 3.2780, 3.2803, 3.2793, 3.2793, 3.2788, 3.2797, 3.2780,
    3.2799, 3.2813, 3.2803, 3.2768, 3.2803, 3.2796, 3.2800, 3.2796, 3.2783, 3.2780,
]''',
  box=cut(F2_CODE, F2_ANS, F2_M),
  blanks=[(F2_M, F2_ANS)],
  hint='Compute <code>mean</code> and unbiased <code>std = x.std(unbiased=True)</code>, then <code>t_stat = (mean - target) / (std / math.sqrt(n))</code>, <code>p_val = student_t_cdf(t_stat, df=n - 1)</code>, and check <code>not uses_banned_inductor_flags</code>, <code>timed_steps &gt; 0</code>, and <code>p_val &lt; alpha</code>.',
  holes='''    mean = float(x.mean().item())
    std = float(x.std(unbiased=____).item())
    se = std / math.sqrt(n)
    t_stat = (mean - target) / max(se, 1e-12)
    p_val = student_t_cdf(t_stat, df=____)
    rules_ok = (not uses_banned_inductor_flags) and (timed_steps > 0) and (p_val < ____) and (mean < target)''',
  checks='''
_res18 = verify_track1_submission(RECORD18_LOSSES)
_chk('Record #18 80-run log passes with mean ~3.2791, std ~0.0019, and p < 0.0005', lambda: _res18 is not None and _res18['accepted'] and _close(_res18['mean'], 3.2791, 2e-4) and _close(_res18['std'], 0.0019, 2e-4) and _res18['p_value'] < 0.0005)
_res_noisy = verify_track1_submission([3.278, 3.282, 3.279, 3.280])
_chk('noisy 4-run submission (mean 3.27975, high p-value) is rejected', lambda: _res_noisy is not None and (not _res_noisy['accepted']) and _res_noisy['p_value'] > 0.1)
_chk('noisy run: unbiased std 0.001708, t = -0.2928, one-sided p = P(T_3 <= t) = 0.3944', lambda: _close(_res_noisy['std'], 0.001708, 2e-6) and _close(_res_noisy['t_stat'], -0.2928, 2e-4) and _close(_res_noisy['p_value'], 0.3944, 1e-3))
_res_banned = verify_track1_submission(RECORD18_LOSSES, uses_banned_inductor_flags=True)
_chk('banned torch._inductor.config flag disqualifies even a p < 0.0001 submission', lambda: _res_banned is not None and not _res_banned['accepted'])
_res_zero_steps = verify_track1_submission(RECORD18_LOSSES, timed_steps=0)
_chk('zero timed steps disqualifies submission', lambda: _res_zero_steps is not None and not _res_zero_steps['accepted'])
''')
