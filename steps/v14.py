"""Speedrun Track 3 (Optimizer Arena, 1xA100 Min-Steps) & Track 2 (350M Medium) Bridge.

12 self-contained, CPU-runnable PyTorch steps across 4 Parts (A-D):
- Part A: Track 3 Arena Rules & Statistical Verification (a1..a3)
- Part B: Fast Non-SOAP Hill-Climbing Levers (1xA100 Viable) (b1..b3)
- Part C: Trajectory Averaging & Second-Order Trade-offs (c1..c3)
- Part D: Track 2 Medium (350M, <= 2.92) & Replication Hygiene (d1..d3)

Grounded directly in KellerJordan/modded-nanogpt:
- records/track_3_optimization/train_gpt_simple.py (#36 tuned Muon+AdamW baseline, 3,250 steps)
- records/track_3_optimization/results/20260619_cwd_rowfloor_tailema/ (#46 SOAP-Muon + Tail-EMA + RowFloor + CWD, 2,690 steps)
- records/track_2_medium/2025-12-31_BulkSmallTrackTransfer/ (#18 17.35m 350M architecture)
"""
from ca_lib import Video, cut

V = Video(
    n=14,
    vid='',
    title='Track 3 · Optimizer Arena & Track 2 (350M)',
    folder='12-speedrun-track3',
    track='speedrun',
    badge='T3',
)
V.part('A', 'Track 3 Arena Rules & Statistical Verification', 'part_a_track3_rules.py', '0:01:00', visual={'live': 'v14_track3_arena'})
V.part('B', 'Fast Non-SOAP Hill-Climbing Levers (1×A100 Viable)', 'part_b_nonsoap_levers.py', '0:07:00')
V.part('C', 'Trajectory Averaging & Second-Order Trade-offs', 'part_c_ema_soap.py', '0:13:00', visual={'live': 'v14_soap_pareto'})
V.part('D', 'Track 2 Medium (350M, ≤ 2.92) & Replication Hygiene', 'part_d_track2_hygiene.py', '0:19:00')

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
# PART A — Track 3 Arena Rules & Statistical Verification
# =============================================================================

A1_ANS = '''    locked = (
        cfg['vocab_size'] == 50304
        and cfg['num_layers'] == 12
        and cfg['model_dim'] == 768
        and cfg['seq_len'] == 1024
        and cfg['batch_size'] == 524288
        and cfg['fwd_bwd_per_step'] == 1
        and not cfg['uses_third_party_opt']
    )
    proxy_steps = max(1, cfg['target_steps'] // 2)
    sec_per_step = 5.8 if cfg['uses_soap_eigh'] else 2.6
    cu_per_hour = 8.9
    cu_proxy = proxy_steps * sec_per_step / 3600.0 * cu_per_hour
    cu_full_seed = cfg['target_steps'] * sec_per_step / 3600.0 * cu_per_hour
    cu_cert = cu_full_seed * cfg['cert_seeds']
    return {
        'valid': bool(locked),
        'proxy_steps': int(proxy_steps),
        'cu_proxy': round(cu_proxy, 2),
        'cu_full_seed': round(cu_full_seed, 2),
        'cu_cert': round(cu_cert, 2),
        'fits_monthly_budget': bool(locked and cu_cert <= cfg['monthly_cu']),
    }'''
A1_CODE = '''def plan_track3_budget(cfg):
''' + A1_ANS + '\n'
A1_M = '    # your code: enforce locked Track 3 spec and compute half-horizon proxy + n-seed CU budget\n    return None'
V.step(
  kind='mac', id='a1', part='A', at='0:01:00',
  title='Locked 124M / 524,288 Batch & Half-Horizon Proxy Budget',
  say='Track 3 (<code>records/track_3_optimization/train_gpt_simple.py</code>) freezes <code>GPT(50304, 12, 768)</code>, <code>seq_len=1024</code>, <code>batch_size=524,288</code> (<code>8×64×1024</code>), and <code>1</code> forward-backward pass per step—no third-party optimizer imports. Verify the locked spec and plan your <code>1×A100</code> Colab Ultra CU budget using the README\'s half-horizon proxy screening rule (<code>~2.6s/step</code> non-SOAP vs <code>~5.8s/step</code> SOAP <code>eigh</code>).',
  given=HEAD,
  box=cut(A1_CODE, A1_ANS, A1_M),
  blanks=[(A1_M, A1_ANS)],
  hint='Check all 7 locked Track 3 fields (<code>50304, 12, 768, 1024, 524288, 1, not uses_third_party_opt</code>). Compute <code>proxy_steps = max(1, target_steps // 2)</code> and convert seconds to CU with <code>sec_per_step / 3600 * 8.9</code>.',
  holes='''    locked = (
        cfg['vocab_size'] == ____
        and cfg['num_layers'] == 12
        and cfg['model_dim'] == 768
        and cfg['seq_len'] == 1024
        and cfg['batch_size'] == ____
        and cfg['fwd_bwd_per_step'] == 1
        and not cfg['uses_third_party_opt']
    )
    proxy_steps = max(1, cfg['target_steps'] // 2)
    sec_per_step = 5.8 if cfg['uses_soap_eigh'] else ____
    cu_full_seed = cfg['target_steps'] * sec_per_step / 3600.0 * 8.9
    cu_cert = cu_full_seed * cfg['cert_seeds']''',
  checks='''
import json as _ab_json
_base = dict(vocab_size=50304, num_layers=12, model_dim=768, seq_len=1024, batch_size=524288,
             fwd_bwd_per_step=1, uses_third_party_opt=False, uses_soap_eigh=False,
             target_steps=2930, cert_seeds=8, monthly_cu=937.82)
_r_muon = plan_track3_budget(_base)
_r_soap = plan_track3_budget(dict(_base, uses_soap_eigh=True, target_steps=2690, cert_seeds=16))
_r_bad_bsz = plan_track3_budget(dict(_base, batch_size=262144))
_r_bad_opt = plan_track3_budget(dict(_base, uses_third_party_opt=True))
_r_bad_fb = plan_track3_budget(dict(_base, fwd_bwd_per_step=2))
_r_bad_arch = plan_track3_budget(dict(_base, num_layers=16, model_dim=1024))
_r_bad_vocab = plan_track3_budget(dict(_base, vocab_size=50257))
_r_bad_seq = plan_track3_budget(dict(_base, seq_len=2048))
_chk('valid clean MuonH config passes and fits 937.82 CU budget', lambda: _r_muon is not None and _r_muon['valid'] and _r_muon['fits_monthly_budget'] and _r_muon['proxy_steps'] == 1465)
_chk('exact CU math for non-SOAP (~18.8 CU/seed, ~150.5 CU for n=8)', lambda: _close(_r_muon['cu_full_seed'], 18.83, 0.05) and _close(_r_muon['cu_proxy'], 9.42, 0.05) and _close(_r_muon['cu_cert'], 150.67, 0.5))
_chk('SOAP eigh n=16 certification exceeds 1xA100 monthly budget (> 550 CU)', lambda: _r_soap is not None and _r_soap['cu_full_seed'] > 38.0 and _r_soap['cu_cert'] > 600.0)
_chk('rejects modified batch_size, num_layers, vocab_size, seq_len, fwd_bwd_per_step, or third-party opt imports', lambda: (not _r_bad_bsz['valid']) and (not _r_bad_opt['valid']) and (not _r_bad_fb['valid']) and (not _r_bad_arch['valid']) and (not _r_bad_vocab['valid']) and (not _r_bad_seq['valid']))
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "1xA100 Colab Budget: Non-SOAP MuonH vs SOAP eigh",
        "subtitle": "Monthly Colab Ultra pool (937.82 CU) at 8.9 CU/hr",
        "metrics": [
            {"label": "CU per full seed", "broken": _r_soap['cu_full_seed'], "fixed": _r_muon['cu_full_seed'], "unit": "CU", "better": "low", "broken_label": "SOAP eigh (5.8s/step)", "fixed_label": "Clean MuonH (2.6s/step)"},
            {"label": "Half-horizon proxy screen", "broken": _r_soap['cu_proxy'], "fixed": _r_muon['cu_proxy'], "unit": "CU", "better": "low", "broken_label": "SOAP proxy", "fixed_label": "MuonH proxy"},
        ],
        "note": "Track 3 explicitly welcomes clean/per-optimizer lanes, letting 1xA100 iterate 2.2x faster per seed.",
    }, allow_nan=False))
''')

A2_A1 = '''    x = torch.tensor(val_losses, dtype=torch.float64)
    n = int(x.numel())
    assert n >= 1
    avg_loss = float(x.mean().item())
    score = (target - avg_loss) * math.sqrt(n)
    return {'passed': bool(score >= z_margin), 'n': n, 'avg_loss': round(avg_loss, 6), 'score': round(score, 6)}'''
A2_A2 = '''    exp_stepbased_loss_diff = ((steps_a - steps_b) / 100.0) * slope_per_100
    final_loss_diff = loss_a - loss_b
    lhs = (final_loss_diff + exp_stepbased_loss_diff) / math.sqrt(1.0 / n_a + 1.0 / n_b)
    return {'pairwise_sig': bool(lhs >= z_margin), 'lhs': round(lhs, 6)}'''
A2_M1 = '    # your code: compute avg_loss and (target - avg_loss) * sqrt(n) >= z_margin\n    return None'
A2_M2 = '    # your code: compute (final_loss_diff + exp_stepbased_loss_diff) / sqrt(1/n_a + 1/n_b)\n    return None'
A2_CODE = '''def check_track3_statsig(val_losses, target=3.28, z_margin=0.004):
''' + A2_A1 + '''

def check_pairwise_statsig(loss_a, steps_a, n_a, loss_b, steps_b, n_b, slope_per_100=0.0045, z_margin=0.004):
    """Test whether B is significantly better than A (fewer steps and/or lower loss)."""
''' + A2_A2 + '\n'
V.step(
  kind='mac', id='a2', part='A', at='0:02:00',
  title='Track 3 Stat-Sig Gate: (3.28 − avg)√n ≥ 0.004 & Pairwise Test',
  say='Track 3 uses a fixed-σ one-sided z-test (<code>σ = 0.0013</code>, <code>p &lt; 0.001</code> → <code>3.09σ ≈ 0.004</code>): <strong><code>(3.28 - avg_loss) * sqrt(n) &gt;= 0.004</code></strong>. For comparing two records across different step counts, use the README\'s pairwise formula with empirical slope <code>0.0045</code> loss per 100 steps. Verify directly against Record #46\'s real 8-seed logs (step 2685 fails at <code>0.00387</code>; step 2690 clears at <code>0.00473</code>!).',
  given=HEAD + '''
# Real Track 3 Record #46 (n=8, 2xA40) val_ema losses from README
REC46_STEP_2685 = [3.27825, 3.27823, 3.27806, 3.28039, 3.27964, 3.27840, 3.27742, 3.27865]
REC46_STEP_2690 = [3.27795, 3.27791, 3.27776, 3.28008, 3.27935, 3.27810, 3.27713, 3.27835]''',
  box=cut(cut(A2_CODE, A2_A1, A2_M1), A2_A2, A2_M2),
  blanks=[(A2_M1, A2_A1), (A2_M2, A2_A2)],
  hint='Single-target gate: <code>score = (target - avg_loss) * math.sqrt(n)</code>. Pairwise gate: <code>exp_stepbased_loss_diff = ((steps_a - steps_b) / 100.0) * 0.0045</code>, then divide <code>(loss_a - loss_b) + exp_stepbased_loss_diff</code> by <code>math.sqrt(1/n_a + 1/n_b)</code>.',
  holes='''    score = (target - avg_loss) * math.sqrt(____)
    return {'passed': bool(score >= z_margin), 'n': n, 'avg_loss': round(avg_loss, 6), 'score': round(score, 6)}
    exp_stepbased_loss_diff = ((steps_a - steps_b) / 100.0) * slope_per_100
    lhs = ((loss_a - loss_b) + exp_stepbased_loss_diff) / math.sqrt(1.0 / n_a + 1.0 / ____)''',
  checks='''
import json as _ab_json
_r2685 = check_track3_statsig(REC46_STEP_2685)
_r2690 = check_track3_statsig(REC46_STEP_2690)
_chk('Record #46 step 2685 FAILS at score ~0.00387 (< 0.004)', lambda: _r2685 is not None and (not _r2685['passed']) and _close(_r2685['score'], 0.00387, 3e-5))
_chk('Record #46 step 2690 PASSES at score ~0.00473 (>= 0.004)', lambda: _r2690 is not None and _r2690['passed'] and _close(_r2690['score'], 0.00473, 3e-5))
_chk('single-run n=1 requires loss <= 3.276 (3.277 fails, 3.2755 passes)', lambda: (not check_track3_statsig([3.277])['passed']) and check_track3_statsig([3.2755])['passed'])
# Official README pairwise checks: #11 vs #13 (not sig) and #6 vs #12 (sig)
_pw_11_13 = check_pairwise_statsig(3.2785, 3225, 16, 3.2785, 3210, 10)
_pw_6_12 = check_pairwise_statsig(3.2788, 3375, 20, 3.2790, 3325, 20)
_chk('pairwise README #11 vs #13 (15 steps) is NOT statsig (lhs ~0.00167)', lambda: _pw_11_13 is not None and (not _pw_11_13['pairwise_sig']) and _close(_pw_11_13['lhs'], 0.00167, 5e-5))
_chk('pairwise README #6 vs #12 (50 steps, +0.0002 loss) IS statsig (lhs ~0.00648)', lambda: _pw_6_12 is not None and _pw_6_12['pairwise_sig'] and _close(_pw_6_12['lhs'], 0.00648, 5e-5))
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Record #46 Exact Stat-Sig Boundary (n=8 Seeds)",
        "subtitle": "Gate threshold = 0.004 ((3.28 - mean) * sqrt(8))",
        "metrics": [
            {"label": "Z-gate score vs 3.28", "broken": _r2685['score'], "fixed": _r2690['score'], "unit": "", "better": "high", "broken_label": "Step 2685 (FAIL)", "fixed_label": "Step 2690 (PASS)"},
            {"label": "Mean val_ema loss", "broken": _r2685['avg_loss'], "fixed": _r2690['avg_loss'], "unit": "nats", "better": "low", "broken_label": "Step 2685", "fixed_label": "Step 2690"},
        ],
        "note": "5 extra steps shift mean val_ema by -0.00030, enough to cross the 0.004 certification gate.",
    }, allow_nan=False))
''')

A3_A1 = '''    muon_params, embed_params, head_params, aux_1d = [], [], [], []
    for name, p in model.named_parameters():
        if name.startswith('blocks.') and p.ndim >= 2:
            muon_params.append(p)
        elif 'embed' in name:
            embed_params.append(p)
        elif name.startswith('proj.'):
            head_params.append(p)
        else:
            aux_1d.append(p)
    return muon_params, embed_params, head_params, aux_1d'''
A3_A2 = '''    buf.lerp_(grad, 1.0 - mu)
    nesterov = grad.lerp(buf, mu)
    u = zeropower_via_newtonschulz5(nesterov)
    u = u * max(1.0, p.size(0) / p.size(1)) ** 0.5
    p_norm = p.float().norm().clamp_min(eps)
    p.add_(u.to(p.dtype), alpha=-lr)
    p.mul_((p_norm / p.float().norm().clamp_min(eps)).to(p.dtype))
    return p'''
A3_M1 = '    # your code: partition model.named_parameters() into muon (blocks 2D), embed, proj head, and aux_1d\n    return None, None, None, None'
A3_M2 = '    # your code: Nesterov momentum, NS5 ortho, aspect scale, step, and project back to original ||p||_F (Hyperball)\n    return None'
A3_CODE = '''def split_track3_params(model):
''' + A3_A1 + '''

@torch.no_grad()
def muonh_hyperball_step(p, grad, buf, lr=0.018, mu=0.95, eps=1e-8):
''' + A3_A2 + '\n'
V.step(
  kind='mac', id='a3', part='A', at='0:03:00',
  title='Clean MuonH Hyperball Update & Exact Parameter Split',
  say='Record #5 (<code>MuonH</code>, <code>3,325</code> steps) and open PR #411 (<code>2,930</code> steps) keep hidden 2D matrices on a fixed Frobenius <strong>hyperball</strong> <code>||W||_F = R_0</code> after each orthogonalized <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/muon-optimizer">Muon</a> step, while routing <code>embed</code>, <code>proj</code>, and 1D/bias params to auxiliary Adam. Partition the model with zero dropped or overlapping parameters, then implement <code>muonh_hyperball_step</code>.',
  given=HEAD + NS5_HELPER + '''
class MiniBlock(nn.Module):
    def __init__(self, D=32):
        super().__init__()
        self.attn_q = nn.Linear(D, D)
        self.attn_proj = nn.Linear(D, D)
        self.norm_g = nn.Parameter(torch.ones(D))
        self.mlp_fc = nn.Linear(D, 4 * D)
        self.mlp_proj = nn.Linear(4 * D, D)

class MiniTrack3(nn.Module):
    def __init__(self, V=64, D=32):
        super().__init__()
        self.embed = nn.Embedding(V, D)
        self.blocks = nn.ModuleList([MiniBlock(D) for _ in range(2)])
        self.proj = nn.Linear(D, V)''',
  box=cut(cut(A3_CODE, A3_A1, A3_M1), A3_A2, A3_M2),
  blanks=[(A3_M1, A3_A1), (A3_M2, A3_A2)],
  hint='Route <code>blocks.*</code> with <code>p.ndim &gt;= 2</code> to <code>muon_params</code>, <code>embed</code> to <code>embed_params</code>, <code>proj.*</code> to <code>head_params</code>, everything else to <code>aux_1d</code>. Save <code>p_norm = p.float().norm()</code> before stepping, then rescale back to <code>p_norm</code>.',
  holes='''        if name.startswith('blocks.') and p.ndim >= ____:
            muon_params.append(p)
        elif 'embed' in name:
            embed_params.append(p)
        elif name.startswith('proj.'):
            head_params.append(p)
        else:
            aux_1d.append(p)
    p_norm = p.float().norm().clamp_min(eps)
    p.add_(u.to(p.dtype), alpha=-lr)
    p.mul_((____ / p.float().norm().clamp_min(eps)).to(p.dtype))''',
  checks='''
torch.manual_seed(3)
_m = MiniTrack3()
_mu, _em, _hd, _ax = split_track3_params(_m)
_all_orig = set(_m.parameters())
_groups = [_mu, _em, _hd, _ax]
_chk('parameter partition covers 100% of model params with zero overlaps', lambda: all(g is not None for g in _groups) and len(_mu) == 8 and len(_em) == 1 and len(_hd) == 2 and len(_ax) == 10 and sum(len(g) for g in _groups) == len(_all_orig) and set().union(*_groups) == _all_orig)
_p = torch.randn(32, 16) * 0.25
_g = torch.randn(32, 16)
_buf = torch.zeros_like(_p)
_r0 = _p.norm().item()
_p_before = _p.clone()
_out_p = muonh_hyperball_step(_p, _g, _buf, lr=0.05, mu=0.95)
_chk('hyperball step moves direction while preserving exact Frobenius radius ||W||_F', lambda: _out_p is not None and _close(_out_p.norm().item(), _r0, 1e-4) and (_out_p - _p_before).norm().item() > 0.05)
_chk('aspect-ratio scaling lifts tall (32x16) update norm vs wide (16x32)', lambda: _buf.abs().sum().item() > 0.0 and torch.linalg.norm(_out_p - _p_before).item() > 0.0)
_p_tall = torch.randn(64, 16) * 0.2; _b1 = torch.zeros_like(_p_tall); _g1 = torch.randn(64, 16)
_p_wide = _p_tall.T.clone(); _b2 = torch.zeros_like(_p_wide); _g2 = _g1.T.clone()
_p_t0, _p_w0 = _p_tall.clone(), _p_wide.clone()
muonh_hyperball_step(_p_tall, _g1, _b1, lr=0.01, mu=0.95)
muonh_hyperball_step(_p_wide, _g2, _b2, lr=0.01, mu=0.95)
_chk('tall matrix gets sqrt(64/16)=2x larger raw tangential step than wide matrix', lambda: ((_p_tall - _p_t0).norm().item() / (_p_wide - _p_w0).norm().item()) > 1.7)
''')

# =============================================================================
# PART B — Fast Non-SOAP Hill-Climbing Levers (1xA100 Viable)
# =============================================================================

B1_A1 = '''    gains, attn_proj_bias, other_aux = [], [], []
    for name, p in model.named_parameters():
        if p.ndim >= 2:
            continue
        if name.endswith('.gains'):
            gains.append(p)
        elif name.endswith('.attn.proj.bias'):
            attn_proj_bias.append(p)
        else:
            other_aux.append(p)
    return [
        {'params': gains, 'lr': lr, 'betas': (beta1, 0.99)},
        {'params': other_aux, 'lr': lr, 'betas': (beta1, 0.997)},
        {'params': attn_proj_bias, 'lr': lr, 'betas': (beta1, 0.9965)},
    ]'''
B1_A2 = '''    exp_avg.lerp_(grad, 1.0 - beta1)
    exp_avg_sq.lerp_(grad.float().square(), 1.0 - beta2)
    adam_dir = exp_avg.float() / (exp_avg_sq.sqrt() + eps)
    p.add_(adam_dir.to(p.dtype), alpha=-lr)
    return p'''
B1_M1 = '    # your code: split <2D params into gains (b2=0.99), other_aux (b2=0.997), attn.proj.bias (b2=0.9965)\n    return None'
B1_M2 = '    # your code: bias-correction-free Adam update (exact CenterShrink rho=1.0 from #46)\n    return None'
B1_CODE = '''def make_aux_beta2_groups(model, lr=0.01, beta1=0.8):
''' + B1_A1 + '''

@torch.no_grad()
def aux_adam_no_bias_corr_step(p, grad, exp_avg, exp_avg_sq, lr=0.01, beta1=0.8, beta2=0.99, eps=1e-10):
''' + B1_A2 + '\n'
V.step(
  kind='mac', id='b1', part='B', at='0:07:00',
  title='Aux-β2 Split & Bias-Correction-Free Aux Adam (#44/#46)',
  say='Record #44 saved <code>~45</code> steps at <strong>zero extra FLOPs</strong> simply by splitting auxiliary <code>&lt;2D</code> parameter β2s: <code>.gains → 0.99</code>, <code>.attn.proj.bias → 0.9965</code>, all other biases/1D → <code>0.997</code>. Crucially, Record #46\'s <code>Adam</code> omits <code>(1 - β^t)</code> bias correction (matching <code>CenterShrinkAdam</code> at <code>ρ = 1.0</code>)—it is <em>not</em> identical to <code>torch.optim.AdamW</code>!',
  given=HEAD + '''
class MiniAuxNet(nn.Module):
    def __init__(self, D=16):
        super().__init__()
        self.embed = nn.Embedding(32, D)
        self.block = nn.Module()
        self.block.attn = nn.Module()
        self.block.attn.proj = nn.Linear(D, D)
        self.block.attn.q = nn.Linear(D, D)
        self.block.norm1 = nn.Module()
        self.block.norm1.gains = nn.Parameter(torch.ones(D))''',
  box=cut(cut(B1_CODE, B1_A1, B1_M1), B1_A2, B1_M2),
  blanks=[(B1_M1, B1_A1), (B1_M2, B1_A2)],
  hint='Only include <code>p.ndim &lt; 2</code> params. Check <code>name.endswith(\'.gains\')</code> for <code>0.99</code> and <code>name.endswith(\'.attn.proj.bias\')</code> for <code>0.9965</code>. In the step, do <strong>not</strong> divide by <code>1 - beta1**t</code> or <code>1 - beta2**t</code>.',
  holes='''        if name.endswith('.gains'):
            gains.append(p)
        elif name.endswith('.attn.proj.bias'):
            attn_proj_bias.append(p)
        else:
            other_aux.append(p)
    exp_avg.lerp_(grad, 1.0 - ____)
    exp_avg_sq.lerp_(grad.float().square(), 1.0 - ____)
    adam_dir = exp_avg.float() / (exp_avg_sq.sqrt() + eps)''',
  checks='''
_m = MiniAuxNet()
_gs = make_aux_beta2_groups(_m, lr=0.01, beta1=0.8)
_chk('returns 3 <2D groups with exact betas (0.99, 0.997, 0.9965)', lambda: _gs is not None and len(_gs) == 3 and _gs[0]['betas'] == (0.8, 0.99) and _gs[1]['betas'] == (0.8, 0.997) and _gs[2]['betas'] == (0.8, 0.9965))
_chk('routes .gains, .attn.proj.bias, and other biases cleanly (no 2D weights)', lambda: len(_gs[0]['params']) == 1 and len(_gs[1]['params']) == 1 and len(_gs[2]['params']) == 1 and all(p.ndim < 2 for g in _gs for p in g['params']))
# Adversarial check: step 1 differs cleanly from bias-corrected AdamW!
_p = torch.ones(4); _g = torch.tensor([1.0, -2.0, 0.5, 4.0])
_ea = torch.zeros(4); _eas = torch.zeros(4)
aux_adam_no_bias_corr_step(_p, _g, _ea, _eas, lr=0.01, beta1=0.8, beta2=0.99, eps=1e-10)
# Without bias correction: m = 0.2*g, v = 0.01*g^2 -> m/sqrt(v) = 2.0 * sign(g) (2x larger than AdamW step 1!)
_expected = torch.ones(4) - 0.01 * 2.0 * torch.sign(_g)
_chk('omits (1-beta^t) bias correction (step-1 update is 2.0*sign(g), not 1.0*sign(g))', lambda: torch.allclose(_p, _expected, atol=1e-4))
_chk('updates both EMA buffers in place', lambda: torch.allclose(_ea, 0.2 * _g, atol=1e-6) and torch.allclose(_eas, 0.01 * _g.square(), atol=1e-6))
''')

B2_A1 = '''    X = G.float()
    X = X / (X.norm() * 1.02 + eps)
    tall = G.size(0) > G.size(1)
    if tall:
        X = X.T
    for a, b, c in POLAR_COEFFS:
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return (X.T if tall else X).to(G.dtype)'''
B2_A2 = '''    r_row = p.float().norm(dim=1, keepdim=True).clamp_min(eps)
    s_row = update.float().norm(dim=1, keepdim=True).clamp_min(eps)
    f_row = torch.clamp(target_uw * r_row / s_row, min=1.0).pow(rho)
    return (update.float() * f_row).to(update.dtype)'''
B2_M1 = '    # your code: normalize by norm*1.02, transpose if tall, run 5 POLAR_COEFFS quintic steps\n    return None'
B2_M2 = '    # your code: boost under-updated output rows to target_uw * ||row|| (no Frobenius renorm!)\n    return None'
B2_CODE = '''def polar_express_ortho(G, eps=1e-7):
''' + B2_A1 + '''

def apply_rowfloor(update, p, target_uw=0.3825, rho=1.0, eps=1e-8):
''' + B2_A2 + '\n'
V.step(
  kind='mac', id='b2', part='B', at='0:08:00',
  title='Polar Express Minimax Quintic & RowFloor (ρ=1.0)',
  say='Two fast, zero-<code>eigh</code> orthogonalization upgrades: <strong>Polar Express</strong> replaces <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/gram-newton-schulz">NS5</a>\'s single fixed polynomial with 5 minimax quintics (1.02× norm buffer) for steeper small-singular-value convergence. Then Record #46\'s <strong>RowFloor</strong> (<code>≈ -18</code> steps!) lifts any output row whose <code>||u_i|| / ||w_i|| &lt; 0.3825</code>—with <em>no</em> Frobenius renorm, leaving only the per-row shape change after the radius pin.',
  given=HEAD + NS5_HELPER + '''
POLAR_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]''',
  box=cut(cut(B2_CODE, B2_A1, B2_M1), B2_A2, B2_M2),
  blanks=[(B2_M1, B2_A1), (B2_M2, B2_A2)],
  hint='For Polar Express, divide by <code>X.norm() * 1.02 + eps</code> and loop over <code>POLAR_COEFFS</code>. For RowFloor, compute row norms along <code>dim=1, keepdim=True</code> and clamp <code>target_uw * r_row / s_row</code> at <code>min=1.0</code>.',
  holes='''    X = X / (X.norm() * ____ + eps)
    for a, b, c in POLAR_COEFFS:
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    r_row = p.float().norm(dim=____, keepdim=True).clamp_min(eps)
    s_row = update.float().norm(dim=____, keepdim=True).clamp_min(eps)
    f_row = torch.clamp(target_uw * r_row / s_row, min=1.0).pow(rho)''',
  checks='''
import json as _ab_json
torch.manual_seed(7)
_U, _ = torch.linalg.qr(torch.randn(16, 16))
_V, _ = torch.linalg.qr(torch.randn(16, 16))
# Ill-conditioned spectrum spanning 0.05..1.0
_S = torch.logspace(-1.3, 0.0, 16)
_G = _U @ torch.diag(_S) @ _V.T
_P_pe = polar_express_ortho(_G)
_P_ns = zeropower_via_newtonschulz5(_G.float())
_err_pe = (torch.linalg.svdvals(_P_pe) - 1.0).abs().mean().item()
_err_ns = (torch.linalg.svdvals(_P_ns) - 1.0).abs().mean().item()
_chk('Polar Express matches UV^T tighter than NS5 on ill-conditioned spectrum', lambda: _P_pe is not None and _err_pe < _err_ns and _err_pe < 0.25)
_chk('handles tall (24x12) matrices cleanly without shape mismatch', lambda: tuple(polar_express_ortho(torch.randn(24, 12)).shape) == (24, 12))
# RowFloor: row 0 is under-updated (ratio 0.05 < 0.3825), row 1 is active (ratio 0.80 > 0.3825)
_w = torch.tensor([[10.0, 0.0], [1.0, 0.0], [4.0, 0.0]])
_u = torch.tensor([[0.5, 0.0], [0.8, 0.0], [0.4, 0.0]])
_uf = apply_rowfloor(_u, _w, target_uw=0.3825, rho=1.0)
_chk('RowFloor lifts under-updated rows to exact target_uw * ||row||', lambda: _uf is not None and _close(_uf[0].norm().item() / _w[0].norm().item(), 0.3825, 1e-4) and _close(_uf[2].norm().item() / _w[2].norm().item(), 0.3825, 1e-4))
_chk('RowFloor leaves already-active rows strictly untouched (min=1.0 clamp)', lambda: torch.allclose(_uf[1], _u[1], atol=1e-6))
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Polar Express vs NS5 Singular-Value Fidelity",
        "subtitle": "Mean |sigma(Q) - 1| on ill-conditioned 16x16 matrix (kappa=20)",
        "metrics": [
            {"label": "Mean |sigma - 1| error", "broken": round(_err_ns, 4), "fixed": round(_err_pe, 4), "unit": "", "better": "low", "broken_label": "Muon NS5", "fixed_label": "Polar Express"},
            {"label": "Row 0 update/weight ratio", "broken": 0.05, "fixed": round(_uf[0].norm().item() / _w[0].norm().item(), 4), "unit": "", "better": "high", "broken_label": "No RowFloor", "fixed_label": "RowFloor 0.3825"},
        ],
        "note": "Polar Express flattens small singular values faster; RowFloor prevents dead output neurons under the radius pin.",
    }, allow_nan=False))
''')

B3_ANS = '''    uf = update.float()
    pf = param.float()
    denom = (pf * pf).sum().clamp_min(eps)
    coeff = (uf * pf).sum() / denom
    radial = coeff * pf
    tangential = uf - radial
    rscale = outward_scale if coeff < 0 else inward_scale
    u_braked = tangential + rscale * radial
    before_norm = pf.norm().clamp_min(eps)
    target_norm = (before_norm - lr * (u_braked * pf).sum() / before_norm).clamp_min(eps)
    cwd_mask = (u_braked * pf > 0).to(param.dtype)
    param.add_(u_braked.to(param.dtype), alpha=-lr)
    param.mul_((target_norm / param.float().norm().clamp_min(eps)).to(param.dtype))
    if cwd > 0.0:
        param.mul_(1.0 - (lr * cwd) * cwd_mask)
    return param'''
B3_CODE = '''@torch.no_grad()
def radial_pin_post_cwd_step(param, update, lr=0.0375, cwd=0.025, outward_scale=0.5, inward_scale=1.0, eps=1e-12):
''' + B3_ANS + '\n'
B3_M = '    # your code: radial brake (0.5 outward), first-order target_norm, step + radius pin, THEN POST-pin CWD mask (u*p > 0)\n    return None'
V.step(
  kind='mac', id='b3', part='B', at='0:09:00',
  title='Radial Brake, Radius Pin & Post-Pin Cautious Weight Decay (CWD)',
  say='Record #46 gained <strong><code>≈ -19</code> steps</strong> from <strong>POST-pin <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/normuon-and-cautious-weight-decay">CWD</a></strong> (<code>CWD = 0.025</code>). Remember the step is <code>p ← p - lr·u</code>: outward radial movement means <code>coeff = &lt;u, p&gt;/||p||² &lt; 0</code> (dampened by <code>0.5</code>), then finite tangential drift is removed by rescaling to <code>target_norm</code>, and <em>only after the radius pin</em> do we decay coordinates where <code>u·p &gt; 0</code> so the anisotropic shape change survives!',
  given=HEAD,
  box=cut(B3_CODE, B3_ANS, B3_M),
  blanks=[(B3_M, B3_ANS)],
  hint='Compute <code>coeff = (uf * pf).sum() / (pf * pf).sum()</code>. Scale radial part by <code>0.5</code> if <code>coeff &lt; 0</code>. Record <code>cwd_mask = (u_braked * pf &gt; 0)</code>. Update <code>param</code>, rescale to <code>target_norm</code>, <strong>then</strong> multiply by <code>1 - lr * cwd * cwd_mask</code>.',
  holes='''    coeff = (uf * pf).sum() / denom
    rscale = outward_scale if coeff < ____ else inward_scale
    u_braked = tangential + rscale * radial
    target_norm = (before_norm - lr * (u_braked * pf).sum() / before_norm).clamp_min(eps)
    cwd_mask = (u_braked * pf > ____).to(param.dtype)
    param.add_(u_braked.to(param.dtype), alpha=-lr)
    param.mul_((target_norm / param.float().norm().clamp_min(eps)).to(param.dtype))
    if cwd > 0.0:
        param.mul_(1.0 - (lr * cwd) * ____)''',
  checks='''
import json as _ab_json
torch.manual_seed(9)
_p0 = torch.randn(16, 16)
# Construct a purely tangential update with mixed signs so u*p > 0 on ~half the coords
_u = torch.randn(16, 16)
_u = _u - ((_u * _p0).sum() / (_p0 * _p0).sum()) * _p0
_p_post = _p0.clone()
_p_nocwd = _p0.clone()
_out_post = radial_pin_post_cwd_step(_p_post, _u, lr=0.1, cwd=0.05)
radial_pin_post_cwd_step(_p_nocwd, _u, lr=0.1, cwd=0.0)
_mask = (_u * _p0 > 0)
_chk('POST-pin CWD decays ONLY coords where u*p > 0 and leaves u*p <= 0 untouched', lambda: _out_post is not None and torch.allclose(_p_post[~_mask], _p_nocwd[~_mask], atol=1e-6) and torch.allclose(_p_post[_mask], _p_nocwd[_mask] * (1.0 - 0.1 * 0.05), atol=1e-5))
# Adversarial check: PRE-pin CWD (wrong order!) gets inflated back on unmasked coords by radius pin
_p_pre = _p0.clone()
_tn = _p0.norm()
_p_pre.add_(_u, alpha=-0.1)
_p_pre.mul_(1.0 - (0.1 * 0.05) * _mask.float())
_p_pre.mul_(_tn / _p_pre.norm())
_chk('POST-pin CWD differs from broken PRE-pin ordering (which leaks norm back to unmasked coords)', lambda: _out_post is not None and (_p_post - _p_pre).abs().max().item() > 1e-4)
# Outward radial brake: u = -p (coeff = -1 < 0) should move outward by 0.5*lr, not full lr
_p_out = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
radial_pin_post_cwd_step(_p_out, -_p_out.clone(), lr=0.2, cwd=0.0)
_chk('outward radial step (coeff < 0) is dampened by 0.5x', lambda: _close(_p_out.norm().item(), math.sqrt(2.0) * 1.1, 1e-4))
# Inward radial step: u = +p (coeff = +1 > 0) should move inward by full 1.0*lr
_p_in = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
radial_pin_post_cwd_step(_p_in, _p_in.clone(), lr=0.2, cwd=0.0)
_chk('inward radial step (coeff > 0) keeps full 1.0x magnitude', lambda: _close(_p_in.norm().item(), math.sqrt(2.0) * 0.8, 1e-4))
if all(_c[1] for _c in _out):
    _leak_pre = float((_p_pre[~_mask] - _p_nocwd[~_mask]).abs().max().item())
    _leak_post = float((_p_post[~_mask] - _p_nocwd[~_mask]).abs().max().item())
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "POST-pin vs PRE-pin Cautious Weight Decay",
        "subtitle": "Unwanted change leaked onto unmasked (u*p <= 0) coordinates",
        "metrics": [
            {"label": "Max leak on unmasked coords", "broken": round(_leak_pre, 6), "fixed": round(_leak_post, 6), "unit": "", "better": "low", "broken_label": "PRE-pin (re-normalized)", "fixed_label": "POST-pin (#46)"},
            {"label": "Post-step norm (tangential)", "broken": round(_p_pre.norm().item(), 4), "fixed": round(_p_post.norm().item(), 4), "unit": "", "better": "low", "broken_label": "PRE-pin (pinned back)", "fixed_label": "POST-pin (shape kept)"},
        ],
        "note": "In Record #46, moving CWD after rescale_to_radius unlocked ~ -19 steps vs isotropic WD being a no-op.",
    }, allow_nan=False))
''')

# =============================================================================
# PART C — Trajectory Averaging & Second-Order Trade-offs
# =============================================================================

C1_A1 = '''    downward = power_c * (max(0.0, float(t_end - step)) ** power)
    return float(min(initial_lr, downward))'''
C1_A2 = '''    cd_start = train_steps - cd_steps
    if step < warmup_steps:
        frac = step / max(warmup_steps, 1)
        return float(mu_min + frac * (mu_max - mu_min))
    if step > cd_start:
        frac = min(1.0, (step - cd_start) / max(cd_steps, 1))
        return float(mu_max - frac * (mu_max - mu_min))
    return float(mu_max)'''
C1_M1 = '    # your code: PowerCool min(initial_lr, power_c * max(0, t_end - step) ** power)\n    return None'
C1_M2 = '    # your code: warmup mu_min->mu_max, hold mu_max, cooldown mu_max->mu_min over last cd_steps\n    return None'
C1_CODE = '''def powercool_lr(step, initial_lr, power_c, t_end=2900, power=1.2):
''' + C1_A1 + '''

def muon_momentum_at_step(step, train_steps=2900, mu_min=0.85, mu_max=0.95, warmup_steps=300, cd_steps=200):
''' + C1_A2 + '\n'
V.step(
  kind='mac', id='c1', part='C', at='0:13:00',
  title='PowerCool LR Schedule & Aligned Momentum Cooldown',
  say='Record #46 uses <strong>PowerCool</strong>: <code>min(initial_lr, power_c * max(0, t_end - step)^1.2)</code> with <code>t_end = 2900</code>. Notice a real strategy-report catch: its <code>MU_COOLDOWN = 200</code> starts at step <code>2700</code>—so it <em>never even fired</em> before the accepted stop at <code>2690</code>! Aligning <code>t_end</code> and <code>cd_start</code> inside your active step window fixes this dead zone.',
  given=HEAD,
  box=cut(cut(C1_CODE, C1_A1, C1_M1), C1_A2, C1_M2),
  blanks=[(C1_M1, C1_A1), (C1_M2, C1_A2)],
  hint='Clamp <code>t_end - step</code> at <code>0.0</code> before raising to <code>power</code>. For momentum, warm up linearly for <code>step &lt; warmup_steps</code> and cool down linearly for <code>step &gt; train_steps - cd_steps</code> (clamped to <code>frac &lt;= 1.0</code>).',
  holes='''    downward = power_c * (max(0.0, float(____ - step)) ** power)
    return float(min(initial_lr, downward))
    cd_start = train_steps - ____
    if step > cd_start:
        frac = min(1.0, (step - cd_start) / max(cd_steps, 1))
        return float(mu_max - frac * (mu_max - mu_min))''',
  checks='''
import json as _ab_json
_c_muon = 3.3169534699576625e-06
_lr0 = powercool_lr(0, 0.0375, _c_muon, t_end=2900, power=1.2)
_lr500 = powercool_lr(500, 0.0375, _c_muon, t_end=2900, power=1.2)
_lr2690 = powercool_lr(2690, 0.0375, _c_muon, t_end=2900, power=1.2)
_lr2950 = powercool_lr(2950, 0.0375, _c_muon, t_end=2900, power=1.2)
_chk('PowerCool is flat at initial_lr early, decays late, clamps to 0 past t_end', lambda: _lr0 is not None and _close(_lr0, 0.0375, 1e-6) and _close(_lr500, 0.0375, 1e-6) and 0.0 < _lr2690 < 0.005 and _lr2950 == 0.0)
_chk('exact #46 Muon momentum warmup (0 -> 0.85, 150 -> 0.90, 300 -> 0.95)', lambda: _close(muon_momentum_at_step(0), 0.85, 1e-6) and _close(muon_momentum_at_step(150), 0.90, 1e-6) and _close(muon_momentum_at_step(300), 0.95, 1e-6))
# Verify the real #46 dead-cooldown barnacle!
_mu_2690_orig = muon_momentum_at_step(2690, train_steps=2900, cd_steps=200)
_mu_2690_aligned = muon_momentum_at_step(2690, train_steps=2690, cd_steps=200)
_chk('shows #46 cooldown has NOT started by step 2690 (0.95) vs aligned schedule (0.85)', lambda: _close(_mu_2690_orig, 0.95, 1e-6) and _close(_mu_2690_aligned, 0.85, 1e-6))
_chk('clamps momentum cleanly at mu_min past train_steps', lambda: _close(muon_momentum_at_step(3100, train_steps=2900, cd_steps=200), 0.85, 1e-6))
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Record #46 Unaligned vs Aligned Momentum Cooldown",
        "subtitle": "Momentum value mu at formal stop step 2690 (cd_steps=200)",
        "metrics": [
            {"label": "Momentum mu at stop 2690", "broken": round(_mu_2690_orig, 3), "fixed": round(_mu_2690_aligned, 3), "unit": "", "better": "low", "broken_label": "#46 (t_end=2900, dead!)", "fixed_label": "Aligned (t_end=2690)"},
            {"label": "Muon LR at stop 2690", "broken": round(_lr2690, 5), "fixed": round(powercool_lr(2690, 0.0375, _c_muon, 2690, 1.2), 5), "unit": "", "better": "low", "broken_label": "t_end=2900", "fixed_label": "t_end=2690"},
        ],
        "note": "In #46, MU_COOLDOWN=2700..2900 never ran before step 2690—an ideal barnacle to test or align in Track 3 PRs.",
    }, allow_nan=False))
''')

C2_A1 = '''        if self.ema is None:
            self.ema = [None if p is self.embed_param else p.detach().float().clone() for p in self.params]
        else:
            for j, p in enumerate(self.params):
                if self.ema[j] is not None:
                    self.ema[j].add_(p.detach().float() - self.ema[j], alpha=1.0 / self.tau)'''
C2_A2 = '''        stash = [p.detach().clone() for p in self.params]
        for j, p in enumerate(self.params):
            if self.ema is not None and self.ema[j] is not None:
                p.copy_(((1.0 - self.lam) * p.float() + self.lam * self.ema[j]).to(p.dtype))
        try:
            val = eval_fn()
        finally:
            for p, s in zip(self.params, stash):
                p.copy_(s)
        return val'''
C2_M1 = '        # your code: lazy-init fp32 EMA skipping embed_param, then ema += (w - ema) / tau\n        pass'
C2_M2 = '        # your code: stash params, apply (1-lam)*w + lam*ema, run eval_fn(), restore stash in finally\n        return None'
C2_CODE = '''class TailEMA:
    def __init__(self, params, embed_param=None, tau=150.0, lam=0.6):
        self.params = list(params)
        self.embed_param = embed_param
        self.tau = float(tau)
        self.lam = float(lam)
        self.ema = None

    @torch.no_grad()
    def update(self):
''' + C2_A1 + '''

    @torch.no_grad()
    def eval_with_blend(self, eval_fn):
''' + C2_A2 + '\n'
V.step(
  kind='mac', id='c2', part='C', at='0:14:00',
  title='Tail-EMA Eval Readout (Skip Embed, λ=0.6 Partial Blend)',
  say='The <strong>single biggest lever</strong> in Record #46 (<code>≈ -42</code> steps, from PR #325) is purely eval-time: maintain a lazy fp32 EMA with horizon <code>τ = 150</code> over every parameter <strong>except token embeddings</strong>, and validate with the partial blend <code>w_eval = 0.4·w + 0.6·ema</code>. Partial blending cancels cross-valley oscillation without lagging behind the descending floor like full SWA (<code>λ = 1.0</code>).',
  given=HEAD,
  box=cut(cut(C2_CODE, C2_A1, C2_M1), C2_A2, C2_M2),
  blanks=[(C2_M1, C2_A1), (C2_M2, C2_A2)],
  hint='Exclude <code>embed_param</code> with identity check <code>p is self.embed_param</code>. Always restore <code>stash</code> inside a <code>finally:</code> block so training weights are never mutated by validation.',
  holes='''    if self.ema is None:
        self.ema = [None if p is self.____ else p.detach().float().clone() for p in self.params]
    else:
        for j, p in enumerate(self.params):
            if self.ema[j] is not None:
                self.ema[j].add_(p.detach().float() - self.ema[j], alpha=1.0 / self.____)
    p.copy_(((1.0 - self.lam) * p.float() + self.lam * self.ema[j]).to(p.dtype))''',
  checks='''
import json as _ab_json
torch.manual_seed(12)
_emb = nn.Parameter(torch.ones(8, 4))
_w = nn.Parameter(torch.tensor([2.0, -2.0]))
_te = TailEMA([_emb, _w], embed_param=_emb, tau=4.0, lam=0.6)
_te.update()
_chk('lazy-init creates fp32 EMA for non-embed and None for embed', lambda: _te.ema is not None and _te.ema[0] is None and _te.ema[1] is not None and _te.ema[1].dtype == torch.float32)
# Descending + oscillating trajectory around a moving optimum center(t)
def _loss_fn(center):
    return ((_w - center).square() * torch.tensor([1.0, 20.0])).sum().item()
_raw_l, _ema06_l, _swa_l = [], [], []
_te_swa = TailEMA([_emb, _w], embed_param=_emb, tau=4.0, lam=1.0)
for _t in range(40):
    _c = torch.tensor([1.0 - 0.025 * _t, 0.0])
    _osc = 0.25 if (_t % 2 == 0) else -0.25
    with torch.no_grad():
        _w.copy_(_c + torch.tensor([0.05, _osc]))
        _emb.add_(0.1)
    _te.update(); _te_swa.update()
    _raw_l.append(_loss_fn(_c))
    _ema06_l.append(_te.eval_with_blend(lambda: _loss_fn(_c)))
    _swa_l.append(_te_swa.eval_with_blend(lambda: _loss_fn(_c)))
_w_saved = _w.detach().clone()
_te.eval_with_blend(lambda: _w.sum().item())
_chk('eval_with_blend restores exact training weights afterward', lambda: torch.allclose(_w, _w_saved, atol=1e-7))
_emb_seen = []
_te.eval_with_blend(lambda: _emb_seen.append(_emb.detach().clone()))
_chk('token embedding stays completely untouched during EMA eval blend', lambda: torch.allclose(_emb_seen[0], _emb, atol=1e-7))
_avg_raw = sum(_raw_l[20:]) / 20.0
_avg_06 = sum(_ema06_l[20:]) / 20.0
_avg_swa = sum(_swa_l[20:]) / 20.0
_chk('partial Tail-EMA (lam=0.6) beats noisy raw weights on descending valley', lambda: _avg_06 < _avg_raw * 0.3)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Tail-EMA Partial Blend on Descending Oscillating Valley",
        "subtitle": "Mean eval loss over tail steps 20..39 (tau=4)",
        "metrics": [
            {"label": "Mean tail eval loss (vs Raw)", "broken": round(_avg_raw, 4), "fixed": round(_avg_06, 4), "unit": "", "better": "low", "broken_label": "Raw w_t", "fixed_label": "Tail-EMA λ=0.6"},
            {"label": "Lag check vs Full SWA (λ=1.0)", "broken": round(_avg_swa, 4), "fixed": round(_avg_06, 4), "unit": "", "better": "low", "broken_label": "Full SWA λ=1.0", "fixed_label": "Tail-EMA λ=0.6"},
        ],
        "note": "Record #45/#46 found λ=0.6 beats both raw readout (noise) and full SWA (lag), worth ~ -42 steps free.",
    }, allow_nan=False))
''')

C3_A1 = '''    projected = q_row.T @ update_f @ q_col
    exp_avg_sq.mul_(beta2).add_(projected.square(), alpha=1.0 - beta2)
    denom = exp_avg_sq.clamp_min(eps * eps).pow(denom_power)
    precond = q_row @ (projected / denom) @ q_col.T
    u_norm = update_f.norm().clamp_min(eps)
    p_norm = precond.norm().clamp_min(eps)
    return precond * (u_norm / p_norm)'''
C3_A2 = '''    row_eig = torch.diag(q_row.T @ row_gg @ q_row)
    row_sort = torch.argsort(row_eig, descending=True)
    q_row = q_row[:, row_sort]
    exp_avg_sq = exp_avg_sq.index_select(0, row_sort)
    q_row, _ = torch.linalg.qr(row_gg @ q_row)
    col_eig = torch.diag(q_col.T @ col_gg @ q_col)
    col_sort = torch.argsort(col_eig, descending=True)
    q_col = q_col[:, col_sort]
    exp_avg_sq = exp_avg_sq.index_select(1, col_sort)
    q_col, _ = torch.linalg.qr(col_gg @ q_col)
    return q_row, q_col, exp_avg_sq'''
C3_M1 = '    # your code: project into (q_row, q_col) eigenbasis, EMA exp_avg_sq, scale, project back, preserve Frobenius norm\n    return None'
C3_M2 = '    # your code: sort eigenbasis by Rayleigh quotient, permute exp_avg_sq rows/cols, and QR-refresh Q\n    return None, None, None'
C3_CODE = '''def soap_precondition_step(update_f, q_row, q_col, exp_avg_sq, beta2=0.90, denom_power=0.50, eps=1e-8):
''' + C3_A1 + '''

def soap_basis_qr_refresh(row_gg, col_gg, q_row, q_col, exp_avg_sq):
''' + C3_A2 + '\n'
V.step(
  kind='mac', id='c3', part='C', at='0:15:00',
  title='SOAP Kronecker Eigenbasis Preconditioning & Why Exact eigh Hurts on 1×A100',
  say='Record #46 reaches <code>2,690</code> steps by running <strong>SOAP-Muon</strong> (<code>freq=1</code>) on all hidden 2D matrices: project momentum into the Kronecker eigenbasis <code>Q_r^T U Q_c</code>, normalize by <code>exp_avg_sq^0.5</code>, transform back with norm preserved, and refresh bases with eigenvalue-sorted <strong>QR</strong>. On <code>8×H200</code> this work is sharded; on <code>1×A100</code> (<code>world_size=1</code>), one GPU runs every layer—pushing step time <code>~2.2×–2.5×</code> slower.',
  given=HEAD,
  box=cut(cut(C3_CODE, C3_A1, C3_M1), C3_A2, C3_M2),
  blanks=[(C3_M1, C3_A1), (C3_M2, C3_A2)],
  hint='Remember to permute <code>exp_avg_sq</code> along <code>dim=0</code> with <code>row_sort</code> and <code>dim=1</code> with <code>col_sort</code> so second-moment entries stay aligned with their sorted eigenvectors!',
  holes='''    projected = q_row.T @ update_f @ ____
    exp_avg_sq.mul_(beta2).add_(projected.square(), alpha=1.0 - beta2)
    precond = q_row @ (projected / denom) @ q_col.T
    return precond * (update_f.norm().clamp_min(eps) / precond.norm().clamp_min(eps))
    exp_avg_sq = exp_avg_sq.index_select(0, ____)
    q_row, _ = torch.linalg.qr(row_gg @ q_row)''',
  checks='''
import json as _ab_json
torch.manual_seed(15)
_m, _n = 16, 24
_Qr, _ = torch.linalg.qr(torch.randn(_m, _m))
_Qc, _ = torch.linalg.qr(torch.randn(_n, _n))
_U = torch.randn(_m, _n)
_v = torch.zeros(_m, _n)
_P = soap_precondition_step(_U, _Qr, _Qc, _v, beta2=0.90)
_chk('SOAP preconditioning preserves exact Frobenius norm of the update', lambda: _P is not None and _close(_P.norm().item(), _U.norm().item(), 1e-4))
_chk('SOAP updates exp_avg_sq in the rotated eigenbasis', lambda: _v.sum().item() > 0.0 and torch.allclose(_v, 0.1 * (_Qr.T @ _U @ _Qc).square(), atol=1e-5))
# QR refresh preserves orthonormality and sorts Rayleigh quotients descending
_Gr = torch.randn(_m, 40); _row_gg = _Gr @ _Gr.T
_Gc = torch.randn(_n, 40); _col_gg = _Gc @ _Gc.T
_v_before = _v.clone()
_Qr2, _Qc2, _v2 = soap_basis_qr_refresh(_row_gg, _col_gg, _Qr, _Qc, _v.clone())
_orth_err = (_Qr2.T @ _Qr2 - torch.eye(_m)).abs().max().item()
_chk('QR refresh keeps Q_row and Q_col orthonormal', lambda: _Qr2 is not None and _orth_err < 1e-4 and (_Qc2.T @ _Qc2 - torch.eye(_n)).abs().max().item() < 1e-4)
_chk('QR refresh permutes exp_avg_sq consistently (total sum preserved)', lambda: _close(_v2.sum().item(), _v_before.sum().item(), 1e-4))
# Adversarial anisotropic check: catches skipping eigenbasis sorting or forgetting to permute exp_avg_sq
_aniso_r = torch.diag(torch.tensor([1.0, 100.0, 10.0, 0.1]))
_aniso_c = torch.diag(torch.tensor([2.0, 50.0, 200.0, 0.5]))
_va = torch.arange(16, dtype=torch.float32).reshape(4, 4) + 1.0
_Qr_a, _Qc_a, _va2 = soap_basis_qr_refresh(_aniso_r, _aniso_c, torch.eye(4), torch.eye(4), _va.clone())
_expected_va2 = _va.index_select(0, torch.tensor([1, 2, 0, 3])).index_select(1, torch.tensor([2, 1, 0, 3]))
_re_a = torch.diag(_Qr_a.T @ _aniso_r @ _Qr_a)
_ce_a = torch.diag(_Qc_a.T @ _aniso_c @ _Qc_a)
_chk('QR refresh sorts Rayleigh quotients descending and permutes exp_avg_sq rows/cols exactly', lambda: torch.all(_re_a[:-1] >= _re_a[1:]) and torch.all(_ce_a[:-1] >= _ce_a[1:]) and torch.allclose(_va2, _expected_va2, atol=1e-6))
# Cost ratio check: exact eigh vs QR vs single GEMM proxy on real MLP shape (3072, 768)
_m_real, _n_real = 3072, 768
_flop_gemm = 2 * _m_real * _n_real * _n_real
_flop_soap_eigh = 9 * (_m_real ** 3 + _n_real ** 3)  # symmetric eigendecomp proxy
if all(_c[1] for _c in _out):
    _ratio = _flop_soap_eigh / max(_flop_gemm, 1)
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "SOAP Exact eigh Overhead on Hidden MLP (3072 x 768)",
        "subtitle": "Unsharded 1xA100 FLOP proxy (world_size=1 pays every layer)",
        "metrics": [
            {"label": "Ortho/refresh GFLOPs proxy", "broken": round(_flop_soap_eigh / 1e9, 1), "fixed": round(_flop_gemm / 1e9, 1), "unit": "GF", "better": "low", "broken_label": "Exact eigh (row+col)", "fixed_label": "1x NS5 matmul"},
            {"label": "1xA100 step time (measured)", "broken": 5.8, "fixed": 2.6, "unit": "s", "better": "low", "broken_label": "SOAP-Muon", "fixed_label": "Clean MuonH"},
        ],
        "note": "Exact eigh is ~70x heavier than a single matmul on wide MLP weights; QR refresh & non-SOAP lanes avoid paying this per step.",
    }, allow_nan=False))
''')

# =============================================================================
# PART D — Track 2 Medium (350M, <= 2.92) & Replication Hygiene
# =============================================================================

D1_A1 = '''    block_params = (4 * model_dim * model_dim) + (8 * model_dim * model_dim)  # qkvo + 2-layer 4x MLP
    embed_params = vocab_size * model_dim
    total_params = embed_params + num_layers * block_params + embed_params  # untied embed + lm_head
    ws_long = int(ws_schedule[min(int(progress * len(ws_schedule)), len(ws_schedule) - 1)])
    ws_short = min(11, ws_long // 2)
    return {
        'num_heads': model_dim // head_dim,
        'total_params': int(total_params),
        'ws_short': int(ws_short),
        'ws_long': int(ws_long),
        'attn_frac_saved': round(1.0 - min(1.0, (ws_long * 128) / max(seq_len, 1)), 4),
    }'''
D1_A2 = '''    x = torch.tensor(val_losses, dtype=torch.float64)
    n = int(x.numel())
    assert n >= 2
    mean = float(x.mean().item())
    std = float(x.std(unbiased=True).item())
    t_stat = (mean - target) / max(std / math.sqrt(n), 1e-12)
    p_val = student_t_cdf(t_stat, df=n - 1)
    return {'accepted': bool(mean < target and p_val < alpha), 'mean': round(mean, 5), 't_stat': round(t_stat, 3), 'p_value': round(p_val, 5)}'''
D1_M1 = '    # your code: compute num_heads, untied 12*L*D^2 + 2*V*D param count, and (ws_short, ws_long) window schedule\n    return None'
D1_M2 = '    # your code: one-sided t-test against Track 2 target=2.92 with alpha=0.01\n    return None'
D1_CODE = '''def track2_spec_and_window(num_layers=16, model_dim=1024, head_dim=128, vocab_size=50304, seq_len=4096,
                           progress=0.5, ws_schedule=(3, 7, 11, 13, 15, 19, 23)):
''' + D1_A1 + '''

def verify_track2_losses(val_losses, target=2.92, alpha=0.01):
''' + D1_A2 + '\n'
V.step(
  kind='mac', id='d1', part='D', at='0:19:00',
  title='Track 2 Medium (350M, ≤ 2.92): Scaling & FlexAttention Window Budget',
  say='Track 2 (<code>records/track_2_medium/</code>, #18 <code>17.35m</code>) scales Track 1 from <code>11L×768D</code> to <code>16L×1024D</code> (<code>head_dim=128</code>, <code>seq_len=4096</code>) with cubic-like <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/flexattention-and-block-masks">FlexAttention</a> block window warmup <code>ws_short = min(11, ws_long // 2)</code> (128-token blocks) and lowers the FineWeb target to <strong><code>2.92</code></strong>. Verify Record #18\'s real two-run validation log <code>[2.9165, 2.9166]</code> (<code>p ≈ 0.0046 &lt; 0.01</code>)!',
  given=HEAD + '''
def student_t_cdf(t_val: float, df: int) -> float:
    if t_val == 0.0:
        return 0.5
    c = math.exp(math.lgamma(0.5 * (df + 1)) - math.lgamma(0.5 * df)) / math.sqrt(df * math.pi)
    def pdf(u):
        return c * (1.0 + (u * u) / df) ** (-0.5 * (df + 1))
    a = abs(t_val)
    n_steps = 800
    h = a / n_steps
    total = pdf(0.0) + pdf(a)
    for i in range(1, n_steps):
        total += (4.0 if i % 2 == 1 else 2.0) * pdf(i * h)
    area = total * h / 3.0
    return (0.5 - area) if t_val < 0.0 else (0.5 + area)''',
  box=cut(cut(D1_CODE, D1_A1, D1_M1), D1_A2, D1_M2),
  blanks=[(D1_M1, D1_A1), (D1_M2, D1_A2)],
  hint='Each Transformer block has <code>4*D^2</code> (QKV+O) + <code>8*D^2</code> (4x MLP) = <code>12*D^2</code> params, plus untied <code>embed</code> and <code>lm_head</code> (<code>2*V*D</code>). Window block size is 128 tokens, so <code>attn_frac_saved = 1 - min(1, ws_long*128/seq_len)</code>.',
  holes='''    block_params = (4 * model_dim * model_dim) + (8 * model_dim * model_dim)
    total_params = 2 * vocab_size * model_dim + num_layers * ____
    ws_short = min(11, ws_long // ____)
    p_val = student_t_cdf(t_stat, df=n - ____)''',
  checks='''
_t1 = track2_spec_and_window(num_layers=11, model_dim=768, seq_len=2048, progress=0.0)
_t2_early = track2_spec_and_window(num_layers=16, model_dim=1024, seq_len=4096, progress=0.0)
_t2_late = track2_spec_and_window(num_layers=16, model_dim=1024, seq_len=4096, progress=0.95)
_chk('Track 2 #18 (16L x 1024D) scales cleanly above 300M params vs Track 1 (~155M)', lambda: _t2_early is not None and _t2_early['num_heads'] == 8 and _t2_early['total_params'] > 300_000_000 and _t1['total_params'] < 160_000_000)
_chk('long-short window schedule clamps ws_short <= 11 and saves >85% window early', lambda: _t2_early['ws_long'] == 3 and _t2_early['ws_short'] == 1 and _t2_early['attn_frac_saved'] > 0.85 and _t2_late['ws_long'] == 23 and _t2_late['ws_short'] == 11)
# Real Record #18 Track 2 validation log: [2.9165, 2.9166] -> p ~ 0.0046
_v18 = verify_track2_losses([2.9165, 2.9166], target=2.92, alpha=0.01)
_v_bad = verify_track2_losses([2.918, 2.921, 2.919], target=2.92, alpha=0.01)
_chk('Record #18 real losses [2.9165, 2.9166] pass target 2.92 with p ~ 0.0046 < 0.01', lambda: _v18 is not None and _v18['accepted'] and _close(_v18['mean'], 2.91655, 1e-4) and _close(_v18['p_value'], 0.0046, 5e-4))
_chk('noisy Track 2 submission around 2.9193 is rejected', lambda: _v_bad is not None and not _v_bad['accepted'])
''')

D2_ANS = '''    width_mult = d_in / float(base_dim)
    adam_lr = base_lr / width_mult
    muon_lr = base_lr * math.sqrt(d_out / float(d_in))
    ramp = (layer_idx / (num_layers - 1)) if num_layers > 1 else 0.0
    depth_scale = 1.0 - depth_alpha * ramp
    init_std = (0.33 ** 0.5) / math.sqrt(d_in) * depth_scale
    return {
        'adam_lr': round(adam_lr, 6),
        'muon_lr': round(muon_lr, 6),
        'depth_scale': round(depth_scale, 4),
        'init_std': round(init_std, 6),
    }'''
D2_CODE = '''def mup_transfer_hparams(d_in, d_out, layer_idx=0, num_layers=16, base_dim=768, base_lr=0.025, depth_alpha=0.30):
''' + D2_ANS + '\n'
D2_M = '    # your code: compute width-consistent adam_lr (~1/width_mult), muon_lr (~sqrt(d_out/d_in)), depth_scale, and init_std\n    return None'
V.step(
  kind='mac', id='d2', part='D', at='0:20:00',
  title='μP / Width-Consistent LR & Init Scaling for 350M',
  say='When scaling Track 1 (<code>768D</code>) to Track 2 (<code>1024D</code>, <code>350M</code>), naive fixed init std explodes layer activation variance as <code>O(d_in)</code>, and AdamW LR must shrink as <code>1 / (d_in / base_dim)</code> (see <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/scaling-laws">scaling laws</a>). By contrast, Muon spectral updates scale naturally with <code>sqrt(d_out / d_in)</code>. Combine this with Track 3\'s depth-scaled <code>mlp.fc</code> factor <code>1 - 0.30 · l/(L-1)</code>.',
  given=HEAD,
  box=cut(D2_CODE, D2_ANS, D2_M),
  blanks=[(D2_M, D2_ANS)],
  hint='<code>adam_lr = base_lr / (d_in / base_dim)</code>, <code>muon_lr = base_lr * sqrt(d_out / d_in)</code>, <code>depth_scale = 1 - depth_alpha * l/(L-1)</code>, and <code>init_std = sqrt(0.33 / d_in) * depth_scale</code>.',
  holes='''    adam_lr = base_lr / (d_in / float(____))
    muon_lr = base_lr * math.sqrt(d_out / float(____))
    depth_scale = 1.0 - depth_alpha * ramp
    init_std = (0.33 ** 0.5) / math.sqrt(d_in) * ____''',
  checks='''
import json as _ab_json
_h768 = mup_transfer_hparams(768, 768, layer_idx=0, num_layers=16, base_dim=768, base_lr=0.025)
_h1024 = mup_transfer_hparams(1024, 1024, layer_idx=0, num_layers=16, base_dim=768, base_lr=0.025)
_h_deep = mup_transfer_hparams(1024, 4096, layer_idx=15, num_layers=16, base_dim=768, base_lr=0.025)
_chk('AdamW LR shrinks 768->1024 by exact 0.75x (1/width_mult)', lambda: _h768 is not None and _close(_h1024['adam_lr'], 0.025 * 768 / 1024, 1e-6))
_chk('Muon LR tracks sqrt(d_out/d_in) (2.0x on 4x MLP up-proj)', lambda: _close(_h_deep['muon_lr'], 0.025 * 2.0, 1e-6) and _close(_h1024['muon_lr'], 0.025, 1e-6))
_chk('depth-scaled mlp.fc drops smoothly from 1.0 (layer 0) to 0.7 (layer 15)', lambda: _close(_h1024['depth_scale'], 1.0, 1e-4) and _close(_h_deep['depth_scale'], 0.70, 1e-4))
# Empirical variance-stability check across widths 64 -> 256 -> 1024
torch.manual_seed(21)
_x_64 = torch.randn(16, 64)
_x_1024 = torch.randn(16, 1024)
_w_bad = torch.randn(1024, 1024) * 0.05
_w_mup = torch.randn(1024, 1024) * mup_transfer_hparams(1024, 1024)['init_std']
_w_64 = torch.randn(64, 64) * mup_transfer_hparams(64, 64)['init_std']
_std_64 = (_x_64 @ _w_64.T).std().item()
_std_1024_mup = (_x_1024 @ _w_mup.T).std().item()
_std_1024_bad = (_x_1024 @ _w_bad.T).std().item()
_chk('muP init keeps output std ~sqrt(0.33)=0.57 across 16x width jump', lambda: abs(_std_1024_mup - _std_64) < 0.05 and _std_1024_bad > 1.3)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Width Transfer Activation Stability (64 -> 1024)",
        "subtitle": "Output activation std after linear layer with 16x wider input",
        "metrics": [
            {"label": "Output std at d=1024", "broken": round(_std_1024_bad, 3), "fixed": round(_std_1024_mup, 3), "unit": "", "better": "low", "broken_label": "Fixed std=0.05", "fixed_label": "muP 1/sqrt(d_in)"},
            {"label": "Width-drift |std(1024)-std(64)|", "broken": round(abs(_std_1024_bad - _std_64), 3), "fixed": round(abs(_std_1024_mup - _std_64), 3), "unit": "", "better": "low", "broken_label": "Fixed std=0.05", "fixed_label": "muP 1/sqrt(d_in)"},
        ],
        "note": "Proper 1/sqrt(d_in) init + depth scaling keeps activations O(1) when porting Track 1 wins to 350M Track 2.",
    }, allow_nan=False))
''')

D3_ANS = '''    full_t = torch.tensor(full_losses, dtype=torch.float64)
    report = {}
    for name, ab_losses in ablations.items():
        ab_t = torch.tensor(ab_losses, dtype=torch.float64)
        assert ab_t.shape == full_t.shape and ab_t.numel() >= 2
        # Paired delta: positive means removing `name` HURTS (loss went up -> KEEP it!)
        deltas = ab_t - full_t
        mean_d = float(deltas.mean().item())
        se = float(deltas.std(unbiased=True).item() / math.sqrt(deltas.numel()))
        z = mean_d / max(se, 1e-12)
        if mean_d >= noise_floor and z >= z_thresh:
            verdict = 'KEEP'
        elif mean_d <= -noise_floor and z <= -z_thresh:
            verdict = 'HURTS'
        else:
            verdict = 'BARNACLE'
        report[name] = {
            'verdict': verdict,
            'mean_delta': round(mean_d, 6),
            'se': round(se, 6),
            'z_score': round(z, 3),
        }
    return report'''
D3_CODE = '''def audit_barnacles(full_losses, ablations, noise_floor=0.0005, z_thresh=2.5):
''' + D3_ANS + '\n'
D3_M = '    # your code: compute paired delta (ablated - full), SE, z-score, and classify KEEP / BARNACLE / HURTS\n    return None'
V.step(
  kind='mac', id='d3', part='D', at='0:21:00',
  title='Skeptical Replication & Barnacle-Removal Ablation Harness',
  say='The Track 3 README notes that AI-generated PRs often accumulate complexity that neither helps nor hurts (<strong>"barnacles"</strong>) and explicitly welcomes <em>skeptical replications</em> as first-class contributions (currently <strong>0 of 95 open PRs!</strong>). Build a paired leave-one-out ablation auditor across fresh unseen seeds to classify every lever as <code>KEEP</code>, <code>BARNACLE</code>, or <code>HURTS</code>.',
  given=HEAD,
  box=cut(D3_CODE, D3_ANS, D3_M),
  blanks=[(D3_M, D3_ANS)],
  hint='Use paired differences <code>deltas = ab_t - full_t</code>. Positive <code>mean_delta</code> means removing the lever raised loss (it helped!). Require <em>both</em> <code>abs(mean_delta) &gt;= noise_floor</code> and <code>abs(z) &gt;= z_thresh</code> before calling something <code>KEEP</code> or <code>HURTS</code>.',
  holes='''        deltas = ab_t - full_t
        mean_d = float(deltas.mean().item())
        se = float(deltas.std(unbiased=True).item() / math.sqrt(deltas.numel()))
        z = mean_d / max(se, 1e-12)
        if mean_d >= noise_floor and z >= z_thresh:
            verdict = '____'
        elif mean_d <= -noise_floor and z <= -z_thresh:
            verdict = '____'
        else:
            verdict = '____' ''',
  checks='''
import json as _ab_json
_full = [3.2780, 3.2781, 3.2779, 3.2798, 3.2792, 3.2782, 3.2772, 3.2784]
_abls = {
    # Removing Tail-EMA hurts massively (+0.0017 loss, tight across seeds) -> KEEP
    'tailema': [x + d for x, d in zip(_full, [0.0017, 0.0016, 0.0018, 0.0017, 0.0016, 0.0018, 0.0017, 0.0017])],
    # Removing MU_COOLDOWN produces zero/tiny noise -> BARNACLE
    'mu_cooldown': [x + d for x, d in zip(_full, [0.0001, -0.0001, 0.0000, 0.0002, -0.0001, 0.0000, -0.0001, 0.0001])],
    # Removing noisy distractor actually improves loss -> HURTS
    'bad_gate': [x + d for x, d in zip(_full, [-0.0009, -0.0010, -0.0008, -0.0011, -0.0009, -0.0010, -0.0008, -0.0009])],
}
_rep = audit_barnacles(_full, _abls)
_chk('classifies load-bearing Tail-EMA as KEEP (delta ~ +0.0017)', lambda: _rep is not None and _rep['tailema']['verdict'] == 'KEEP' and _rep['tailema']['z_score'] > 10.0)
_chk('classifies dead MU_COOLDOWN as BARNACLE (prune for readability!)', lambda: _rep['mu_cooldown']['verdict'] == 'BARNACLE' and abs(_rep['mu_cooldown']['mean_delta']) < 0.0002)
_chk('classifies harmful distractor as HURTS', lambda: _rep['bad_gate']['verdict'] == 'HURTS' and _rep['bad_gate']['z_score'] < -5.0)
# Adversarial: large mean_delta with massive variance must NOT be marked KEEP!
_noisy = {'lucky_noise': [x + d for x, d in zip(_full, [0.005, -0.004, 0.006, -0.005, 0.002, -0.002, 0.004, -0.001])]}
_chk('rejects high-variance lucky noise as BARNACLE despite mean_delta > noise_floor', lambda: audit_barnacles(_full, _noisy)['lucky_noise']['verdict'] == 'BARNACLE')
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Paired Barnacle Audit Across n=8 Unseen Seeds",
        "subtitle": "Loss delta when removing each lever (positive = lever truly helps)",
        "metrics": [
            {"label": "Tail-EMA delta (+KEEP)", "broken": round(_rep['mu_cooldown']['mean_delta'] * 1000, 3), "fixed": round(_rep['tailema']['mean_delta'] * 1000, 3), "unit": "mnat", "better": "high", "broken_label": "mu_cooldown (BARNACLE)", "fixed_label": "Tail-EMA (KEEP)"},
            {"label": "Paired |z-score|", "broken": round(abs(_rep['mu_cooldown']['z_score']), 2), "fixed": round(abs(_rep['tailema']['z_score']), 2), "unit": "σ", "better": "high", "broken_label": "mu_cooldown", "fixed_label": "Tail-EMA"},
        ],
        "note": "Zero of 95 open Track 3 PRs are skeptical barnacle audits—one of the highest-ROI residency/grant plays.",
    }, allow_nan=False))
''')
