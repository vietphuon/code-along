"""Video 11: NanoChat 2 — LLM Psychology, Tools & Verifiable RL.

13 self-contained, deterministic, CPU-runnable steps (3 here, 10 mac) across 3 Parts (A-C):
- Part A: LLM Psychology: Hallucination, Tools & Tokens-to-Think (a1..a5)
- Part B: Reinforcement Learning: Verifiable Rewards, GRPO & RLHF (b1..b5) [live: v11_grpo_rl]
- Part C: Real NanoChat RL Mechanics & Test-Time Scaling (c1..c3)

Grounded directly in:
- karpathy/nanochat HEAD 92d63d4 (tasks/gsm8k.py, nanochat/engine.py use_calculator,
  scripts/chat_rl.py DAPO token-level REINFORCE, Discussion #558 stop-token bug).
- Andrej Karpathy, "Deep Dive into LLMs like ChatGPT" (Feb 5, 2025, 7xTGNNLPyMI, 3:31:23).
  Verified Karpathy timestamps appear on conceptual steps; nanochat-only code steps use at=''.
"""
from ca_lib import Video, cut

V = Video(
    n=11,
    vid='7xTGNNLPyMI',
    title='NanoChat 2: Psychology, Tools & Verifiable RL',
    folder='11-nanochat-rl',
    track='curriculum',
)
V.part('A', 'LLM Psychology: Hallucination, Tools & Tokens-to-Think', 'part_a_psychology_tools.py', '1:20:32')
V.part('B', 'Reinforcement Learning: Verifiable Rewards, GRPO & RLHF', 'part_b_rl_grpo_rlhf.py', '2:07:28', visual={'live': 'v11_grpo_rl'})
V.part('C', 'NanoChat RL Rollout Mechanics & Test-Time Scaling', 'part_c_rl_mechanics.py', '')

HEAD = '''import math
import torch
import torch.nn as nn
import torch.nn.functional as F
'''

CALC_HELPER = '''def _safe_eval(expr):
    try:
        return eval(expr, {"__builtins__": {}}, {})
    except Exception:
        return None

def use_calculator(expr):
    expr = expr.replace(",", "")
    if all(x in "0123456789*+-/.() " for x in expr):
        if "**" in expr:
            return None
        return _safe_eval(expr)
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'\\"()._ "
    if not all(x in allowed for x in expr):
        return None
    bad = ['__', 'import', 'exec', 'eval', 'compile', 'open', 'file',
           'input', 'raw_input', 'globals', 'locals', 'vars', 'dir',
           'getattr', 'setattr', 'delattr', 'hasattr']
    low = expr.lower()
    if any(p in low for p in bad):
        return None
    if '.count(' not in expr:
        return None
    return _safe_eval(expr)
'''

# =============================================================================
# PART A — LLM Psychology: Hallucination, Tools & Tokens-to-Think (a1..a5)
# =============================================================================

A1_ANS = '''    probs = F.softmax(logits, dim=-1)
    max_p, pred = probs.max(dim=-1)
    ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
    is_correct = (pred == targets).float()
    wrong_mask = pred != targets
    overconf_wrong = ((max_p >= conf_thresh) & wrong_mask).float().mean().item()
    ece = 0.0
    for b in range(5):
        lo, hi = b * 0.2, (b + 1) * 0.2
        in_bin = (max_p > lo) & (max_p <= hi) if b > 0 else (max_p >= lo) & (max_p <= hi)
        if in_bin.any():
            ece += in_bin.float().mean().item() * abs(is_correct[in_bin].mean().item() - max_p[in_bin].mean().item())
    return {
        'acc': is_correct.mean().item(),
        'mean_conf': max_p.mean().item(),
        'mean_entropy': ent.mean().item(),
        'overconf_wrong_rate': overconf_wrong,
        'ece': ece,
    }'''
A1_M = '    # your code: compute acc, mean_conf, mean_entropy, overconf_wrong_rate, and 5-bin ECE\n    return None'
A1_CODE = '''def calibration_report(logits, targets, conf_thresh=0.7):
''' + A1_ANS + '\n'
V.step(
  kind='mac', id='a1', part='A', at='1:20:32',
  title='Hallucination & knowledge-boundary calibration',
  say='Why do LLMs <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/hallucination">hallucinate</a> (<code>1:20:32</code>)? Base models are trained to emit confident internet-style completions even when they don\'t know — and knowledge lives fuzzily in weights while exact facts need working memory (context). Measure overconfident wrong rate and 5-bin <strong>ECE</strong> (Expected Calibration Error) before vs after temperature/abstention calibration.',
  given=HEAD,
  box=cut(A1_CODE, A1_ANS, A1_M),
  blanks=[(A1_M, A1_ANS)],
  hint='Compute <code>probs = F.softmax(logits, dim=-1)</code>, <code>max_p, pred = probs.max(dim=-1)</code>, entropy <code>-(probs * log_probs).sum(-1)</code>, and sum <code>bin_frac * |bin_acc - bin_conf|</code> over 5 equal bins on <code>[0, 1]</code>.',
  holes='''    probs = F.softmax(logits, dim=-1)
    max_p, pred = probs.max(dim=-1)
    ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
    overconf_wrong = ((max_p >= conf_thresh) & (pred != targets)).float().mean().item()''',
  checks='''
import json as _ab_json
torch.manual_seed(42)
_logits_halluc = torch.tensor([
    [5.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0],
    [5.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0],
    [0.0, 0.0, 5.0, 0.0], [0.0, 0.0, 0.0, 5.0],
])
_targets = torch.tensor([0, 1, 2, 3, 0, 1])
_r_bad = calibration_report(_logits_halluc, _targets, conf_thresh=0.7)
_r_cal = calibration_report(_logits_halluc / 3.5, _targets, conf_thresh=0.7)
_p_bad = F.softmax(_logits_halluc, dim=-1).max(-1).values.mean().item()
_p_cal = F.softmax(_logits_halluc / 3.5, dim=-1).max(-1).values.mean().item()
_ece_bad_ref = abs(2/6 - _p_bad)
_ece_cal_ref = abs(2/6 - _p_cal)
_lg_mix = torch.tensor([[0.1, 0.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0]])
_r_mix = calibration_report(_lg_mix, torch.tensor([0, 1]), conf_thresh=0.7)
_pm = F.softmax(_lg_mix, dim=-1).max(-1).values
_ece_mix_ref = 0.5 * abs(1.0 - _pm[0].item()) + 0.5 * abs(0.0 - _pm[1].item())
_chk('overconfident hallucinator reports acc=2/6, overconf_wrong_rate=4/6, and exact unsigned ECE', lambda: _r_bad is not None and _close(_r_bad['acc'], 2/6, 1e-4) and _close(_r_bad['overconf_wrong_rate'], 4/6, 1e-4) and _close(_r_bad['ece'], _ece_bad_ref, 1e-4) and _r_bad['ece'] >= 0.0)
_chk('multi-bin ECE sums abs errors (underconf-correct + overconf-wrong do not cancel)', lambda: _r_mix is not None and _close(_r_mix['ece'], _ece_mix_ref, 1e-4) and _r_mix['ece'] > 0.8)
_chk('temperature calibration cuts unsigned ECE accurately and overconfident wrong rate to 0', lambda: _close(_r_cal['ece'], _ece_cal_ref, 1e-4) and _r_cal['ece'] >= 0.0 and _r_cal['ece'] < _r_bad['ece'] - 0.3 and _r_cal['overconf_wrong_rate'] == 0.0)
_chk('entropy is non-negative and strictly increases after softening logits', lambda: _r_bad['mean_entropy'] >= 0.0 and _r_cal['mean_entropy'] > _r_bad['mean_entropy'] + 0.5)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Overconfident Hallucinator vs Temperature-Calibrated Logits",
        "subtitle": "Unseen factual queries (2/6 correct, threshold=0.70)",
        "metrics": [
            {"label": "Overconfident wrong rate", "broken": round(_r_bad['overconf_wrong_rate']*100, 1), "fixed": round(_r_cal['overconf_wrong_rate']*100, 1), "unit": "%", "better": "low", "broken_label": "Sharp logits (T=1)", "fixed_label": "Calibrated (T=3.5)"},
            {"label": "Expected Calibration Error", "broken": round(_r_bad['ece'], 4), "fixed": round(_r_cal['ece'], 4), "unit": "ECE", "better": "low", "broken_label": "Sharp logits (T=1)", "fixed_label": "Calibrated (T=3.5)"},
        ],
        "note": "Accuracy is identical (33.3%), but calibration turns silent lies into recoverable uncertainty.",
    }, allow_nan=False))
''')

A2_ANS = '''def extract_answer(completion):
    match = GSM_RE.search(completion)
    if match:
        return match.group(1).strip().replace(",", "")
    return None

def parse_gsm8k_parts(answer):
    assistant_parts = []
    for part in re.split(r'(<<[^>]+>>)', answer):
        if part.startswith('<<') and part.endswith('>>'):
            inner = part[2:-2]
            if '=' in inner:
                expr, result = inner.rsplit('=', 1)
            else:
                expr, result = inner, ""
            assistant_parts.append({"type": "python", "text": expr})
            assistant_parts.append({"type": "python_output", "text": result})
        else:
            assistant_parts.append({"type": "text", "text": part})
    return assistant_parts'''
A2_M = '# your code: implement extract_answer (GSM_RE, strip commas) and parse_gsm8k_parts (<<expr=res>> -> python + python_output)\npass'
A2_CODE = '''import re
GSM_RE = re.compile(r"#### (\\-?[0-9\\.\\,]+)")

''' + A2_ANS + '\n'
V.step(
  kind='here', id='a2', part='A', at='1:33:38',
  title='GSM8K <<expr=result>> → tool-call parts parser',
  say='How does NanoChat teach <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/tool-use">tool use</a> during SFT? <code>tasks/gsm8k.py:L21-L84</code> splits OpenAI GSM8K calculator tags <code>&lt;&lt;12/60=0.2&gt;&gt;</code> into structured dicts: <code>{"type": "python", "text": expr}</code> (supervised, <code>mask=1</code>) followed immediately by <code>{"type": "python_output", "text": result}</code> (unsupervised, <code>mask=0</code>). And <code>extract_answer</code> parses the canonical number after <code>#### </code>.',
  box=cut(A2_CODE, A2_ANS, A2_M),
  blanks=[(A2_M, A2_ANS)],
  hint='Use <code>re.split(r"(<<[^>]+>>)", answer)</code>. Use <code>inner.rsplit("=", 1)</code> to split expression and result. Strip commas in <code>extract_answer</code> so <code>"#### 1,250"</code> becomes <code>"1250"</code>.',
  holes='''    for part in re.split(r'(<<[^>]+>>)', answer):
        if part.startswith('<<') and part.endswith('>>'):
            expr, result = inner.rsplit('=', 1)
            assistant_parts.append({"type": ____, "text": expr})
            assistant_parts.append({"type": ____, "text": result})''',
  checks='''
_ans = "Weng earns 12/60 = $<<12/60=0.2>>0.2 per min.\\nTotal = <<0.2*50=10>>10.\\n#### 10"
_parts = parse_gsm8k_parts(_ans)
_py = [p for p in _parts if p["type"] == "python"]
_outp = [p for p in _parts if p["type"] == "python_output"]
_chk('splits both <<expr=res>> tool calls into python + python_output parts', lambda: _py == [{"type": "python", "text": "12/60"}, {"type": "python", "text": "0.2*50"}] and _outp == [{"type": "python_output", "text": "0.2"}, {"type": "python_output", "text": "10"}])
_chk('extract_answer strips commas and handles negatives/decimals', lambda: extract_answer("step\\n#### 1,250.5") == "1250.5" and extract_answer("#### -42") == "-42" and extract_answer("no marker") is None)
_chk('preserves surrounding text parts including final #### answer', lambda: _parts[-1]["type"] == "text" and extract_answer(_parts[-1]["text"]) == "10")
''')

A3_ANS = '''    expr = expr.replace(",", "")
    if all(x in "0123456789*+-/.() " for x in expr):
        if "**" in expr:
            return None
        try:
            return eval(expr, {"__builtins__": {}}, {})
        except Exception:
            return None
    allowed_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'\\"()._ "
    if not all(x in allowed_chars for x in expr):
        return None
    dangerous = ['__', 'import', 'exec', 'eval', 'compile', 'open', 'file',
                 'input', 'raw_input', 'globals', 'locals', 'vars', 'dir',
                 'getattr', 'setattr', 'delattr', 'hasattr']
    expr_lower = expr.lower()
    if any(p in expr_lower for p in dangerous):
        return None
    if '.count(' not in expr:
        return None
    try:
        return eval(expr, {"__builtins__": {}}, {})
    except Exception:
        return None'''
A3_M = '    # your code: allow pure arithmetic (no **) OR safe .count() string calls; block dangerous builtins/dunders\n    return None'
A3_CODE = '''def use_calculator(expr):
''' + A3_ANS + '\n'
V.step(
  kind='here', id='a3', part='A', at='1:34:30',
  title='Safe calculator tool (use_calculator + adversarial guard)',
  say='<code>nanochat/engine.py:L46-L79</code> intercepts tool calls during decoding and evaluates them with <code>use_calculator(expr)</code> (wrapped in a 3s <code>SIGALRM</code> timeout on Unix). It allows two safe families: (1) pure math (banning <code>**</code> so the model can\'t DoS with <code>9**9**9</code>), and (2) string <code>.count()</code> calls (for spelling!) while blocking dunders and introspection keywords. See <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/code-reward-anti-cheat">code-reward-anti-cheat</a> &amp; <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/execution-sandbox">execution-sandbox</a>.',
  box=cut(A3_CODE, A3_ANS, A3_M),
  blanks=[(A3_M, A3_ANS)],
  hint='Strip commas first. For math allowlist <code>"0123456789*+-/.() "</code>, reject <code>"**"</code>. For string calls, check <code>allowed_chars</code>, reject any keyword in <code>dangerous</code> (case-insensitive!), require <code>".count("</code>, and call <code>eval(expr, {"__builtins__": {}}, {})</code>.',
  holes='''    if all(x in "0123456789*+-/.() " for x in expr):
        if ____ in expr:
            return None
        return eval(expr, {"__builtins__": {}}, {})
    ...
    if any(p in expr.lower() for p in dangerous):
        return None
    if ____ not in expr:
        return None''',
  checks='''
_chk('evaluates comma-formatted arithmetic: "1,200 * 0.25 + 50" -> 350.0', lambda: use_calculator("1,200 * 0.25 + 50") == 350.0)
_chk('blocks exponential DoS "9**9**9" (while allowing 2+2=4)', lambda: use_calculator("2+2") == 4 and use_calculator("9**9**9") is None)
_chk("allows safe .count() spelling query: 'strawberry'.count('r') -> 3", lambda: use_calculator("'strawberry'.count('r')") == 3)
_chk('blocks sandbox escapes (__import__, eval, getattr, open, non-.count methods)', lambda: use_calculator("2+2") == 4 and all(use_calculator(bad) is None for bad in [
    "__import__('os').system('ls')",
    "eval('1+1')",
    "getattr('a', '__class__')",
    "open('/etc/passwd')",
    "'abc'.upper()",
    "'strawberry'.count('r'); 1",
    "().__class__.__base__",
]))
''')

A4_ANS = '''def train_direct_vs_cot(mode, steps=180, lr=0.04):
    torch.manual_seed(0)
    X = torch.tensor([[(i >> b) & 1 for b in range(8)] for i in range(256)], dtype=torch.float32)
    y_final = (X.sum(dim=1) % 2).long()
    if mode == 'direct':
        net = nn.Sequential(nn.Linear(8, 4), nn.Tanh(), nn.Linear(4, 2))
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        for _ in range(steps):
            loss = F.cross_entropy(net(X), y_final)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            return (net(X).argmax(-1) == y_final).float().mean().item()
    elif mode == 'cot':
        pair_step = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 2))
        opt = torch.optim.Adam(pair_step.parameters(), lr=lr)
        pairs = X.view(-1, 4, 2).reshape(-1, 2)
        py = (pairs.sum(dim=1) % 2).long()
        for _ in range(steps):
            loss = F.cross_entropy(pair_step(pairs), py)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            cur = X
            while cur.size(1) > 1:
                p = cur.view(-1, 2)
                pred = pair_step(p).argmax(-1).float()
                cur = pred.view(X.size(0), -1)
            return (cur.squeeze(-1).long() == y_final).float().mean().item()
    raise ValueError(mode)'''
A4_M = '    # your code: compare direct single-pass parity vs chained 2-bit CoT scratchpad with same 4-unit bottleneck\n    return None'
A4_CODE = A4_ANS + '\n'
V.step(
  kind='mac', id='a4', part='A', at='1:46:56',
  title='Models need tokens to think (8-bit parity: direct vs CoT)',
  say='At <code>1:46:56</code>, Karpathy states a foundational rule: <strong>"Models need tokens to think."</strong> A Transformer does a fixed amount of compute per token. Asking for an 8-bit parity / multi-step arithmetic answer in <em>one</em> token forces a tiny circuit to solve the whole problem at once; letting the model emit intermediate scratchpad tokens (<a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/thinking-models">thinking-models</a>) reduces it to trivial 2-input steps chained together!',
  given=HEAD,
  box=cut(A4_CODE, A4_ANS, A4_M),
  blanks=[(A4_M, A4_ANS)],
  hint='Both modes use the same 4-unit hidden bottleneck. <code>direct</code> tries to map all 8 bits to <code>sum(bits) % 2</code> in one shot; <code>cot</code> trains on 2-bit XOR pairs and recursively reduces <code>8 → 4 → 2 → 1</code>.',
  holes='''        with torch.no_grad():
            cur = X
            while cur.size(1) > 1:
                p = cur.view(-1, 2)
                pred = pair_step(p).argmax(-1).float()
                cur = pred.view(X.size(0), -1)
            return (cur.squeeze(-1).long() == y_final).float().mean().item()''',
  checks='''
import json as _ab_json
_acc_dir = train_direct_vs_cot('direct', steps=180)
_acc_cot = train_direct_vs_cot('cot', steps=180)
_acc_cot_0 = train_direct_vs_cot('cot', steps=0)
_chk('direct 1-token bottleneck struggles on 8-bit parity (< 0.72)', lambda: _acc_dir is not None and _acc_dir < 0.72)
_chk('CoT scratchpad starts untrained (< 0.70 at steps=0) and solves 8-bit parity (>= 0.99 after training)', lambda: _acc_cot_0 is not None and _acc_cot_0 < 0.70 and _acc_cot is not None and _acc_cot >= 0.99)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "8-bit Parity with Fixed 4-Unit Compute per Token",
        "subtitle": "Same hidden width: 1-token direct answer vs chained CoT scratchpad tokens",
        "metrics": [
            {"label": "Exact accuracy (256 inputs)", "broken": round(_acc_dir*100, 1), "fixed": round(_acc_cot*100, 1), "unit": "%", "better": "high", "broken_label": "Direct (1 token)", "fixed_label": "CoT scratchpad (8→4→2→1)"},
        ],
        "note": "Giving a bounded-depth model extra forward passes via tokens unlocks exponential reasoning capacity.",
    }, allow_nan=False))
''')

A5_ANS = '''def bpe_count_vs_tool(word, ch, bpe_tokens):
    token_contains = sum(1 for t in bpe_tokens if ch in t)
    exact = use_calculator(f"{word!r}.count({ch!r})")
    return {
        'n_tokens': len(bpe_tokens),
        'token_contains_count': token_contains,
        'exact_tool_count': exact,
        'blind_gap': exact - token_contains,
    }'''
A5_M = '    # your code: compare naive token-contains count against exact use_calculator(.count()) result\n    return None'
A5_CODE = CALC_HELPER + '''
''' + A5_ANS + '\n'
V.step(
  kind='here', id='a5', part='A', at='2:01:11',
  title='Spelling blindness ("strawberry") & jagged intelligence',
  say='Why can a frontier model win gold at Math Olympiad yet swear <code>"strawberry"</code> has 2 <code>r</code>\'s (<a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/jagged-intelligence">jagged-intelligence</a>, <code>2:04:53</code>)? Because <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/tokenizer-glitches">BPE merges letters</a> into opaque chunks like <code>["st", "raw", "berry"]</code> — the double <code>rr</code> sits inside a single token ID! Compare Karpathy\'s <a href="obsidian://open?vault=ml-wiki&file=wiki/sources/x-2025-10-24-nanochat-spellingbee">nanochat spellingbee</a> guide: you fix it via character-level scratchpad SFT or a <code>.count()</code> tool call.',
  box=cut(A5_CODE, A5_ANS, A5_M),
  blanks=[(A5_M, A5_ANS)],
  hint='Count how many chunks in <code>bpe_tokens</code> contain <code>ch</code>, then call <code>use_calculator(f"{word!r}.count({ch!r})")</code> for the exact character count, and return <code>blind_gap = exact - token_contains</code>.',
  holes='''    token_contains = sum(1 for t in bpe_tokens if ch in t)
    exact = use_calculator(f"{word!r}.count({ch!r})")
    return {'n_tokens': len(bpe_tokens), 'token_contains_count': token_contains, 'exact_tool_count': exact, 'blind_gap': exact - token_contains}''',
  checks='''
_sb = bpe_count_vs_tool("strawberry", "r", ["st", "raw", "berry"])
_ms = bpe_count_vs_tool("mississippi", "s", ["miss", "iss", "ippi"])
_chk("BPE [st, raw, berry] only contains r in 2 tokens vs exact 3 r characters", lambda: _sb is not None and _sb['token_contains_count'] == 2 and _sb['exact_tool_count'] == 3 and _sb['blind_gap'] == 1)
_chk("BPE [miss, iss, ippi] hides 4 s characters across only 2 tokens", lambda: _ms is not None and _ms['token_contains_count'] == 2 and _ms['exact_tool_count'] == 4 and _ms['blind_gap'] == 2)
''')

# =============================================================================
# PART B — Reinforcement Learning: Verifiable Rewards, GRPO & RLHF (b1..b5)
# =============================================================================

B1_ANS = '''    n = len(records)
    assert n > 0
    k_max = len(records[0])
    passk = {}
    for k in range(1, k_max + 1):
        hits = sum(1 for outcomes in records if any(bool(o) for o in outcomes[:k]))
        passk[f'pass@{k}'] = hits / n
    flat = [float(bool(o)) for outcomes in records for o in outcomes]
    return {
        'passk': passk,
        'mean_reward': sum(flat) / len(flat),
        'n_problems': n,
    }'''
B1_M = '    # your code: compute pass@1..pass@k and mean_reward across binary rollout outcomes\n    return None'
B1_CODE = '''def compute_passk(records):
''' + B1_ANS + '\n'
V.step(
  kind='mac', id='b1', part='B', at='2:14:42',
  title='Verifiable reward & pass@k estimator',
  say='At <code>2:07:28</code>, SFT hits the ceiling of human demonstrations. For <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/rlvr">verifiable domains</a> (math, code), we replace imitation with trial-and-error rollouts scored by an exact binary reward (<code>tasks/gsm8k.py:L109-L116</code>). Implement <code>compute_passk</code> matching <code>scripts/chat_rl.py:L227-L237</code>: if any of the first <code>k</code> rollouts passes, that problem counts toward <code>pass@k</code>.',
  given=HEAD,
  box=cut(B1_CODE, B1_ANS, B1_M),
  blanks=[(B1_M, B1_ANS)],
  hint='For each <code>k in range(1, k_max + 1)</code>, count problems where <code>any(bool(o) for o in outcomes[:k])</code> and divide by <code>len(records)</code>.',
  holes='''    for k in range(1, k_max + 1):
        hits = sum(1 for outcomes in records if any(bool(o) for o in outcomes[:____]))
        passk[f'pass@{k}'] = hits / n''',
  checks='''
_recs = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 0, 0],
]
_res = compute_passk(_recs)
_chk('pass@1=0.25, pass@2=0.50, pass@3=0.50, pass@4=0.75', lambda: _res is not None and _res['passk'] == {'pass@1': 0.25, 'pass@2': 0.5, 'pass@3': 0.5, 'pass@4': 0.75})
_chk('mean_reward is 3/16 = 0.1875', lambda: _close(_res['mean_reward'], 3/16, 1e-6))
_chk('pass@k is monotonically non-decreasing in k', lambda: all(_res['passk'][f'pass@{k}'] <= _res['passk'][f'pass@{k+1}'] for k in range(1, 4)))
''')

B2_ANS = '''def compute_advantages(rewards, mode='centered', eps=1e-6):
    r = torch.as_tensor(rewards, dtype=torch.float32)
    mu = r.mean()
    zero_var = bool((r.std(unbiased=False).item()) < 1e-8)
    if mode == 'centered':
        adv = r - mu
    elif mode == 'zscore':
        std = r.std(unbiased=False)
        adv = (r - mu) / (std + eps)
    else:
        raise ValueError(mode)
    return adv, zero_var'''
B2_M = '    # your code: compute centered (r - mu, nanochat chat_rl.py) or zscore ((r - mu)/(std + eps)) advantage and detect zero-reward collapse\n    return None'
B2_CODE = B2_ANS + '\n'
V.step(
  kind='mac', id='b2', part='B', at='2:20:00',
  title='Group-relative advantage: r - mu vs z-score & zero-reward collapse',
  say='In <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/grpo">GRPO</a> (<a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/group-relative-advantage">group-relative-advantage</a>), the group mean replaces the expensive PPO critic (<a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/value-model-baseline">value-model-baseline</a>). <strong>Critical NanoChat detail</strong> (<code>scripts/chat_rl.py:L10, L143-L144</code>): Karpathy uses <strong><code>advantages = rewards - mu</code></strong> — NO <code>/ sigma</code>! Dividing by <code>std</code> over-amplifies rare-variance groups (1/16 right gets <code>+3.87×</code> gradient!). And watch the <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/zero-reward-problem">zero-reward problem</a>: all-<code>0</code> or all-<code>1</code> groups produce zero gradient.',
  given=HEAD,
  box=cut(B2_CODE, B2_ANS, B2_M),
  blanks=[(B2_M, B2_ANS)],
  hint='Compute <code>mu = r.mean()</code> and <code>std = r.std(unbiased=False)</code>. Return <code>(r - mu, zero_var)</code> for <code>"centered"</code> and <code>((r - mu) / (std + eps), zero_var)</code> for <code>"zscore"</code>.',
  holes='''    mu = r.mean()
    zero_var = bool(r.std(unbiased=False).item() < 1e-8)
    adv = (r - mu) if mode == 'centered' else (r - mu) / (r.std(unbiased=False) + eps)''',
  checks='''
import json as _ab_json
_rare = [1, 0, 0, 0, 0, 0, 0, 0]
_a_c_rare, _z0 = compute_advantages(_rare, 'centered')
_a_z_rare, _ = compute_advantages(_rare, 'zscore')
_a_all0, _z_all0 = compute_advantages([0, 0, 0, 0], 'centered')
_a_all1, _z_all1 = compute_advantages([1, 1, 1, 1], 'centered')
_chk('centered r - mu sums to 0 and matches exact 1 - 1/8 = 0.875', lambda: _a_c_rare is not None and _close(_a_c_rare.sum().item(), 0.0, 1e-6) and _close(_a_c_rare[0].item(), 0.875, 1e-5) and not _z0)
_chk('z-score amplifies rare 1/8 group by > 2.5x vs centered r - mu', lambda: _a_z_rare[0].item() > 2.6 and _a_z_rare[0].item() / _a_c_rare[0].item() > 2.9)
_chk('zero-reward / all-correct groups flag zero_var=True and produce EXACTLY zero advantage', lambda: _z_all0 and _z_all1 and _a_all0.abs().max().item() == 0.0 and _a_all1.abs().max().item() == 0.0)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Rare-Success (1/8) Advantage Spike: z-score vs Centered (r - mu)",
        "subtitle": "Why nanochat scripts/chat_rl.py omits / sigma (Dr. GRPO / REINFORCE style)",
        "metrics": [
            {"label": "Positive token advantage (1/8)", "broken": round(_a_z_rare[0].item(), 3), "fixed": round(_a_c_rare[0].item(), 3), "unit": "adv", "better": "low", "broken_label": "z-score (r-μ)/σ", "fixed_label": "nanochat r-μ"},
            {"label": "All-0 / all-1 group signal", "broken": 0.0, "fixed": 0.0, "unit": "adv", "better": "high", "broken_label": "zero-var collapse", "fixed_label": "zero-var collapse"},
        ],
        "note": "Centered r - μ prevents noisy 1/16 rollouts from dominating step variance (still 0 when all fail or all pass).",
    }, allow_nan=False))
''')

B3_ANS = '''def dapo_token_loss(logits, targets, advantages, norm_mode='token'):
    nll = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction='none').view_as(targets)
    logp = -nll
    valid_mask = (targets >= 0).float()
    if norm_mode == 'token':
        num_valid = valid_mask.sum().clamp(min=1.0)
        pg_obj = (logp * advantages.unsqueeze(-1)).sum() / num_valid
    elif norm_mode == 'sequence':
        seq_lens = valid_mask.sum(dim=-1).clamp(min=1.0)
        pg_obj = ((logp * advantages.unsqueeze(-1)).sum(dim=-1) / seq_lens).mean()
    else:
        raise ValueError(norm_mode)
    return -pg_obj'''
B3_M = '    # your code: compute -pg_obj using logp=-NLL and token-level (DAPO) vs sequence-level normalization\n    return None'
B3_CODE = B3_ANS + '\n'
V.step(
  kind='mac', id='b3', part='B', at='2:27:47',
  title='DAPO token-level loss vs sequence-level GRPO (no KL, no PPO clip)',
  say='Look at Karpathy\'s comment in <code>scripts/chat_rl.py:L4-L10, L264-L273</code>: <em>"I put GRPO in quotes because we end up with REINFORCE"</em> — (1) no KL penalty, (2) no PPO ratio/clip (purely on-policy!), (3) <strong>DAPO token-level normalization</strong> (divide by total valid tokens <code>num_valid</code>, NOT per-sequence length), (4) <code>r - mu</code>. See <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/grpo-loss-variants">grpo-loss-variants</a>, <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/grpo-batch-accounting">grpo-batch-accounting</a> &amp; <a href="obsidian://open?vault=ml-wiki&file=wiki/entities/deepseek-r1">DeepSeek-R1</a>.',
  given=HEAD,
  box=cut(B3_CODE, B3_ANS, B3_M),
  blanks=[(B3_M, B3_ANS)],
  hint='Compute <code>logp = -F.cross_entropy(..., ignore_index=-1, reduction="none").view_as(targets)</code>. For <code>token</code>, sum over all valid tokens and divide by <code>(targets &gt;= 0).sum().clamp(min=1)</code>. Return <code>-pg_obj</code>.',
  holes='''    logp = -F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction='none').view_as(targets)
    if norm_mode == 'token':
        pg_obj = (logp * advantages.unsqueeze(-1)).sum() / (targets >= 0).sum().clamp(min=1).float()
    return -pg_obj''',
  checks='''
torch.manual_seed(5)
_lg = torch.zeros(2, 8, 6, requires_grad=True)
_tgt = torch.tensor([[1, 2, -1, -1, -1, -1, -1, -1], [1, 2, 3, 4, 5, 0, 1, 2]], dtype=torch.long)
_adv = torch.tensor([1.0, -1.0])
_l_tok = dapo_token_loss(_lg, _tgt, _adv, 'token')
_l_seq = dapo_token_loss(_lg, _tgt, _adv, 'sequence')
_lg.grad = None; _l_tok.backward(); _g_tok = _lg.grad.clone()
_lg.grad = None; _l_seq.backward(); _g_seq = _lg.grad.clone()
_short_tok_g = _g_tok[0, 0].abs().sum().item()
_long_tok_g = _g_tok[1, 0].abs().sum().item()
_short_seq_g = _g_seq[0, 0].abs().sum().item()
_long_seq_g = _g_seq[1, 0].abs().sum().item()
_logp_u = -math.log(6.0)
_l_tok_ref = -((2 * _logp_u * 1.0 + 8 * _logp_u * (-1.0)) / 10.0)
_l_seq_ref = -(((2 * _logp_u * 1.0) / 2.0 + (8 * _logp_u * (-1.0)) / 8.0) / 2.0)
_chk('DAPO token & sequence loss match exact sign and magnitude (-sum(logp*adv)/norm)', lambda: _close(_l_tok.item(), _l_tok_ref, 1e-5) and _close(_l_seq.item(), _l_seq_ref, 1e-5))
_chk('DAPO token-level norm gives equal per-token gradient weight regardless of length', lambda: _close(_short_tok_g, _long_tok_g, 1e-5))
_chk('sequence-level norm creates 4x length bias (short 2-tok vs long 8-tok)', lambda: _close(_short_seq_g / _long_seq_g, 4.0, 1e-4))
_chk('masked (-1) positions receive EXACTLY zero gradient', lambda: _g_tok[0, 2:].abs().max().item() == 0.0)
''')

B4_ANS = '''def run_toy_rl(steps=45, group_size=8, lr=0.12):
    torch.manual_seed(0)
    logits_table = nn.Parameter(torch.zeros(4, 3, 4))
    opt = torch.optim.Adam([logits_table], lr=lr)
    history = []
    for step in range(steps):
        p = step % 4
        probs = F.softmax(logits_table[p], dim=-1)
        acts = torch.multinomial(probs, num_samples=group_size, replacement=True).T
        masks = torch.tensor([[1, 0, 1]], dtype=torch.float32).expand(group_size, 3)
        target_ans = (p + 2) % 4
        rewards = ((acts[:, 0] == 1) & (acts[:, 2] == target_ans)).float()
        adv = rewards - rewards.mean()
        logp_all = F.log_softmax(logits_table[p], dim=-1)
        chosen_logp = logp_all.unsqueeze(0).expand(group_size, -1, -1).gather(-1, acts.unsqueeze(-1)).squeeze(-1)
        num_valid = masks.sum().clamp(min=1.0)
        pg_obj = (chosen_logp * masks * adv.unsqueeze(-1)).sum() / num_valid
        loss = -pg_obj
        opt.zero_grad(); loss.backward(); opt.step()
        history.append(rewards.mean().item())
    with torch.no_grad():
        pred = logits_table.argmax(dim=-1)
        eval_ok = [int(pred[p, 0].item() == 1 and pred[p, 2].item() == (p + 2) % 4) for p in range(4)]
    return {'init_reward': sum(history[:4]) / 4, 'final_reward': sum(history[-4:]) / 4, 'greedy_acc': sum(eval_ok) / 4, 'logits_pos1_grad_norm': 0.0 if logits_table.grad is None else logits_table.grad[:, 1].abs().max().item()}'''
B4_M = '    # your code: run on-policy centered-advantage RL with mask=0 on forced tool slot pos1\n    return None'
B4_CODE = B4_ANS + '\n'
V.step(
  kind='mac', id='b4', part='B', at='2:33:07',
  title='On-policy RL loop (DeepSeek-R1 toy + masked tool tokens)',
  say='Watch <a href="obsidian://open?vault=ml-wiki&file=wiki/sources/report-deepseek-r1">DeepSeek-R1</a>\'s core loop (<code>2:27:47</code>, AIME 2024 jumping to <code>71.0% pass@1 / 86.7% maj@64</code>) run in <1s on CPU! Just like <code>scripts/chat_rl.py:L138-L140</code>, our toy policy samples a tool call (slot 0, <code>mask=1</code>), receives a forced tool output (slot 1, <strong><code>mask=0</code></strong>), and emits a final answer (slot 2, <code>mask=1</code>). Pure verifiable reward + centered <code>r - mu</code> pushes greedy accuracy to 100% with <em>zero</em> gradient on slot 1!',
  given=HEAD,
  box=cut(B4_CODE, B4_ANS, B4_M),
  blanks=[(B4_M, B4_ANS)],
  hint='Use <code>adv = rewards - rewards.mean()</code>, multiply <code>chosen_logp * masks * adv.unsqueeze(-1)</code>, normalize by <code>masks.sum().clamp(min=1.0)</code>, and minimize <code>-pg_obj</code>.',
  holes='''        adv = rewards - rewards.mean()
        pg_obj = (chosen_logp * ____ * adv.unsqueeze(-1)).sum() / masks.sum().clamp(min=1.0)
        loss = -pg_obj''',
  checks='''
import json as _ab_json
_r1 = run_toy_rl(steps=1, group_size=8, lr=0.18)
_r = run_toy_rl(steps=60, group_size=8, lr=0.18)
_chk('init reward starts near random chance (1/16 = 0.0625, < 0.30) and 1 step cannot hit >= 0.75', lambda: _r is not None and _r1 is not None and _r['init_reward'] < 0.30 and _r1['greedy_acc'] < 0.75)
_chk('final rollout reward jumps sharply (> 0.80) and greedy_acc hits 1.0', lambda: _r is not None and _r['final_reward'] > 0.80 and _r['greedy_acc'] == 1.0)
_chk('forced tool-output slot (mask=0) receives EXACTLY zero gradient', lambda: _r['logits_pos1_grad_norm'] == 0.0)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "On-Policy Verifiable RL (Toy DeepSeek-R1 / chat_rl.py)",
        "subtitle": "60 steps, group_size=8, centered r-μ, DAPO token norm, mask=0 on tool output",
        "metrics": [
            {"label": "Mean rollout reward", "broken": round(_r['init_reward']*100, 1), "fixed": round(_r['final_reward']*100, 1), "unit": "%", "better": "high", "broken_label": "Step 0-3 (initial)", "fixed_label": "Final 4 steps"},
            {"label": "Greedy exact accuracy", "broken": 6.25, "fixed": round(_r['greedy_acc']*100, 1), "unit": "%", "better": "high", "broken_label": "Random (1/16)", "fixed_label": "After RL"},
        ],
        "note": "No SFT labels, no critic, no PPO clip — just binary verifiable rewards and masked tool outputs.",
    }, allow_nan=False))
''')

B5_ANS = '''def bradley_terry_loss(r_chosen, r_rejected):
    return -F.logsigmoid(r_chosen - r_rejected).mean()

def simulate_reward_hacking(steps=80, kl_beta=0.0, lr=0.15):
    w_true = torch.tensor([1.0, -0.3])
    w_proxy = torch.tensor([0.7, 1.5])
    ref = torch.tensor([0.0, 0.0])
    policy_mean = nn.Parameter(ref.clone())
    opt = torch.optim.Adam([policy_mean], lr=lr)
    for _ in range(steps):
        proxy_r = (policy_mean * w_proxy).sum()
        kl_pen = 0.5 * ((policy_mean - ref) ** 2).sum()
        loss = -(proxy_r - kl_beta * kl_pen)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return {
            'proxy_reward': (policy_mean * w_proxy).sum().item(),
            'true_reward': (policy_mean * w_true).sum().item(),
            'kl_dist': (0.5 * ((policy_mean - ref) ** 2).sum()).item(),
        }'''
B5_M = '# your code: implement Bradley-Terry pairwise preference loss and proxy-vs-true reward hacking simulator with KL penalty\npass'
B5_CODE = B5_ANS + '\n'
V.step(
  kind='mac', id='b5', part='B', at='2:48:26',
  title='RLHF Bradley-Terry reward model & reward hacking (Goodhart\'s law)',
  say='What about <em>unverifiable</em> domains like writing poems (<code>2:48:26</code>)? <a href="obsidian://open?vault=ml-wiki&file=wiki/sources/src-2022-ouyang-instructgpt">InstructGPT</a> / RLHF trains a <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/rlhf-reward-model">reward model simulator</a> from human pairwise rankings via <strong>Bradley-Terry</strong> loss: <code>-log σ(r_chosen - r_rejected)</code>. But optimize an imperfect proxy RM too hard without a KL leash and <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/reward-hacking">reward hacking</a> explodes — proxy score skyrockets while KL blows up!',
  given=HEAD,
  box=cut(B5_CODE, B5_ANS, B5_M),
  blanks=[(B5_M, B5_ANS)],
  hint='For <code>bradley_terry_loss</code>, use <code>-F.logsigmoid(r_chosen - r_rejected).mean()</code>. In <code>simulate_reward_hacking</code>, minimize <code>-(proxy_r - kl_beta * kl_pen)</code> where <code>kl_pen = 0.5 * ((policy_mean - ref) ** 2).sum()</code>.',
  holes='''def bradley_terry_loss(r_chosen, r_rejected):
    return -F.logsigmoid(____ - ____).mean()
...
    loss = -(proxy_r - kl_beta * kl_pen)''',
  checks='''
import json as _ab_json
_bt0 = bradley_terry_loss(torch.tensor([0.0]), torch.tensor([0.0])).item()
_bt_good = bradley_terry_loss(torch.tensor([3.0, 2.0]), torch.tensor([0.0, -1.0])).item()
_bt_bad = bradley_terry_loss(torch.tensor([-2.0]), torch.tensor([2.0])).item()
_hack = simulate_reward_hacking(steps=80, kl_beta=0.0, lr=0.15)
_safe = simulate_reward_hacking(steps=80, kl_beta=1.2, lr=0.15)
_chk('Bradley-Terry loss equals ln(2)≈0.6931 on ties, tiny when chosen>>rejected, large when inverted', lambda: _close(_bt0, math.log(2), 1e-5) and _bt_good < 0.06 and _bt_bad > 3.5)
_chk('no KL leash lets proxy reward exploit (> 15) with massive KL drift (> 50) far above true reward', lambda: _hack['proxy_reward'] > 15.0 and _hack['proxy_reward'] > 2.5 * _hack['true_reward'] and _hack['kl_dist'] > 50.0)
_chk('KL regularization bounds drift (kl_dist < 2.0) and preserves sane proxy-true alignment', lambda: _safe['kl_dist'] < 2.0 and _safe['proxy_reward'] < 3.0 and _safe['true_reward'] > 0.0)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "RLHF Reward Hacking: No KL Leash vs KL Penalty (β=1.2)",
        "subtitle": "Proxy RM over-weights fluff (w_proxy=[0.7, 1.5]) vs true quality (w_true=[1.0, -0.3])",
        "metrics": [
            {"label": "KL drift from reference", "broken": round(_hack['kl_dist'], 2), "fixed": round(_safe['kl_dist'], 2), "unit": "KL", "better": "low", "broken_label": "kl_beta=0.0 (hacked)", "fixed_label": "kl_beta=1.2 (anchored)"},
            {"label": "Proxy reward (gamed)", "broken": round(_hack['proxy_reward'], 2), "fixed": round(_safe['proxy_reward'], 2), "unit": "r", "better": "low", "broken_label": "kl_beta=0.0", "fixed_label": "kl_beta=1.2"},
        ],
        "note": "Without a KL trust region, RL over-optimizes the learned reward model's blind spots (Goodhart's Law).",
    }, allow_nan=False))
''')

# =============================================================================
# PART C — NanoChat RL Rollout Mechanics & Test-Time Scaling (c1..c3)
# =============================================================================

C1_ANS = '''def probe_disc558_stop_grad(include_eos_in_mask):
    # Prompt len=2, completion = [ans_tok=3, asst_end=4], padded to total len=5 with asst_end=4
    # Bug (Discussion #558): Engine.generate_batch strips <|assistant_end|>, and chat_rl pads with 4 at mask=0!
    seq = torch.tensor([[1, 2, 3, 4, 4]], dtype=torch.long)  # inputs=[:4], targets=[1:]=[2, 3, 4, 4]
    if include_eos_in_mask:
        # Fixed: prompt(0,0), ans(1), FIRST <|assistant_end|>(1), extra pad(0)
        mask = torch.tensor([[0, 0, 1, 1, 0]], dtype=torch.int8)
    else:
        # Buggy: stripped EOS means ONLY ans(1), all trailing 4s get mask=0
        mask = torch.tensor([[0, 0, 1, 0, 0]], dtype=torch.int8)
    targets = seq[:, 1:].clone()
    targets[mask[:, 1:] == 0] = -1
    logits = torch.zeros(1, 4, 6, requires_grad=True)
    nll = F.cross_entropy(logits.view(-1, 6), targets.view(-1), ignore_index=-1, reduction='none').view_as(targets)
    logp = -nll
    adv = torch.tensor([1.0])
    num_valid = (targets >= 0).float().sum().clamp(min=1.0)
    loss = -(logp * adv.unsqueeze(-1)).sum() / num_valid
    loss.backward()
    # Position 2 in targets predicts the first <|assistant_end|> (token 4); position 3 is trailing pad
    eos_grad = logits.grad[0, 2, 4].abs().item()
    pad_grad = logits.grad[0, 3].abs().max().item()
    ans_grad = logits.grad[0, 1, 3].abs().item()
    return {'targets': targets[0].tolist(), 'ans_grad': ans_grad, 'eos_grad': eos_grad, 'pad_grad': pad_grad}'''
C1_M = '    # your code: reproduce Discussion #558 (stripped <|assistant_end|> -> mask=0) vs fixed (first <|assistant_end|> gets mask=1, trailing pad stays 0)\n    return None'
C1_CODE = C1_ANS + '\n'
V.step(
  kind='mac', id='c1', part='C', at='',
  title='Discussion #558: stripped <|assistant_end|> stop-token gradient bug',
  say='A subtle real bug caught in <a href="obsidian://open?vault=ml-wiki&file=wiki/sources/src-2026-nanochat-discussions">Discussion #558</a> &amp; <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/grpo">GRPO</a>: <code>Engine.generate_batch()</code> stops and <strong>strips</strong> <code>&lt;|assistant_end|&gt;</code> when a rollout finishes, and then <code>scripts/chat_rl.py</code> right-pads shorter rollouts with <code>&lt;|assistant_end|&gt;</code> at <code>mask=0</code>! Result: <strong>zero RL gradient ever trains the model when to stop</strong>. Compare the buggy mask against keeping <code>mask=1</code> on the first <code>&lt;|assistant_end|&gt;</code> while keeping trailing pads masked at <code>0</code>.',
  given=HEAD,
  box=cut(C1_CODE, C1_ANS, C1_M),
  blanks=[(C1_M, C1_ANS)],
  hint='With <code>seq = [[1, 2, 3, 4, 4]]</code>, shifted targets are <code>[2, 3, 4, 4]</code>. Position <code>2</code> predicts the first <code>&lt;|assistant_end|&gt;</code> (ID <code>4</code>) and position <code>3</code> is extra padding. Set <code>mask = [[0, 0, 1, 1, 0]]</code> for the fix vs <code>[[0, 0, 1, 0, 0]]</code> for the bug.',
  holes='''    mask = torch.tensor([[0, 0, 1, ____, 0]], dtype=torch.int8) if include_eos_in_mask else torch.tensor([[0, 0, 1, 0, 0]], dtype=torch.int8)
    targets = seq[:, 1:].clone()
    targets[mask[:, 1:] == 0] = -1''',
  checks='''
import json as _ab_json
_bug = probe_disc558_stop_grad(False)
_fix = probe_disc558_stop_grad(True)
_chk('buggy stripped-EOS path gives EXACTLY 0.0 gradient to <|assistant_end|>', lambda: _bug is not None and _bug['targets'] == [-1, 3, -1, -1] and _bug['ans_grad'] > 0.5 and _bug['eos_grad'] == 0.0 and _bug['pad_grad'] == 0.0)
_chk('fixed path gives positive RL gradient to first <|assistant_end|> while keeping trailing pad at 0.0', lambda: _fix is not None and _fix['targets'] == [-1, 3, 4, -1] and _fix['eos_grad'] > 0.3 and _fix['pad_grad'] == 0.0)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Discussion #558: RL Stop-Token Gradient (Stripped vs Preserved EOS)",
        "subtitle": "Engine.generate_batch strips <|assistant_end|>; chat_rl pads with mask=0",
        "metrics": [
            {"label": "|grad| on first <|assistant_end|>", "broken": round(_bug['eos_grad'], 4), "fixed": round(_fix['eos_grad'], 4), "unit": "grad", "better": "high", "broken_label": "Buggy (stripped EOS)", "fixed_label": "Fixed (1st EOS mask=1)"},
            {"label": "|grad| on trailing pad tokens", "broken": round(_bug['pad_grad'], 4), "fixed": round(_fix['pad_grad'], 4), "unit": "grad", "better": "low", "broken_label": "Trailing pad", "fixed_label": "Trailing pad (stays 0)"},
        ],
        "note": "Always keep the terminating EOS token supervised (mask=1) and mask only post-EOS padding (mask=0).",
    }, allow_nan=False))
''')

C2_ANS = '''def collate_rl_rollouts(sequences, masks, prefix_len, pad_id):
    max_len = max(len(s) for s in sequences)
    B = len(sequences)
    inputs = torch.full((B, max_len - 1), pad_id, dtype=torch.long)
    targets = torch.full((B, max_len - 1), -1, dtype=torch.long)
    for i, (seq, m) in enumerate(zip(sequences, masks)):
        assert len(seq) == len(m) and len(seq) >= prefix_len
        L = len(seq)
        t_seq = torch.tensor(seq, dtype=torch.long)
        t_mask = torch.tensor(m, dtype=torch.int8)
        inputs[i, :L - 1] = t_seq[:-1]
        row_tgt = t_seq[1:].clone()
        row_tgt[:prefix_len - 1] = -1
        row_tgt[t_mask[1:] == 0] = -1
        targets[i, :L - 1] = row_tgt
    return inputs, targets'''
C2_M = '    # your code: right-pad sequences to max_len, shift by 1, mask prompt (:prefix_len-1), forced tool outputs (mask[1:]==0), and padding to -1\n    return None'
C2_CODE = C2_ANS + '\n'
V.step(
  kind='mac', id='c2', part='C', at='',
  title='RL batch collation: right-padding, prompt mask & tool-output mask=0',
  say='In <code>scripts/chat_rl.py:L115-L150</code>, each group of rollouts has variable lengths AND interleaved forced tool outputs (<code>&lt;|output_start|&gt;...&lt;|output_end|&gt;</code> with <code>mask=0</code>). Implement <code>collate_rl_rollouts</code> to right-pad sequences to <code>max_len</code> with <code>pad_id</code> while setting <strong>three</strong> distinct regions of <code>targets</code> to <code>-1</code>: (1) prompt targets <code>[:prefix_len - 1]</code>, (2) forced tool outputs <code>t_mask[1:] == 0</code>, and (3) right-padding slots.',
  given=HEAD,
  box=cut(C2_CODE, C2_ANS, C2_M),
  blanks=[(C2_M, C2_ANS)],
  hint='Allocate <code>inputs</code> filled with <code>pad_id</code> and <code>targets</code> filled with <code>-1</code> of shape <code>(B, max_len - 1)</code>. For each rollout of length <code>L</code>, mask both <code>row_tgt[:prefix_len - 1] = -1</code> and <code>row_tgt[t_mask[1:] == 0] = -1</code>.',
  holes='''        row_tgt = t_seq[1:].clone()
        row_tgt[:____] = -1
        row_tgt[t_mask[1:] == ____] = -1
        targets[i, :L - 1] = row_tgt''',
  checks='''
# prefix_len = 3 -> prompt tokens [0, 1, 2], so target idx 0 (tok 1) & 1 (tok 2) are prompt (-1); target idx 2 predicts tok 3 (first completion token!)
_seqs = [
    [0, 1, 2, 10, 11, 12, 13],  # L=7: tok 10(m=1), tok 11,12=tool output(m=0), tok 13(m=1)
    [0, 1, 2, 20, 21],          # L=5: tok 20,21(m=1), right-padded by 2
]
_msks = [
    [0, 0, 0, 1, 0, 0, 1],
    [0, 0, 0, 1, 1],
]
_inp, _tgt = collate_rl_rollouts(_seqs, _msks, prefix_len=3, pad_id=99)
# Also verify explicit prompt masking even if caller passes mask=1 on prompt tokens (like Engine.generate_batch)
_, _tgt_p1 = collate_rl_rollouts([[0, 1, 2, 10, 11]], [[1, 1, 1, 1, 0]], prefix_len=3, pad_id=99)
_lg = torch.randn(2, 6, 30, requires_grad=True)
_loss = F.cross_entropy(_lg.view(-1, 30), _tgt.view(-1), ignore_index=-1)
_loss.backward()
_chk('inputs right-padded with pad_id=99 to max_len-1 = 6', lambda: _inp is not None and _inp.tolist() == [[0, 1, 2, 10, 11, 12], [0, 1, 2, 20, 99, 99]])
_chk('targets mask prompt (0..1), tool outputs (3..4 on row 0), and padding (4..5 on row 1) to -1', lambda: _tgt.tolist() == [[-1, -1, 10, -1, -1, 13], [-1, -1, 20, 21, -1, -1]] and _tgt_p1.tolist() == [[-1, -1, 10, -1]])
_chk('exact zero gradient on prompt, tool outputs, and padding; non-zero on assistant tokens', lambda: _lg.grad[_tgt == -1].abs().max().item() == 0.0 and _lg.grad[_tgt >= 0].abs().min().item() > 0.0)
''')

C3_ANS = '''def eval_test_time_scaling(rollout_answers, golds):
    from collections import Counter
    assert len(rollout_answers) == len(golds) and len(golds) > 0
    n = len(golds)
    p1 = sum(1 for rs, g in zip(rollout_answers, golds) if rs[0] == g) / n
    pk = sum(1 for rs, g in zip(rollout_answers, golds) if g in rs) / n
    maj_hits = 0
    for rs, g in zip(rollout_answers, golds):
        counts = Counter(rs)
        # Deterministic tie-break by first appearance order
        winner = max(counts.keys(), key=lambda ans: counts[ans])
        if winner == g:
            maj_hits += 1
    majk = maj_hits / n
    return {'pass@1': p1, 'maj@k': majk, 'pass@k': pk, 'verifier_gap': pk - majk}'''
C3_M = '    # your code: compute pass@1, maj@k (plurality vote), pass@k (oracle/verifier upper bound), and verifier_gap\n    return None'
C3_CODE = C3_ANS + '\n'
V.step(
  kind='mac', id='c3', part='C', at='2:29:35',
  title='Test-time scaling: pass@1, majority vote (maj@k) & verifier gap',
  say='At <code>2:29:35</code>, Karpathy shows DeepSeek-R1-Zero Table 2 on AIME 2024: single-sample <code>pass@1</code> hits <code>71.0%</code>, while sampling multiple chains and taking a <strong>majority vote (<code>maj@k</code>)</strong> climbs to <strong><code>86.7%</code></strong> — and an exact verifier/oracle reaches <code>pass@k</code>! Implement <code>eval_test_time_scaling</code> and inspect the gap between <code>pass@1 ≤ maj@k ≤ pass@k</code> (on <a href="obsidian://open?vault=ml-wiki&file=wiki/sources/src-2026-nanochat-discussions">nanochat d20 GSM8K</a>, <code>pass@1 ≈ 7.6%</code> while <code>pass@8 ≈ 21%</code>!). See <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/rlvr">RLVR</a> &amp; <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/thinking-models">thinking-models</a>.',
  given=HEAD,
  box=cut(C3_CODE, C3_ANS, C3_M),
  blanks=[(C3_M, C3_ANS)],
  hint='For each problem, <code>pass@1</code> checks <code>rs[0] == g</code>, <code>pass@k</code> checks <code>g in rs</code>, and <code>maj@k</code> checks whether the most frequent answer in <code>Counter(rs)</code> equals <code>g</code>.',
  holes='''    p1 = sum(1 for rs, g in zip(rollout_answers, golds) if rs[0] == g) / n
    pk = sum(1 for rs, g in zip(rollout_answers, golds) if ____ in rs) / n
    winner = max(counts.keys(), key=lambda ans: counts[ans])''',
  checks='''
import json as _ab_json
_rollouts = [
    ["42", "42", "17", "42", "9"],   # pass@1=1, maj=42(1), pass@k=1
    ["11", "20", "20", "20", "13"],  # pass@1=0, maj=20(1), pass@k=1
    ["7", "5", "7", "3", "3"],       # pass@1=0, maj=7(0), pass@k=1 (gold=5)
    ["1", "2", "3", "4", "6"],       # pass@1=0, maj=1(0), pass@k=0 (gold=99)
    ["8", "8", "8", "1", "2"],       # pass@1=1, maj=8(1), pass@k=1
]
_golds = ["42", "20", "5", "99", "8"]
_res = eval_test_time_scaling(_rollouts, _golds)
_chk('exact pass@1=0.4, maj@k=0.6, pass@k=0.8, verifier_gap=0.2', lambda: _res is not None and _close(_res['pass@1'], 0.4, 1e-6) and _close(_res['maj@k'], 0.6, 1e-6) and _close(_res['pass@k'], 0.8, 1e-6) and _close(_res['verifier_gap'], 0.2, 1e-6))
_chk('tie-breaking prefers first appearance when counts tie', lambda: eval_test_time_scaling([["a", "b", "a", "b"]], ["a"])['maj@k'] == 1.0)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Test-Time Compute Ladder: pass@1 → maj@k → pass@k (Verifier)",
        "subtitle": "Why RL + test-time sampling unlocks latent capability already reachable at pass@k",
        "metrics": [
            {"label": "Single sample vs Majority Vote", "broken": round(_res['pass@1']*100, 1), "fixed": round(_res['maj@k']*100, 1), "unit": "%", "better": "high", "broken_label": "pass@1", "fixed_label": "maj@5 (self-consistency)"},
            {"label": "Majority Vote vs Verifier Bound", "broken": round(_res['maj@k']*100, 1), "fixed": round(_res['pass@k']*100, 1), "unit": "%", "better": "high", "broken_label": "maj@5", "fixed_label": "pass@5 (exact verifier)"},
        ],
        "note": "On DeepSeek-R1-Zero AIME 2024, pass@1=71.0% climbs to maj@64=86.7% purely via test-time voting.",
    }, allow_nan=False))
''')
