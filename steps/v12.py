"""Video 12: NanoChat 3 — Inference Engine, KV Cache, Sandbox & Capstone.

12 self-contained, deterministic, CPU-runnable steps (1 here, 11 mac) across 3 Parts (A-C):
- Part A: Sampling & Modern KVCache Internals (a1..a5) [live: v12_kv_tool_loop]
- Part B: Tool-Use State Machine & Sandbox Boundary (b1..b3)
- Part C: Evaluation, Multi-Turn CLI Chat & End-to-End Capstone (c1..c4)

Grounded directly in:
- karpathy/nanochat HEAD 92d63d4 (nanochat/engine.py KVCache + prev_embedding smear +
  advance(T) + RowState + use_calculator, nanochat/execution.py, scripts/infer_bench.py,
  scripts/chat_eval.py ChatCORE, scripts/chat_cli.py).
- Andrej Karpathy, "Deep Dive into LLMs like ChatGPT" (Feb 5, 2025, 7xTGNNLPyMI, 3:31:23).
  Verified Karpathy timestamps appear on conceptual steps; nanochat-only code steps use at=''.
"""
from ca_lib import Video, cut

V = Video(
    n=12,
    vid='7xTGNNLPyMI',
    title='NanoChat 3: Inference Engine, KV Cache & Capstone',
    folder='12-nanochat-engine',
    track='curriculum',
)
V.part('A', 'Sampling & Modern KVCache Internals', 'part_a_sampling_kvcache.py', '0:26:01', visual={'live': 'v12_kv_tool_loop'})
V.part('B', 'Tool-Use State Machine & Execution Sandbox', 'part_b_rowstate_sandbox.py', '')
V.part('C', 'Evaluation, Multi-Turn CLI Chat & Full-Stack Capstone', 'part_c_eval_cli_capstone.py', '3:21:46')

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
# PART A — Sampling & Modern KVCache Internals (a1..a5)
# =============================================================================

A1_ANS = '''    assert temperature >= 0.0
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        vals, idx = torch.topk(logits, k, dim=-1)
        probs = F.softmax(vals / temperature, dim=-1)
        choice = torch.multinomial(probs, num_samples=1, generator=rng)
        return idx.gather(1, choice)
    probs = F.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=rng)'''
A1_M = '    # your code: handle greedy (T=0), top_k truncation + gather, and temperature multinomial sampling\n    return None'
A1_CODE = '''@torch.inference_mode()
def sample_next_token(logits, rng, temperature=1.0, top_k=None):
''' + A1_ANS + '\n'
V.step(
  kind='mac', id='a1', part='A', at='0:26:01',
  title='sample_next_token: greedy, temperature & top-k',
  say='Exact replica of <code>nanochat/engine.py:L141-L156</code>! At <code>temperature=0.0</code>, return deterministic <code>argmax</code>; otherwise optionally restrict to <code>top_k</code> with <code>torch.topk</code>, divide by <code>temperature</code>, apply softmax, and sample with the seeded <code>rng</code> generator (mapping back via <code>idx.gather(1, choice)</code>). See <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/rollout-sampling">rollout-sampling</a>.',
  given=HEAD,
  box=cut(A1_CODE, A1_ANS, A1_M),
  blanks=[(A1_M, A1_ANS)],
  hint='Clamp <code>k = min(top_k, logits.size(-1))</code>, sample <code>choice</code> from <code>F.softmax(vals / temperature, dim=-1)</code>, then map back to vocab IDs with <code>idx.gather(1, choice)</code>.',
  holes='''    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    if top_k is not None and top_k > 0:
        vals, idx = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
        choice = torch.multinomial(F.softmax(vals / temperature, dim=-1), num_samples=1, generator=rng)
        return idx.gather(____, ____)''',
  checks='''
_lg = torch.tensor([[1.0, 5.0, 4.9, -10.0, -10.0], [3.0, 0.5, 4.0, 2.0, 1.0]])
_g0 = sample_next_token(_lg, None, temperature=0.0)
_rng1 = torch.Generator().manual_seed(123)
_rng2 = torch.Generator().manual_seed(123)
_s1 = [sample_next_token(_lg[:1], _rng1, temperature=1.0, top_k=2).item() for _ in range(30)]
_s2 = [sample_next_token(_lg[:1], _rng2, temperature=1.0, top_k=2).item() for _ in range(30)]
_rng_cold = torch.Generator().manual_seed(7)
_rng_hot = torch.Generator().manual_seed(7)
_s_cold = [sample_next_token(_lg[:1], _rng_cold, temperature=0.2, top_k=2).item() for _ in range(120)]
_s_hot = [sample_next_token(_lg[:1], _rng_hot, temperature=5.0, top_k=2).item() for _ in range(120)]
_chk('temperature=0.0 returns exact argmax [[1], [2]]', lambda: _g0 is not None and _g0.shape == (2, 1) and _g0.squeeze(-1).tolist() == [1, 2])
_chk('top_k=2 never samples outside top-2 tokens {1, 2}', lambda: set(_s1).issubset({1, 2}) and len(set(_s1)) == 2)
_chk('lower temperature (0.2) concentrates mass on argmax token 1 far more than T=5.0', lambda: _s_cold.count(1) > _s_hot.count(1) + 8)
_chk('seeded generator produces bit-identical draw sequence', lambda: _s1 == _s2)
''')

A2_ANS = '''class KVCache:
    def __init__(self, batch_size, num_heads, seq_len, head_dim, num_layers):
        self.batch_size = batch_size
        self.max_seq_len = seq_len
        self.n_layers = num_layers
        self.n_heads = num_heads
        self.head_dim = head_dim
        self.k_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim)
        self.v_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim)
        self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32)

    def get_pos(self):
        return int(self.cache_seqlens[0].item())

    def update(self, layer_idx, k, v):
        t0 = self.get_pos()
        T = k.size(1)
        self.k_cache[layer_idx, :, t0:t0+T] = k
        self.v_cache[layer_idx, :, t0:t0+T] = v
        if layer_idx == self.n_layers - 1:
            self.cache_seqlens += T
        return self.k_cache[layer_idx, :, :t0+T], self.v_cache[layer_idx, :, :t0+T]

    def prefill(self, other):
        assert self.get_pos() == 0, "Cannot prefill non-empty cache"
        pos = other.get_pos()
        self.k_cache[:, :, :pos] = other.k_cache[:, :, :pos]
        self.v_cache[:, :, :pos] = other.v_cache[:, :, :pos]
        self.cache_seqlens.fill_(pos)'''
A2_M = '# your code: implement KVCache with (n_layers, B, T, H, D) layout, update(), and batch=1 prefill() clone\npass'
A2_CODE = A2_ANS + '\n'
V.step(
  kind='mac', id='a2', part='A', at='',
  title='KVCache prefill → clone & bit-exact decode parity',
  say='For parallel rollouts in RL &amp; chat, <code>nanochat/engine.py:L82-L138</code> runs a <strong>batch=1 prefill</strong> once, then calls <code>kv_cache_decode.prefill(kv_cache_prefill)</code> to broadcast the cached K/V across <code>num_samples</code> rows! Notice the FA3 layout: <code>(n_layers, B, T, H_kv, D)</code>. Verify cached step-by-step decode matches naive full-sequence causal attention within <code>1e-5</code>! See <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/kv-cache">kv-cache</a>.',
  given=HEAD + '''
def _causal_step(x, wq, wk, wv, kv=None, layer_idx=0):
    B, T, C = x.shape
    q = wq(x).view(B, T, 2, C // 2)
    k = wk(x).view(B, T, 2, C // 2)
    v = wv(x).view(B, T, 2, C // 2)
    if kv is not None:
        k, v = kv.update(layer_idx, k, v)
    q_, k_, v_ = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    scores = (q_ @ k_.transpose(-2, -1)) / math.sqrt(k.size(-1))
    if T > 1:
        m = torch.tril(torch.ones(T, k.size(1)))
        scores = scores.masked_fill(m == 0, float('-inf'))
    out = (F.softmax(scores, dim=-1) @ v_).transpose(1, 2).contiguous().view(B, T, C)
    return out
''',
  box=cut(A2_CODE, A2_ANS, A2_M),
  blanks=[(A2_M, A2_ANS)],
  hint='Advance <code>self.cache_seqlens += T</code> only on <code>layer_idx == self.n_layers - 1</code> so all layers read the same <code>t0</code>. In <code>prefill</code>, copy slice <code>[:, :, :pos]</code> (broadcasts batch=1 to <code>batch_size</code> automatically!) and call <code>self.cache_seqlens.fill_(pos)</code>.',
  holes='''        if layer_idx == self.n_layers - 1:
            self.cache_seqlens += ____
        return self.k_cache[layer_idx, :, :t0+T], self.v_cache[layer_idx, :, :t0+T]
    def prefill(self, other):
        pos = other.get_pos()
        self.k_cache[:, :, :pos] = other.k_cache[:, :, :pos]
        self.v_cache[:, :, :pos] = other.v_cache[:, :, :pos]
        self.cache_seqlens.fill_(____)''',
  checks='''
torch.manual_seed(9)
_x = torch.randn(1, 6, 16)
_wq, _wk, _wv = nn.Linear(16, 16, bias=False), nn.Linear(16, 16, bias=False), nn.Linear(16, 16, bias=False)
_ref = _causal_step(_x, _wq, _wk, _wv)
_c_pre = KVCache(1, 2, 4, 8, 1)
_o_pre = _causal_step(_x[:, :4], _wq, _wk, _wv, kv=_c_pre, layer_idx=0)
_c_dec = KVCache(3, 2, 8, 8, 1)
_c_dec.prefill(_c_pre)
_d4 = _causal_step(_x[:, 4:5].expand(3, -1, -1), _wq, _wk, _wv, kv=_c_dec, layer_idx=0)
_d5 = _causal_step(_x[:, 5:6].expand(3, -1, -1), _wq, _wk, _wv, kv=_c_dec, layer_idx=0)
_bad_nonempty = False
try:
    _c_dec.prefill(_c_pre)
except AssertionError:
    _bad_nonempty = True
_c_2l = KVCache(1, 2, 8, 8, 2)
_zk = torch.zeros(1, 3, 2, 8)
_c_2l.update(0, _zk, _zk)
_pos_after_l0 = _c_2l.get_pos()
_c_2l.update(1, _zk, _zk)
_pos_after_l1 = _c_2l.get_pos()
_chk('multi-layer KVCache advances cache_seqlens ONLY on final layer (0 -> 0 -> 3, not 6)', lambda: _pos_after_l0 == 0 and _pos_after_l1 == 3)
_chk('prefill() broadcasts batch=1 cache to 3 parallel rows at pos=4', lambda: _c_pre.get_pos() == 4 and _c_dec.get_pos() == 6 and _c_dec.k_cache.shape == (1, 3, 8, 2, 8))
_chk('cached decode steps match full-sequence causal attention within 1e-5', lambda: torch.allclose(_o_pre, _ref[:, :4], atol=1e-5) and torch.allclose(_d4[0:1], _ref[:, 4:5], atol=1e-5) and torch.allclose(_d5[2:3], _ref[:, 5:6], atol=1e-5))
_chk('prefill() rejects non-empty destination cache', lambda: _bad_nonempty)
''')

A3_ANS = '''def sdpa_three_case(q, k, v):
    # q: (B, H, Tq, D), k,v: (B, H, Tk, D) with Tk >= Tq
    Tq, Tk = q.size(2), k.size(2)
    assert Tk >= Tq
    if Tq == Tk:
        # Case 1: full prefill (square causal mask)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    elif Tq == 1:
        # Case 2: single-token decode (attends to ALL cached keys, no mask!)
        return F.scaled_dot_product_attention(q, k, v, is_causal=False)
    else:
        # Case 3: hybrid chunked prefill (1 < Tq < Tk): prefix is fully visible + causal tril on new Tq tokens
        prefix = Tk - Tq
        attn_mask = torch.zeros((Tq, Tk), dtype=torch.bool, device=q.device)
        attn_mask[:, :prefix] = True
        attn_mask[:, prefix:] = torch.tril(torch.ones((Tq, Tq), dtype=torch.bool, device=q.device))
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)'''
A3_M = '    # your code: handle all 3 SDPA regimes (Tq==Tk causal, Tq==1 unmasked, 1<Tq<Tk hybrid prefix+tril mask)\n    return None'
A3_CODE = A3_ANS + '\n'
V.step(
  kind='mac', id='a3', part='A', at='',
  title='3-case SDPA causal mask (prefill, Tq=1 decode & chunked 1<Tq<Tk)',
  say='Why does PyTorch\'s <code>is_causal=True</code> silently break during chunked prefill or multi-turn caching? Because PyTorch aligns <code>is_causal=True</code> to the <strong>top-left</strong> corner of a rectangular <code>(Tq, Tk)</code> matrix, masking out keys after index <code>0</code>! As explained in <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/kv-cache">kv-cache</a> and <a href="obsidian://open?vault=ml-wiki&file=wiki/sources/src-2025-sankalp-kv-cache">Sankalp\'s KV-cache deep dive</a>, cached SDPA has <strong>3 cases</strong>: (1) <code>Tq == Tk</code> → <code>is_causal=True</code>, (2) <code>Tq == 1</code> → <code>is_causal=False</code>, (3) <code>1 &lt; Tq &lt; Tk</code> → explicit boolean mask <code>[ones(Tq, Tk-Tq), tril(Tq, Tq)]</code>. Verify bit-exact parity with 1-shot full attention!',
  given=HEAD,
  box=cut(A3_CODE, A3_ANS, A3_M),
  blanks=[(A3_M, A3_ANS)],
  hint='When <code>1 &lt; Tq &lt; Tk</code>, set <code>prefix = Tk - Tq</code>, mark <code>attn_mask[:, :prefix] = True</code> (all prior cached tokens visible), and <code>attn_mask[:, prefix:] = torch.tril(torch.ones((Tq, Tq), dtype=torch.bool))</code>.',
  holes='''    if Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=____)
    elif Tq == 1:
        return F.scaled_dot_product_attention(q, k, v, is_causal=____)
    else:
        prefix = Tk - Tq
        attn_mask = torch.zeros((Tq, Tk), dtype=torch.bool, device=q.device)
        attn_mask[:, :prefix] = True
        attn_mask[:, prefix:] = torch.tril(torch.ones((Tq, Tq), dtype=torch.bool, device=q.device))
        return F.scaled_dot_product_attention(q, k, v, attn_mask=____)''',
  checks='''
torch.manual_seed(11)
_q = torch.randn(2, 3, 9, 8)
_k = torch.randn(2, 3, 9, 8)
_v = torch.randn(2, 3, 9, 8)
_full = F.scaled_dot_product_attention(_q, _k, _v, is_causal=True)
# Chunk 1 (prefill 4 tokens: Tq=Tk=4), Chunk 2 (chunked prefill 4 tokens: Tq=4, Tk=8!), Step 3 (decode 1 token: Tq=1, Tk=9)
_c1 = sdpa_three_case(_q[:, :, :4], _k[:, :, :4], _v[:, :, :4])
_c2 = sdpa_three_case(_q[:, :, 4:8], _k[:, :, :8], _v[:, :, :8])
_c3 = sdpa_three_case(_q[:, :, 8:9], _k[:, :, :9], _v[:, :, :9])
_wrong_causal = F.scaled_dot_product_attention(_q[:, :, 4:8], _k[:, :, :8], _v[:, :, :8], is_causal=True)
_chk('Case 1 (Tq==Tk=4) matches full causal attention exactly', lambda: _c1 is not None and torch.allclose(_c1, _full[:, :, :4], atol=1e-5))
_chk('Case 3 (1 < Tq=4 < Tk=8) matches full attention (where naive is_causal=True fails!)', lambda: _c2 is not None and torch.allclose(_c2, _full[:, :, 4:8], atol=1e-5) and not torch.allclose(_wrong_causal, _full[:, :, 4:8], atol=1e-2))
_chk('Case 2 (Tq=1, Tk=9) matches full attention on final token', lambda: _c3 is not None and torch.allclose(_c3, _full[:, :, 8:9], atol=1e-5))
''')

A4_ANS = '''class SmearKVCache:
    def __init__(self, batch_size, seq_len, n_embd):
        self.batch_size = batch_size
        self.max_seq_len = seq_len
        self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32)
        self.prev_embedding = torch.zeros(batch_size, 1, n_embd)

    def get_pos(self):
        return int(self.cache_seqlens[0].item())

    def advance(self, num_tokens):
        self.cache_seqlens += num_tokens

    def prefill(self, other):
        assert self.get_pos() == 0
        pos = other.get_pos()
        self.cache_seqlens.fill_(pos)
        self.prev_embedding.copy_(other.prev_embedding)

def cached_smear_forward(x, smear_gate, smear_lambda, kv_cache=None):
    # x: (B, T, C)
    B, T, C = x.shape
    if kv_cache is None:
        if T == 1:
            return x
        gate = smear_lambda * torch.sigmoid(smear_gate(x[:, 1:, :24]))
        return torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
    t0 = kv_cache.get_pos()
    if t0 == 0:
        # First chunk: position 0 has no previous token; positions 1..T-1 smear from x[:, :-1]
        if T > 1:
            gate = smear_lambda * torch.sigmoid(smear_gate(x[:, 1:, :24]))
            out = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:
            out = x
    else:
        # Cached continuation: prepend cached prev_embedding so x[:, 0] smears from the last token of the previous call!
        prev_seq = torch.cat([kv_cache.prev_embedding, x[:, :-1]], dim=1)
        gate = smear_lambda * torch.sigmoid(smear_gate(x[:, :, :24]))
        out = x + gate * prev_seq
    kv_cache.prev_embedding.copy_(x[:, -1:, :].detach())
    kv_cache.advance(T)
    return out'''
A4_M = '# your code: implement SmearKVCache (prev_embedding + advance(T) clock) and cached_smear_forward matching uncached smear bit-for-bit\npass'
A4_CODE = A4_ANS + '\n'
V.step(
  kind='mac', id='a4', part='A', at='',
  title='KVCache prev_embedding smear state & single-layer advance(T) clock',
  say='In <code>nanochat</code> HEAD <code>92d63d4</code> (<code>nanochat/gpt.py</code> &amp; <code>nanochat/engine.py</code>), bigram <strong>Smear</strong> mixes <code>x[t-1]</code> into <code>x[t]</code> — which breaks <code>T=1</code> cached decoding unless <code>KVCache</code> ALSO stores <strong><code>prev_embedding</code></strong> (the last raw token embedding before smear) and advances <code>cache_seqlens</code> once via <strong><code>advance(T)</code></strong>! Implement <code>SmearKVCache</code> and prove bit-exact parity across prefill → <code>prefill()</code> clone → token-by-token decode. See <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/kv-cache">kv-cache</a>.',
  given=HEAD,
  box=cut(A4_CODE, A4_ANS, A4_M),
  blanks=[(A4_M, A4_ANS)],
  hint='When <code>t0 &gt; 0</code>, build <code>prev_seq = torch.cat([kv_cache.prev_embedding, x[:, :-1]], dim=1)</code>, apply <code>out = x + gate * prev_seq</code>, then store <code>x[:, -1:, :].detach()</code> into <code>kv_cache.prev_embedding</code> and call <code>kv_cache.advance(T)</code>.',
  holes='''    else:
        prev_seq = torch.cat([kv_cache.____, x[:, :-1]], dim=1)
        gate = smear_lambda * torch.sigmoid(smear_gate(x[:, :, :24]))
        out = x + gate * prev_seq
    kv_cache.prev_embedding.copy_(x[:, -1:, :].detach())
    kv_cache.____(T)''',
  checks='''
torch.manual_seed(17)
_x = torch.randn(1, 7, 24)
_sg = nn.Linear(24, 1, bias=False)
_lam = torch.tensor(0.35)
_ref = cached_smear_forward(_x, _sg, _lam, kv_cache=None)
_kv_pre = SmearKVCache(1, 16, 24)
_o_pre = cached_smear_forward(_x[:, :4], _sg, _lam, kv_cache=_kv_pre)
_kv_dec = SmearKVCache(2, 16, 24)
_kv_dec.prefill(_kv_pre)
_o4 = cached_smear_forward(_x[:, 4:5].expand(2, -1, -1), _sg, _lam, kv_cache=_kv_dec)
_o56 = cached_smear_forward(_x[:, 5:7].expand(2, -1, -1), _sg, _lam, kv_cache=_kv_dec)
_chk('prefill(4) + clone(B=2) + decode(1) + chunk(2) advances pos 0 -> 4 -> 5 -> 7', lambda: _kv_pre.get_pos() == 4 and _kv_dec.get_pos() == 7)
_chk('cached smear matches uncached full-sequence smear bit-for-bit across all 7 tokens', lambda: torch.allclose(_o_pre, _ref[:, :4], atol=1e-5) and torch.allclose(_o4[0:1], _ref[:, 4:5], atol=1e-5) and torch.allclose(_o56[1:2], _ref[:, 5:7], atol=1e-5))
_chk('stored prev_embedding uses RAW x[:, -1:] (not already-smeared output!)', lambda: torch.allclose(_kv_dec.prev_embedding[0:1], _x[:, 6:7], atol=1e-6))
''')

A5_ANS = '''def kv_cache_memory_plan(n_layer, n_kv_head, head_dim, seq_len, batch_size=1, dtype_bytes=2, window_pattern="SSSL"):
    # Compute full-context KV bytes vs SSSL sliding-window KV bytes + 1024-token lazy growth capacity
    pat = window_pattern.upper()
    short_w = min(seq_len, -(-seq_len // 4 // 128) * 128)
    per_tok_layer = 2 * n_kv_head * head_dim * dtype_bytes * batch_size
    full_bytes = n_layer * seq_len * per_tok_layer
    eff_lens = [seq_len if (i == n_layer - 1 or pat[i % len(pat)] == "L") else short_w for i in range(n_layer)]
    sssl_bytes = sum(L * per_tok_layer for L in eff_lens)
    # Early nanochat lazy growth rounds capacity up to multiples of 1024
    grow_cap = ((seq_len + 1023) // 1024) * 1024
    return {
        'full_kv_mib': full_bytes / (1024 * 1024),
        'sssl_kv_mib': sssl_bytes / (1024 * 1024),
        'savings_pct': 100.0 * (1.0 - sssl_bytes / max(1, full_bytes)),
        'grow_cap_1024': grow_cap,
    }'''
A5_M = '    # your code: compute full vs SSSL sliding-window KV-cache MiB (last layer always L), savings_pct, and 1024-aligned growth capacity\n    return None'
A5_CODE = A5_ANS + '\n'
V.step(
  kind='mac', id='a5', part='A', at='',
  title='KV-cache memory math: SSSL sliding window & 1024-step growth',
  say='Long context makes the <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/kv-cache">KV cache</a> dominate VRAM and memory bandwidth: every layer stores <code>2 × B × T_eff × H_kv × D × dtype_bytes</code>. NanoChat\'s <strong><code>SSSL</code></strong> <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/attention-sinks-and-sliding-window">sliding window</a> caps 3 out of 4 layers at <code>short_w = ceil(seq_len/4, 128)</code> while keeping every 4th and the final layer at full <code>L</code> — cutting KV memory by &gt;50%! Also compute early nanochat\'s <code>1024</code>-aligned lazy allocation capacity.',
  given=HEAD,
  box=cut(A5_CODE, A5_ANS, A5_M),
  blanks=[(A5_M, A5_ANS)],
  hint='Per-layer per-token bytes = <code>2 * n_kv_head * head_dim * dtype_bytes * batch_size</code>. Layer <code>i</code> uses <code>seq_len</code> if <code>i == n_layer - 1</code> or <code>pat[i % len(pat)] == "L"</code>, else <code>short_w</code>.',
  holes='''    eff_lens = [seq_len if (i == n_layer - 1 or pat[i % len(pat)] == ____) else short_w for i in range(n_layer)]
    sssl_bytes = sum(L * per_tok_layer for L in eff_lens)
    grow_cap = ((seq_len + 1023) // ____) * 1024''',
  checks='''
import json as _ab_json
# d24-scale config: 24 layers, 12 kv heads, head_dim=128, seq_len=8192, batch=8, bf16 (2 bytes)
_m = kv_cache_memory_plan(24, 12, 128, 8192, batch_size=8, dtype_bytes=2, window_pattern="SSSL")
_m_odd = kv_cache_memory_plan(5, 4, 64, 1500, batch_size=1, dtype_bytes=2, window_pattern="SSSL")
# For 24 layers of SSSL: 6 L layers (8192) + 18 S layers (2048) -> avg len = (6*8192 + 18*2048)/24 = 3584 -> 56.25% savings!
_chk('24-layer SSSL cuts KV cache memory by exact 56.25% vs full attention', lambda: _m is not None and _close(_m['savings_pct'], 56.25, 1e-4) and _close(_m['full_kv_mib'], (24 * 2 * 12 * 128 * 2 * 8 * 8192) / (1024**2), 1e-3))
_chk('final layer forced to L on n_layer=5 (SSSL -> S,S,S,L,L) and 1500 rounds up to 2048', lambda: _m_odd is not None and _m_odd['grow_cap_1024'] == 2048 and _m_odd['savings_pct'] > 35.0 and _m_odd['savings_pct'] < 50.0)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "KV-Cache VRAM (24L, 12 KV heads, ctx=8192, B=8, bf16): Full vs SSSL",
        "subtitle": "3/4 short-window layers (T/4) + 1/4 full-context layers (last layer always L)",
        "metrics": [
            {"label": "Total KV cache footprint", "broken": round(_m['full_kv_mib'], 1), "fixed": round(_m['sssl_kv_mib'], 1), "unit": "MiB", "better": "low", "broken_label": "Full L×24", "fixed_label": "NanoChat SSSL"},
            {"label": "KV memory saved", "broken": 0.0, "fixed": round(_m['savings_pct'], 1), "unit": "%", "better": "high", "broken_label": "Full L×24", "fixed_label": "NanoChat SSSL"},
        ],
        "note": "Combined with GQA, SSSL halves decode KV bandwidth without losing long-range recall on L layers.",
    }, allow_nan=False))
''')

# =============================================================================
# PART B — Tool-Use State Machine & Execution Sandbox (b1..b3)
# =============================================================================

B1_ANS = '''from collections import deque

def step_row_state(state, sampled_token, tokenizer, calc_fn):
    p_s = tokenizer.encode_special("<|python_start|>")
    p_e = tokenizer.encode_special("<|python_end|>")
    o_s = tokenizer.encode_special("<|output_start|>")
    o_e = tokenizer.encode_special("<|output_end|>")
    a_e = tokenizer.encode_special("<|assistant_end|>")
    bos = tokenizer.get_bos_token_id()

    is_forced = len(state['forced_tokens']) > 0
    mask = 0 if is_forced else 1
    nxt = state['forced_tokens'].popleft() if is_forced else sampled_token
    state['current_tokens'].append(nxt)

    if nxt == a_e or nxt == bos:
        state['completed'] = True
    if nxt == p_s:
        state['in_python_block'] = True
        state['python_expr_tokens'] = []
    elif nxt == p_e and state['in_python_block']:
        state['in_python_block'] = False
        if state['python_expr_tokens']:
            expr = tokenizer.decode(state['python_expr_tokens'])
            result = calc_fn(expr)
            if result is not None:
                state['forced_tokens'].append(o_s)
                state['forced_tokens'].extend(tokenizer.encode(str(result)))
                state['forced_tokens'].append(o_e)
        state['python_expr_tokens'] = []
    elif state['in_python_block']:
        state['python_expr_tokens'].append(nxt)
    return nxt, mask'''
B1_M = '# your code: step Engine RowState machine — pop forced_tokens with mask=0, trigger calc_fn on <|python_end|>\npass'
B1_CODE = TINY_TOK_DEF + CALC_HELPER + '''
''' + B1_ANS + '\n'
V.step(
  kind='mac', id='b1', part='B', at='',
  title='RowState tool-use state machine (forced tokens, mask=0)',
  say='Look at how cleanly <code>nanochat/engine.py:L160-L275</code> fuses tool calls right into token-by-token decoding! On <code>&lt;|python_start|&gt;</code>, <code>RowState</code> begins buffering expression tokens; on <code>&lt;|python_end|&gt;</code>, it invokes <code>use_calculator(expr)</code> and pushes <code>[&lt;|output_start|&gt;, *result_tokens, &lt;|output_end|&gt;]</code> onto <code>forced_tokens</code>. Subsequent steps pop forced tokens with <strong><code>mask=0</code></strong> so RL never trains on Python\'s output! See <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/tool-use">tool-use</a>.',
  given=HEAD,
  box=cut(B1_CODE, B1_ANS, B1_M),
  blanks=[(B1_M, B1_ANS)],
  hint='Check <code>is_forced = len(state["forced_tokens"]) &gt; 0</code> first. Forced tokens get <code>mask=0</code> and are popped via <code>popleft()</code>; sampled tokens get <code>mask=1</code>.',
  holes='''    is_forced = len(state['forced_tokens']) > 0
    mask = 0 if is_forced else 1
    nxt = state['forced_tokens'].____() if is_forced else sampled_token
    ...
    if result is not None:
        state['forced_tokens'].append(o_s)
        state['forced_tokens'].extend(tokenizer.encode(str(result)))
        state['forced_tokens'].append(o_e)''',
  checks='''
_tok = MiniTokenizer()
_st = {'current_tokens': [], 'forced_tokens': deque(), 'in_python_block': False, 'python_expr_tokens': [], 'completed': False}
_stream = [_tok.encode_special("<|python_start|>")] + _tok.encode("12+30") + [_tok.encode_special("<|python_end|>")]
_emitted, _masks = [], []
for _t in _stream:
    _nt, _mk = step_row_state(_st, _t, _tok, use_calculator)
    _emitted.append(_nt); _masks.append(_mk)
while _st['forced_tokens']:
    _nt, _mk = step_row_state(_st, 99, _tok, use_calculator)
    _emitted.append(_nt); _masks.append(_mk)
_nt_end, _mk_end = step_row_state(_st, _tok.encode_special("<|assistant_end|>"), _tok, use_calculator)
_emitted.append(_nt_end); _masks.append(_mk_end)
_os, _oe = _tok.encode_special("<|output_start|>"), _tok.encode_special("<|output_end|>")
_i_os, _i_oe = _emitted.index(_os), _emitted.index(_oe)
_chk('injects <|output_start|> 42 <|output_end|> after <|python_end|>', lambda: _tok.decode(_emitted[_i_os+1:_i_oe]).strip() == "42")
_chk('all forced tool-output tokens have mask=0, sampled tokens have mask=1', lambda: all(m == 0 for m in _masks[_i_os:_i_oe+1]) and all(m == 1 for m in _masks[:_i_os]) and _masks[-1] == 1)
_chk('marks state completed=True on <|assistant_end|>', lambda: _st['completed'] is True)
''')

B2_ANS = '''import subprocess, sys, tempfile

GUARD = """
import faulthandler, builtins, os, shutil, subprocess, sys
faulthandler.disable()
builtins.exit = None; builtins.quit = None; builtins.help = None
os.environ["OMP_NUM_THREADS"] = "1"
for name in ("kill", "system", "remove", "unlink", "fork", "chmod", "chown"):
    setattr(os, name, None)
shutil.rmtree = None
subprocess.Popen = None
"""

def execute_code_mini(code, timeout=2.0):
    program = GUARD + f"\\nexec(compile({code!r}, '<llm>', 'exec'), {{'__name__': '__main__'}})\\n"
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-c", program],
                cwd=tmpdir, env={"PATH": "/usr/bin:/bin"},
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {'success': False, 'stdout': '', 'error': 'timeout', 'timeout': True}
    err = None if proc.returncode == 0 else (proc.stderr.strip().splitlines() or ['Execution failed'])[-1]
    return {'success': proc.returncode == 0, 'stdout': proc.stdout, 'error': err, 'timeout': False}

def inference_arithmetic(n_matmul_params, n_layer, n_head, n_kv_head, head_dim, context_len, dtype_bytes=2, batch_size=1, peak_bw_gbps=3350.0, step_ms=10.0):
    attn_flops = 4 * n_layer * n_head * head_dim * context_len
    decode_flops_per_tok = 2 * n_matmul_params + attn_flops
    weight_bytes = n_matmul_params * dtype_bytes
    kv_bytes_per_tok = n_layer * 2 * n_kv_head * head_dim * dtype_bytes
    kv_read = kv_bytes_per_tok * context_len * batch_size
    total_bytes = weight_bytes + kv_read
    ai = (decode_flops_per_tok * batch_size) / max(total_bytes, 1)
    achieved_gbps = (total_bytes / (step_ms / 1000.0)) / 1e9
    mbu = achieved_gbps / peak_bw_gbps
    return {'kv_bytes_per_tok': kv_bytes_per_tok, 'arithmetic_intensity': ai, 'mbu': mbu, 'total_bytes': total_bytes}'''
B2_M = '# your code: implement hardened subprocess execute_code_mini (nanochat/execution.py) + inference_arithmetic / MBU (infer_bench.py)\npass'
B2_CODE = B2_ANS + '\n'
V.step(
  kind='mac', id='b2', part='B', at='',
  title='Hardened execution sandbox + decode arithmetic intensity & MBU',
  say='Two July 2026 NanoChat commits in one step! <strong><code>f4f69f9</code></strong> shortened <code>nanochat/execution.py</code> to 134 LOC (fresh subprocess in <code>TemporaryDirectory</code>, scrubbed env, disabled destructive <code>os</code>/<code>subprocess</code> calls, hard timeout kill — <em>explicitly not kernel-level isolation</em>; see <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/execution-sandbox">execution-sandbox</a>). And <strong><code>eb16d01</code></strong> added <code>scripts/infer_bench.py</code> measuring <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/decode-arithmetic-intensity">decode arithmetic intensity</a> &amp; <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/serving-latency-metrics">MBU</a>. See <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/transformer-inference-arithmetic">transformer-inference-arithmetic</a>.',
  given=HEAD,
  box=cut(B2_CODE, B2_ANS, B2_M),
  blanks=[(B2_M, B2_ANS)],
  hint='Use <code>subprocess.run([sys.executable, "-c", program], cwd=tmpdir, env={"PATH": "/usr/bin:/bin"}, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)</code>. For decode, <code>weight_bytes = n_matmul_params * dtype_bytes</code> is read ONCE across the batch, multiplying arithmetic intensity by <code>batch_size</code>!',
  holes='''    total_bytes = n_matmul_params * dtype_bytes + kv_bytes_per_tok * context_len * batch_size
    ai = (decode_flops_per_tok * ____) / max(total_bytes, 1)
    mbu = ((total_bytes / (step_ms / 1000.0)) / 1e9) / peak_bw_gbps''',
  checks='''
import json as _ab_json
_ok = execute_code_mini("print(sum(range(10)))")
_blk = execute_code_mini("import os; os.system('echo oops')")
_tmo = execute_code_mini("while True: pass", timeout=0.3)
_b1 = inference_arithmetic(124_000_000, 12, 12, 12, 64, 1024, dtype_bytes=2, batch_size=1, peak_bw_gbps=3350.0, step_ms=0.12)
_b16 = inference_arithmetic(124_000_000, 12, 12, 12, 64, 1024, dtype_bytes=2, batch_size=16, peak_bw_gbps=3350.0, step_ms=0.45)
_chk('sandbox runs clean code and captures stdout', lambda: _ok['success'] and _ok['stdout'].strip() == '45')
_chk('sandbox blocks os.system via GUARD', lambda: (not _blk['success']) and _blk['error'] is not None)
_chk('sandbox kills infinite loop on timeout', lambda: (not _tmo['success']) and _tmo['timeout'] is True)
_b1_kv_tok = 12 * 2 * 12 * 64 * 2
_b1_w_bytes = 124_000_000 * 2
_b1_tot_ref = _b1_w_bytes + _b1_kv_tok * 1024 * 1
_b1_flops_ref = 2 * 124_000_000 + 4 * 12 * 12 * 64 * 1024
_b1_ai_ref = _b1_flops_ref / _b1_tot_ref
_b1_mbu_ref = ((_b1_tot_ref / (0.12 / 1000.0)) / 1e9) / 3350.0
_chk('exact decode total_bytes, arithmetic_intensity, MBU, and batching speedup (B=1->16 > 5x)', lambda: _b1['total_bytes'] == _b1_tot_ref and _close(_b1['arithmetic_intensity'], _b1_ai_ref, 1e-4) and _close(_b1['mbu'], _b1_mbu_ref, 1e-4) and _b16['arithmetic_intensity'] / _b1['arithmetic_intensity'] > 5.0 and _b1['kv_bytes_per_tok'] == _b1_kv_tok)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Decode Regime (124M bf16, ctx=1024): Batch=1 vs Batch=16",
        "subtitle": "nanochat/gpt.py:L351-L388 & scripts/infer_bench.py — weights read once per step!",
        "metrics": [
            {"label": "Arithmetic Intensity", "broken": round(_b1['arithmetic_intensity'], 2), "fixed": round(_b16['arithmetic_intensity'], 2), "unit": "FLOP/B", "better": "high", "broken_label": "batch=1 (bandwidth-bound)", "fixed_label": "batch=16 (batched)"},
        ],
        "note": "Batch=1 decode does ~1 FLOP/byte on H100 (needs ~295 FLOP/byte to saturate tensor cores!).",
    }, allow_nan=False))
''')

B3_ANS = '''def dispatch_nanochat_tool(mode, payload, platform_name='darwin'):
    # Two distinct execution surfaces in karpathy/nanochat:
    # 1) 'chat_tool' (engine.py): restricted in-process use_calculator() — NO arbitrary defs/imports!
    # 2) 'humaneval' (tasks/humaneval.py -> execution.py): subprocess sandbox; RLIMIT_AS/DATA skipped on darwin!
    if mode == 'chat_tool':
        val = use_calculator(payload)
        return {
            'backend': 'use_calculator',
            'ok': val is not None,
            'result': val,
            'rlimit_enforced': False,
        }
    elif mode == 'humaneval':
        is_darwin = str(platform_name).lower().startswith('darwin')
        rlimit_enforced = not is_darwin
        # Run in clean isolated namespace for deterministic CPU check
        ns = {}
        try:
            exec(compile(payload, '<humaneval>', 'exec'), {'__builtins__': {'range': range, 'len': len, 'sum': sum, 'int': int, 'abs': abs}}, ns)
            ok = True
            err = None
        except Exception as e:
            ok = False
            err = type(e).__name__
        return {
            'backend': 'execution_subprocess',
            'ok': ok,
            'error': err,
            'rlimit_enforced': rlimit_enforced,
        }
    raise ValueError(mode)'''
B3_M = '    # your code: route chat_tool -> use_calculator vs humaneval -> execution_subprocess, noting macOS darwin skips rlimit\n    return None'
B3_CODE = CALC_HELPER + '''
''' + B3_ANS + '\n'
V.step(
  kind='mac', id='b3', part='B', at='',
  title='Runtime use_calculator vs. HumanEval execution.py & macOS rlimit caveat',
  say='A common mistake in third-party walkthroughs (see <a href="obsidian://open?vault=ml-wiki&file=wiki/sources/src-2025-learnopencv-nanochat">LearnOpenCV fact-check</a>) is conflating <code>nanochat/engine.py</code> with <code>nanochat/execution.py</code>! At chat runtime, <code>&lt;|python_start|&gt;</code> calls ONLY the restricted in-process <code>use_calculator()</code> (arithmetic + <code>.count()</code>). <code>execution.py</code> is called ONLY by <code>tasks/humaneval.py:L95</code> — and explicitly <strong>skips <code>resource.setrlimit(RLIMIT_AS)</code> on macOS (<code>darwin</code>)</strong> because Darwin\'s virtual-memory accounting kills Python immediately! See <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/execution-sandbox">execution-sandbox</a>.',
  given=HEAD,
  box=cut(B3_CODE, B3_ANS, B3_M),
  blanks=[(B3_M, B3_ANS)],
  hint='Route <code>mode == "chat_tool"</code> strictly through <code>use_calculator(payload)</code> (so <code>def f(): return 1</code> returns <code>ok=False</code>!). For <code>mode == "humaneval"</code>, set <code>rlimit_enforced = not platform_name.lower().startswith("darwin")</code>.',
  holes='''    if mode == 'chat_tool':
        val = use_calculator(payload)
        return {'backend': 'use_calculator', 'ok': val is not None, 'result': val, 'rlimit_enforced': False}
    elif mode == 'humaneval':
        rlimit_enforced = not str(platform_name).lower().startswith(____)''',
  checks='''
_c_ok = dispatch_nanochat_tool('chat_tool', '12 * 5 + 4')
_c_def = dispatch_nanochat_tool('chat_tool', 'def add(a,b): return a+b')
_h_mac = dispatch_nanochat_tool('humaneval', 'def add(a,b): return a+b\\nassert add(2,3)==5', platform_name='darwin')
_h_lin = dispatch_nanochat_tool('humaneval', 'def add(a,b): return a+b\\nassert add(2,3)==5', platform_name='linux')
_h_fail = dispatch_nanochat_tool('humaneval', 'assert 1 == 2', platform_name='linux')
_chk('chat_tool evaluates arithmetic via use_calculator and rejects arbitrary def code', lambda: _c_ok is not None and _c_ok['backend'] == 'use_calculator' and _c_ok['ok'] and _c_ok['result'] == 64 and not _c_def['ok'])
_chk('humaneval executes multi-line functions + assertions and reports failure on bad assert', lambda: _h_mac['backend'] == 'execution_subprocess' and _h_mac['ok'] and not _h_fail['ok'] and _h_fail['error'] == 'AssertionError')
_chk('rlimit_enforced is True on linux and False on macOS darwin', lambda: _h_lin['rlimit_enforced'] is True and _h_mac['rlimit_enforced'] is False)
''')

# =============================================================================
# PART C — Evaluation, Multi-Turn CLI Chat & Full-Stack Capstone (c1..c4)
# =============================================================================

C1_ANS = '''def categorical_eval_and_chatcore(logits, letter_ids, gold_idx, task_results, baselines=None):
    if baselines is None:
        baselines = {'ARC-Easy': 0.25, 'ARC-Challenge': 0.25, 'MMLU': 0.25, 'GSM8K': 0.0, 'HumanEval': 0.0}
    focus = logits[:, letter_ids]
    pred_idx = focus.argmax(dim=-1)
    cat_acc = (pred_idx == torch.as_tensor(gold_idx)).float().mean().item()
    centered = [(task_results[t] - baselines[t]) / (1.0 - baselines[t]) for t in baselines]
    chatcore = sum(centered) / len(centered)
    return cat_acc, chatcore'''
C1_M = '    # your code: clamp logits to letter_ids for single-pass MC accuracy, then compute baseline-centered ChatCORE\n    return None'
C1_CODE = C1_ANS + '\n'
V.step(
  kind='mac', id='c1', part='C', at='',
  title='Categorical eval & ChatCORE centered mean',
  say='<code>scripts/chat_eval.py:L87-L152, L202-L238</code> evaluates multiple-choice tasks (<code>ARC-Easy</code>, <code>ARC-Challenge</code>, <code>MMLU</code>) in <strong>one forward pass</strong> by clamping logits at the answer position to <code>A/B/C/D</code> token IDs. Combined with generative <code>GSM8K</code> and <code>HumanEval</code>, <strong>ChatCORE</strong> normalizes each task by its random baseline (<code>0.25</code> for MC, <code>0.0</code> for open-ended) so <code>0</code> = random and <code>1</code> = perfect! See <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/benchmark-verification">benchmark-verification</a>.',
  given=HEAD,
  box=cut(C1_CODE, C1_ANS, C1_M),
  blanks=[(C1_M, C1_ANS)],
  hint='Slice <code>focus = logits[:, letter_ids]</code>, take <code>argmax(dim=-1)</code>. For ChatCORE: <code>sum((acc - b) / (1 - b) for t in baselines) / len(baselines)</code>.',
  holes='''    focus = logits[:, ____]
    pred_idx = focus.argmax(dim=-1)
    centered = [(task_results[t] - baselines[t]) / (1.0 - baselines[t]) for t in baselines]
    chatcore = sum(centered) / len(centered)''',
  checks='''
_lg = torch.tensor([
    [99.0, 0.0, 1.0, 0.0, 5.0, 0.0, 2.0, 0.0, 0.0, 0.0],
    [99.0, 0.0, 1.0, 0.0, 2.0, 0.0, 7.0, 0.0, 0.0, 0.0],
    [99.0, 0.0, 6.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0],
])
_acc_mc, _cc_rand = categorical_eval_and_chatcore(_lg, [2, 4, 6, 8], [1, 2, 2], {'ARC-Easy': 0.25, 'ARC-Challenge': 0.25, 'MMLU': 0.25, 'GSM8K': 0.0, 'HumanEval': 0.0})
_, _cc_perf = categorical_eval_and_chatcore(_lg, [2, 4, 6, 8], [1, 2, 2], {'ARC-Easy': 1.0, 'ARC-Challenge': 1.0, 'MMLU': 1.0, 'GSM8K': 1.0, 'HumanEval': 1.0})
_, _cc_mid = categorical_eval_and_chatcore(_lg, [2, 4, 6, 8], [1, 2, 2], {'ARC-Easy': 0.625, 'ARC-Challenge': 0.625, 'MMLU': 0.625, 'GSM8K': 0.5, 'HumanEval': 0.5})
_chk('clamping to letter_ids ignores huge irrelevant token 0 -> acc=2/3 (unclamped gets 0.0)', lambda: _close(_acc_mc, 2/3, 1e-6))
_chk('ChatCORE maps random baseline -> 0.0, mid -> 0.5, perfect -> 1.0', lambda: _close(_cc_rand, 0.0, 1e-6) and _close(_cc_mid, 0.5, 1e-6) and _close(_cc_perf, 1.0, 1e-6))
''')

C2_ANS = '''def run_chat_cli_turns(tokenizer, turns, gen_fn):
    bos = tokenizer.get_bos_token_id()
    u_s, u_e = tokenizer.encode_special("<|user_start|>"), tokenizer.encode_special("<|user_end|>")
    a_s, a_e = tokenizer.encode_special("<|assistant_start|>"), tokenizer.encode_special("<|assistant_end|>")
    conv_tokens = [bos]
    for user_input in turns:
        cmd = user_input.strip().lower()
        if cmd in ('quit', 'exit'):
            break
        if cmd == 'clear':
            conv_tokens = [bos]
            continue
        if not user_input.strip():
            continue
        conv_tokens.append(u_s)
        conv_tokens.extend(tokenizer.encode(user_input))
        conv_tokens.append(u_e)
        conv_tokens.append(a_s)
        resp = list(gen_fn(conv_tokens))
        if not resp or resp[-1] != a_e:
            resp.append(a_e)
        conv_tokens.extend(resp)
    return conv_tokens'''
C2_M = '    # your code: maintain conversation_tokens across turns, handle clear/quit, append missing <|assistant_end|>\n    return None'
C2_CODE = TINY_TOK_DEF + '''
''' + C2_ANS + '\n'
V.step(
  kind='here', id='c2', part='C', at='',
  title='Multi-turn chat_cli token loop & truncation guard',
  say='Note commit <strong><code>da32e1d</code></strong>: Karpathy deleted <code>scripts/chat_web.py</code> and <code>nanochat/ui.html</code> (~1,169 LOC) — <strong><code>scripts/chat_cli.py</code></strong> (just 100 LOC!) is now the live chat loop. It keeps <code>conversation_tokens = [bos]</code>, handles <code>clear</code>/<code>quit</code>/<code>exit</code>, appends <code>user_start + enc(msg) + user_end + assistant_start</code>, streams tokens, and appends a missing <strong><code>&lt;|assistant_end|&gt;</code></strong> whenever <code>max_tokens</code> truncates a reply so the next turn stays valid!',
  box=cut(C2_CODE, C2_ANS, C2_M),
  blanks=[(C2_M, C2_ANS)],
  hint='If <code>not resp or resp[-1] != a_e</code>, append <code>a_e</code> before extending <code>conv_tokens</code>. On <code>"clear"</code>, reset <code>conv_tokens = [bos]</code>.',
  holes='''        if cmd == 'clear':
            conv_tokens = [____]
            continue
        ...
        if not resp or resp[-1] != ____:
            resp.append(____)
        conv_tokens.extend(resp)''',
  checks='''
_tok = MiniTokenizer()
_ae = _tok.encode_special("<|assistant_end|>")
_us = _tok.encode_special("<|user_start|>")
_calls = []
def _mock_gen(ctx):
    _calls.append(list(ctx))
    if len(_calls) == 1:
        return _tok.encode("Hello") + [_ae]
    return _tok.encode("blue")
_final = run_chat_cli_turns(_tok, ["hi", "why", "quit", "ignored"], _mock_gen)
_n_calls_turn = len(_calls)
_ctx_grew = len(_calls) == 2 and len(_calls[1]) > len(_calls[0])
_cleared = run_chat_cli_turns(_tok, ["hi", "clear", "hi"], _mock_gen)
_chk('preserves turn 1 context when calling turn 2 and stops on quit', lambda: _n_calls_turn == 2 and _ctx_grew)
_chk('truncation guard appends missing <|assistant_end|> at end of turn 2', lambda: _final[-1] == _ae and _final.count(_ae) == 2 and _final.count(_us) == 2)
_chk('clear resets conversation_tokens back to [bos]', lambda: _cleared[0] == _tok.get_bos_token_id() and _cleared.count(_us) == 1)
''')

C3_ANS = '''def simulate_multiturn_kv_vs_reprefill(turn_token_counts, max_seq_len=256):
    # Each entry in turn_token_counts is (user_toks, asst_toks) for one turn.
    # Naive chat_cli re-prefills full conversation_tokens from scratch on every turn -> O(N^2) prefill tokens!
    # Persistent prefix-cached chat appends only the new tokens -> O(N), evicting oldest full turns if > max_seq_len.
    naive_prefill_toks = 0
    cached_prefill_toks = 0
    history = []  # list of (u, a) turn tuples currently in context
    bos = 1
    evictions = 0
    for u, a in turn_token_counts:
        # Naive re-prefills bos + all past turns + new user turn before decoding 'a' tokens
        cur_total = bos + sum(pu + pa for pu, pa in history) + u
        while cur_total + a > max_seq_len and history:
            history.pop(0)
            evictions += 1
            cur_total = bos + sum(pu + pa for pu, pa in history) + u
        naive_prefill_toks += cur_total
        # Cached only prefills (bos if first/evicted, else just new u); if evicted, must re-prefill remaining window
        if cached_prefill_toks == 0:
            cached_prefill_toks += bos + u
        else:
            cached_prefill_toks += u
        history.append((u, a))
    final_len = bos + sum(pu + pa for pu, pa in history)
    return {
        'naive_prefill_toks': naive_prefill_toks,
        'cached_prefill_toks': cached_prefill_toks,
        'speedup': naive_prefill_toks / max(1, cached_prefill_toks),
        'evictions': evictions,
        'final_len': final_len,
    }'''
C3_M = '    # your code: compare O(N^2) full re-prefill vs O(N) KV prefix reuse across turns, evicting oldest full turns when > max_seq_len\n    return None'
C3_CODE = C3_ANS + '\n'
V.step(
  kind='mac', id='c3', part='C', at='',
  title='Multi-turn KV prefix reuse vs. re-prefill & context overflow guard',
  say='Notice a subtle real limitation of <code>scripts/chat_cli.py</code>: every turn passes the entire growing <code>conversation_tokens</code> into <code>Engine.generate()</code>, re-prefilling the whole chat history from scratch ($O(N^2)$ prefill work across $N$ turns!). Production servers persist the <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/kv-cache">KV cache</a> across turns (prefix caching → $O(N)$ prefill!) and guard against <code>max_seq_len</code> overflow by dropping oldest complete <code>(user, assistant)</code> pairs while keeping <code>&lt;|bos|&gt;</code>. See <a href="obsidian://open?vault=ml-wiki&file=wiki/concepts/serving-latency-metrics">serving-latency-metrics</a>.',
  given=HEAD,
  box=cut(C3_CODE, C3_ANS, C3_M),
  blanks=[(C3_M, C3_ANS)],
  hint='Before each turn <code>(u, a)</code>, compute <code>cur_total = 1 + sum(pu + pa for pu, pa in history) + u</code>. While <code>cur_total + a &gt; max_seq_len and history</code>, pop <code>history.pop(0)</code> and increment <code>evictions</code>. Add <code>cur_total</code> to naive prefill vs just <code>u</code> (plus <code>1</code> on turn 0) to cached prefill.',
  holes='''        while cur_total + a > max_seq_len and history:
            history.pop(____)
            evictions += 1
            cur_total = bos + sum(pu + pa for pu, pa in history) + u
        naive_prefill_toks += cur_total
        cached_prefill_toks += (bos + u) if cached_prefill_toks == 0 else ____''',
  checks='''
import json as _ab_json
_turns_fit = [(20, 40), (25, 45), (30, 50), (20, 30)]  # total = 1 + 60 + 70 + 80 + 50 = 261 <= 512
_r_fit = simulate_multiturn_kv_vs_reprefill(_turns_fit, max_seq_len=512)
# Naive prefill: (1+20) + (1+60+25) + (1+130+30) + (1+210+20) = 21 + 86 + 161 + 231 = 499
# Cached prefill: (1+20) + 25 + 30 + 20 = 96 -> speedup = 499 / 96 = 5.198x!
_r_ev = simulate_multiturn_kv_vs_reprefill([(30, 50), (30, 50), (30, 50)], max_seq_len=180)
# Turn1: 81 <= 180; Turn2: 161 <= 180; Turn3: 161+80=241 > 180 -> evicts turn1 -> 161 <= 180 (1 eviction)
_chk('4-turn fit case computes exact naive=499 vs cached=96 prefill tokens (> 5x speedup, 0 evictions)', lambda: _r_fit is not None and _r_fit['naive_prefill_toks'] == 499 and _r_fit['cached_prefill_toks'] == 96 and _r_fit['evictions'] == 0 and _r_fit['final_len'] == 261 and _r_fit['speedup'] > 5.0)
_chk('overflow guard evicts oldest complete turn while preserving <|bos|> and <= max_seq_len', lambda: _r_ev is not None and _r_ev['evictions'] == 1 and _r_ev['final_len'] == 161 and _r_ev['final_len'] <= 180)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "4-Turn Chat Prefill Tokens: Re-Prefill (chat_cli) vs KV Prefix Reuse",
        "subtitle": "4 turns of (20-30 user, 30-50 asst) tokens within max_seq_len=512",
        "metrics": [
            {"label": "Total prefill tokens processed", "broken": _r_fit['naive_prefill_toks'], "fixed": _r_fit['cached_prefill_toks'], "unit": "tok", "better": "low", "broken_label": "Naive re-prefill O(N²)", "fixed_label": "KV prefix cache O(N)"},
            {"label": "Prefill compute reduction", "broken": 1.0, "fixed": round(_r_fit['speedup'], 2), "unit": "×", "better": "high", "broken_label": "Baseline", "fixed_label": "Prefix cache"},
        ],
        "note": "Reusing cached K/V across turns turns quadratic TTFT growth into O(new user tokens).",
    }, allow_nan=False))
''')

C4_ANS = '''def run_tiny_nanochat_capstone(pretrain_steps=15, sft_steps=25, rl_steps=12):
    torch.manual_seed(1)
    V = 13
    tok_emb = nn.Embedding(V, 16)
    pos_emb = nn.Embedding(8, 16)
    attn_q = nn.Linear(16, 16, bias=False)
    attn_k = nn.Linear(16, 16, bias=False)
    attn_v = nn.Linear(16, 16, bias=False)
    lm_head = nn.Linear(16, V, bias=False)
    params = [tok_emb.weight, pos_emb.weight, attn_q.weight, attn_k.weight, attn_v.weight, lm_head.weight]

    def fwd(ids):
        B, T = ids.shape
        x = tok_emb(ids) + pos_emb(torch.arange(T))
        q, k, v = attn_q(x), attn_k(x), attn_v(x)
        s = (q @ k.transpose(-2, -1)) / 4.0
        s = s.masked_fill(torch.tril(torch.ones(T, T)) == 0, float('-inf'))
        h = F.softmax(s, dim=-1) @ v
        return lm_head(F.rms_norm(x + h, (16,)))

    opt = torch.optim.Adam(params, lr=0.05)
    docs = torch.tensor([[0, 5, 10, 6, 11, 7], [0, 7, 12, 8, 9, 5]])
    base_loss = float('nan')
    for _ in range(pretrain_steps):
        lg = fwd(docs[:, :-1])
        loss = F.cross_entropy(lg.reshape(-1, V), docs[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        base_loss = loss.item()

    convs = torch.tensor([
        [0, 1, 5, 2, 3, 9, 4],
        [0, 1, 6, 2, 3, 10, 4],
        [0, 1, 7, 2, 3, 11, 4],
        [0, 1, 8, 2, 3, 12, 4],
    ])
    cmask = torch.tensor([[0, 0, 0, 0, 0, 1, 1]] * 4)
    sft_tgt = convs[:, 1:].clone()
    sft_tgt[cmask[:, 1:] == 0] = -1
    opt = torch.optim.Adam(params, lr=0.04)
    with torch.no_grad():
        sft_loss = F.cross_entropy(fwd(convs[:, :-1]).reshape(-1, V), sft_tgt.reshape(-1), ignore_index=-1).item()
    for _ in range(sft_steps):
        lg = fwd(convs[:, :-1])
        loss = F.cross_entropy(lg.reshape(-1, V), sft_tgt.reshape(-1), ignore_index=-1)
        opt.zero_grad(); loss.backward(); opt.step()
        sft_loss = loss.item()

    def eval_chat():
        ok = 0
        with torch.no_grad():
            for p_tok, a_tok in [(5, 9), (6, 10), (7, 11), (8, 12)]:
                prefix = torch.tensor([[0, 1, p_tok, 2, 3]])
                p1 = fwd(prefix)[:, -1].argmax(-1).item()
                p2 = fwd(torch.cat([prefix, torch.tensor([[p1]])], dim=1))[:, -1].argmax(-1).item()
                if p1 == a_tok and p2 == 4:
                    ok += 1
        return ok / 4.0

    sft_acc = eval_chat()
    opt = torch.optim.Adam(params, lr=0.02)
    for step in range(rl_steps):
        idx = step % 4
        prefix = convs[idx:idx+1, :5].expand(8, -1)
        a_true = convs[idx, 5].item()
        lg1 = fwd(prefix)[:, -1]
        a1 = torch.multinomial(F.softmax(lg1, dim=-1), 1)
        lg2 = fwd(torch.cat([prefix, a1], dim=1))[:, -1]
        a2 = torch.multinomial(F.softmax(lg2, dim=-1), 1)
        rew = ((a1.squeeze(-1) == a_true) & (a2.squeeze(-1) == 4)).float()
        adv = rew - rew.mean()
        lp = F.log_softmax(lg1, -1).gather(-1, a1).squeeze(-1) + F.log_softmax(lg2, -1).gather(-1, a2).squeeze(-1)
        loss = -(lp * adv).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    rl_acc = eval_chat()
    return {'base_loss': round(base_loss, 4), 'sft_loss': round(sft_loss, 4), 'sft_acc': sft_acc, 'rl_acc': rl_acc}'''
C4_M = '    # your code: wire all 3 textbook stages (pretrain -> masked SFT -> verifiable RL) and return stage metrics\n    return None'
C4_CODE = C4_ANS + '\n'
V.step(
  kind='mac', id='c4', part='C', at='3:21:46',
  title='Capstone: end-to-end tiny NanoChat (pretrain → SFT → RL → chat)',
  say='Grand summary (<code>3:21:46</code>): remember Karpathy\'s textbook analogy from <a href="obsidian://open?vault=ml-wiki&file=wiki/sources/src-2025-deep-dive-llms">Deep Dive into LLMs</a> — (1) <strong>Pretraining</strong> reads background exposition (unmasked next-token loss), (2) <strong>SFT</strong> studies worked examples (assistant-only <code>mask[:, 1:]</code>), and (3) <strong>RL</strong> drills practice problems (verifiable reward, centered <code>r - μ</code>). Watch all three stages turn a random tiny Transformer into an exact chat assistant in under 1 second on CPU!',
  given=HEAD,
  box=cut(C4_CODE, C4_ANS, C4_M),
  blanks=[(C4_M, C4_ANS)],
  hint='Pretrain unmasked on <code>docs</code>, SFT with <code>sft_tgt[cmask[:, 1:] == 0] = -1</code> on <code>convs</code>, then run on-policy RL using <code>adv = rew - rew.mean()</code> and <code>loss = -(lp * adv).mean()</code>.',
  holes='''    sft_tgt = convs[:, 1:].clone()
    sft_tgt[cmask[:, 1:] == 0] = ____
    ...
    adv = rew - rew.mean()
    loss = -(lp * ____).mean()''',
  checks='''
import json as _ab_json
_res0 = run_tiny_nanochat_capstone(pretrain_steps=15, sft_steps=0, rl_steps=0)
_res = run_tiny_nanochat_capstone()
_chk('pretraining drops loss cleanly (< 1.5) and sft_steps=0 cannot solve chat', lambda: _res is not None and _res0 is not None and _res['base_loss'] < 1.5 and _res0['sft_acc'] < 0.5)
_chk('masked SFT drops loss sharply (< 0.25) and teaches chat reply + <|assistant_end|>', lambda: _res is not None and _res['sft_loss'] < 0.25 and _res['sft_acc'] >= 0.75)
_chk('end-to-end RL polish achieves 100% exact chat + stop-token accuracy', lambda: _res is not None and _res['rl_acc'] == 1.0)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "3-Stage NanoChat Capstone (Tiny 1L Transformer, CPU)",
        "subtitle": "Pretraining (next-token) → SFT (masked assistant) → RL (centered r-μ)",
        "metrics": [
            {"label": "Stage loss (base → SFT)", "broken": _res['base_loss'], "fixed": _res['sft_loss'], "unit": "nats", "better": "low", "broken_label": "After pretrain", "fixed_label": "After masked SFT"},
            {"label": "Chat + <|assistant_end|> acc", "broken": round(_res['sft_acc']*100, 1), "fixed": round(_res['rl_acc']*100, 1), "unit": "%", "better": "high", "broken_label": "After SFT", "fixed_label": "After RL polish"},
        ],
        "note": "Every piece of Karpathy's nanochat & Deep Dive — from tokens to RL — running end-to-end on your Mac.",
    }, allow_nan=False))
''')
