"""Video 9 on the page, Let's reproduce GPT-2 (124M): 35 code-along steps from build-along 10-reproduce-gpt2.

Times come from the '# [h:mm:ss]' comments in those files and from the chapter transcripts.
Reference code is Andrej Karpathy's (MIT), from build-nanogpt as kept in the build-along folder.
All models here are tiny (n_layer 2, n_head 2, n_embd 32, block_size 16-32) and run on the CPU.
Parts H and I cover the final hour (from_pretrained, FineWeb shards, val eval, HellaSwag, torchrun DDP, checkpointing) on tiny local synthetic data.
The step ids a1 ... i1 are keys in the owner's saved code: do not rename them.
"""
from ca_lib import Video, cut

V = Video(n=9, vid='l8pRSuU81PU', title="Let's reproduce GPT-2 (124M)", folder='10-reproduce-gpt2')
V.part('A', 'The GPT-2 nn.Module', 'step01_gpt2_module.py', '0:13:48')
V.part('B', 'Sampling with top-k', 'step02_sample.py', '0:33:32')
V.part('C', 'Batches, the loss, overfit one batch', 'step03_overfit_batch.py', '0:45:51')
V.part('D', 'Data loader, weight tying, init', 'step04_loader_tying_init.py', '1:02:01')
V.part('E', 'Make it fast: flash attention', 'step05_speed.py', '1:22:19', visual={'live': 'v9_flash'})
V.part('F', 'GPT-3 training settings', 'step06_train_gpt2.py', '2:14:56')
V.part('G', 'Speedrun essentials: padding, precision, scale tag, DDP', 'step05_speed.py', '1:33:50', visual={'live': 'v9_scaling'})
V.part('H', 'Final hour: from_pretrained, FineWeb shards, val, HellaSwag, torchrun DDP', 'step06_train_gpt2.py', '2:50:10')
V.part('I', 'Checkpointing & Stage 2 GPT-2 (124M) launch', 'step06_train_gpt2.py', '3:52:00')

# ---------- Reference code, as in build-along 10-reproduce-gpt2 ----------
HEAD = '''import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F
'''
CFG = '''
@dataclass
class GPTConfig:
    block_size: int = 1024  # max sequence length
    vocab_size: int = 50257  # number of tokens: 50,000 BPE merges + 256 bytes tokens + 1 <|endoftext|> token
    n_layer: int = 12  # number of layers
    n_head: int = 12  # number of heads
    n_embd: int = 768  # embedding dimension
'''
# step01: attention with the (T,T) mask
QKV = '''        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)'''
ATT = '''        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)'''
MERGE = '''        y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble all head outputs side by side
        y = self.c_proj(y)'''
ATTN1 = '''
class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        # regularization
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        # not really a 'bias', more of a mask, but following the OpenAI/HF naming though
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                             .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)
        qkv = self.c_attn(x)
''' + QKV + '\n' + ATT + '\n' + MERGE + '''
        return y
'''
MLP_INIT = '''        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)'''
MLP1 = '''
class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
''' + MLP_INIT + '''

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x
'''
BLOCK_FWD = '''        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))'''
BLOCK1 = '''
class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
''' + BLOCK_FWD + '''
        return x
'''
MDICT = '''        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))'''
EMB = '''        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)  # shape (T)
        pos_emb = self.transformer.wpe(pos)  # position embeddings of shape (T, n_embd)
        tok_emb = self.transformer.wte(idx)  # token embeddings of shape (B, T, n_embd)
        x = tok_emb + pos_emb'''
TOP = '''        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)'''
LOSS = '''        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))'''
FWD = '''
    def forward(self, idx, targets=None):
        # idx is of shape (B, T)
        B, T = idx.size()
        assert T <= self.config.block_size, f"Cannot forward sequence of length {T}, block size is only {self.config.block_size}"
''' + EMB + '\n' + TOP + '''
        loss = None
''' + LOSS + '''
        return logits, loss
'''
GPT1 = '''
class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

''' + MDICT + '''
        # final classifier to 50257, no bias
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
''' + FWD
MODEL1 = HEAD + CFG + ATTN1 + MLP1 + BLOCK1 + GPT1
TINY = 'GPTConfig(block_size=32, vocab_size=50257, n_layer=2, n_head=2, n_embd=32)'

# step04: residual flags, weight tying, GPT-2 init
ATTN4 = ATTN1.replace('''        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
''', '''        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1
''')
MLP4 = MLP1.replace('''        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
''', '''        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1
''')
TIE = '        self.transformer.wte.weight = self.lm_head.weight'
SCALE = '''            if hasattr(module, "NANOGPT_SCALE_INIT"):
                std *= (2 * self.config.n_layer) ** -0.5'''
INIT_LIN = '''            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)'''
INIT_EMB = '            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)'
INITW = '''
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            # std 0.02, as in the OpenAI GPT-2 code
            std = 0.02
            # residual layers add up; scale by 1/sqrt(number of residual layers)
''' + SCALE + '\n' + INIT_LIN + '''
        elif isinstance(module, nn.Embedding):
''' + INIT_EMB + '\n'
GPT4 = '''
class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

''' + MDICT + '''
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # weight sharing scheme: the embedding at the bottom is the classifier at the top
''' + TIE + '''

        # init params
        self.apply(self._init_weights)
''' + INITW + FWD
LOADER_NEXT = '''        buf = self.tokens[self.current_position: self.current_position + B * T + 1]
        x = (buf[:-1]).view(B, T)  # inputs
        y = (buf[1:]).view(B, T)  # targets
        self.current_position += B * T
        if self.current_position + (B * T + 1) > len(self.tokens):
            self.current_position = 0'''
LOADER = '''
import tiktoken

class DataLoaderLite:
    def __init__(self, B, T):
        self.B = B
        self.T = T

        # at init load tokens from disk and store them in memory
        with open('data/input.txt', 'r') as f:
            text = f.read()
        enc = tiktoken.get_encoding("gpt2")
        tokens = enc.encode(text)
        self.tokens = torch.tensor(tokens)

        # state
        self.current_position = 0

    def next_batch(self):
        B, T = self.B, self.T
''' + LOADER_NEXT + '''
        return x, y
'''

# step05: flash attention, no mask buffer
SDPA = '        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # flash attention'
ATTN5 = '''
class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1
        # regularization
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x):
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)
        qkv = self.c_attn(x)
''' + QKV + '\n' + SDPA + '\n' + MERGE + '''
        return y
'''
MODEL5 = HEAD + CFG + ATTN5 + MLP4 + BLOCK1 + GPT4

# A tiny batch of real text for the model steps
BATCH = '''
import tiktoken
enc = tiktoken.get_encoding("gpt2")
with open('data/input.txt', 'r') as f:
    text = f.read()
tokens = enc.encode(text[:1000])
B, T = 4, 32
buf = torch.tensor(tokens[:B * T + 1])
x = buf[:-1].view(B, T)
y = buf[1:].view(B, T)
'''

# ---------- Part A: the GPT-2 nn.Module ----------
M = '        # your code: self.transformer, a ModuleDict with wte, wpe, h and ln_f'
V.step(kind='mac', id='a1', part='A', at='0:15:26', title='The module layout: wte, wpe, h, ln_f',
  say='Make <code>self.transformer</code>, an <code>nn.ModuleDict</code> with four parts. They are the token table <code>wte</code>, the position table <code>wpe</code>, the list of blocks <code>h</code>, and the final LayerNorm <code>ln_f</code>.',
  given=HEAD + CFG + ATTN1 + MLP1 + BLOCK1,
  box=cut(GPT1, MDICT, M), blanks=[(M, MDICT)],
  hint='The names must match the HuggingFace weights. A table is an <code>nn.Embedding(rows, n_embd)</code>. The blocks go in an <code>nn.ModuleList</code>.',
  holes='''        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.____, config.n_embd),
            wpe=nn.Embedding(config.____, config.n_embd),
            h=nn.____([Block(config) for _ in range(config.____)]),
            ln_f=nn.____(config.n_embd),
        ))''',
  checks='''
torch.manual_seed(0)
_m = GPT(''' + TINY + ''')
_sd = _m.state_dict()
_m2 = GPT(GPTConfig(block_size=16, vocab_size=128, n_layer=3, n_head=2, n_embd=16))
_chk('transformer.wte is an Embedding of shape (vocab_size, n_embd)', lambda: isinstance(_m.transformer.wte, nn.Embedding) and tuple(_sd['transformer.wte.weight'].shape) == (50257, 32) and tuple(_m2.transformer.wte.weight.shape) == (128, 16))
_chk('transformer.wpe is an Embedding of shape (block_size, n_embd)', lambda: isinstance(_m.transformer.wpe, nn.Embedding) and tuple(_sd['transformer.wpe.weight'].shape) == (32, 32) and tuple(_m2.transformer.wpe.weight.shape) == (16, 16))
_chk('transformer.h is a ModuleList of config.n_layer Blocks', lambda: isinstance(_m.transformer.h, nn.ModuleList) and len(_m.transformer.h) == 2 and len(_m2.transformer.h) == 3 and 'transformer.h.1.mlp.c_proj.weight' in _sd and 'transformer.h.2.ln_1.weight' not in _sd)
_chk('transformer.ln_f is a LayerNorm of size config.n_embd', lambda: isinstance(_m.transformer.ln_f, nn.LayerNorm) and tuple(_sd['transformer.ln_f.weight'].shape) == (32,) and tuple(_m2.transformer.ln_f.weight.shape) == (16,))
''')

M = '        # your code: the attention branch, then the MLP branch'
V.step(kind='mac', id='a2', part='A', at='0:19:28', title='Block: two residual branches, pre-norm',
  say='Write the two lines of <code>Block.forward</code>. Each branch normalizes x first, then adds its result back onto x. Attention comes first, then the MLP.',
  given=HEAD + CFG + ATTN1 + MLP1,
  box=cut(BLOCK1, BLOCK_FWD, M), blanks=[(M, BLOCK_FWD)],
  hint='The LayerNorm sits inside the branch, so the residual stream x itself is never normalized. Use <code>ln_1</code> with attention and <code>ln_2</code> with the MLP.',
  holes='''        x = x + self.____(self.____(x))
        x = x + self.____(self.____(x))''',
  checks='''
torch.manual_seed(0)
_b = Block(GPTConfig(block_size=8, vocab_size=100, n_layer=1, n_head=2, n_embd=16))
_x = torch.randn(2, 8, 16)
_h = _x + _b.attn(_b.ln_1(_x))
_chk('the output is not the input: both branches add to x', lambda: not torch.allclose(_b(_x), _x))
_chk('the output matches attention then MLP, each on a normalized x', lambda: torch.allclose(_b(_x), _h + _b.mlp(_b.ln_2(_h)), atol=1e-6))
''')

M = '        # your code: c_fc, gelu and c_proj'
V.step(kind='mac', id='a3', part='A', at='0:21:06', title='MLP: grow 4 times, tanh GELU, shrink back',
  say='Make the three layers of the MLP. <code>c_fc</code> maps n_embd to 4 times n_embd. <code>gelu</code> is the tanh version of GELU. <code>c_proj</code> maps back to n_embd.',
  given=HEAD + CFG,
  box=cut(MLP1, MLP_INIT, M), blanks=[(M, MLP_INIT)],
  hint='Both outer layers are <code>nn.Linear(in, out)</code>. GPT-2 used the approximate GELU, so pass the argument that picks it.',
  holes='''        self.c_fc = nn.Linear(config.n_embd, ____ * config.n_embd)
        self.gelu = nn.GELU(approximate=____)
        self.c_proj = nn.Linear(____, ____)''',
  checks='''
torch.manual_seed(0)
_mlp = MLP(GPTConfig(block_size=8, vocab_size=100, n_layer=1, n_head=2, n_embd=16))
_mlp2 = MLP(GPTConfig(block_size=8, vocab_size=100, n_layer=1, n_head=2, n_embd=24))
_chk('c_fc maps n_embd to 4*n_embd with bias', lambda: tuple(_mlp.c_fc.weight.shape) == (64, 16) and _mlp.c_fc.bias is not None and tuple(_mlp2.c_fc.weight.shape) == (96, 24))
_chk('c_proj maps 4*n_embd back to n_embd with bias', lambda: tuple(_mlp.c_proj.weight.shape) == (16, 64) and _mlp.c_proj.bias is not None and tuple(_mlp2.c_proj.weight.shape) == (24, 96))
_chk('the GELU is nn.GELU with approximate="tanh"', lambda: isinstance(_mlp.gelu, nn.GELU) and getattr(_mlp.gelu, 'approximate', None) == 'tanh')
''')

ATTN_CHECK = '''
torch.manual_seed(0)
_a = CausalSelfAttention(GPTConfig(block_size=8, vocab_size=100, n_layer=1, n_head=2, n_embd=16))
_x = torch.randn(2, 8, 16)
_x2 = _x.clone(); _x2[:, 5:] += 1.0
'''
M = '        # your code: split qkv into q, k, v and make the heads a batch dimension'
V.step(kind='mac', id='a4', part='A', at='0:25:58', title='Attention: split q, k, v into heads',
  say='Split <code>qkv</code> into <code>q</code>, <code>k</code> and <code>v</code>, each n_embd wide. Then reshape each one to (B, nh, T, hs), so the heads act like a batch dimension.',
  given=HEAD + CFG,
  box=cut(ATTN1, QKV, M), blanks=[(M, QKV)],
  hint='<code>split</code> cuts the last dimension into equal pieces. <code>view</code> it as (B, T, nh, hs) first, then swap the T and nh dimensions.',
  holes='''        q, k, v = qkv.split(____, dim=____)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(____, ____)  # (B, nh, T, hs)
        q = q.____(B, T, self.n_head, C // self.n_head).transpose(____, ____)  # (B, nh, T, hs)
        v = v.____(B, T, self.n_head, C // self.n_head).transpose(____, ____)  # (B, nh, T, hs)''',
  checks='''
torch.manual_seed(0)
_a = CausalSelfAttention(GPTConfig(block_size=8, vocab_size=100, n_layer=1, n_head=2, n_embd=16))
_x = torch.randn(2, 8, 16)
_chk('the output has shape (2, 8, 16)', lambda: tuple(_a(_x).shape) == (2, 8, 16))
_chk('the output sum of squares is 13.765 (seeded run)', lambda: _close((_a(_x) ** 2).sum().item(), 13.765463, 1e-3))
''')

M = '        # your code: att from q and k, the causal mask, softmax, then y'
V.step(kind='mac', id='a5', part='A', at='0:26:25', title='Attention: scores, causal mask, softmax',
  say='Compute the scores <code>att</code> from q and k, scaled by 1 over the square root of the head size. Mask the future with the <code>bias</code> buffer, take the softmax, then weight the values.',
  given=HEAD + CFG,
  box=cut(ATTN1, ATT, M), blanks=[(M, ATT)],
  hint='Transpose the last two dimensions of k for the matmul. Where the mask is 0, put minus infinity, so the softmax gives 0 there.',
  holes='''        att = (q @ k.____(-2, -1)) * (1.0 / math.sqrt(k.size(____)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == ____, float(____))
        att = F.softmax(att, dim=____)
        y = ____ @ ____  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)''',
  checks=ATTN_CHECK + '''
_chk('the output sum of squares is 13.765 (seeded run)', lambda: _close((_a(_x) ** 2).sum().item(), 13.765463, 1e-3))
_chk('tokens 0 to 4 do not see a change in tokens 5 to 7, and shorter T=5 works', lambda: torch.allclose(_a(_x)[:, :5], _a(_x2)[:, :5], atol=1e-6) and torch.allclose(_a(_x[:, :5]), _a(_x)[:, :5], atol=1e-5))
''')

M = '        # your code: put the heads side by side again, then the output projection'
V.step(kind='mac', id='a6', part='A', at='0:26:57', title='Attention: join the heads, project out',
  say='Turn <code>y</code> from (B, nh, T, hs) back into (B, T, C), with the heads side by side. Then pass it through <code>c_proj</code>.',
  given=HEAD + CFG,
  box=cut(ATTN1, MERGE, M), blanks=[(M, MERGE)],
  hint='Undo the transpose from the split step. After a transpose the memory is out of order, so <code>view</code> needs <code>contiguous()</code> first.',
  holes='''        y = y.transpose(____, ____).____().view(B, T, ____)  # re-assemble all head outputs side by side
        y = self.____(y)''',
  checks=ATTN_CHECK + '''
def _a6_ref(a, x):
    B, T, C = x.size()
    q, k, v = a.c_attn(x).split(C, dim=2)
    q, k, v = [t.view(B, T, a.n_head, C // a.n_head).transpose(1, 2) for t in (q, k, v)]
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return a.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))
_chk('the output has shape (2, 8, 16)', lambda: tuple(_a(_x).shape) == (2, 8, 16))
_chk('the output matches recombined heads passed through c_proj', lambda: _close((_a(_x) ** 2).sum().item(), 13.765463, 1e-3) and torch.allclose(_a(_x), _a6_ref(_a, _x), atol=1e-5))
''')

A6B_ANS = '''        q, k, v = qkv.split(C, dim=2)
        q = q.view(B, T, self.nh, C // self.nh).transpose(1, 2)
        k = k.view(B, T, self.nh, C // self.nh).transpose(1, 2)
        v = v.view(B, T, self.nh, C // self.nh).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)'''
A6B_CODE = '''class BatchedMHA(nn.Module):
    def __init__(self, C, nh, block_size):
        super().__init__()
        self.nh = nh
        self.c_attn = nn.Linear(C, 3 * C)
        self.c_proj = nn.Linear(C, C)
        self.register_buffer("bias", torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
''' + A6B_ANS + '''
        return y
'''
A6B_M = '        # your code: split qkv to (B, nh, T, hs), causal attention, recombine and c_proj'
V.step(kind='mac', id='a6b', part='A', at='0:27:15', optional=True, title='Parallel 4D batched MHA vs ModuleList loop on M1 MPS',
  say='In Video 7 we looped over heads in an <code>nn.ModuleList</code>. Implement fused 4D <code>BatchedMHA.forward</code> so all heads run in one batched matmul on MPS/CPU, then compare exact output and latency against <code>LoopMHA</code>.',
  given=HEAD + '''
class LoopHead(nn.Module):
    def __init__(self, C, hs, block_size):
        super().__init__()
        self.query = nn.Linear(C, hs)
        self.key = nn.Linear(C, hs)
        self.value = nn.Linear(C, hs)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.query(x), self.key(x), self.value(x)
        wei = (q @ k.transpose(-2, -1)) * (k.size(-1) ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        return F.softmax(wei, dim=-1) @ v

class LoopMHA(nn.Module):
    def __init__(self, C, nh, block_size):
        super().__init__()
        self.heads = nn.ModuleList([LoopHead(C, C // nh, block_size) for _ in range(nh)])
        self.proj = nn.Linear(C, C)

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))''',
  box=cut(A6B_CODE, A6B_ANS, A6B_M), blanks=[(A6B_M, A6B_ANS)],
  hint='Split <code>qkv</code> into <code>q, k, v</code> along dim=2, view each as <code>(B, T, self.nh, C // self.nh)</code> and transpose dims 1 and 2. After <code>att @ v</code>, transpose back, call <code>contiguous().view(B, T, C)</code>, and apply <code>self.c_proj</code>.',
  holes='''        q, k, v = qkv.split(____, dim=2)
        q = q.view(B, T, self.nh, C // self.nh).transpose(____, ____)
        k = k.view(B, T, self.nh, C // self.nh).transpose(____, ____)
        v = v.view(B, T, self.nh, C // self.nh).transpose(____, ____)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(____)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == ____, float(____))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).____().view(B, T, C)
        y = self.____(y)''',
  checks='''
import json as _ab_json, time as _ab_time
_dev = "mps" if (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()) else "cpu"
_sync = torch.mps.synchronize if _dev == "mps" else (lambda: None)
torch.manual_seed(0)
_B, _T, _C, _nh = 8, 64, 256, 8
_loop = LoopMHA(_C, _nh, _T).to(_dev).eval()
_batched = BatchedMHA(_C, _nh, _T).to(_dev).eval()
with torch.no_grad():
    _qw = torch.cat([h.query.weight for h in _loop.heads], dim=0)
    _kw = torch.cat([h.key.weight for h in _loop.heads], dim=0)
    _vw = torch.cat([h.value.weight for h in _loop.heads], dim=0)
    _qb = torch.cat([h.query.bias for h in _loop.heads], dim=0)
    _kb = torch.cat([h.key.bias for h in _loop.heads], dim=0)
    _vb = torch.cat([h.value.bias for h in _loop.heads], dim=0)
    _batched.c_attn.weight.copy_(torch.cat([_qw, _kw, _vw], dim=0))
    _batched.c_attn.bias.copy_(torch.cat([_qb, _kb, _vb], dim=0))
    _batched.c_proj.weight.copy_(_loop.proj.weight)
    _batched.c_proj.bias.copy_(_loop.proj.bias)
    _x = torch.randn(_B, _T, _C, device=_dev)
    _out_l = _loop(_x)
    _out_b = _batched(_x)
    _out_l_short = _loop(_x[:, :16])
    _out_b_short = _batched(_x[:, :16])
    _max_diff = (_out_b - _out_l).abs().max().item()
    for _ in range(5):
        _loop(_x); _batched(_x)
    _sync()
    _iters = 25
    _t0 = _ab_time.perf_counter()
    for _ in range(_iters):
        _loop(_x)
    _sync()
    _loop_ms = (_ab_time.perf_counter() - _t0) * 1000.0 / _iters
    _t0 = _ab_time.perf_counter()
    for _ in range(_iters):
        _batched(_x)
    _sync()
    _batched_ms = (_ab_time.perf_counter() - _t0) * 1000.0 / _iters
    _speedup = _loop_ms / max(_batched_ms, 1e-9)
_chk('BatchedMHA output has shape (8, 64, 256)', lambda: tuple(_out_b.shape) == (8, 64, 256))
_chk('BatchedMHA matches LoopMHA numerically on full T=64 and shorter T=16 (atol=1e-4)', lambda: torch.allclose(_out_b, _out_l, atol=1e-4) and torch.allclose(_out_b_short, _out_l_short, atol=1e-4))
_chk('BatchedMHA is faster than LoopMHA on live device', lambda: _speedup > (1.3 if _dev == "mps" else 1.0))
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "4D Batched MHA vs ModuleList loop",
        "subtitle": f"B=8, T=64, C=256, nh=8 on {_dev}",
        "metrics": [
            {"label": "Forward latency", "broken": round(_loop_ms, 3), "fixed": round(_batched_ms, 3), "unit": "ms", "better": "low", "broken_label": "ModuleList loop", "fixed_label": "Batched 4D MHA", "delta": f"{_speedup:.2f}x faster"},
            {"label": "Max abs diff", "broken": float(f"{_max_diff:.2e}"), "fixed": 0.0, "unit": "", "better": "note", "broken_label": "Measured diff", "fixed_label": "Exact match"},
        ],
        "note": "Fusing heads into one 4D tensor collapses ~6*nh sequential launches into one batched matmul with identical math.",
    }, allow_nan=False))
''')

FWD_CHECK = '''
torch.manual_seed(0)
_m = GPT(''' + TINY + ''')
_idx = torch.randint(0, 50257, (2, 8))
_logits, _ = _m(_idx)
'''
M = '        # your code: pos, pos_emb, tok_emb, and x as their sum'
V.step(kind='mac', id='a7', part='A', at='0:31:51', title='Forward: token plus position embeddings',
  say='Make the positions 0 to T-1 on the same device as <code>idx</code>. Look up the position and token embeddings, and add them to get <code>x</code>.',
  given=HEAD + CFG + ATTN1 + MLP1 + BLOCK1,
  box=cut(GPT1, EMB, M), blanks=[(M, EMB)],
  hint='<code>torch.arange</code> gives the positions. pos_emb is (T, n_embd) and tok_emb is (B, T, n_embd), so the sum broadcasts over B.',
  holes='''        pos = torch.arange(0, ____, dtype=torch.long, device=idx.device)  # shape (T)
        pos_emb = self.transformer.____(pos)  # position embeddings of shape (T, n_embd)
        tok_emb = self.transformer.____(idx)  # token embeddings of shape (B, T, n_embd)
        x = ____ + ____''',
  checks=FWD_CHECK + '''
_same = torch.full((1, 4), 42)
_chk('the logits have shape (2, 8, 50257)', lambda: tuple(_logits.shape) == (2, 8, 50257))
_chk('the same token at two places gives different logits', lambda: not torch.allclose(_m(_same)[0][0, 0], _m(_same)[0][0, 1]))
_chk('the logits match a seeded run', lambda: _close(_logits[0, 0, :5].sum().item(), -2.072257, 1e-4))
''')

M = '        # your code: run the blocks, the final LayerNorm, then lm_head'
V.step(kind='mac', id='a8', part='A', at='0:32:49', title='Forward: blocks, ln_f, lm_head',
  say='Send <code>x</code> through each block in turn. Then apply the final LayerNorm and the classifier <code>lm_head</code> to get the <code>logits</code>.',
  given=HEAD + CFG + ATTN1 + MLP1 + BLOCK1,
  box=cut(GPT1, TOP, M), blanks=[(M, TOP)],
  hint='The blocks are in <code>self.transformer.h</code>. Each block takes x and gives a new x of the same shape.',
  holes='''        for block in self.transformer.____:
            x = ____(x)
        x = self.transformer.____(x)
        logits = self.____(x)  # (B, T, vocab_size)''',
  checks=FWD_CHECK + '''
def _a8_ref(m, idx):
    x = m.transformer.wte(idx) + m.transformer.wpe(torch.arange(0, idx.size(1), dtype=torch.long, device=idx.device))
    for blk in m.transformer.h:
        x = blk(x)
    return m.lm_head(m.transformer.ln_f(x))
_chk('the logits have shape (2, 8, 50257)', lambda: tuple(_logits.shape) == (2, 8, 50257))
_chk('the logits match blocks -> ln_f -> lm_head across the full tensor', lambda: _close(_logits[0, 0, :5].sum().item(), -2.072257, 1e-4) and torch.allclose(_logits, _a8_ref(_m, _idx), atol=1e-5))
''')

# ---------- Part B: sampling ----------
SAMPLE_ANS = '''        logits = logits[:, -1, :]  # (B, vocab_size)
        probs = F.softmax(logits, dim=-1)
        topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
        ix = torch.multinomial(topk_probs, 1)  # (B, 1)
        xcol = torch.gather(topk_indices, -1, ix)  # (B, 1)'''
SAMPLE = '''torch.manual_seed(42)
while x.size(1) < max_length:
    with torch.no_grad():
        logits, _ = model(x)  # (B, T, vocab_size)
''' + SAMPLE_ANS + '''
    x = torch.cat((x, xcol), dim=1)
'''
M = '        # your code: last logits, probs, top-k 50, sample one, map it back to a token'
V.step(kind='mac', id='b1', part='B', at='0:38:16', title='The sampling loop with top-k 50',
  say='Keep the logits at the last position only and turn them into probabilities. Keep the top 50, sample one of them, and map it back to a token id <code>xcol</code>.',
  given=MODEL1 + '''
import tiktoken
torch.manual_seed(42)
model = GPT(''' + TINY + ''')
model.eval()
num_return_sequences = 5
max_length = 30
enc = tiktoken.get_encoding("gpt2")
tokens = enc.encode("Hello, I'm a language model,")
tokens = torch.tensor(tokens, dtype=torch.long)  # (8,)
tokens = tokens.unsqueeze(0).repeat(num_return_sequences, 1)  # (5, 8)
x = tokens''',
  box=cut(SAMPLE, SAMPLE_ANS, M), blanks=[(M, SAMPLE_ANS)],
  hint='<code>torch.topk</code> gives values and their indices. <code>torch.multinomial</code> picks a position inside the top 50, and <code>torch.gather</code> looks up which token sits there.',
  holes='''        logits = logits[:, ____, :]  # (B, vocab_size)
        probs = F.softmax(logits, dim=____)
        topk_probs, topk_indices = torch.topk(probs, ____, dim=-1)
        ix = torch.multinomial(____, 1)  # (B, 1)
        xcol = torch.gather(____, -1, ix)  # (B, 1)''',
  checks='''
def _in_top50():
    with torch.no_grad():
        for t in range(8, 30):
            top = torch.topk(model(x[:, :t])[0][:, -1, :], 50, dim=-1).indices
            if not (top == x[:, t:t + 1]).any(dim=1).all():
                return False
    return True
_chk('x grew to 5 rows of 30 tokens, prefix kept', lambda: tuple(x.shape) == (5, 30) and torch.equal(x[:, :8], tokens))
_chk('every new token is one of the 50 most likely at its step', _in_top50)
_chk('the sampled tokens match a seeded run', lambda: x[:, 8:].sum().item() == 2843211)
''')

# ---------- Part C: batches, the loss, overfit one batch ----------
C1_ANS = '''buf = torch.tensor(tokens[:B * T + 1])
x = buf[:-1].view(B, T)
y = buf[1:].view(B, T)'''
V.step(kind='mac', id='c1', part='C', at='0:50:28', title='Make a (B, T) batch and its targets',
  say='Take B*T+1 tokens as a tensor <code>buf</code>. The inputs <code>x</code> are all but the last token, and the targets <code>y</code> are all but the first. View both as (B, T).',
  given='''import torch
import tiktoken
enc = tiktoken.get_encoding("gpt2")
with open('data/input.txt', 'r') as f:
    text = f.read()
tokens = enc.encode(text[:1000])
B, T = 4, 32''',
  box='# your code: buf, x and y\n',
  blanks=[('# your code: buf, x and y', C1_ANS)],
  hint='The extra token is there so that the last input also has a target. The targets are the inputs moved one place to the left.',
  holes='''buf = torch.tensor(tokens[:B * T + ____])
x = buf[____].view(B, T)
y = buf[____].view(B, T)''',
  checks='''
_chk('x and y are both (4, 32)', lambda: tuple(x.shape) == (4, 32) and tuple(y.shape) == (4, 32))
_chk('x holds tokens 0..127 in row-major order', lambda: torch.equal(x.view(-1), torch.tensor(tokens[:128])))
_chk('each target in y is the next token (tokens 1..128)', lambda: torch.equal(y.view(-1), torch.tensor(tokens[1:129])))
''')

M = '        # your code: if there are targets, the cross-entropy loss'
V.step(kind='mac', id='c2', part='C', at='0:53:45', title='Add the loss to forward',
  say='When <code>targets</code> are given, set <code>loss</code> to the cross-entropy of the logits against the targets. Flatten both first, because cross-entropy wants 2D logits.',
  given=HEAD + CFG + ATTN1 + MLP1 + BLOCK1 + BATCH,
  box=cut(GPT1, LOSS, M + '\n        pass'), blanks=[(M + '\n        pass', LOSS)],
  hint='The logits become (B*T, vocab_size) and the targets become one long row of B*T ids. <code>view(-1, ...)</code> works out the B*T for you.',
  holes='''        if targets is not ____:
            loss = F.cross_entropy(logits.view(____, logits.size(-1)), targets.view(____))''',
  checks='''
torch.manual_seed(0)
_m = GPT(''' + TINY + ''')
_logits, _loss = _m(x, y)
_ls, _loss_s = _m(x[:2, :8].contiguous(), y[:2, :8].contiguous())
_chk('forward(x, y) gives a differentiable loss', lambda: _loss is not None and _loss.requires_grad)
_chk('forward(x) without targets returns loss=None', lambda: _loss is not None and _m(x)[1] is None)
_chk('the loss is cross-entropy for both (4, 32) and smaller (2, 8) batches', lambda: _close(_loss.item(), F.cross_entropy(_logits.view(-1, 50257), y.view(-1)).item(), 1e-5) and _close(_loss_s.item(), F.cross_entropy(_ls.view(-1, 50257), y[:2, :8].reshape(-1)).item(), 1e-5))
_chk('at init the loss is within 0.5 of -ln(1/50257) = 10.82', lambda: abs(_loss.item() - 10.82) < 0.5)
''')

C3_ANS = '''    optimizer.zero_grad()
    logits, loss = model(x, y)
    loss.backward()
    optimizer.step()'''
C3_BOX = '''optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
for i in range(10):
    # your code: one step of the optimization
    pass
'''
M = '    # your code: one step of the optimization\n    pass'
V.step(kind='mac', id='c3', part='C', at='0:58:28', title='Overfit one batch with AdamW',
  say='Write one optimization step on the same batch: clear the old gradients, run forward to get the loss, backpropagate, then update.',
  given=MODEL1 + BATCH + '''
torch.manual_seed(1337)
model = GPT(''' + TINY + ''')
_, loss0 = model(x, y)''',
  box=C3_BOX, blanks=[(M, C3_ANS)],
  hint='PyTorch adds new gradients onto old ones, so clear them first. The optimizer has a method for that and one for the update.',
  holes='''    optimizer.____()
    logits, loss = model(____, ____)
    loss.____()
    optimizer.____()''',
  checks='''
_chk('after 10 steps the loss on this batch went down', lambda: model(x, y)[1].item() < loss0.item() - 0.1)
_chk('the final loss matches a seeded run', lambda: _close(model(x, y)[1].item(), 10.807779, 1e-3))
''')

# ---------- Part D: data loader, weight tying, init ----------
M = '        # your code: take the batch, move on, wrap around at the end'
V.step(kind='mac', id='d1', part='D', at='1:02:28', title='DataLoaderLite.next_batch',
  say='Take B*T+1 tokens from <code>current_position</code> and make <code>x</code> and <code>y</code>. Move the position on by B*T. If the next batch would run past the end, go back to 0.',
  given='import torch',
  box=cut(LOADER, LOADER_NEXT, M), blanks=[(M, LOADER_NEXT)],
  hint='It is the batch from step c1, but the slice starts at the current position. Check the end for the next batch, not for this one.',
  holes='''        buf = self.tokens[self.current_position: self.current_position + ____]
        x = (buf[:-1]).view(B, T)  # inputs
        y = (buf[1:]).view(B, T)  # targets
        self.current_position += ____
        if self.current_position + (B * T + 1) > ____:
            self.current_position = ____''',
  checks='''
_dl = DataLoaderLite(4, 32)
_x1, _y1 = _dl.next_batch()
_x2, _y2 = _dl.next_batch()
_chk('batch 1 is tokens 0 to 127, targets moved by one', lambda: torch.equal(_x1.view(-1), _dl.tokens[:128]) and torch.equal(_y1.view(-1), _dl.tokens[1:129]))
_chk('batch 2 starts at token 128 with targets shifted by one', lambda: torch.equal(_x2.view(-1), _dl.tokens[128:256]) and torch.equal(_y2.view(-1), _dl.tokens[129:257]))
def _wrap():
    _dl.current_position = len(_dl.tokens) - 256
    _dl.next_batch()
    return _dl.current_position == 0
_chk('near the end of the file (when B*T+1 would overflow) the position wraps to 0', _wrap)
''')

TINY_M = '''
torch.manual_seed(0)
_m = GPT(''' + TINY + ''')
'''
M = '        # your code: share one weight matrix between wte and lm_head'
V.step(kind='mac', id='d2', part='D', at='1:12:00', title='Weight tying: wte and lm_head share one tensor',
  say='Make the token embedding use the same weight tensor as <code>lm_head</code>. Then the input table and the output classifier are one matrix.',
  given=HEAD + CFG + ATTN4 + MLP4 + BLOCK1,
  box=cut(GPT4, TIE, M), blanks=[(M, TIE)],
  hint='Point the <code>weight</code> of one module at the weight of the other. The old wte tensor is then thrown away.',
  holes='        self.transformer.wte.____ = self.lm_head.____',
  checks=TINY_M + '''
_chk('wte and lm_head use the same memory', lambda: _m.transformer.wte.weight.data_ptr() == _m.lm_head.weight.data_ptr())
_chk('the tiny model now has 1,634,720 parameters, not 3,242,944', lambda: sum(p.numel() for p in _m.parameters()) == 1634720)
''')

GPT4_NOSCALE = GPT4.replace(SCALE + '\n', '').replace('            # residual layers add up; scale by 1/sqrt(number of residual layers)\n', '')
M1 = '            # your code: normal init with std, and zero the bias if there is one\n            pass'
M2 = '            # your code: normal init with std 0.02\n            pass'
V.step(kind='mac', id='d3', part='D', at='1:15:16', title='Init: normal with std 0.02, zero biases',
  say='In <code>_init_weights</code>, give each Linear weight a normal init with std <code>std</code>, and set its bias to zeros if it has one. Give each Embedding a normal init with std 0.02.',
  given=HEAD + CFG + ATTN4 + MLP4 + BLOCK1,
  box=cut(cut(GPT4_NOSCALE, INIT_LIN, M1), INIT_EMB, M2), blanks=[(M1, INIT_LIN), (M2, INIT_EMB)],
  hint='Use the in-place functions in <code>torch.nn.init</code>: one draws from a normal, one fills with zeros. <code>lm_head</code> has no bias, so test for None.',
  holes='''            torch.nn.init.____(module.weight, mean=0.0, std=____)
            if module.bias is not ____:
                torch.nn.init.____(module.bias)
            torch.nn.init.normal_(module.weight, mean=____, std=____)''',
  checks=TINY_M + '''
_lin_nb = nn.Linear(64, 64, bias=False)
_m._init_weights(_lin_nb)
_chk('the position table has mean near 0 and std near 0.02', lambda: abs(_m.transformer.wpe.weight.mean().item()) < 0.005 and _close(_m.transformer.wpe.weight.std().item(), 0.02, 0.003))
_chk('c_attn and biasless Linear weights have mean near 0 and std near 0.02', lambda: abs(_m.transformer.h[0].attn.c_attn.weight.mean().item()) < 0.005 and _close(_m.transformer.h[0].attn.c_attn.weight.std().item(), 0.02, 0.002) and abs(_lin_nb.weight.mean().item()) < 0.005 and _close(_lin_nb.weight.std().item(), 0.02, 0.002))
_chk('every Linear bias starts at zero', lambda: all((mm.bias == 0).all() for mm in _m.modules() if isinstance(mm, nn.Linear) and mm.bias is not None))
''')

M = '            # your code: scale std down for the layers that add into the residual stream\n            pass'
V.step(kind='mac', id='d4', part='D', at='1:20:20', title='Scale down the residual projections',
  say='If the module has the <code>NANOGPT_SCALE_INIT</code> flag, multiply <code>std</code> by 1 over the square root of 2 times n_layer. Each block adds into the residual stream twice.',
  given=HEAD + CFG + ATTN4 + MLP4 + BLOCK1,
  box=cut(GPT4, SCALE, M), blanks=[(M, SCALE)],
  hint='<code>hasattr</code> tells you if the flag is set. A power of -0.5 is 1 over the square root.',
  holes='''            if hasattr(module, ____):
                std *= (____ * self.config.n_layer) ** ____''',
  checks=TINY_M + '''
torch.manual_seed(0)
_m8 = GPT(GPTConfig(block_size=32, vocab_size=100, n_layer=8, n_head=2, n_embd=32))
_chk('the attention c_proj has std near 0.02 / sqrt(4) = 0.01 while untagged c_attn stays near 0.02', lambda: _close(_m.transformer.h[0].attn.c_proj.weight.std().item(), 0.01, 0.0015) and _close(_m.transformer.h[0].attn.c_attn.weight.std().item(), 0.02, 0.0025))
_chk('the MLP c_proj scales with n_layer (0.01 at n_layer=2, 0.005 at n_layer=8)', lambda: _close(_m.transformer.h[1].mlp.c_proj.weight.std().item(), 0.01, 0.001) and _close(_m8.transformer.h[0].mlp.c_proj.weight.std().item(), 0.005, 0.001))
''')

D4B_ANS = '''            std = self.C ** -0.5
            if self.scale_residual and hasattr(module, "NANOGPT_SCALE_INIT"):
                std *= (2 * self.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)'''
D4B_CODE = '''class ResidualStack(nn.Module):
    def __init__(self, n_layer, C, scale_residual=True):
        super().__init__()
        self.n_layer = n_layer
        self.C = C
        self.scale_residual = scale_residual
        self.blocks = nn.ModuleList([ResidualBlock(C) for _ in range(n_layer)])
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
''' + D4B_ANS + '''

    def forward_stds(self, x):
        stds = [x.std().item()]
        for block in self.blocks:
            x = block(x)
            stds.append(x.std().item())
        return stds
'''
D4B_M = '            # your code: unit-variance std = C**-0.5; scale tagged layers by (2*n_layer)**-0.5\n            pass'
V.step(kind='mac', id='d4b', part='D', at='1:20:40', optional=True, title='Residual projection init scaling 1 / sqrt(2 * n_layer) (NANOGPT_SCALE_INIT)',
  say='Every Transformer block adds two branches into the residual stream. Initialize each Linear weight with unit-variance <code>std = C ** -0.5</code>, and when <code>scale_residual</code> is True and <code>NANOGPT_SCALE_INIT</code> is set, scale <code>std</code> by <code>(2 * n_layer) ** -0.5</code> so activation std stays near <code>sqrt(2)</code> across 24 layers.',
  given=HEAD + '''
class ResidualBlock(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.ln_1 = nn.LayerNorm(C)
        self.attn_proj = nn.Linear(C, C, bias=False)
        self.attn_proj.NANOGPT_SCALE_INIT = 1
        self.ln_2 = nn.LayerNorm(C)
        self.mlp_proj = nn.Linear(C, C, bias=False)
        self.mlp_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        x = x + self.attn_proj(self.ln_1(x))
        x = x + self.mlp_proj(self.ln_2(x))
        return x''',
  box=cut(D4B_CODE, D4B_ANS, D4B_M), blanks=[(D4B_M, D4B_ANS)],
  hint='Start with <code>std = self.C ** -0.5</code> so each unscaled branch adds variance 1. Then check <code>self.scale_residual and hasattr(module, "NANOGPT_SCALE_INIT")</code> before multiplying <code>std</code> by <code>(2 * self.n_layer) ** -0.5</code> and calling <code>torch.nn.init.normal_</code>.',
  holes='''            std = self.C ** ____
            if self.scale_residual and hasattr(module, ____):
                std *= (____ * self.n_layer) ** ____
            torch.nn.init.____(module.weight, mean=0.0, std=std)''',
  checks='''
import json as _ab_json
torch.manual_seed(0)
_u_net = ResidualStack(24, 128, scale_residual=False)
torch.manual_seed(0)
_s_net = ResidualStack(24, 128, scale_residual=True)
torch.manual_seed(42)
_x = torch.randn(16, 16, 128)
with torch.no_grad():
    _u_stds = _u_net.forward_stds(_x)
    _s_stds = _s_net.forward_stds(_x)
_w_ratio = _s_net.blocks[0].attn_proj.weight.std().item() / max(_u_net.blocks[0].attn_proj.weight.std().item(), 1e-9)
torch.manual_seed(0)
_untagged = nn.Linear(128, 128, bias=False)
_s_net._init_weights(_untagged)
torch.manual_seed(0)
_s8 = ResidualStack(8, 64, scale_residual=True)
torch.manual_seed(0)
_u8 = ResidualStack(8, 64, scale_residual=False)
_w_ratio8 = _s8.blocks[0].attn_proj.weight.std().item() / max(_u8.blocks[0].attn_proj.weight.std().item(), 1e-9)
_chk('unscaled final std(x_24) grows sharply near sqrt(1 + 2*24) = 7.0 (> 4.5)', lambda: _u_stds[-1] > 4.5 and _close(_u8.blocks[0].attn_proj.weight.std().item(), 64 ** -0.5, 0.015))
_chk('scaled final std(x_24) stays bounded near sqrt(2) = 1.41 (< 2.0)', lambda: 1.0 < _s_stds[-1] < 2.0)
_chk('only NANOGPT_SCALE_INIT layers scale by (2 * n_layer) ** -0.5 (tested at L=24 and L=8)', lambda: _close(_w_ratio, (2 * 24) ** -0.5, 0.03) and _close(_w_ratio8, (2 * 8) ** -0.5, 0.03) and _close(_untagged.weight.std().item(), 128 ** -0.5, 0.01))
if all(_c[1] for _c in _out):
    _xs = [0, 4, 8, 12, 16, 20, 24]
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Residual init scaling across 24 blocks",
        "subtitle": "C=128, 2 residual branches/block, unit-var fan_in**-0.5 base init",
        "metrics": [
            {"label": "Final layer std(x_24)", "broken": round(_u_stds[-1], 2), "fixed": round(_s_stds[-1], 2), "unit": "", "better": "low", "broken_label": "Unscaled", "fixed_label": "Scaled 1/sqrt(2L)"},
        ],
        "curves": {
            "x_label": "Block",
            "y_label": "std(x)",
            "x": _xs,
            "series": [
                {"name": "Unscaled", "role": "broken", "y": [round(_u_stds[i], 3) for i in _xs]},
                {"name": "Scaled 1/sqrt(2L)", "role": "fixed", "y": [round(_s_stds[i], 3) for i in _xs]},
            ],
        },
        "note": "Each unscaled branch adds Var=1 so std grows as sqrt(1+2L); 1/sqrt(2L) keeps total variance bounded near 2.",
    }, allow_nan=False))
''')

# ---------- Part E: flash attention ----------
M = '        # your code: y from one fused causal attention call'
V.step(kind='mac', id='e1', part='E', at='2:05:05', title='Flash attention in one call',
  say='Replace the four attention lines with one call to <code>F.scaled_dot_product_attention</code>. Tell it the attention is causal, so it masks the future itself.',
  given=HEAD + CFG,
  box=cut(ATTN5, SDPA, M), blanks=[(M, SDPA)],
  hint='It takes q, k and v in the same (B, nh, T, hs) shape you already have. There is a flag for the causal mask, so no <code>bias</code> buffer is needed.',
  holes='        y = F.____(q, k, v, ____=True)  # flash attention',
  checks='''
torch.manual_seed(0)
_a = CausalSelfAttention(GPTConfig(block_size=8, vocab_size=100, n_layer=1, n_head=2, n_embd=16))
_x = torch.randn(2, 8, 16)
def _manual(a, x):
    B, T, C = x.size()
    q, k, v = a.c_attn(x).split(C, dim=2)
    q, k, v = [t.view(B, T, 2, C // 2).transpose(1, 2) for t in (q, k, v)]
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
    att = att.masked_fill(torch.tril(torch.ones(T, T)) == 0, float("-inf"))
    y = F.softmax(att, dim=-1) @ v
    return a.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))
_orig_sdpa = F.scaled_dot_product_attention
_sdpa_calls = 0
def _spy_sdpa(*args, **kwargs):
    global _sdpa_calls
    _sdpa_calls += 1
    return _orig_sdpa(*args, **kwargs)
try:
    F.scaled_dot_product_attention = _spy_sdpa
    _out_e1 = _a(_x)
finally:
    F.scaled_dot_product_attention = _orig_sdpa
_chk('the output has shape (2, 8, 16) and calls F.scaled_dot_product_attention', lambda: tuple(_out_e1.shape) == (2, 8, 16) and _sdpa_calls > 0)
_chk('it gives the same output as the masked attention from step a5', lambda: _sdpa_calls > 0 and torch.allclose(_out_e1, _manual(_a, _x), atol=1e-5))
''')

E1B_A1 = '''    m_new = torch.maximum(m, x_block.max(dim=-1).values)
    alpha = torch.exp(m - m_new)
    p_tilde = torch.exp(x_block - m_new.unsqueeze(-1))
    l_new = alpha * l + p_tilde.sum(dim=-1)'''
E1B_A2 = '''            m, l, alpha, p_tilde = online_softmax_merge(m, l, S)
            O_acc = alpha.unsqueeze(-1) * O_acc + p_tilde @ V_j'''
E1B_A3 = '''        O[i0:i1] = O_acc / l.unsqueeze(-1)'''
E1B_M1 = '''    # your code: Milakov & Gimelshein (2018) online softmax update (m_new, alpha, p_tilde, l_new)
    m_new, l_new, alpha, p_tilde = m, l, None, None'''
E1B_M2 = '''            # your code: merge tile S with online_softmax_merge and accumulate un-normalized O_acc
            pass'''
E1B_M3 = '''        # your code: FlashAttention-2 deferred division (divide O_acc by l once per Q-block)
        pass'''
E1B_CODE = '''def online_softmax_merge(m, l, x_block):
    # m, l: (Br,), x_block: (Br, Bc)
''' + E1B_A1 + '''
    return m_new, l_new, alpha, p_tilde

def flash_attention_2(Q, K, V, Br=16, Bc=16, causal=True):
    T, d = Q.shape
    scale = 1.0 / math.sqrt(d)
    O = torch.zeros_like(Q)
    tiles_run = 0
    for i0 in range(0, T, Br):
        i1 = min(i0 + Br, T)
        Q_i = Q[i0:i1]
        m = torch.full((i1 - i0,), float("-inf"), dtype=Q.dtype, device=Q.device)
        l = torch.zeros((i1 - i0,), dtype=Q.dtype, device=Q.device)
        O_acc = torch.zeros((i1 - i0, d), dtype=Q.dtype, device=Q.device)
        for j0 in range(0, T, Bc):
            if causal and j0 >= i1:
                continue
            j1 = min(j0 + Bc, T)
            K_j, V_j = K[j0:j1], V[j0:j1]
            S = (Q_i @ K_j.transpose(-2, -1)) * scale
            if causal and j1 > i0:
                q_idx = torch.arange(i0, i1, device=Q.device).unsqueeze(1)
                k_idx = torch.arange(j0, j1, device=Q.device).unsqueeze(0)
                S = S.masked_fill(k_idx > q_idx, float("-inf"))
            tiles_run += 1
''' + E1B_A2 + '''
''' + E1B_A3 + '''
    return O, tiles_run
'''
V.step(kind='mac', id='e1b', part='E', at='2:05:30', optional=True, title='Online softmax & tiled FlashAttention-2 (Milakov 2018 + FA2)',
  say='Build the exact math behind FlashAttention without ever allocating a <code>(T, T)</code> score matrix. First, implement <code>online_softmax_merge</code> from Milakov &amp; Gimelshein (2018) to update the running max <code>m</code> and normalizer <code>l</code> in one pass. Second, use it inside <code>flash_attention_2</code> to keep an un-normalized output accumulator <code>O_acc</code> in SRAM and divide by <code>l</code> once after each Q-block finishes (FlashAttention-2 deferred normalization).',
  given=HEAD,
  box=cut(cut(cut(E1B_CODE, E1B_A1, E1B_M1), E1B_A2, E1B_M2), E1B_A3, E1B_M3),
  blanks=[(E1B_M1, E1B_A1), (E1B_M2, E1B_A2), (E1B_M3, E1B_A3)],
  hint='In <code>online_softmax_merge</code>, compute <code>m_new = torch.maximum(m, x_block.max(dim=-1).values)</code>, rescale factor <code>alpha = torch.exp(m - m_new)</code>, un-normalized weights <code>p_tilde = torch.exp(x_block - m_new.unsqueeze(-1))</code>, and <code>l_new = alpha * l + p_tilde.sum(dim=-1)</code>. In <code>flash_attention_2</code>, rescale <code>O_acc</code> by <code>alpha.unsqueeze(-1)</code> before adding <code>p_tilde @ V_j</code>, then divide by <code>l.unsqueeze(-1)</code> after the inner loop.',
  holes='''    m_new = torch.____(m, x_block.max(dim=-1).values)
    alpha = torch.exp(m - ____)
    p_tilde = torch.exp(x_block - m_new.____(-1))
    l_new = ____ * l + p_tilde.sum(dim=-1)
            m, l, alpha, p_tilde = ____(m, l, S)
            O_acc = alpha.unsqueeze(-1) * ____ + p_tilde @ ____
        O[i0:i1] = O_acc / ____.unsqueeze(-1)''',
  checks='''
import json as _ab_json
torch.manual_seed(0)
_x_big = torch.randn(4, 64) * 30.0
_m = torch.full((4,), float("-inf"))
_l = torch.zeros(4)
for _chunk in _x_big.split(8, dim=-1):
    _m, _l, _, _ = online_softmax_merge(_m, _l, _chunk)
_online_sm = torch.exp(_x_big - _m.unsqueeze(-1)) / _l.unsqueeze(-1)
_ref_sm = F.softmax(_x_big, dim=-1)
_chk('online_softmax_merge matches F.softmax even on large logits (*30, no overflow)', lambda: torch.isfinite(_online_sm).all() and torch.allclose(_online_sm, _ref_sm, atol=1e-6))

_mL, _lL = torch.full((4,), float("-inf")), torch.zeros(4)
_mL, _lL, _, _ = online_softmax_merge(_mL, _lL, _x_big[:, :32])
_mR, _lR = torch.full((4,), float("-inf")), torch.zeros(4)
_mR, _lR, _, _ = online_softmax_merge(_mR, _lR, _x_big[:, 32:])
_m_par = torch.maximum(_mL, _mR)
_l_par = _lL * torch.exp(_mL - _m_par) + _lR * torch.exp(_mR - _m_par)
_chk('online (m, l) merge is associative (parallel left+right equals streaming)', lambda: torch.allclose(_m_par, _m, atol=1e-6) and torch.allclose(_l_par, _l, atol=1e-5))

torch.manual_seed(7)
_T, _d = 64, 32
_Q, _K, _V = torch.randn(_T, _d), torch.randn(_T, _d), torch.randn(_T, _d)
_ref_causal = F.scaled_dot_product_attention(_Q.unsqueeze(0), _K.unsqueeze(0), _V.unsqueeze(0), is_causal=True).squeeze(0)
_ref_full = F.scaled_dot_product_attention(_Q.unsqueeze(0), _K.unsqueeze(0), _V.unsqueeze(0), is_causal=False).squeeze(0)
_O_c16, _tiles_c16 = flash_attention_2(_Q, _K, _V, Br=16, Bc=16, causal=True)
_O_c_rect, _ = flash_attention_2(_Q, _K, _V, Br=16, Bc=32, causal=True)
_O_f16, _tiles_f16 = flash_attention_2(_Q, _K, _V, Br=16, Bc=16, causal=False)
_chk('flash_attention_2 matches PyTorch SDPA (causal & non-causal, square & rect tiles)', lambda: torch.allclose(_O_c16, _ref_causal, atol=1e-5) and torch.allclose(_O_c_rect, _ref_causal, atol=1e-5) and torch.allclose(_O_f16, _ref_full, atol=1e-5))
_chk('causal tiling skips strictly future blocks (10 vs 16 tiles at T=64, B=16) while matching causal SDPA', lambda: _tiles_c16 == 10 and _tiles_f16 == 16 and torch.allclose(_O_c16, _ref_causal, atol=1e-5))
if all(_c[1] for _c in _out):
    _max_err = (_O_c16 - _ref_causal).abs().max().item()
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Standard HBM attention vs Tiled FlashAttention-2",
        "subtitle": "T=64, d=32, Br=Bc=16 (Milakov 2018 online softmax + FA2 deferred / l)",
        "metrics": [
            {"label": "Peak score matrix materialized", "broken": _T * _T, "fixed": 16 * 16, "unit": " elems", "better": "low", "broken_label": "Full (T x T)", "fixed_label": "Tile (Br x Bc)", "delta": f"{(_T * _T) // (16 * 16)}x smaller"},
            {"label": "Causal tiles evaluated", "broken": _tiles_f16, "fixed": _tiles_c16, "unit": " tiles", "better": "low", "broken_label": "All tiles", "fixed_label": "Causal skip"},
            {"label": "Max error vs PyTorch SDPA", "broken": float(f"{_max_err:.2e}"), "fixed": 0.0, "unit": "", "better": "note", "broken_label": "Measured diff", "fixed_label": "Exact attention"},
        ],
        "note": "Online softmax merges K/V tiles in 1 pass; FA2 defers dividing O_acc by l until each Q-block finishes.",
    }, allow_nan=False))
''')

# ---------- Part F: GPT-3 training settings ----------
STEP_GIVEN = MODEL5 + BATCH + '''
torch.manual_seed(1337)
model = GPT(''' + TINY + ''')
logits, loss = model(x, y)
loss.backward()
# not in the lecture: the gradient norm before clipping, for the checks
_norm_before = torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters()))'''
CLIP = 'norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)'
V.step(kind='mac', id='f1', part='F', at='2:17:42', title='Clip the global gradient norm at 1.0',
  say='After <code>backward</code>, clip the gradients of all parameters so that their global norm is at most 1.0. Keep the norm that the call returns in <code>norm</code>.',
  given=STEP_GIVEN,
  box='# your code: clip the gradients and keep the norm\n',
  blanks=[('# your code: clip the gradients and keep the norm', CLIP)],
  hint='The function lives in <code>torch.nn.utils</code>. Its name ends in an underscore because it changes the gradients in place.',
  holes='norm = torch.nn.utils.____(model.____(), ____)',
  checks='''
_chk('norm is the global norm from before the clip', lambda: _close(float(norm), _norm_before.item(), 1e-4))
_chk('the global gradient norm is now 1.0', lambda: _close(torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters())).item(), 1.0, 1e-4))
''')

WARM = '''    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps'''
CAP = '''    if it > max_steps:
        return min_lr'''
COS = '''    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # coeff starts at 1 and goes to 0
    return min_lr + coeff * (max_lr - min_lr)'''
GETLR = '''def get_lr(it):
    # 1) linear warmup for warmup_iters steps
''' + WARM + '''
    # 2) if it > lr_decay_iters, return min learning rate
''' + CAP + '''
    # 3) in between, use cosine decay down to min learning rate
''' + COS + '\n'
LR_GIVEN = '''import math
max_lr = 6e-4
min_lr = max_lr * 0.1
warmup_steps = 10
max_steps = 50'''
MW = '    # your code: the warmup line'
MC = '    # your code: after max_steps'
V.step(kind='here', id='f2', part='F', at='2:24:18', title='get_lr: linear warmup, and a floor at the end',
  say='During warmup, return max_lr times (it + 1) over warmup_steps. After <code>max_steps</code>, return <code>min_lr</code>.',
  given=LR_GIVEN,
  box=cut(cut(GETLR, WARM, MW), CAP, MC), blanks=[(MW, WARM), (MC, CAP)],
  hint='Each part is an <code>if</code> with a <code>return</code>. The +1 makes step 0 use a small rate, not 0.',
  holes='''    if it < ____:
        return max_lr * (____) / warmup_steps
    if it > ____:
        return ____''',
  checks='''
_chk('get_lr(0) is a tenth of max_lr', lambda: _close(get_lr(0), 6e-5, 1e-12))
_chk('get_lr(4) is half of max_lr', lambda: _close(get_lr(4), 3e-4, 1e-12))
_chk('get_lr(10) hits max_lr (warmup uses strict <)', lambda: _close(get_lr(0), 6e-5, 1e-12) and _close(get_lr(10), 6e-4, 1e-12))
_chk('get_lr(51) and get_lr(60), after max_steps, return min_lr', lambda: _close(get_lr(51), 6e-5, 1e-12) and _close(get_lr(60), 6e-5, 1e-12))
''')

M = '    # your code: decay_ratio, coeff and the cosine learning rate'
V.step(kind='here', id='f3', part='F', at='2:24:26', title='get_lr: cosine decay from max_lr to min_lr',
  say='Between warmup and <code>max_steps</code>, work out how far along the decay you are, from 0 to 1. Turn that into a cosine coefficient from 1 to 0, and return the rate between min_lr and max_lr.',
  given=LR_GIVEN,
  box=cut(GETLR, COS, M), blanks=[(M, COS)],
  hint='The coefficient is half of (1 + cos(pi times the ratio)). It is 1 at the start of the decay and 0 at the end.',
  holes='''    decay_ratio = (it - ____) / (max_steps - ____)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * ____))  # coeff starts at 1 and goes to 0
    return min_lr + ____ * (max_lr - min_lr)''',
  checks='''
_chk('get_lr(10), the start of the decay, is max_lr', lambda: _close(get_lr(10), 6e-4, 1e-12))
_chk('get_lr(20), quarter way, follows the cosine curve (not linear)', lambda: _close(get_lr(20), 6e-5 + 0.5 * (1.0 + math.cos(math.pi * 0.25)) * (6e-4 - 6e-5), 1e-12))
_chk('get_lr(30), half way, is 3.3e-4', lambda: _close(get_lr(30), 3.3e-4, 1e-12))
_chk('get_lr(50), the end, is min_lr', lambda: _close(get_lr(50), 6e-5, 1e-12))
''')

DECAY = '''        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]'''
CONF = '''
class GPT(GPT):

    def configure_optimizers(self, weight_decay, learning_rate, device_type):
        # start with all of the candidate parameters (that require grad)
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
''' + DECAY + '''
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8)
        return optimizer
'''
M = '        # your code: decay_params (2D and up) and nodecay_params (the rest)'
V.step(kind='mac', id='f4', part='F', at='2:30:10', title='Weight decay only on the 2D parameters',
  say='Split the parameters into two lists. <code>decay_params</code> holds every tensor with 2 or more dimensions. <code>nodecay_params</code> holds the rest: biases and LayerNorm weights.',
  given=MODEL5,
  box=cut(CONF, DECAY, M), blanks=[(M, DECAY)],
  hint='A tensor tells you its number of dimensions with <code>.dim()</code>. Loop over <code>param_dict.items()</code> in a list comprehension.',
  holes='''        decay_params = [p for n, p in param_dict.items() if p.____() >= ____]
        nodecay_params = [p for n, p in param_dict.items() if p.____() < ____]''',
  checks='''
torch.manual_seed(0)
_m = GPT(''' + TINY + ''')
_g = _m.configure_optimizers(weight_decay=0.1, learning_rate=6e-4, device_type='cpu').param_groups
_chk('10 2D weight tensors get weight decay 0.1', lambda: len(_g[0]['params']) == 10 and _g[0]['weight_decay'] == 0.1 and all(p.dim() >= 2 for p in _g[0]['params']))
_chk('18 1D bias and LayerNorm tensors get no weight decay', lambda: len(_g[1]['params']) == 18 and all(p.dim() < 2 for p in _g[1]['params']))
_chk('the LayerNorm weight of ln_f is in the no-decay group', lambda: any(p is _m.transformer.ln_f.weight for p in _g[1]['params']))
''')

ACC_ANS = '''    loss = loss / grad_accum_steps
    loss_accum += loss.detach()
    loss.backward()'''
ACC = '''optimizer.zero_grad()
loss_accum = 0.0
for micro_step in range(grad_accum_steps):
    x, y = train_loader.next_batch()
    logits, loss = model(x, y)
''' + ACC_ANS + '\n'
M = '    # your code: scale the loss, add it to loss_accum, backward'
V.step(kind='mac', id='f5', part='F', at='2:44:23', title='Gradient accumulation: divide the loss',
  say='In each micro step, divide the loss by <code>grad_accum_steps</code>. Add a detached copy to <code>loss_accum</code>, then backpropagate. The gradients then match one big batch.',
  given=MODEL5 + LOADER + '''
torch.manual_seed(1337)
model = GPT(''' + TINY + ''')
optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4)
train_loader = DataLoaderLite(B=2, T=32)
grad_accum_steps = 4  # 4 micro batches of 2 x 32 tokens make one batch of 256 tokens''',
  box=cut(ACC, ACC_ANS, M), blanks=[(M, ACC_ANS)],
  hint='Each micro loss is a mean over its own batch. Backward adds the gradients up, so scale each loss first. <code>detach()</code> keeps loss_accum out of the graph.',
  holes='''    loss = loss / ____
    loss_accum += loss.____()
    loss.____()''',
  checks='''
_X = train_loader.tokens[:257][:-1].view(8, 32)
_Y = train_loader.tokens[:257][1:].view(8, 32)
_full = model(_X, _Y)[1]
_chk('loss_accum is the mean loss of the 256 tokens', lambda: _close(float(loss_accum), _full.item(), 1e-4))
_chk('loss_accum is detached from the autograd graph', lambda: float(loss_accum) > 0 and not getattr(loss_accum, 'requires_grad', False))
_chk('the lm_head gradient matches one batch of 8 x 32', lambda: torch.allclose(model.lm_head.weight.grad, torch.autograd.grad(_full, model.lm_head.weight)[0], atol=1e-6))
''')

F5B_A1 = '''        if divide:
            loss = loss / grad_accum_steps
        loss.backward()'''
F5B_A2 = '    pre_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)'
F5B_M1 = '        # your code: divide loss by grad_accum_steps when divide is True, then backward\n        pass'
F5B_M2 = '    # your code: clip global grad norm in place to max_norm and save pre_norm\n    pre_norm = None'
F5B_CODE = '''def accum_grad(model, X_full, Y_full, grad_accum_steps, divide=True):
    model.zero_grad()
    B_micro = X_full.size(0) // grad_accum_steps
    for k in range(grad_accum_steps):
        xb = X_full[k * B_micro:(k + 1) * B_micro]
        yb = Y_full[k * B_micro:(k + 1) * B_micro]
        loss = F.cross_entropy(model(xb), yb)
''' + F5B_A1 + '''

def clip_outlier(model, X_spike, Y_spike, max_norm=1.0):
    model.zero_grad()
    loss = F.cross_entropy(model(X_spike), Y_spike)
    loss.backward()
''' + F5B_A2 + '''
    return float(pre_norm)
'''
V.step(kind='mac', id='f5b', part='F', at='2:44:40', optional=True, title='Gradient accumulation / K bug & clip_grad_norm_(1.0)',
  say='Prove two classic training bugs live. First, in <code>accum_grad</code>, divide each micro-batch loss by <code>grad_accum_steps</code> when <code>divide=True</code> so the accumulated gradient matches a single full batch instead of growing <code>K</code>x too large. Second, in <code>clip_outlier</code>, apply <code>clip_grad_norm_</code> so an outlier spike is rescaled to norm 1.0 without changing its direction.',
  given=HEAD + '''
def make_tiny_mlp():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 16))

def flat_grad(model):
    return torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()])''',
  box=cut(cut(F5B_CODE, F5B_A1, F5B_M1), F5B_A2, F5B_M2),
  blanks=[(F5B_M1, F5B_A1), (F5B_M2, F5B_A2)],
  hint='In <code>accum_grad</code>, guard <code>loss = loss / grad_accum_steps</code> with <code>if divide:</code> right before <code>loss.backward()</code>. In <code>clip_outlier</code>, call <code>torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)</code>.',
  holes='''        if divide:
            loss = loss / ____
        loss.____()
    pre_norm = torch.nn.utils.____(model.____(), max_norm)''',
  checks='''
import json as _ab_json
_K, _Bm = 8, 4
torch.manual_seed(7)
_Xf = torch.randn(_K * _Bm, 32)
_Yf = torch.randint(0, 16, (_K * _Bm,))
_m = make_tiny_mlp()
_m.zero_grad()
F.cross_entropy(_m(_Xf), _Yf).backward()
_g_full = flat_grad(_m).clone()
accum_grad(_m, _Xf, _Yf, _K, divide=False)
_g_broken = flat_grad(_m).clone()
_norm_broken = _g_broken.norm().item()
accum_grad(_m, _Xf, _Yf, _K, divide=True)
_g_fixed = flat_grad(_m).clone()
_norm_fixed = _g_fixed.norm().item()
_ratio = _norm_broken / max(_norm_fixed, 1e-12)
_max_diff = (_g_fixed - _g_full).abs().max().item()
_X_spike = _Xf * 10.0
_m.zero_grad()
F.cross_entropy(_m(_X_spike), _Yf).backward()
_g_pre = flat_grad(_m).clone()
_pre_norm = clip_outlier(_m, _X_spike, _Yf, 1.0)
_g_post = flat_grad(_m).clone()
_post_norm = _g_post.norm().item()
_cos = F.cosine_similarity(_g_pre.unsqueeze(0), _g_post.unsqueeze(0)).item()
_pre_norm_half = clip_outlier(_m, _X_spike, _Yf, 0.5)
_post_norm_half = flat_grad(_m).norm().item()
_chk('omitting / K inflates accumulated grad norm by K = 8x', lambda: abs(_ratio - _K) < 0.1)
_chk('dividing by K matches single full-batch gradient (atol=1e-5)', lambda: torch.allclose(_g_fixed, _g_full, atol=1e-5))
_chk('outlier spike returns true pre-clip norm (> 2.0) and clips to exact max_norm (1.0 and 0.5)', lambda: _pre_norm > 2.0 and _close(_pre_norm, _g_pre.norm().item(), 1e-4) and _close(_post_norm, 1.0, 1e-3) and _close(_post_norm_half, 0.5, 1e-3))
_chk('clip_grad_norm_(1.0) preserves gradient direction (cos > 0.999)', lambda: _cos > 0.999)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "Grad accum / K bug & global norm clipping",
        "subtitle": "K=8 micro-batches vs full batch, plus 10x outlier spike",
        "metrics": [
            {"label": "Accumulated grad norm", "broken": round(_norm_broken, 3), "fixed": round(_norm_fixed, 3), "unit": "", "better": "low", "broken_label": "No / K", "fixed_label": "With / K", "delta": f"{_ratio:.1f}x inflated"},
            {"label": "Full-batch max grad diff", "broken": float(f"{_max_diff:.2e}"), "fixed": 0.0, "unit": "", "better": "note", "broken_label": "Measured diff", "fixed_label": "Exact match"},
            {"label": "Outlier batch grad norm", "broken": round(_pre_norm, 2), "fixed": round(_post_norm, 3), "unit": "", "better": "low", "broken_label": "Unclipped", "fixed_label": "Clipped (1.0)"},
        ],
        "note": f"Dividing by K=8 recovers the exact full-batch gradient; clipping rescales spikes to ||g||<=1.0 with cos={_cos:.4f}.",
    }, allow_nan=False))
''')

# ---------- Part G: speedrun essentials ----------
G1_ANS = '''cfg = GPTConfig(block_size=32, vocab_size=50304, n_layer=2, n_head=2, n_embd=32)
model = GPT(cfg)
logits, loss = model(x, y)'''
G1_M = '# your code: tiny cfg (block_size=32, n_layer=2, n_head=2, n_embd=32) with vocab_size=50304, model, then logits and loss'
V.step(kind='mac', id='g1', part='G', at='2:08:50', title='Pad vocab_size from 50257 to 50304',
  say='50257 is an ugly number for GPU kernels. Build a tiny <code>cfg</code> (<code>block_size=32, n_layer=2, n_head=2, n_embd=32</code>) with <code>vocab_size=50304</code> (the next multiple of 128), build <code>model</code>, and run it on <code>(x, y)</code> into <code>logits, loss</code>. Extra logits never appear in targets and get driven down by cross-entropy.',
  given=MODEL5 + BATCH + '\ntorch.manual_seed(0)',
  box=G1_M + '\n',
  blanks=[(G1_M, G1_ANS)],
  hint='Keep the tiny dims (<code>block_size=32, n_layer=2, n_head=2, n_embd=32</code>) and change only <code>vocab_size=50304</code>.',
  holes='''cfg = GPTConfig(block_size=32, vocab_size=____, n_layer=2, n_head=2, n_embd=32)
model = GPT(____)
logits, loss = model(____, ____)''',
  checks='''
_chk('cfg keeps tiny dims with vocab_size=50304 (a multiple of 128)', lambda: cfg.vocab_size == 50304 and cfg.vocab_size % 128 == 0 and (cfg.block_size, cfg.n_layer, cfg.n_head, cfg.n_embd) == (32, 2, 2, 32))
_chk('logits come from model(x, y) with 50304 channels while targets stay below 50257', lambda: tuple(logits.shape) == (4, 32, 50304) and int(y.max().item()) < 50257 and torch.allclose(logits, model(x)[0], atol=1e-5))
_chk('loss is valid cross-entropy over all 50304 logits', lambda: _close(loss.item(), F.cross_entropy(logits.view(-1, 50304), y.view(-1)).item(), 1e-5))
''')

G2_ANS = '''torch.set_float32_matmul_precision("high")
with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    logits, loss = model(x, y)'''
G2_M = '# your code: enable TF32 matmul precision, then get logits, loss from model(x, y) under cpu bfloat16 autocast'
V.step(kind='mac', id='g2', part='G', at='1:45:10', title='TF32 matmul precision and bfloat16 autocast',
  say='Set float32 matmul precision to <code>"high"</code> (TF32 on Ampere+ GPUs), then wrap <code>logits, loss = model(x, y)</code> in <code>torch.autocast</code> with <code>device_type="cpu"</code> and <code>dtype=torch.bfloat16</code>. Weights stay float32 while activations and logits run in bfloat16.',
  given=MODEL5 + BATCH + '''
torch.set_float32_matmul_precision("highest")
torch.manual_seed(0)
model = GPT(''' + TINY + ''')''',
  box=G2_M + '\n',
  blanks=[(G2_M, G2_ANS)],
  hint='Call <code>torch.set_float32_matmul_precision("high")</code>, then open <code>with torch.autocast(device_type="cpu", dtype=torch.bfloat16):</code>.',
  holes='''torch.set_float32_matmul_precision(____)
with torch.____(device_type="cpu", dtype=torch.____):
    logits, loss = model(x, y)''',
  checks='''
with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    _ref_logits, _ref_loss = model(x, y)
_chk('float32 matmul precision is set to high', lambda: torch.get_float32_matmul_precision() == "high")
_chk('logits and loss match cpu bfloat16 autocast execution', lambda: logits.dtype == torch.bfloat16 and loss is not None and torch.equal(logits, _ref_logits) and _close(loss.item(), _ref_loss.item(), 1e-6))
_chk('model weights stay float32 while autocast runs', lambda: model.lm_head.weight.dtype == torch.float32 and logits.dtype == torch.bfloat16)
''')

G3_TAG = '        self.c_proj.NANOGPT_SCALE_INIT = 1'
G3_MA = '        # your code: tag self.c_proj with NANOGPT_SCALE_INIT = 1 (attention)'
G3_MM = '        # your code: tag self.c_proj with NANOGPT_SCALE_INIT = 1 (MLP)'
G3_BOX = cut(ATTN5, G3_TAG, G3_MA) + cut(MLP4, G3_TAG, G3_MM)
V.step(kind='mac', id='g3', part='G', at='1:20:20', title='Tag residual c_proj layers with NANOGPT_SCALE_INIT',
  say='In step d4 the <code>NANOGPT_SCALE_INIT</code> flag was pre-filled. Tag <code>self.c_proj.NANOGPT_SCALE_INIT = 1</code> in both <code>CausalSelfAttention</code> and <code>MLP</code> so <code>_init_weights</code> scales only the residual output projections.',
  given=HEAD + CFG,
  box=G3_BOX.strip('\n'),
  blanks=[(G3_MA, G3_TAG), (G3_MM, G3_TAG)],
  hint='Attach the attribute directly on <code>self.c_proj</code> right after creating it in each <code>__init__</code>.',
  holes='''        self.c_proj.____ = 1
        self.c_proj.____ = 1''',
  checks=BLOCK1 + GPT4 + TINY_M + '''
_tagged = [n for n, mod in _m.named_modules() if hasattr(mod, 'NANOGPT_SCALE_INIT')]
_chk('all four c_proj layers (and no others) carry truthy NANOGPT_SCALE_INIT', lambda: _tagged == ['transformer.h.0.attn.c_proj', 'transformer.h.0.mlp.c_proj', 'transformer.h.1.attn.c_proj', 'transformer.h.1.mlp.c_proj'] and all(bool(getattr(mod, 'NANOGPT_SCALE_INIT', False)) for _, mod in _m.named_modules() if hasattr(mod, 'NANOGPT_SCALE_INIT')))
_chk('tagged attention c_proj has scaled std near 0.01', lambda: _close(_m.transformer.h[0].attn.c_proj.weight.std().item(), 0.01, 0.0015))
_chk('tagged MLP c_proj has scaled std near 0.01', lambda: _close(_m.transformer.h[1].mlp.c_proj.weight.std().item(), 0.01, 0.0015))
''')

G4_A1 = '''    if ddp:
        model.require_backward_grad_sync = (micro_step == grad_accum_steps - 1)'''
G4_A2 = '''if ddp:
    dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)'''
G4_M1 = '    # your code: sync DDP gradients only on the last micro_step'
G4_M2 = '# your code: average loss_accum across ranks with dist.all_reduce'
G4_CODE = '''optimizer.zero_grad()
loss_accum = 0.0
for micro_step in range(grad_accum_steps):
    x, y = train_loader.next_batch()
    logits, loss = model(x, y)
    loss = loss / grad_accum_steps
    loss_accum += loss.detach()
''' + G4_A1 + '''
    loss.backward()
''' + G4_A2 + '\n'
V.step(kind='mac', id='g4', part='G', at='2:55:10', title='DDP: sync only on the last micro-step and all_reduce loss',
  say='Under DDP, syncing gradients on every micro-step wastes bandwidth. Set <code>model.require_backward_grad_sync</code> to <code>True</code> only on the final micro-step before <code>loss.backward()</code>. After the loop, average <code>loss_accum</code> across ranks with <code>dist.all_reduce</code>.',
  given=MODEL5 + LOADER + '''
class _MockReduceOp:
    AVG = "AVG"

class _MockDist:
    ReduceOp = _MockReduceOp
    def __init__(self):
        self.calls = []
    def all_reduce(self, tensor, op=None):
        self.calls.append(("all_reduce", op))
        tensor.mul_(0.5)  # simulate averaging with a lower-loss peer rank

dist = _MockDist()
ddp = True
torch.manual_seed(1337)
model = GPT(''' + TINY + ''')
optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4)
train_loader = DataLoaderLite(B=2, T=32)
grad_accum_steps = 4
sync_log = []
model.lm_head.weight.register_hook(lambda g: sync_log.append(getattr(model, "require_backward_grad_sync", None)))''',
  box=cut(cut(G4_CODE, G4_A1, G4_M1), G4_A2, G4_M2),
  blanks=[(G4_M1, G4_A1), (G4_M2, G4_A2)],
  hint='Compare <code>micro_step == grad_accum_steps - 1</code> right before <code>loss.backward()</code>. Then pass <code>op=dist.ReduceOp.AVG</code> to <code>dist.all_reduce</code>.',
  holes='''    if ddp:
        model.____ = (micro_step == ____ - 1)
if ddp:
    dist.____(loss_accum, op=dist.ReduceOp.____)''',
  checks='''
_X = train_loader.tokens[:257][:-1].view(8, 32)
_Y = train_loader.tokens[:257][1:].view(8, 32)
_full = model(_X, _Y)[1].item()
_chk('gradient sync is False on micro-steps 0..2 and True only on step 3', lambda: sync_log == [False, False, False, True])
_chk('dist.all_reduce was called once with ReduceOp.AVG after the loop', lambda: dist.calls == [("all_reduce", dist.ReduceOp.AVG)])
_chk('loss_accum was reduced in place and stays detached', lambda: not getattr(loss_accum, 'requires_grad', False) and _close(float(loss_accum), _full * 0.5, 1e-4))
''')

# ---------- Part H: final hour (from_pretrained, FineWeb shards, val, HellaSwag, torchrun DDP) ----------
H1_ANS = '''    transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
    for k in sd_keys_hf:
        if any(k.endswith(w) for w in transposed):
            assert sd_hf[k].shape[::-1] == sd[k].shape
            with torch.no_grad():
                sd[k].copy_(sd_hf[k].t())
        else:
            assert sd_hf[k].shape == sd[k].shape
            with torch.no_grad():
                sd[k].copy_(sd_hf[k])'''
H1_M = '    # your code: list the 4 Conv1D weight suffixes, assert matching shapes, and copy sd_hf into sd under torch.no_grad()'
H1_CODE = '''def from_pretrained(config, sd_hf):
    model = GPT(config)
    sd = model.state_dict()
    sd_keys = [k for k in sd.keys() if not k.endswith('.attn.bias')]
    sd_keys_hf = [k for k in sd_hf.keys()
                  if not k.endswith('.attn.masked_bias') and not k.endswith('.attn.bias')]
    assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
''' + H1_ANS + '''
    return model

GPT.from_pretrained = staticmethod(from_pretrained)
'''
V.step(kind='mac', id='h1', part='H', at='0:29:45', title='GPT.from_pretrained: transpose Conv1D weights and copy HF state_dict',
  say='HuggingFace GPT-2 stores four linear layers as OpenAI <code>Conv1D</code> weights (transposed relative to <code>nn.Linear</code>): <code>attn.c_attn.weight</code>, <code>attn.c_proj.weight</code>, <code>mlp.c_fc.weight</code>, and <code>mlp.c_proj.weight</code>. Loop over <code>sd_keys_hf</code>, assert the (reversed or exact) shapes match <code>sd[k]</code>, and copy each tensor in place under <code>torch.no_grad()</code>.',
  given=MODEL5 + '''
def make_fake_hf_sd(config):
    torch.manual_seed(42)
    C, V, T = config.n_embd, config.vocab_size, config.block_size
    sd_hf = {}
    wte = torch.randn(V, C) * 0.02
    sd_hf['transformer.wte.weight'] = wte
    sd_hf['transformer.wpe.weight'] = torch.randn(T, C) * 0.02
    sd_hf['lm_head.weight'] = wte.clone()
    sd_hf['transformer.ln_f.weight'] = torch.ones(C) + torch.randn(C) * 0.05
    sd_hf['transformer.ln_f.bias'] = torch.randn(C) * 0.02
    for i in range(config.n_layer):
        p = f'transformer.h.{i}.'
        sd_hf[p + 'ln_1.weight'] = torch.ones(C) + torch.randn(C) * 0.05
        sd_hf[p + 'ln_1.bias'] = torch.randn(C) * 0.02
        sd_hf[p + 'attn.c_attn.weight'] = torch.randn(C, 3 * C) * 0.05
        sd_hf[p + 'attn.c_attn.bias'] = torch.randn(3 * C) * 0.02
        sd_hf[p + 'attn.c_proj.weight'] = torch.randn(C, C) * 0.05
        sd_hf[p + 'attn.c_proj.bias'] = torch.randn(C) * 0.02
        sd_hf[p + 'attn.bias'] = torch.tril(torch.ones(T, T)).view(1, 1, T, T)
        sd_hf[p + 'attn.masked_bias'] = torch.tensor(-1e4)
        sd_hf[p + 'ln_2.weight'] = torch.ones(C) + torch.randn(C) * 0.05
        sd_hf[p + 'ln_2.bias'] = torch.randn(C) * 0.02
        sd_hf[p + 'mlp.c_fc.weight'] = torch.randn(C, 4 * C) * 0.05
        sd_hf[p + 'mlp.c_fc.bias'] = torch.randn(4 * C) * 0.02
        sd_hf[p + 'mlp.c_proj.weight'] = torch.randn(4 * C, C) * 0.05
        sd_hf[p + 'mlp.c_proj.bias'] = torch.randn(C) * 0.02
    return sd_hf

def hf_conv1d_forward(sd_hf, config, idx):
    B, T = idx.size()
    C, nh = config.n_embd, config.n_head
    pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
    x = sd_hf['transformer.wte.weight'][idx] + sd_hf['transformer.wpe.weight'][pos]
    for i in range(config.n_layer):
        p = f'transformer.h.{i}.'
        h = F.layer_norm(x, (C,), sd_hf[p + 'ln_1.weight'], sd_hf[p + 'ln_1.bias'])
        qkv = h @ sd_hf[p + 'attn.c_attn.weight'] + sd_hf[p + 'attn.c_attn.bias']
        q, k, v = qkv.split(C, dim=2)
        k = k.view(B, T, nh, C // nh).transpose(1, 2)
        q = q.view(B, T, nh, C // nh).transpose(1, 2)
        v = v.view(B, T, nh, C // nh).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = y @ sd_hf[p + 'attn.c_proj.weight'] + sd_hf[p + 'attn.c_proj.bias']
        x = x + y
        h = F.layer_norm(x, (C,), sd_hf[p + 'ln_2.weight'], sd_hf[p + 'ln_2.bias'])
        h = h @ sd_hf[p + 'mlp.c_fc.weight'] + sd_hf[p + 'mlp.c_fc.bias']
        h = F.gelu(h, approximate='tanh')
        h = h @ sd_hf[p + 'mlp.c_proj.weight'] + sd_hf[p + 'mlp.c_proj.bias']
        x = x + h
    x = F.layer_norm(x, (C,), sd_hf['transformer.ln_f.weight'], sd_hf['transformer.ln_f.bias'])
    return x @ sd_hf['lm_head.weight'].t()

cfg_hf = GPTConfig(block_size=16, vocab_size=64, n_layer=2, n_head=2, n_embd=32)
sd_hf = make_fake_hf_sd(cfg_hf)''',
  box=cut(H1_CODE, H1_ANS, H1_M),
  blanks=[(H1_M, H1_ANS)],
  hint='Check <code>any(k.endswith(w) for w in transposed)</code>. For Conv1D keys assert <code>sd_hf[k].shape[::-1] == sd[k].shape</code> and call <code>sd[k].copy_(sd_hf[k].t())</code> inside <code>with torch.no_grad():</code>.',
  holes='''    transposed = ['attn.c_attn.weight', '____', 'mlp.c_fc.weight', '____']
    for k in sd_keys_hf:
        if any(k.endswith(w) for w in transposed):
            assert sd_hf[k].shape[____] == sd[k].shape
            with torch.no_grad():
                sd[k].copy_(sd_hf[k].____())
        else:
            assert sd_hf[k].shape == sd[k].shape
            with torch.no_grad():
                sd[k].copy_(sd_hf[k])''',
  checks='''
torch.manual_seed(7)
_m = GPT.from_pretrained(cfg_hf, sd_hf)
_sd = _m.state_dict()
_idx = torch.randint(0, cfg_hf.vocab_size, (2, 12))
with torch.no_grad():
    _logits, _ = _m(_idx)
    _ref_logits = hf_conv1d_forward(sd_hf, cfg_hf, _idx)
_t_keys = ['transformer.h.0.attn.c_attn.weight', 'transformer.h.0.attn.c_proj.weight',
           'transformer.h.1.mlp.c_fc.weight', 'transformer.h.1.mlp.c_proj.weight']
_bad_hf = dict(sd_hf)
_bad_hf['transformer.h.0.attn.c_attn.weight'] = torch.zeros(1, 1)
_bad_raised = False
try:
    GPT.from_pretrained(cfg_hf, _bad_hf)
except AssertionError:
    _bad_raised = True
_chk('all four Conv1D weight groups are transposed copies of sd_hf', lambda: all(torch.allclose(_sd[k], sd_hf[k].t()) for k in _t_keys))
_chk('non-transposed weights (wte, wpe, ln_f) match sd_hf exactly', lambda: torch.allclose(_sd['transformer.wte.weight'], sd_hf['transformer.wte.weight']) and torch.allclose(_sd['transformer.wpe.weight'], sd_hf['transformer.wpe.weight']) and torch.allclose(_sd['transformer.ln_f.weight'], sd_hf['transformer.ln_f.weight']))
_chk('forward logits match HF Conv1D reference identically (atol=1e-5)', lambda: torch.allclose(_logits, _ref_logits, atol=1e-5))
_chk('shape mismatch in sd_hf raises AssertionError', lambda: _bad_raised)
''')

H2_A1 = '''    npt = np.load(filename)
    npt = npt.astype(np.int32)
    ptt = torch.tensor(npt, dtype=torch.long)
    return ptt'''
H2_A2 = '''        self.current_position += B * T * self.num_processes
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_tokens(self.shards[self.current_shard])
            self.current_position = B * T * self.process_rank'''
H2_M1 = '    # your code: load uint16 .npy file, cast to int32, and return a torch.long tensor\n    pass'
H2_M2 = '        # your code: stride by B * T * num_processes and roll over to the next shard when out of bounds\n        pass'
H2_CODE = '''def load_tokens(filename):
''' + H2_A1 + '''

class DataLoaderLite:
    def __init__(self, B, T, process_rank, num_processes, shard_dir, split):
        self.B = B
        self.T = T
        self.process_rank = process_rank
        self.num_processes = num_processes
        assert split in {'train', 'val'}
        shards = sorted([os.path.join(shard_dir, s) for s in os.listdir(shard_dir) if split in s])
        self.shards = shards
        assert len(shards) > 0, f"no shards found for split {split}"
        self.reset()

    def reset(self):
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = self.B * self.T * self.process_rank

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position + B * T + 1]
        x = (buf[:-1]).view(B, T)
        y = (buf[1:]).view(B, T)
''' + H2_A2 + '''
        return x, y
'''
V.step(kind='mac', id='h2', part='H', at='3:11:20', title='Sharded FineWeb-Edu DataLoaderLite with multi-rank stride',
  say='FineWeb-Edu shards are saved as <code>uint16</code> NumPy arrays. Implement <code>load_tokens</code> to read a <code>.npy</code> shard into a <code>torch.long</code> tensor (casting via <code>np.int32</code> so tokens above 32767 stay unsigned), then advance <code>current_position</code> by <code>B * T * self.num_processes</code> and roll over to <code>(current_shard + 1) % len(shards)</code> when the next step would run past the shard.',
  given='import os\nimport numpy as np\nimport torch',
  box=cut(cut(H2_CODE, H2_A1, H2_M1), H2_A2, H2_M2),
  blanks=[(H2_M1, H2_A1), (H2_M2, H2_A2)],
  hint='Use <code>np.load(filename).astype(np.int32)</code> then <code>torch.tensor(..., dtype=torch.long)</code>. On rollover, reset <code>self.current_position = B * T * self.process_rank</code>.',
  holes='''    npt = np.load(filename)
    npt = npt.astype(np.____)
    ptt = torch.tensor(npt, dtype=torch.____)
    return ptt
        self.current_position += B * T * self.____
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.____)
            self.tokens = load_tokens(self.shards[self.current_shard])
            self.current_position = B * T * self.____''',
  checks='''
import tempfile as _tf
with _tf.TemporaryDirectory() as _td:
    _s0 = os.path.join(_td, 'edufineweb_train_000001.npy')
    _s1 = os.path.join(_td, 'edufineweb_train_000002.npy')
    _sv = os.path.join(_td, 'edufineweb_val_000000.npy')
    np.save(_s0, np.arange(0, 85, dtype=np.uint16))
    np.save(_s1, np.arange(50000, 50085, dtype=np.uint16))
    np.save(_sv, np.arange(2000, 2085, dtype=np.uint16))
    _t1 = load_tokens(_s1)
    _r0 = DataLoaderLite(B=2, T=8, process_rank=0, num_processes=2, shard_dir=_td, split='train')
    _r1 = DataLoaderLite(B=2, T=8, process_rank=1, num_processes=2, shard_dir=_td, split='train')
    _x0_a, _y0_a = _r0.next_batch()
    _x1_a, _y1_a = _r1.next_batch()
    _x0_b, _ = _r0.next_batch()
    _x1_b, _ = _r1.next_batch()
    _shard_after_roll = (_r0.current_shard, _r1.current_shard, _r0.current_position, _r1.current_position)
    _x0_c, _ = _r0.next_batch()
    _x1_c, _ = _r1.next_batch()
    _r0.next_batch()
    _r1.next_batch()
    _shard_after_wrap = (_r0.current_shard, _r1.current_shard, _r0.current_position, _r1.current_position)
    _val = DataLoaderLite(B=2, T=8, process_rank=0, num_processes=1, shard_dir=_td, split='val')
    _xv, _ = _val.next_batch()
_chk('load_tokens converts uint16 shard to 1D torch.long without sign overflow (>32767)', lambda: _t1.dtype == torch.long and _t1.shape == (85,) and int(_t1[0].item()) == 50000 and int(_t1[-1].item()) == 50084)
_chk('rank 0 and rank 1 read disjoint slices and stride by B * T * num_processes', lambda: int(_x0_a[0, 0]) == 0 and int(_y0_a[0, 0]) == 1 and int(_x1_a[0, 0]) == 16 and int(_x0_b[0, 0]) == 32 and int(_x1_b[0, 0]) == 48)
_chk('shard rollover moves both ranks to shard 1 and resets position to B * T * process_rank', lambda: _shard_after_roll == (1, 1, 0, 16) and int(_x0_c[0, 0]) == 50000 and int(_x1_c[0, 0]) == 50016)
_chk('second rollover wraps cleanly back to shard 0 and val split isolates val shards', lambda: _shard_after_wrap == (0, 0, 0, 16) and len(_val.shards) == 1 and int(_xv[0, 0]) == 2000)
''')

H3_A1 = '''model.eval()
val_loader.reset()
with torch.no_grad():
    val_loss_accum = 0.0
    for _ in range(val_loss_steps):
        x, y = val_loader.next_batch()
        logits, loss = model(x, y)
        loss = loss / val_loss_steps
        val_loss_accum += loss.detach()'''
H3_A2 = '''if ddp:
    dist.all_reduce(val_loss_accum, op=dist.ReduceOp.AVG)'''
H3_M1 = '# your code: switch model to eval, reset val_loader, and average loss over val_loss_steps inside torch.no_grad()'
H3_M2 = '# your code: if ddp, average val_loss_accum across ranks with dist.all_reduce'
H3_CODE = H3_A1 + '\n' + H3_A2 + '\n'
V.step(kind='mac', id='h3', part='H', at='3:25:15', title='Validation loss evaluation loop with DDP all_reduce',
  say='Every few hundred steps, evaluate the held-out validation split cleanly: call <code>model.eval()</code> and <code>val_loader.reset()</code>, average the loss across <code>val_loss_steps</code> batches inside <code>torch.no_grad()</code>, and call <code>dist.all_reduce(val_loss_accum, op=dist.ReduceOp.AVG)</code> when <code>ddp</code> is enabled.',
  given=MODEL5 + '''
class _TinyValLoader:
    def __init__(self, B, T, vocab_size):
        torch.manual_seed(99)
        self.B, self.T = B, T
        self.tokens = torch.randint(0, vocab_size, (B * T * 12 + 1,))
        self.current_position = B * T * 4  # intentionally offset to verify reset()
        self.reset_calls = 0

    def reset(self):
        self.current_position = 0
        self.reset_calls += 1

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position + B * T + 1]
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        self.current_position += B * T
        return x, y

class _MockReduceOp:
    AVG = "AVG"

class _MockDist:
    ReduceOp = _MockReduceOp
    def __init__(self):
        self.calls = []
    def all_reduce(self, tensor, op=None):
        self.calls.append(("all_reduce", op))
        tensor.mul_(0.5)

dist = _MockDist()
ddp = True
torch.manual_seed(1337)
_cfg = GPTConfig(block_size=16, vocab_size=64, n_layer=2, n_head=2, n_embd=32)
model = GPT(_cfg)
model.train()
val_loader = _TinyValLoader(B=2, T=16, vocab_size=64)
val_loss_steps = 4
grad_flags = []
train_flags = []
def _record_eval(mod, inp, out):
    grad_flags.append(torch.is_grad_enabled())
    train_flags.append(model.training)
model.lm_head.register_forward_hook(_record_eval)''',
  box=cut(cut(H3_CODE, H3_A1, H3_M1), H3_A2, H3_M2),
  blanks=[(H3_M1, H3_A1), (H3_M2, H3_A2)],
  hint='Call <code>model.eval()</code> and <code>val_loader.reset()</code> before opening <code>with torch.no_grad():</code>. Divide each batch loss by <code>val_loss_steps</code> and accumulate <code>loss.detach()</code>, then reduce with <code>op=dist.ReduceOp.AVG</code>.',
  holes='''model.____()
val_loader.____()
with torch.____():
    val_loss_accum = 0.0
    for _ in range(val_loss_steps):
        x, y = val_loader.next_batch()
        logits, loss = model(x, y)
        loss = loss / ____
        val_loss_accum += loss.detach()
if ddp:
    dist.____(val_loss_accum, op=dist.ReduceOp.____)''',
  checks='''
_user_grad_flags = list(grad_flags)
_user_train_flags = list(train_flags)
with torch.no_grad():
    _ref_sum = 0.0
    for _i in range(val_loss_steps):
        _p = _i * 2 * 16
        _b = val_loader.tokens[_p : _p + 2 * 16 + 1]
        _, _l = model(_b[:-1].view(2, 16), _b[1:].view(2, 16))
        _ref_sum += _l.item() / val_loss_steps
_chk('model ran in eval mode on all 4 validation batches', lambda: _user_train_flags == [False, False, False, False] and not model.training)
_chk('torch.no_grad() was active on all 4 validation batches', lambda: _user_grad_flags == [False, False, False, False])
_chk('val_loader.reset() was called before evaluating 4 batches', lambda: val_loader.reset_calls == 1 and val_loader.current_position == 4 * 2 * 16)
_chk('dist.all_reduce averaged val_loss_accum once with ReduceOp.AVG', lambda: dist.calls == [("all_reduce", dist.ReduceOp.AVG)] and _close(float(val_loss_accum), _ref_sum * 0.5, 1e-5))
''')

H4_A1 = '''    shift_logits = (logits[..., :-1, :]).contiguous()
    shift_tokens = (tokens[..., 1:]).contiguous()
    flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_shift_tokens = shift_tokens.view(-1)
    shift_losses = F.cross_entropy(flat_shift_logits, flat_shift_tokens, reduction='none')
    shift_losses = shift_losses.view(tokens.size(0), -1)'''
H4_A2 = '''    shift_mask = (mask[..., 1:]).contiguous()
    masked_shift_losses = shift_losses * shift_mask
    sum_loss = masked_shift_losses.sum(dim=1)
    avg_loss = sum_loss / shift_mask.sum(dim=1)
    pred_norm = avg_loss.argmin().item()'''
H4_M1 = '    # your code: shift logits and tokens by 1, then compute per-token cross_entropy with reduction="none"\n    pass'
H4_M2 = '    # your code: shift mask by 1, mask shift_losses, compute length-normalized avg_loss, and pick argmin()\n    pred_norm = None'
H4_CODE = '''def get_most_likely_row(tokens, mask, logits):
    # evaluate the autoregressive loss at all positions
''' + H4_A1 + '''
    # now get the average loss just for the completion region (where mask == 1), in each row
''' + H4_A2 + '''
    return pred_norm
'''
V.step(kind='mac', id='h4', part='H', at='3:38:10', title='HellaSwag zero-shot completion evaluation',
  say='HellaSwag evaluates 4 candidate completions per prompt. Shift <code>logits[..., :-1, :]</code> against <code>tokens[..., 1:]</code>, compute per-token <code>F.cross_entropy(..., reduction="none")</code>, mask with <code>shift_mask = mask[..., 1:]</code> so only completion tokens count, and divide <code>sum_loss</code> by <code>shift_mask.sum(dim=1)</code> so shorter wrong answers cannot win by having fewer terms.',
  given=HEAD,
  box=cut(cut(H4_CODE, H4_A1, H4_M1), H4_A2, H4_M2),
  blanks=[(H4_M1, H4_A1), (H4_M2, H4_A2)],
  hint='Flatten <code>shift_logits</code> to <code>(-1, V)</code> and <code>shift_tokens</code> to <code>(-1,)</code> before <code>F.cross_entropy(..., reduction="none")</code>, reshape back to <code>(4, T - 1)</code>, multiply by <code>shift_mask</code>, then divide <code>sum_loss</code> by <code>shift_mask.sum(dim=1)</code>.',
  holes='''    shift_logits = (logits[..., ____, :]).contiguous()
    shift_tokens = (tokens[..., ____]).contiguous()
    flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_shift_tokens = shift_tokens.view(-1)
    shift_losses = F.cross_entropy(flat_shift_logits, flat_shift_tokens, reduction=____)
    shift_losses = shift_losses.view(tokens.size(0), -1)
    shift_mask = (mask[..., ____]).contiguous()
    masked_shift_losses = shift_losses * ____
    sum_loss = masked_shift_losses.sum(dim=1)
    avg_loss = sum_loss / shift_mask.sum(dim=____)
    pred_norm = avg_loss.____().item()''',
  checks='''
import json as _ab_json
def _make_hs_suite():
    g = torch.Generator().manual_seed(2024)
    V = 32
    suite = []
    # 14 length-biased examples (correct answer is longer, 8-11 tokens, lower per-token NLL; distractors are short 2-3 tokens)
    # 6 balanced examples (correct answer is short 3-4 tokens, distractors are longer)
    for idx in range(20):
        ctx_len = 4 + (idx % 3)
        long_correct = idx < 14
        label = idx % 4
        if long_correct:
            lens = [2 + ((idx + r) % 2) for r in range(4)]
            lens[label] = 8 + (idx % 4)
        else:
            lens = [7 + ((idx + r) % 3) for r in range(4)]
            lens[label] = 3 + (idx % 2)
        T = ctx_len + max(lens)
        tokens = torch.zeros((4, T), dtype=torch.long)
        mask = torch.zeros((4, T), dtype=torch.long)
        logits = torch.zeros((4, T, V), dtype=torch.float32)
        ctx = torch.randint(0, V, (ctx_len,), generator=g)
        for r in range(4):
            tokens[r, :ctx_len] = ctx
            comp = torch.randint(0, V, (lens[r],), generator=g)
            tokens[r, ctx_len:ctx_len + lens[r]] = comp
            mask[r, ctx_len:ctx_len + lens[r]] = 1
            # Put misleading high loss in prompt prefix on the correct row (proves prompt mask == 0 is respected)
            for t in range(ctx_len - 1):
                tgt = int(tokens[r, t + 1].item())
                logits[r, t, :] = 0.0
                logits[r, t, tgt] = -4.0 if r == label else 3.0
            # Set completion prediction logits at positions t = ctx_len - 1 .. ctx_len + lens[r] - 2
            # (predicting tokens[r, t + 1] where mask[r, t + 1] == 1)
            for k in range(lens[r]):
                t = ctx_len - 1 + k
                tgt = int(tokens[r, t + 1].item())
                # First completion token (t == ctx_len - 1) is extra decisive to verify shift_mask = mask[..., 1:]
                if r == label:
                    boost = 4.5 if k == 0 else 2.8
                else:
                    boost = 0.4 if k == 0 else 1.2
                logits[r, t, :] = 0.0
                logits[r, t, tgt] = boost
        suite.append((tokens, mask, logits, label, lens, long_correct))
    return suite

_suite = _make_hs_suite()
_n_ex = len(_suite)
_raw_hits = 0
_norm_hits = 0
_long_n = 0
_long_raw_hits = 0
_long_norm_hits = 0
_raw_lens = []
_norm_lens = []
for _toks, _msk, _lgt, _lbl, _lens, _is_long in _suite:
    _sl = F.cross_entropy(_lgt[..., :-1, :].contiguous().view(-1, _lgt.size(-1)), _toks[..., 1:].contiguous().view(-1), reduction='none').view(4, -1)
    _sm = _msk[..., 1:].contiguous()
    _pred_raw = (_sl * _sm).sum(dim=1).argmin().item()
    _pred_norm = get_most_likely_row(_toks, _msk, _lgt)
    _raw_hits += int(_pred_raw == _lbl)
    _norm_hits += int(_pred_norm == _lbl)
    if _is_long:
        _long_n += 1
        _long_raw_hits += int(_pred_raw == _lbl)
        _long_norm_hits += int(_pred_norm == _lbl)
    _raw_lens.append(_lens[_pred_raw])
    if isinstance(_pred_norm, int) and 0 <= _pred_norm < 4:
        _norm_lens.append(_lens[_pred_norm])
_acc_raw = _raw_hits / _n_ex
_acc_norm = _norm_hits / _n_ex
_long_raw = _long_raw_hits / _long_n
_long_norm = _long_norm_hits / _long_n
_len_raw = sum(_raw_lens) / len(_raw_lens)
_len_norm = sum(_norm_lens) / len(_norm_lens) if _norm_lens else 0.0
# Shift probe: only the first completion token (predicted at t = ctx_len - 1) favors the label row,
# while distractors are confident on the padding token after the completion. mask[..., :-1] picks row 0.
_pt = torch.tensor([[1, 2, 3, 4, 5, 6]] * 4)
_pm = torch.tensor([[0, 0, 0, 1, 1, 0]] * 4)
_pl = torch.zeros((4, 6, 8))
for _r in range(4):
    _pl[_r, 3, 5] = 1.0
    if _r == 2:
        _pl[_r, 2, 4] = 5.0
    else:
        _pl[_r, 4, 6] = 6.0
_probe_pred = get_most_likely_row(_pt, _pm, _pl)
_chk('get_most_likely_row returns an int row index in 0..3', lambda: len(_norm_lens) == _n_ex)
_chk('length-normalized avg_loss reaches 100% accuracy (20/20) across all 4-choice examples', lambda: _norm_hits == _n_ex)
_chk('raw unnormalized sum_loss suffers length bias (< 50% accuracy vs 100% normalized)', lambda: _acc_raw < 0.5 and _acc_norm > _acc_raw + 0.5)
_chk('prompt-region noise and boundary shift are handled accurately (long-answer win rate 100%)', lambda: _long_norm == 1.0 and _long_raw == 0.0 and _probe_pred == 2)
if all(_c[1] for _c in _out):
    print("@@ABLATION@@" + _ab_json.dumps({
        "title": "HellaSwag: raw sum_loss vs length-normalized avg_loss",
        "subtitle": f"{_n_ex} 4-choice completions with varying lengths (2-11 tokens)",
        "metrics": [
            {"label": "4-choice accuracy", "broken": round(_acc_raw * 100.0, 1), "fixed": round(_acc_norm * 100.0, 1), "unit": "%", "better": "high", "broken_label": "Raw sum_loss", "fixed_label": "Normalized avg_loss", "delta": f"+{(_acc_norm - _acc_raw) * 100.0:.0f} pp"},
            {"label": "Long-answer win rate", "broken": round(_long_raw * 100.0, 1), "fixed": round(_long_norm * 100.0, 1), "unit": "%", "better": "high", "broken_label": "Raw sum_loss", "fixed_label": "Normalized avg_loss"},
            {"label": "Mean chosen length", "broken": round(_len_raw, 1), "fixed": round(_len_norm, 1), "unit": "tok", "better": "note", "broken_label": "Raw sum_loss", "fixed_label": "Normalized avg_loss"},
        ],
        "note": "Raw sum_loss penalizes longer completions (more positive NLL terms); dividing by shift_mask.sum(dim=1) removes length bias.",
    }, allow_nan=False))
''')

H5_ANS = '''    ddp = int(env.get('RANK', -1)) != -1
    if ddp:
        ddp_rank = int(env['RANK'])
        ddp_local_rank = int(env['LOCAL_RANK'])
        ddp_world_size = int(env['WORLD_SIZE'])
        device = f'cuda:{ddp_local_rank}'
        master_process = ddp_rank == 0
    else:
        ddp_rank = 0
        ddp_local_rank = 0
        ddp_world_size = 1
        master_process = True
        device = 'cpu'
    assert total_batch_size % (B * T * ddp_world_size) == 0, "total_batch_size must be divisible by B * T * ddp_world_size"
    grad_accum_steps = total_batch_size // (B * T * ddp_world_size)
    return {
        'ddp': ddp,
        'ddp_rank': ddp_rank,
        'ddp_local_rank': ddp_local_rank,
        'ddp_world_size': ddp_world_size,
        'device': device,
        'master_process': master_process,
        'grad_accum_steps': grad_accum_steps,
    }'''
H5_M = '    # your code: detect RANK/LOCAL_RANK/WORLD_SIZE, compute master_process, assert divisibility, and return grad_accum_steps\n    pass'
H5_CODE = '''def setup_ddp_config(env, total_batch_size=524288, B=16, T=1024):
''' + H5_ANS + '\n'
V.step(kind='mac', id='h5', part='H', at='2:50:10', title='torchrun DDP environment setup',
  say='When launched with <code>torchrun --standalone --nproc_per_node=8 train_gpt2.py</code>, PyTorch sets <code>RANK</code>, <code>LOCAL_RANK</code>, and <code>WORLD_SIZE</code> in <code>os.environ</code>. Parse them from <code>env</code> (falling back to single-process CPU when <code>RANK</code> is absent), set <code>master_process = ddp_rank == 0</code>, assert <code>total_batch_size % (B * T * ddp_world_size) == 0</code>, and compute <code>grad_accum_steps</code>.',
  given='import os',
  box=cut(H5_CODE, H5_ANS, H5_M),
  blanks=[(H5_M, H5_ANS)],
  hint='Check <code>ddp = int(env.get("RANK", -1)) != -1</code>. Under DDP, set <code>device = f"cuda:{ddp_local_rank}"</code>; otherwise <code>ddp_world_size = 1</code>, <code>master_process = True</code>, and <code>device = "cpu"</code>. Divide <code>total_batch_size // (B * T * ddp_world_size)</code>.',
  holes='''    ddp = int(env.get('____', -1)) != -1
    if ddp:
        ddp_rank = int(env['RANK'])
        ddp_local_rank = int(env['____'])
        ddp_world_size = int(env['____'])
        device = f'cuda:{ddp_local_rank}'
        master_process = ddp_rank == ____
    else:
        ddp_rank = 0
        ddp_local_rank = 0
        ddp_world_size = 1
        master_process = True
        device = 'cpu'
    assert total_batch_size % (B * T * ____) == 0
    grad_accum_steps = total_batch_size // (B * T * ____)
    return {
        'ddp': ddp,
        'ddp_rank': ddp_rank,
        'ddp_local_rank': ddp_local_rank,
        'ddp_world_size': ddp_world_size,
        'device': device,
        'master_process': master_process,
        'grad_accum_steps': grad_accum_steps,
    }''',
  checks='''
_single = setup_ddp_config({}, total_batch_size=524288, B=16, T=1024)
_rank0 = setup_ddp_config({'RANK': '0', 'LOCAL_RANK': '0', 'WORLD_SIZE': '8'}, total_batch_size=524288, B=16, T=1024)
_rank3 = setup_ddp_config({'RANK': '3', 'LOCAL_RANK': '3', 'WORLD_SIZE': '8'}, total_batch_size=524288, B=16, T=1024)
_bad_div = False
try:
    setup_ddp_config({'RANK': '0', 'LOCAL_RANK': '0', 'WORLD_SIZE': '8'}, total_batch_size=500000, B=16, T=1024)
except AssertionError:
    _bad_div = True
_chk('single-process fallback sets ddp=False, world_size=1, master=True, grad_accum_steps=32', lambda: _single == {'ddp': False, 'ddp_rank': 0, 'ddp_local_rank': 0, 'ddp_world_size': 1, 'device': 'cpu', 'master_process': True, 'grad_accum_steps': 32})
_chk('8-GPU rank 0 sets ddp=True, cuda:0, master=True, grad_accum_steps=4', lambda: _rank0 == {'ddp': True, 'ddp_rank': 0, 'ddp_local_rank': 0, 'ddp_world_size': 8, 'device': 'cuda:0', 'master_process': True, 'grad_accum_steps': 4})
_chk('8-GPU rank 3 sets cuda:3, master=False, grad_accum_steps=4', lambda: _rank3 == {'ddp': True, 'ddp_rank': 3, 'ddp_local_rank': 3, 'ddp_world_size': 8, 'device': 'cuda:3', 'master_process': False, 'grad_accum_steps': 4})
_chk('indivisible total_batch_size raises AssertionError', lambda: _bad_div)
''')

# ---------- Part I: checkpointing & Stage 2 GPT-2 (124M) launch ----------
I1_A1 = '''    checkpoint = {
        'model': model.state_dict(),
        'config': model.config,
        'step': step,
        'val_loss': val_loss,
        'optimizer': optimizer.state_dict(),
    }
    torch.save(checkpoint, path)'''
I1_A2 = '''    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    return checkpoint['step'], checkpoint['val_loss'], checkpoint['config']'''
I1_M1 = '    # your code: pack model, config, step, val_loss, and optimizer state into a dict and torch.save it\n    pass'
I1_M2 = '    # your code: torch.load the checkpoint (weights_only=False), restore model and optimizer, and return (step, val_loss, config)\n    pass'
I1_CODE = '''def save_checkpoint(path, model, optimizer, step, val_loss):
''' + I1_A1 + '''

def load_checkpoint(path, model, optimizer):
''' + I1_A2 + '\n'
V.step(kind='mac', id='i1', part='I', at='3:52:00', title='Checkpoint save and resume for long cloud runs',
  say='Long cloud training runs must survive disconnects without losing AdamW momentum. Save <code>model.state_dict()</code>, <code>model.config</code>, <code>step</code>, <code>val_loss</code>, and <code>optimizer.state_dict()</code> with <code>torch.save</code>, then restore both weights and optimizer moments with <code>torch.load(..., map_location="cpu", weights_only=False)</code> so continuation loss is bit-identical. When you are ready to launch the real 124M GPT-2 model on FineWeb-Edu, run <code>scripts/verify_stage2_gpt2_colab.py</code> on a Colab L4 or A100 GPU.',
  given=MODEL5 + '\nimport os\nimport tempfile',
  box=cut(cut(I1_CODE, I1_A1, I1_M1), I1_A2, I1_M2),
  blanks=[(I1_M1, I1_A1), (I1_M2, I1_A2)],
  hint='Store keys <code>"model"</code>, <code>"config"</code>, <code>"step"</code>, <code>"val_loss"</code>, and <code>"optimizer"</code>. In <code>load_checkpoint</code>, call both <code>model.load_state_dict</code> and <code>optimizer.load_state_dict</code>.',
  holes='''    checkpoint = {
        'model': model.____(),
        'config': model.____,
        'step': step,
        'val_loss': val_loss,
        'optimizer': optimizer.____(),
    }
    torch.____(checkpoint, path)
    checkpoint = torch.____(path, map_location='cpu', weights_only=False)
    model.____(checkpoint['model'])
    optimizer.____(checkpoint['optimizer'])
    return checkpoint['step'], checkpoint['val_loss'], checkpoint['config']''',
  checks='''
_cfg = GPTConfig(block_size=8, vocab_size=64, n_layer=2, n_head=2, n_embd=16)
torch.manual_seed(0)
_batches = [(torch.randint(0, 64, (2, 8)), torch.randint(0, 64, (2, 8))) for _ in range(5)]
torch.manual_seed(11)
_m1 = GPT(_cfg)
_opt1 = torch.optim.AdamW(_m1.parameters(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8)
for _bx, _by in _batches[:3]:
    _opt1.zero_grad()
    _, _loss = _m1(_bx, _by)
    _loss.backward()
    _opt1.step()

with tempfile.TemporaryDirectory() as _td:
    _ckpt_path = os.path.join(_td, 'model_00003.pt')
    save_checkpoint(_ckpt_path, _m1, _opt1, step=3, val_loss=4.125)
    _file_exists = os.path.isfile(_ckpt_path)
    _raw = torch.load(_ckpt_path, map_location='cpu', weights_only=False) if _file_exists else {}

    # Continue original run for 2 more steps
    _ref_losses = []
    for _bx, _by in _batches[3:]:
        _opt1.zero_grad()
        _, _loss = _m1(_bx, _by)
        _ref_losses.append(_loss.item())
        _loss.backward()
        _opt1.step()

    # Restore into a differently initialized model + fresh optimizer and continue for 2 steps
    torch.manual_seed(999)
    _m2 = GPT(_cfg)
    _opt2 = torch.optim.AdamW(_m2.parameters(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8)
    _ret = load_checkpoint(_ckpt_path, _m2, _opt2) if _file_exists else None
    _res_losses = []
    if _ret is not None:
        for _bx, _by in _batches[3:]:
            _opt2.zero_grad()
            _, _loss = _m2(_bx, _by)
            _res_losses.append(_loss.item())
            _loss.backward()
            _opt2.step()

    # Control: restoring weights WITHOUT optimizer state diverges on step 4
    torch.manual_seed(999)
    _m_noopt = GPT(_cfg)
    _opt_noopt = torch.optim.AdamW(_m_noopt.parameters(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8)
    _noopt_l4 = None
    if _file_exists and 'model' in _raw:
        _m_noopt.load_state_dict(_raw['model'])
        for _bx, _by in _batches[3:]:
            _opt_noopt.zero_grad()
            _, _loss = _m_noopt(_bx, _by)
            _noopt_l4 = _loss.item()
            _loss.backward()
            _opt_noopt.step()

_chk('checkpoint file exists with model, config, step, val_loss, and optimizer keys', lambda: _file_exists and set(_raw.keys()) >= {'model', 'config', 'step', 'val_loss', 'optimizer'})
_chk('load_checkpoint returns saved (step, val_loss, config)', lambda: _ret == (3, 4.125, _cfg))
_chk('restored model matches continuation step 3 loss bit-identically', lambda: len(_res_losses) == 2 and _res_losses[0] == _ref_losses[0])
_chk('restored optimizer state matches step 4 loss bit-identically (unlike fresh AdamW)', lambda: len(_res_losses) == 2 and _res_losses[1] == _ref_losses[1] and _noopt_l4 != _ref_losses[1])
''')

