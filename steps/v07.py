"""Video 7, Let's build GPT: 33 code-along steps (25 coding + 8 live training bridges) from build-along 07-build-gpt step01 to step09.

Times come from those files and from the chapter transcripts. Reference code is Andrej Karpathy's (MIT).
The step ids a1 ... i4 are keys in the owner's saved code (db codealong/code): do not rename them.
Coding steps in Parts D to I use a tiny config and random token ids for instant checks; live training
bridges (b4, d4, e2, f2, g2, h3, i5, i6) train real models on tiny Shakespeare on M1 MPS or Colab GPU.
"""
from ca_lib import Video, cut

V = Video(n=7, vid='kCc8FmEb1nY', title="Let's build GPT", folder='07-build-gpt')
V.part('A', 'Data: tokenizer, split and batches', 'step01_data.py', '0:07:53')
V.part('B', 'The bigram model', 'step02_bigram.py', '0:22:11')
V.part('C', 'The trick in self-attention', 'step03_attention_trick.py', '0:42:13')
V.part('D', 'Position embeddings and one head', 'step04_single_head.py', '0:58:27')
V.part('E', 'Multi-head attention', 'step05_multi_head.py', '1:21:59')
V.part('F', 'Feed-forward', 'step06_feed_forward.py', '1:24:25')
V.part('G', 'Blocks with residual connections', 'step07_residual.py', '1:26:49')
V.part('H', 'LayerNorm', 'step08_layernorm.py', '1:32:52')
V.part('I', 'The full GPT', 'step09_gpt.py', '1:37:50')

# ---------- Reference code, as in build-along 07-build-gpt ----------
TEXT = '''text = "First Citizen:\\nBefore we proceed any further, hear me speak.\\n\\nAll:\\nSpeak, speak.\\n"'''
VOCAB = '''chars = sorted(list(set(text)))
vocab_size = len(chars)'''
CODEC = '''stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]  # encoder: take a string, output a list of integers
decode = lambda l: "".join([itos[i] for i in l])  # decoder: take a list of integers, output a string'''
READ = '''import torch
import torch.nn as nn
from torch.nn import functional as F

with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()
''' + VOCAB + '\n' + CODEC + '\n'
SPLIT = '''data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))  # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]'''
GET_BATCH = '''def get_batch(split, batch_size, block_size, device):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y'''
G_DATA = READ + SPLIT + '\n\n' + GET_BATCH + '''

torch.manual_seed(1337)
xb, yb = get_batch("train", 4, 8, "cpu")
'''

BIGRAM = '''class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx and targets are both (B,T) tensor of integers
        logits = self.token_embedding_table(idx)  # (B,T,C)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:, -1, :]  # focus only on the last time step: (B, C)
            probs = F.softmax(logits, dim=-1)  # (B, C)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx'''

TINY = '''import torch
import torch.nn as nn
from torch.nn import functional as F

# a tiny config, so each run is fast; tokens are random ids, not Shakespeare
vocab_size = 65
batch_size = 4
block_size = 8
n_embd = 32
torch.manual_seed(1337)
xb = torch.randint(vocab_size, (batch_size, block_size))
yb = torch.randint(vocab_size, (batch_size, block_size))
'''
HEAD = '''class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)  # (B,T,hs)
        q = self.query(x)  # (B,T,hs)
        # compute attention scores ("affinities"), scaled by 1/sqrt(head_size)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # (B, T, T)
        wei = F.softmax(wei, dim=-1)  # (B, T, T)
        # perform the weighted aggregation of the values
        v = self.value(x)  # (B,T,hs)
        out = wei @ v  # (B, T, hs)
        return out'''
MHA5 = '''class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])

    def forward(self, x):
        return torch.cat([h(x) for h in self.heads], dim=-1)'''
FF6 = '''class FeedFoward(nn.Module):
    """ a simple linear layer followed by a non-linearity """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, n_embd),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)'''
MHA7 = '''class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        return out'''
FF7 = '''class FeedFoward(nn.Module):
    """ a simple linear layer followed by a non-linearity """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        return self.net(x)'''
BLOCK7 = '''class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)

    def forward(self, x):
        x = x + self.sa(x)
        x = x + self.ffwd(x)
        return x'''
BLOCK8 = '''class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x'''
GPT = '''class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)  # final layer norm
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx)  # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T,C)
        x = tok_emb + pos_emb  # (B,T,C)
        x = self.blocks(x)  # (B,T,C)
        x = self.ln_f(x)  # (B,T,C)
        logits = self.lm_head(x)  # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss'''
G_BLOCK = TINY + '\n' + HEAD + '\n\n\n' + MHA7 + '\n\n\n' + FF7 + '\n'
G_GPT = TINY + '''n_head = 4
n_layer = 2
''' + '\n' + HEAD + '\n\n\n' + MHA7 + '\n\n\n' + FF7 + '\n\n\n' + BLOCK8 + '\n'

# ---------- Part A: data ----------
V.step(kind='here', id='a1', part='A', at='0:09:29', title='The vocabulary: every character in the text',
  say='Make <code>chars</code>, the sorted list of the different characters in <code>text</code>. Then set <code>vocab_size</code> to how many there are.',
  given=TEXT,
  box='# your code: chars and vocab_size\n',
  blanks=[('# your code: chars and vocab_size', VOCAB)],
  hint='A <code>set</code> keeps each character once. Turn it into a list and sort it.',
  holes='''chars = sorted(list(____(text)))
vocab_size = ____(chars)''',
  checks='''
_chk('the short text has 30 different characters', lambda: vocab_size == 30)
_chk('chars is the sorted list of all 30 unique characters in text', lambda: chars == sorted(set(text)) and len(chars) == 30)
''')

V.step(kind='here', id='a2', part='A', at='0:09:50', title='encode and decode',
  say='Map each character to its place in <code>chars</code> and back, with <code>stoi</code> and <code>itos</code>. Then write <code>encode</code> (string to list of integers) and <code>decode</code> (list to string).',
  given=TEXT + '\n' + VOCAB,
  box='# your code: stoi, itos, encode and decode\n',
  blanks=[('# your code: stoi, itos, encode and decode', CODEC)],
  hint='<code>enumerate(chars)</code> gives each index with its character. A lambda can hold a list comprehension.',
  holes='''stoi = {____: ____ for i, ch in enumerate(chars)}
itos = {____: ____ for i, ch in enumerate(chars)}
encode = lambda s: [____[c] for c in s]
decode = lambda l: "".join([____[i] for i in l])''',
  checks='''
_chk("encode('hear') is [15, 13, 10, 23]", lambda: encode('hear') == [15, 13, 10, 23])
_chk("stoi and itos map every char in chars to its index and back", lambda: stoi == {c: i for i, c in enumerate(chars)} and itos == {i: c for i, c in enumerate(chars)})
_chk('encode(text) uses chars indices and decode(encode(text)) gives the text back', lambda: encode(text) == [chars.index(c) for c in text] and decode(encode(text)) == text)
''')

V.step(kind='mac', id='a3', part='A', at='0:12:55', title='The whole text as a tensor, split 90/10',
  say='Encode the whole text into a long tensor <code>data</code>. Put the first 90% in <code>train_data</code> and the rest in <code>val_data</code>.',
  given=READ.rstrip('\n'),
  box='# your code: data, n, train_data and val_data\n',
  blanks=[('# your code: data, n, train_data and val_data', SPLIT)],
  hint='<code>torch.tensor</code> takes a <code>dtype</code>. <code>n</code> is an int, so it can be a slice end.',
  holes='''data = torch.tensor(encode(____), dtype=torch.____)
n = int(____ * len(data))
train_data = data[____]
val_data = data[____]''',
  checks='''
_ref_data = torch.tensor(encode(text), dtype=torch.long)
_chk('data holds all 1115394 characters as integers matching encode(text)', lambda: data.shape == (1115394,) and data.dtype == torch.long and torch.equal(data, _ref_data))
_chk('train_data has 1003854 and val_data has 111540', lambda: len(train_data) == 1003854 and len(val_data) == 111540)
_chk('train_data and val_data match the exact 90/10 split of data', lambda: torch.equal(train_data, _ref_data[:1003854]) and torch.equal(val_data, _ref_data[1003854:]))
''')

GB_ANS = '''    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])'''
GB_MARK = '    # your code: ix, the random start points, then x and y'
V.step(kind='mac', id='a4', part='A', at='0:19:21', title='get_batch: random chunks, targets shifted by one',
  say='Pick <code>batch_size</code> random start points. Stack the chunks of <code>block_size</code> tokens into <code>x</code>. <code>y</code> is the same chunks, one token later.',
  given=READ + SPLIT,
  box=cut(GET_BATCH, GB_ANS, GB_MARK),
  blanks=[(GB_MARK, GB_ANS)],
  hint='A start point must leave room for a full chunk. <code>torch.stack</code> turns a list of 1-D tensors into rows.',
  holes='''    ix = torch.randint(len(data) - ____, (____,))
    x = torch.stack([data[i:i + ____] for i in ix])
    y = torch.stack([data[i + ____:i + block_size + ____] for i in ix])''',
  checks='''
torch.manual_seed(1337)
xb, yb = get_batch("train", 4, 8, "cpu")
torch.manual_seed(1337)
_ix = torch.randint(len(train_data) - 8, (4,))
_rx = torch.stack([train_data[i:i + 8] for i in _ix])
_ry = torch.stack([train_data[i + 1:i + 9] for i in _ix])
torch.manual_seed(1337)
_xv, _yv = get_batch("val", 4, 8, "cpu")
torch.manual_seed(1337)
_ixv = torch.randint(len(val_data) - 8, (4,))
_rxv = torch.stack([val_data[i:i + 8] for i in _ixv])
_ryv = torch.stack([val_data[i + 1:i + 9] for i in _ixv])
_chk('x and y are 4 x 8', lambda: xb.shape == (4, 8) and yb.shape == (4, 8))
_chk('all 4 rows of x match train_data at the random start points', lambda: torch.equal(xb, _rx))
_chk('y is x shifted by 1 and split="val" draws from val_data', lambda: torch.equal(yb, _ry) and torch.equal(_xv, _rxv) and torch.equal(_yv, _ryv))
''')

# ---------- Part B: the bigram model ----------
B1_A1 = '        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)'
B1_A2 = '        logits = self.token_embedding_table(idx)  # (B,T,C)'
B1_M1 = '        # your code: the lookup table, vocab_size x vocab_size'
B1_M2 = '        # your code: logits, read off the table'
V.step(kind='mac', id='b1', part='B', at='0:23:04', title='Bigram: each token reads its logits off a table',
  say='Make the table: an <code>nn.Embedding</code> with one row of <code>vocab_size</code> logits for each token. In <code>forward</code>, read <code>logits</code> off the table for <code>idx</code>.',
  given=G_DATA.rstrip('\n'),
  box=cut(cut(BIGRAM, B1_A1, B1_M1), B1_A2, B1_M2),
  blanks=[(B1_M1, B1_A1), (B1_M2, B1_A2)],
  hint='<code>nn.Embedding</code> takes the number of rows and the row length. Call it like a function on the indices.',
  holes='''        self.token_embedding_table = nn.Embedding(____, ____)
        logits = self.____(idx)  # (B,T,C)''',
  checks='''
torch.manual_seed(1337)
m = BigramLanguageModel(vocab_size)
_chk('token_embedding_table is 65 x 65 and a 4 x 8 batch gives 4 x 8 x 65 logits', lambda: m.token_embedding_table.weight.shape == (65, 65) and m(xb)[0].shape == (4, 8, 65))
_chk('the logits for every token are its row of the table', lambda: torch.equal(m(xb)[0], m.token_embedding_table.weight[xb]))
''')

B2_ANS = '''            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)'''
B2_MARK = '            # your code: reshape for cross_entropy, then the loss\n            pass'
V.step(kind='mac', id='b2', part='B', at='0:27:04', title='The loss: reshape to (B*T, C) for cross_entropy',
  say='<code>F.cross_entropy</code> wants the channels in dimension 1. Stretch <code>logits</code> into (B*T, C) and <code>targets</code> into (B*T). Then compute <code>loss</code>.',
  given=G_DATA.rstrip('\n'),
  box=cut(BIGRAM, B2_ANS, B2_MARK),
  blanks=[(B2_MARK, B2_ANS)],
  hint='Unpack the three sizes from <code>logits.shape</code> first. <code>.view</code> takes the new sizes.',
  holes='''            B, T, C = ____.shape
            logits = logits.view(____, C)
            targets = targets.view(____)
            loss = F.cross_entropy(____, ____)''',
  checks='''
torch.manual_seed(1337)
m = BigramLanguageModel(vocab_size)
logits, loss = m(xb, yb)
_chk('with targets, logits reshape to (B*T, C) for any batch shape', lambda: logits.shape == (32, 65) and m(xb[:2, :3].contiguous(), yb[:2, :3].contiguous())[0].shape == (6, 65))
_chk('the loss matches cross-entropy on the table rows and keeps requires_grad', lambda: loss.requires_grad and _close(loss.item(), F.cross_entropy(m.token_embedding_table.weight[xb.view(-1)], yb.view(-1)).item(), 1e-5))
''')

B3_ANS = '''            logits, loss = self(idx)
            logits = logits[:, -1, :]  # focus only on the last time step: (B, C)
            probs = F.softmax(logits, dim=-1)  # (B, C)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)'''
B3_MARK = '            # your code: predict, keep the last step, softmax, sample, append\n            pass'
V.step(kind='mac', id='b3', part='B', at='0:28:57', title='generate: add one sampled token at a time',
  say='In the loop, get the logits for <code>idx</code>. Keep only the last time step. Turn it into probabilities, sample one token and append it to <code>idx</code>.',
  given=G_DATA.rstrip('\n'),
  box=cut(BIGRAM, B3_ANS, B3_MARK),
  blanks=[(B3_MARK, B3_ANS)],
  hint='<code>self(idx)</code> runs <code>forward</code>. <code>torch.multinomial</code> samples. <code>torch.cat</code> appends on dimension 1.',
  holes='''            logits, loss = ____(idx)
            logits = logits[:, ____, :]
            probs = F.softmax(logits, dim=____)
            idx_next = torch.multinomial(____, num_samples=1)
            idx = torch.cat((idx, ____), dim=1)''',
  checks='''
torch.manual_seed(1337)
m = BigramLanguageModel(vocab_size)
_ctx = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
torch.manual_seed(42)
_gen = m.generate(_ctx.clone(), max_new_tokens=5)
torch.manual_seed(42)
_ref = _ctx.clone()
for _ in range(5):
    _l, _ = m(_ref)
    _p = F.softmax(_l[:, -1, :], dim=-1)
    _ref = torch.cat((_ref, torch.multinomial(_p, num_samples=1)), dim=1)
_chk('a 2 x 3 prompt plus 5 new tokens gives a 2 x 8 tensor', lambda: _gen.shape == (2, 8))
_chk('the original prompt tokens stay unchanged at the front', lambda: _gen.shape == (2, 8) and torch.equal(_gen[:, :3], _ctx))
_chk('each new token is sampled with multinomial from logits[:, -1, :]', lambda: torch.equal(_gen, _ref))
''')

# ---------- Part B bridge: train bigram & diagnose plateau ----------
TRAIN_BASE = READ + SPLIT + '\n\n' + GET_BATCH + '''

device = _ca_device()
'''
B4_GIVEN = TRAIN_BASE + '\n' + BIGRAM
B4_CODE = '''batch_size = 32
block_size = 8
max_iters = 3000
eval_interval = 300
learning_rate = 1e-2
eval_iters = 200
if _CA_SELFTEST_STEPS:
    max_iters = min(max_iters, _CA_SELFTEST_STEPS)
    eval_interval = max(1, max_iters // 2)
    eval_iters = 4

@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split, batch_size, block_size, device)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

torch.manual_seed(1337)
m = BigramLanguageModel(vocab_size).to(device)
ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
before_txt = decode(m.generate(ctx, max_new_tokens=120)[0].tolist())

optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)
for step in range(max_iters):
    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss(m)
        _ca_tick(step, max_iters, losses["train"], losses["val"])
    xb, yb = get_batch("train", batch_size, block_size, device)
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

after_txt = decode(m.generate(ctx, max_new_tokens=240)[0].tolist())
_ca_sample(before_txt, after_txt)'''
B4_A1 = '''    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split, batch_size, block_size, device)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()'''
B4_M1 = '    # your code: switch to eval(), average eval_iters losses for train and val, switch back to train()'
B4_A2 = '''optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)
for step in range(max_iters):
    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss(m)
        _ca_tick(step, max_iters, losses["train"], losses["val"])
    xb, yb = get_batch("train", batch_size, block_size, device)
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()'''
B4_M2 = '# your code: create AdamW optimizer and run the training loop (emit _ca_tick at eval_interval)'
V.step(kind='train', id='b4', part='B', at='0:34:53', title='Train the bigram model with AdamW and estimate_loss',
  say='Write <code>estimate_loss</code> (under <code>@torch.no_grad()</code>) and the <code>AdamW</code> training loop. Run the full 3,000-step M1 training and inspect why the bigram model plateaus around 2.49 before moving into Part C.',
  given=B4_GIVEN,
  box=cut(cut(B4_CODE, B4_A1, B4_M1), B4_A2, B4_M2),
  blanks=[(B4_M1, B4_A1), (B4_M2, B4_A2)],
  hint='<code>estimate_loss</code> loops over <code>["train", "val"]</code>, averages <code>eval_iters</code> losses, and restores <code>model.train()</code>. In the loop: <code>zero_grad(set_to_none=True)</code>, <code>loss.backward()</code>, <code>optimizer.step()</code>.',
  holes='''    model.____()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split, batch_size, block_size, device)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.____()

optimizer = torch.optim.____(m.parameters(), lr=learning_rate)
for step in range(max_iters):
    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss(m)
        _ca_tick(step, max_iters, losses["train"], losses["val"])
    xb, yb = get_batch("train", batch_size, block_size, device)
    logits, loss = m(xb, yb)
    optimizer.____(set_to_none=True)
    loss.____()
    optimizer.____()''',
  train_meta={
    'label': 'Bigram',
    'order': 1,
    'mode': 'code',
    'est_secs': 17,
    'ref_csv': '07-build-gpt/out/step02_bigram_loss.csv',
    'ref_sample': 'Shisacas le\nHeiet havenuke g h hough jooo me s mimerdndoun ave t.\nThtl!\nLApu is yfond es nigond atonthy',
    'target_val': 2.49,
    'bridge_title': 'Why Part C starts with a "bag of words" (xbow)',
    'bridge_body': 'Training longer will not beat ~2.49 and the text stays gibberish because tokens never talk to each other. In Part C, you build the simplest way for token t to average past tokens 0..t, then turn that math into self-attention.',
  },
  checks='''
torch.manual_seed(1337)
_m0 = BigramLanguageModel(vocab_size)
_w_changed = not torch.allclose(m.token_embedding_table.weight.detach().cpu(), _m0.token_embedding_table.weight)
_chk('estimate_loss returns train and val floats and restores model.train()', lambda: 'train' in losses and 'val' in losses and isinstance(losses['val'], float) and m.training and abs(estimate_loss(m)['val'] - losses['val']) < 0.5)
_chk('streaming training loop updated weights, recorded ticks, and lowered loss', lambda: _w_changed and len(_CA_HISTORY) >= 2 and _CA_HISTORY[-1]['val'] < _CA_HISTORY[0]['val'])
_chk('val loss drops below target threshold (2.70)', lambda: _w_changed and len(_CA_HISTORY) >= 2 and _CA_HISTORY[-1]['val'] < _CA_HISTORY[0]['val'] and (True if _CA_SELFTEST_STEPS else _CA_HISTORY[-1]['val'] < 2.70))
_chk('after-training sample generated after training lowered loss', lambda: _w_changed and len(_CA_HISTORY) >= 2 and _CA_HISTORY[-1]['val'] < _CA_HISTORY[0]['val'] and isinstance(after_txt, str) and len(after_txt) >= 100 and after_txt != before_txt)
''')

TRAIN_HARNESS = TRAIN_BASE + '''
@torch.no_grad()
def estimate_loss(model, eval_iters, batch_size, block_size):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split, batch_size, block_size, device)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

def run_train_loop(model, max_iters, eval_interval, learning_rate, batch_size, block_size, eval_iters=200):
    import os as _os
    if _CA_SELFTEST_STEPS:
        max_iters = min(max_iters, _CA_SELFTEST_STEPS)
        eval_interval = max(1, max_iters - 1)
        eval_iters = 2
    model = model.to(device)
    ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
    before_txt = decode(model.generate(ctx, max_new_tokens=16 if _CA_SELFTEST_STEPS else 120)[0].tolist())
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    _ctrl_path = '' if _CA_SELFTEST_STEPS else _os.environ.get('CODEALONG_CONTROL_FILE', '').strip()
    _ckpt_path = '' if _CA_SELFTEST_STEPS else _os.environ.get('CODEALONG_CKPT_PATH', '').strip()
    _fresh_run = _os.environ.get('CODEALONG_FRESH_RUN', '').strip().lower() in ('1', 'true', 'yes')
    _soft_deadline = 0.0 if _CA_SELFTEST_STEPS else float(_os.environ.get('CODEALONG_SOFT_DEADLINE_EPOCH', '0') or '0')
    _arch_sig = [[k, list(v.shape)] for k, v in model.state_dict().items()]
    _last_ctrl_mtime = 0.0

    def _log(msg):
        print('@@LOG@@' + str(msg), flush=True)

    def _save_ckpt(step_idx, val_loss):
        if not _ckpt_path:
            return
        try:
            d = _os.path.dirname(_ckpt_path)
            if d:
                _os.makedirs(d, exist_ok=True)
            tmp_p = _ckpt_path + '.tmp'
            torch.save({
                'step': int(step_idx),
                'max_iters': int(max_iters),
                'val': None if val_loss is None else float(val_loss),
                'arch_sig': _arch_sig,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'history': list(_CA_HISTORY),
                'before_txt': before_txt,
            }, tmp_p)
            _os.replace(tmp_p, _ckpt_path)
            mb = _os.path.getsize(_ckpt_path) / (1024 * 1024)
            _log(f'[ckpt] Saved step {step_idx}/{max_iters} ({mb:.1f} MB)')
        except Exception as _ce:
            _log(f'[ckpt] Save skipped ({_ce})')

    def _check_control():
        nonlocal _soft_deadline, _last_ctrl_mtime
        if _ctrl_path and _os.path.isfile(_ctrl_path):
            try:
                mt = _os.path.getmtime(_ctrl_path)
                if mt != _last_ctrl_mtime:
                    _last_ctrl_mtime = mt
                    with open(_ctrl_path, 'r', encoding='utf-8') as _cf:
                        _cmd = _ca_json.load(_cf)
                    if isinstance(_cmd, dict):
                        if _cmd.get('soft_deadline_epoch'):
                            new_dl = float(_cmd['soft_deadline_epoch'])
                            if new_dl > _soft_deadline:
                                _soft_deadline = new_dl
                                rem = max(0, int(_soft_deadline - _ca_time.time()))
                                _log(f'[train] Live deadline extended (~{rem // 60}m {rem % 60}s remaining)')
                        if _cmd.get('action') == 'finish_now':
                            return 'finish_now'
            except Exception:
                pass
        if _soft_deadline > 0 and _ca_time.time() >= _soft_deadline:
            return 'soft_deadline'
        return ''

    start_step = 0
    if _ckpt_path and not _fresh_run and _os.path.isfile(_ckpt_path):
        try:
            _ck = torch.load(_ckpt_path, map_location=device, weights_only=False)
            _ck_step = int(_ck.get('step', -1))
            if _ck.get('arch_sig') != _arch_sig:
                _log('[ckpt] Architecture changed — starting fresh from step 0.')
            elif _ck_step + 1 >= max_iters:
                _log(f'[ckpt] Prior checkpoint already reached step {_ck_step + 1}/{max_iters} — starting fresh.')
            else:
                model.load_state_dict(_ck['model'])
                optimizer.load_state_dict(_ck['optimizer'])
                if _ck.get('before_txt'):
                    before_txt = _ck['before_txt']
                for _h in (_ck.get('history') or []):
                    _CA_HISTORY.append(_h)
                    print('@@TICK@@' + _ca_json.dumps(_h, allow_nan=False), flush=True)
                start_step = _ck_step + 1
                _vl = _ck.get('val')
                _vtxt = f' (val {_vl:.4f})' if isinstance(_vl, (int, float)) else ''
                _log(f'[ckpt] Resumed from step {_ck_step}{_vtxt} — continuing to {max_iters}.')
        except Exception as _re:
            _log(f'[ckpt] Could not load prior checkpoint ({_re}) — starting fresh.')

    last_eval_step = -1
    last_ckpt_step = -1
    last_val_loss = None
    for step in range(start_step, max_iters):
        if step % eval_interval == 0 or step == max_iters - 1:
            losses = estimate_loss(model, eval_iters, batch_size, block_size)
            _ca_tick(step, max_iters, losses["train"], losses["val"])
            last_eval_step = step
            last_val_loss = losses["val"]
            if step > 0:
                _save_ckpt(step, losses["val"])
                last_ckpt_step = step
        if step > start_step and step < max_iters - 1 and (step % 10 == 0 or step == last_eval_step):
            _stop_reason = _check_control()
            if _stop_reason:
                _lbl = 'Finish & Grade Now' if _stop_reason == 'finish_now' else 'soft safety deadline'
                _log(f'[train] Graceful stop ({_lbl}) at step {step}/{max_iters} — finalizing eval, checkpoint & sample…')
                if last_eval_step != step:
                    losses = estimate_loss(model, eval_iters, batch_size, block_size)
                    _ca_tick(step, max_iters, losses["train"], losses["val"])
                    last_val_loss = losses["val"]
                if last_ckpt_step != step:
                    _save_ckpt(step, last_val_loss)
                    last_ckpt_step = step
                break
        xb, yb = get_batch("train", batch_size, block_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    after_txt = decode(model.generate(ctx, max_new_tokens=16 if _CA_SELFTEST_STEPS else 240)[0].tolist())
    _ca_sample(before_txt, after_txt)
    return model, before_txt, after_txt
'''

# ---------- Part C: the trick in self-attention ----------
TOY = '''import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)
B, T, C = 4, 8, 2  # batch, time, channels
x = torch.randn(B, T, C)
'''
V1 = '''xbow = torch.zeros((B, T, C))
for b in range(B):
    for t in range(T):
        xprev = x[b, :t + 1]  # (t,C)
        xbow[b, t] = torch.mean(xprev, 0)'''
V1_ANS = '''        xprev = x[b, :t + 1]  # (t,C)
        xbow[b, t] = torch.mean(xprev, 0)'''
V1_MARK = '        # your code: xbow[b, t], the mean of x[b] up to and including t\n        pass'
V.step(kind='mac', id='c1', part='C', at='0:45:08', title='Version 1: average the past with two loops',
  say='For each example <code>b</code> and time <code>t</code>, take the tokens up to and including <code>t</code>. Store their mean in <code>xbow[b, t]</code>.',
  given=TOY.rstrip('\n'),
  box=cut(V1, V1_ANS, V1_MARK),
  blanks=[(V1_MARK, V1_ANS)],
  hint='The slice end is not included, so go one past <code>t</code>. Take the mean over the time dimension of the slice.',
  holes='''        xprev = x[b, :____]
        xbow[b, t] = torch.mean(xprev, ____)''',
  checks='''
_ref = x.cumsum(1) / torch.arange(1, T + 1).view(1, T, 1)
_chk('xbow[0, 0] is just x[0, 0]', lambda: torch.allclose(xbow[0, 0], x[0, 0]))
_chk('every xbow[b, t] is the running mean (checked with cumsum)', lambda: torch.allclose(xbow, _ref, atol=1e-6))
''')

V2_ANS = '''wei = torch.tril(torch.ones(T, T))
wei = wei / wei.sum(1, keepdim=True)
xbow2 = wei @ x  # (T, T) @ (B, T, C) ----> (B, T, C)'''
V2_MARK = '# your code: wei, the averaging matrix, then xbow2'
V.step(kind='mac', id='c2', part='C', at='0:52:08', title='Version 2: the same averages with one matmul',
  say='Make <code>wei</code>: a lower-triangular T x T matrix of ones, with each row divided by its sum. Then <code>xbow2</code> is <code>wei</code> times <code>x</code>.',
  given=TOY + V1,
  box=V2_MARK + '\n',
  blanks=[(V2_MARK, V2_ANS)],
  hint='<code>torch.tril</code> keeps the lower triangle. Sum each row with <code>keepdim=True</code> so the division broadcasts. The matmul treats B as a batch dimension.',
  holes='''wei = torch.____(torch.ones(T, T))
wei = wei / wei.sum(____, keepdim=True)
xbow2 = ____ @ x''',
  checks='''
_wref = torch.tril(torch.ones(8, 8))
_wref = _wref / _wref.sum(1, keepdim=True)
_chk('wei is the exact 8 x 8 lower-triangular averaging matrix', lambda: wei.shape == (8, 8) and torch.allclose(wei, _wref, atol=1e-6))
_chk('xbow2 is 4 x 8 x 2 and equals wei @ x', lambda: xbow2.shape == (4, 8, 2) and torch.allclose(xbow2, wei @ x, atol=1e-6))
_chk('xbow2 equals version 1, xbow', lambda: torch.allclose(xbow, xbow2, atol=1e-6))
''')

V3_ANS = '''tril = torch.tril(torch.ones(T, T))
wei = torch.zeros((T, T))
wei = wei.masked_fill(tril == 0, float("-inf"))
wei = F.softmax(wei, dim=-1)
xbow3 = wei @ x'''
V3_MARK = '# your code: wei from zeros, mask the future with -inf, softmax, then xbow3'
V.step(kind='mac', id='c3', part='C', at='0:54:54', title='Version 3: masked_fill and softmax',
  say='Start <code>wei</code> as zeros. Set the future (upper triangle) to minus infinity with <code>masked_fill</code>. Softmax each row, then <code>xbow3</code> is <code>wei</code> times <code>x</code>.',
  given=TOY + V1,
  box=V3_MARK + '\n',
  blanks=[(V3_MARK, V3_ANS)],
  hint='Make <code>tril</code> first. The mask is where <code>tril</code> is 0. Softmax over the last dimension.',
  holes='''tril = torch.tril(torch.ones(____, ____))
wei = torch.zeros((T, T))
wei = wei.masked_fill(tril == ____, float("-inf"))
wei = F.softmax(wei, dim=____)
xbow3 = ____ @ x''',
  checks='''
_wref = torch.tril(torch.ones(8, 8))
_wref = _wref / _wref.sum(1, keepdim=True)
_chk('wei is the exact 8 x 8 lower-triangular softmax averaging matrix', lambda: wei.shape == (8, 8) and torch.allclose(wei, _wref, atol=1e-6))
_chk('xbow3 equals wei @ x and version 1, xbow', lambda: torch.allclose(xbow3, wei @ x, atol=1e-6) and torch.allclose(xbow, xbow3, atol=1e-6))
''')

V4_GIVEN = '''import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)
B, T, C = 4, 8, 32  # batch, time, channels
x = torch.randn(B, T, C)

head_size = 16
key = nn.Linear(C, head_size, bias=False)
query = nn.Linear(C, head_size, bias=False)
value = nn.Linear(C, head_size, bias=False)'''
V4_CODE = '''k = key(x)  # (B, T, 16)
q = query(x)  # (B, T, 16)
wei = q @ k.transpose(-2, -1)  # (B, T, 16) @ (B, 16, T) ---> (B, T, T)

tril = torch.tril(torch.ones(T, T))
wei = wei.masked_fill(tril == 0, float("-inf"))
wei = F.softmax(wei, dim=-1)

v = value(x)
out = wei @ v'''
V4_ANS = '''k = key(x)  # (B, T, 16)
q = query(x)  # (B, T, 16)
wei = q @ k.transpose(-2, -1)  # (B, T, 16) @ (B, 16, T) ---> (B, T, T)'''
V4_MARK = '# your code: k and q for every token, then wei, the dot product of each query with each key'
V.step(kind='mac', id='c4', part='C', at='1:04:09', title='Version 4: affinities from queries and keys',
  say='Every token makes a key <code>k</code> and a query <code>q</code>. <code>wei</code> is the dot product of every query with every key: a T x T matrix for each example.',
  given=V4_GIVEN,
  box=cut(V4_CODE, V4_ANS, V4_MARK),
  blanks=[(V4_MARK, V4_ANS)],
  hint='Call the <code>key</code> and <code>query</code> layers on <code>x</code>. Swap the last two dimensions of <code>k</code> before the matmul.',
  holes='''k = ____(x)
q = ____(x)
wei = q @ k.transpose(____, ____)''',
  checks='''
_chk('wei is 4 x 8 x 8', lambda: wei.shape == (4, 8, 8))
_chk('out matches torch attention with a causal mask and no scaling', lambda: torch.allclose(out, F.scaled_dot_product_attention(query(x), key(x), value(x), is_causal=True, scale=1.0), atol=1e-5))
''')

C4B_GIVEN = READ + SPLIT + '''
T = 16
n_embd = 32
mask_id = vocab_size  # 65 = [MASK] token
mid = T // 2

def get_mlm_batch(split, B=64):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T, (B,))
    x = torch.stack([d[i:i + T] for i in ix]).clone()
    y = x[:, mid].clone()
    x[:, mid] = mask_id
    return x, y

def get_lm_batch(split, B=64):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    x = torch.stack([d[i:i + T] for i in ix])
    y = torch.stack([d[i + 1:i + T + 1] for i in ix])
    return x, y'''
C4B_CODE = '''class AttentionHead(nn.Module):
    """ one head of self-attention: Encoder (causal=False) or Decoder (causal=True) """

    def __init__(self, head_size, block_size, causal=True):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.causal = causal
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.last_wei = None

    def forward(self, x):
        B, t, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        if self.causal:
            wei = wei.masked_fill(self.tril[:t, :t] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        self.last_wei = wei
        v = self.value(x)
        return wei @ v

class TinyBlock(nn.Module):
    def __init__(self, causal=True, extra_mask_tok=False):
        super().__init__()
        self.tok = nn.Embedding(vocab_size + (1 if extra_mask_tok else 0), n_embd)
        self.pos = nn.Embedding(T, n_embd)
        self.h1 = AttentionHead(n_embd // 2, T, causal=causal)
        self.h2 = AttentionHead(n_embd // 2, T, causal=causal)
        self.proj = nn.Linear(n_embd, n_embd)
        self.ffwd = nn.Sequential(nn.Linear(n_embd, 64), nn.ReLU(), nn.Linear(64, n_embd))
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        B, t = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))
        h = self.ln1(x)
        x = x + self.proj(torch.cat([self.h1(h), self.h2(h)], dim=-1))
        x = x + self.ffwd(self.ln2(x))
        return self.head(x)

def run_mlm(causal):
    torch.manual_seed(1337)
    m = TinyBlock(causal=causal, extra_mask_tok=True)
    opt = torch.optim.AdamW(m.parameters(), lr=8e-3)
    for _ in range(220):
        xb, yb = get_mlm_batch("train", 64)
        loss = F.cross_entropy(m(xb)[:, mid, :], yb)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    with torch.no_grad():
        torch.manual_seed(99)
        xv, yv = get_mlm_batch("val", 512)
        logits = m(xv)[:, mid, :]
        return F.cross_entropy(logits, yv).item(), (logits.argmax(-1) == yv).float().mean().item() * 100.0

def run_lm(causal):
    torch.manual_seed(1337)
    m = TinyBlock(causal=causal, extra_mask_tok=False)
    opt = torch.optim.AdamW(m.parameters(), lr=8e-3)
    for _ in range(180):
        xb, yb = get_lm_batch("train", 64)
        loss = F.cross_entropy(m(xb).view(-1, vocab_size), yb.view(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    with torch.no_grad():
        torch.manual_seed(99)
        xv, yv = get_lm_batch("val", 512)
        logits = m(xv)
        vloss = F.cross_entropy(logits.view(-1, vocab_size), yv.view(-1)).item()
        last_loss = F.cross_entropy(logits[:, -1, :], yv[:, -1]).item()
        return vloss, last_loss

enc_loss, enc_acc = run_mlm(causal=False)
dec_loss, dec_acc = run_mlm(causal=True)
leak_loss, leak_last = run_lm(causal=False)
honest_loss, honest_last = run_lm(causal=True)'''
C4B_A1 = '''        if self.causal:
            wei = wei.masked_fill(self.tril[:t, :t] == 0, float("-inf"))'''
C4B_M1 = '        # your code: if self.causal is True, mask the upper triangle of wei with -inf'
C4B_A2 = '''enc_loss, enc_acc = run_mlm(causal=False)
dec_loss, dec_acc = run_mlm(causal=True)
leak_loss, leak_last = run_lm(causal=False)
honest_loss, honest_last = run_lm(causal=True)'''
C4B_M2 = '# your code: run Part A (run_mlm) and Part B (run_lm) for Encoder (causal=False) vs Decoder (causal=True)'
V.step(kind='mac', id='c4b', part='C', at='1:04:30', optional=True, title='Encoder vs Decoder: deleting the tril mask on Tiny Shakespeare',
  say='The only structural difference between an Encoder and a Decoder is one line: whether <code>tril</code> masks the future. Implement the <code>self.causal</code> switch, then compare Encoder (<code>causal=False</code>) vs Decoder (<code>causal=True</code>) on real Tiny Shakespeare: first on BERT-style masked-character restoration, then on next-token language modeling.',
  given=C4B_GIVEN,
  box=cut(cut(C4B_CODE, C4B_A1, C4B_M1), C4B_A2, C4B_M2),
  blanks=[(C4B_M1, C4B_A1), (C4B_M2, C4B_A2)],
  hint='Guard <code>wei = wei.masked_fill(self.tril[:t, :t] == 0, float("-inf"))</code> with <code>if self.causal:</code>. Then call <code>run_mlm</code> and <code>run_lm</code> with <code>causal=False</code> and <code>causal=True</code>.',
  holes='''        if self.____:
            wei = wei.masked_fill(self.tril[:t, :t] == ____, float("-inf"))

enc_loss, enc_acc = run_mlm(causal=____)
dec_loss, dec_acc = run_mlm(causal=____)
leak_loss, leak_last = run_lm(causal=____)
honest_loss, honest_last = run_lm(causal=____)''',
  checks='''
torch.manual_seed(0)
_x = torch.randn(2, 8, n_embd)
_hc = AttentionHead(16, T, causal=True); _hc(_x)
_he = AttentionHead(16, T, causal=False); _he(_x)
_chk('causal=True zeroes the upper triangle of wei, while causal=False attends bidirectionally', lambda: _hc.last_wei[0].triu(1).abs().max().item() < 1e-6 and _he.last_wei[0].triu(1).abs().max().item() > 0.05)
_chk('Part A (masked-char): Encoder beats causal Decoder on held-out val loss and accuracy', lambda: _src.count('run_mlm(') >= 2 and enc_loss < dec_loss - 0.15 and enc_acc > dec_acc + 4.0)
_chk('Part B (next-token LM): deleting tril cheats val loss (< 0.5) while causal stays honest (> 1.5)', lambda: _src.count('run_lm(') >= 2 and leak_loss < 0.5 and honest_loss > 1.5)
_chk('Part B (autoregressive): leaked model collapses at the last position where no t+1 exists', lambda: _src.count('run_lm(') >= 2 and leak_last > honest_last + 0.15 and leak_last > leak_loss + 1.5)
if all(_c[1] for _c in _out):
    import json as _ab_json
    print('@@ABLATION@@' + _ab_json.dumps({
        "title": "Encoder vs Decoder: deleting tril",
        "subtitle": "Real Tiny Shakespeare (vocab=65, n_embd=32)",
        "metrics": [
            {"label": "Masked-char val loss", "broken": round(dec_loss, 3), "fixed": round(enc_loss, 3), "unit": "", "better": "low", "broken_label": "Causal (tril)", "fixed_label": "Encoder (full)"},
            {"label": "Masked-char accuracy", "broken": round(dec_acc, 1), "fixed": round(enc_acc, 1), "unit": "%", "better": "high", "broken_label": "Causal (tril)", "fixed_label": "Encoder (full)"},
            {"label": "Next-token LM val loss", "broken": round(leak_loss, 3), "fixed": round(honest_loss, 3), "unit": "", "better": "note", "broken_label": "No tril (leaked!)", "fixed_label": "Causal (tril)"},
        ],
        "note": "Encoders delete tril to read future context; decoders must keep tril or next-token loss cheats by peeking ahead."
    }, separators=(",", ":")))
''')

# ---------- Part D: position embeddings and one head ----------
POS_MODEL = '''class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)  # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T,C)
        x = tok_emb + pos_emb  # (B,T,C)
        logits = self.lm_head(x)  # (B,T,vocab_size)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss'''
D1_ANS = '''        tok_emb = self.token_embedding_table(idx)  # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T,C)
        x = tok_emb + pos_emb  # (B,T,C)'''
D1_MARK = '        # your code: tok_emb, pos_emb and x, their sum'
V.step(kind='mac', id='d1', part='D', at='1:00:19', title='Token embeddings plus position embeddings',
  say='Embed each token, and embed each position 0 to T-1. Add the two to get <code>x</code>. The <code>lm_head</code> then turns <code>x</code> into logits.',
  given=TINY.rstrip('\n'),
  box=cut(POS_MODEL, D1_ANS, D1_MARK),
  blanks=[(D1_MARK, D1_ANS)],
  hint='<code>torch.arange(T)</code> gives the positions. The (T, C) position part broadcasts over the batch.',
  holes='''        tok_emb = self.____(idx)
        pos_emb = self.____(torch.arange(____, device=idx.device))
        x = ____ + ____''',
  checks='''
torch.manual_seed(1337)
m = BigramLanguageModel()
_x5 = xb[:, :5]
_ref = m.lm_head(m.token_embedding_table.weight[_x5] + m.position_embedding_table.weight[:5])
_chk('a 4 x 5 batch gives 4 x 5 x 65 logits', lambda: m(_x5)[0].shape == (4, 5, 65))
_chk('logits use the token row plus the row of its position', lambda: torch.allclose(m(_x5)[0], _ref, atol=1e-6))
''')

D2_ANS = '''        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))'''
D2_MARK = '        # your code: key, query and value layers, and the tril buffer'
V.step(kind='mac', id='d2', part='D', at='1:19:19', title='Head: key, query, value and the tril buffer',
  say='Make three Linear layers with no bias, from <code>n_embd</code> to <code>head_size</code>. Register the lower-triangular mask as a buffer named <code>tril</code>.',
  given=TINY.rstrip('\n'),
  box=cut(HEAD, D2_ANS, D2_MARK),
  blanks=[(D2_MARK, D2_ANS)],
  hint='The mask is not a parameter, so it goes in with <code>self.register_buffer(name, tensor)</code>.',
  holes='''        self.key = nn.Linear(____, ____, bias=____)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("____", torch.tril(torch.ones(____, ____)))''',
  checks='''
torch.manual_seed(1337)
h = Head(16)
_h8 = Head(8)
_chk('key, query and value map n_embd to head_size with no bias (tested on 16 and 8)', lambda: all(l.weight.shape == (16, 32) and l.bias is None for l in (h.key, h.query, h.value)) and all(l.weight.shape == (8, 32) and l.bias is None for l in (_h8.key, _h8.query, _h8.value)))
_chk('tril is an 8 x 8 lower-triangular buffer, not a parameter', lambda: torch.equal(dict(h.named_buffers())['tril'], torch.tril(torch.ones(8, 8))) and len(list(h.parameters())) == 3)
''')

D3_ANS = '''        k = self.key(x)  # (B,T,hs)
        q = self.query(x)  # (B,T,hs)
        # compute attention scores ("affinities"), scaled by 1/sqrt(head_size)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # (B, T, T)
        wei = F.softmax(wei, dim=-1)  # (B, T, T)'''
D3_MARK = '        # your code: k, q, then wei: scaled scores, masked, softmax'
V.step(kind='mac', id='d3', part='D', at='1:19:19', title='Head forward: scaled scores, mask, softmax',
  say='Compute <code>k</code> and <code>q</code>. Scale the scores by 1/sqrt(head_size), so the softmax does not get too sharp. Mask the future with the first T rows and columns of <code>tril</code>, then softmax.',
  given=TINY.rstrip('\n'),
  box=cut(HEAD, D3_ANS, D3_MARK),
  blanks=[(D3_MARK, D3_ANS)],
  hint='This is version 4 from part C with two changes: the scale, and <code>self.tril</code> cut to T, because T can be less than block_size.',
  holes='''        k = self.____(x)
        q = self.____(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** ____
        wei = wei.masked_fill(self.tril[:____, :____] == 0, float("-inf"))
        wei = F.softmax(wei, dim=____)''',
  checks='''
torch.manual_seed(1337)
h = Head(16)
_x = torch.randn(4, 8, 32)
_ref = lambda x: F.scaled_dot_product_attention(h.query(x), h.key(x), h.value(x), is_causal=True)
_chk('a 4 x 8 x 32 input gives 4 x 8 x 16', lambda: h(_x).shape == (4, 8, 16))
_chk('the output matches torch scaled causal attention', lambda: torch.allclose(h(_x), _ref(_x), atol=1e-5))
_chk('a shorter input, T = 5, also matches', lambda: torch.allclose(h(_x[:, :5]), _ref(_x[:, :5]), atol=1e-5))
''')

D3B_GIVEN = READ + SPLIT + '''
T_src, T_tgt = 14, 10
n_embd = 32
bos_id = vocab_size       # 65 = <BOS>
mask_id = vocab_size + 1  # 66 = corrupted vowel
_vowels = torch.zeros(vocab_size + 2, dtype=torch.bool)
for _v in "aeiouAEIOU":
    if _v in stoi:
        _vowels[stoi[_v]] = True

def get_restore_batch(split, B=64):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T_src, (B,))
    raw = torch.stack([d[i:i + T_src] for i in ix])  # (B, 14)
    src = raw.clone()
    src[_vowels[src]] = mask_id                      # vowel-dropped source
    tgt_y = raw[:, 2:2 + T_tgt].contiguous()         # (B, 10) clean middle target
    bos = torch.full((B, 1), bos_id, dtype=torch.long)
    tgt_in = torch.cat([bos, tgt_y[:, :-1]], dim=1)  # (B, 10) shifted right
    return src, tgt_in, tgt_y

class CausalSelfAttentionHead(nn.Module):
    def __init__(self, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.last_wei = None

    def forward(self, x):
        B, T, C = x.shape
        k, q, v = self.key(x), self.query(x), self.value(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        self.last_wei = wei
        return wei @ v'''
D3B_CODE = '''class CrossAttentionHead(nn.Module):
    """ one head of encoder-decoder cross-attention: Q from decoder, K & V from encoder """

    def __init__(self, head_size):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.last_wei = None

    def forward(self, x_dec, x_enc):
        q = self.query(x_dec)  # (B, T_tgt, hs)
        k = self.key(x_enc)    # (B, T_src, hs)
        v = self.value(x_enc)  # (B, T_src, hs)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T_tgt, T_src)
        wei = F.softmax(wei, dim=-1)  # rectangular, no tril mask
        self.last_wei = wei
        return wei @ v

class EncDecRestoration(nn.Module):
    """ 1-block Encoder-Decoder: causal self-attn -> unmasked cross-attn -> ffwd """

    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(vocab_size + 2, n_embd)
        self.pos_enc = nn.Embedding(T_src, n_embd)
        self.pos_dec = nn.Embedding(T_tgt, n_embd)
        self.enc_ln = nn.LayerNorm(n_embd)
        self.enc_ff = nn.Sequential(nn.Linear(n_embd, 64), nn.ReLU(), nn.Linear(64, n_embd))
        self.sa = CausalSelfAttentionHead(n_embd, T_tgt)
        self.ca = CrossAttentionHead(n_embd)
        self.ffwd = nn.Sequential(nn.Linear(n_embd, 64), nn.ReLU(), nn.Linear(64, n_embd))
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ln3 = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def encode(self, src):
        x_enc = self.tok(src) + self.pos_enc(torch.arange(src.shape[1], device=src.device))
        return x_enc + self.enc_ff(self.enc_ln(x_enc))

    def forward(self, src, tgt_in, ablate_enc=False):
        x_enc = torch.zeros(src.shape[0], src.shape[1], n_embd, device=src.device) if ablate_enc else self.encode(src)
        x_dec = self.tok(tgt_in) + self.pos_dec(torch.arange(tgt_in.shape[1], device=tgt_in.device))
        x_dec = x_dec + self.sa(self.ln1(x_dec))
        x_dec = x_dec + self.ca(self.ln2(x_dec), x_enc)
        x_dec = x_dec + self.ffwd(self.ln3(x_dec))
        return self.lm_head(x_dec)'''
D3B_ANS = '''        q = self.query(x_dec)  # (B, T_tgt, hs)
        k = self.key(x_enc)    # (B, T_src, hs)
        v = self.value(x_enc)  # (B, T_src, hs)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5  # (B, T_tgt, T_src)
        wei = F.softmax(wei, dim=-1)  # rectangular, no tril mask'''
D3B_MARK = '        # your code: q from x_dec, k & v from x_enc, scaled rectangular wei (no tril), softmax'
V.step(kind='mac', id='d3b', part='D', at='1:19:35', optional=True, title='Cross-Attention: rectangular (B, T_tgt, T_src) Encoder-Decoder on Tiny Shakespeare',
  say='In cross-attention, queries come from the decoder (<code>x_dec</code>, length <code>T_tgt=10</code>) while keys and values come from the encoder (<code>x_enc</code>, length <code>T_src=14</code>). Implement <code>CrossAttentionHead.forward</code> with scaled dot products and NO <code>tril</code> mask, then train the 1-block Encoder-Decoder on vowel-corrupted Tiny Shakespeare.',
  given=D3B_GIVEN,
  box=cut(D3B_CODE, D3B_ANS, D3B_MARK),
  blanks=[(D3B_MARK, D3B_ANS)],
  hint='Project <code>q</code> from <code>x_dec</code>, and both <code>k</code> and <code>v</code> from <code>x_enc</code>. Multiply <code>q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5</code> and apply <code>F.softmax(wei, dim=-1)</code> with no causal mask.',
  holes='''        q = self.query(____)
        k = self.key(____)
        v = self.value(____)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** ____
        wei = F.softmax(____, dim=-1)''',
  checks='''
torch.manual_seed(0)
_ca_u = CrossAttentionHead(16)
_xd, _xe = torch.randn(2, 5, n_embd), torch.randn(2, 7, n_embd)
_ca_ref = F.scaled_dot_product_attention(_ca_u.query(_xd), _ca_u.key(_xe), _ca_u.value(_xe), is_causal=False)
_chk('CrossAttentionHead forward matches scaled dot-product cross-attention (1/sqrt(hs), no tril)', lambda: torch.allclose(_ca_u(_xd, _xe), _ca_ref, atol=1e-5))
torch.manual_seed(1337)
_m = EncDecRestoration()
_opt = torch.optim.AdamW(_m.parameters(), lr=8e-3)
for _ in range(300):
    _src, _tin, _ty = get_restore_batch("train", 64)
    _loss = F.cross_entropy(_m(_src, _tin).view(-1, vocab_size), _ty.reshape(-1))
    _opt.zero_grad(set_to_none=True); _loss.backward(); _opt.step()
with torch.no_grad():
    torch.manual_seed(99)
    _sv, _tiv, _tyv = get_restore_batch("val", 256)
    _val_trained = F.cross_entropy(_m(_sv, _tiv).view(-1, vocab_size), _tyv.reshape(-1)).item()
    _val_ablated = F.cross_entropy(_m(_sv, _tiv, ablate_enc=True).view(-1, vocab_size), _tyv.reshape(-1)).item()
    _ = _m(_sv[:1], _tiv[:1])
    _sa_w = _m.sa.last_wei
    _ca_w = _m.ca.last_wei
    _future_mass = torch.triu(_ca_w[0, :, :T_tgt], diagonal=1).sum().item() + _ca_w[0, :, T_tgt:].sum().item()
    _diag_hits = sum(abs(int(_ca_w[0, i].argmax().item()) - (i + 2)) <= 1 for i in range(T_tgt))
_chk('cross-attention weights are rectangular (1, 10, 14) with every row summing to 1.0', lambda: _ca_w.shape == (1, T_tgt, T_src) and torch.allclose(_ca_w.sum(-1), torch.ones(1, T_tgt), atol=1e-5))
_chk('causal self-attention stays lower-triangular while cross-attention reads future source positions j > i', lambda: _sa_w[0].triu(1).abs().max().item() < 1e-6 and _future_mass > 1.0)
_chk('trained Encoder-Decoder val loss beats ablated (x_enc=0) baseline cleanly', lambda: _val_trained < 1.2 and _val_ablated > _val_trained + 1.5)
_chk('cross-attention heatmap aligns along the diagonal across the 10x14 Shakespeare snippet', lambda: _diag_hits >= 7)
if all(_c[1] for _c in _out):
    import json as _ab_json
    _hm = [[round(float(v), 2) for v in row] for row in _ca_w[0].tolist()]
    print('@@ABLATION@@' + _ab_json.dumps({
        "title": "Cross-Attention: rectangular (10, 14) restoration",
        "subtitle": "Real Tiny Shakespeare vowel-dropped source (T_src=14 -> T_tgt=10)",
        "metrics": [
            {"label": "Restoration val loss", "broken": round(_val_ablated, 3), "fixed": round(_val_trained, 3), "unit": "", "better": "low", "broken_label": "Ablated (x_enc=0)", "fixed_label": "Cross-Attn (10x14)"}
        ],
        "heatmap": _hm,
        "note": "Decoder queries (T_tgt=10) attend freely to all encoder keys (T_src=14) with no tril mask, forming a clean diagonal alignment."
    }, separators=(",", ":")))
''')

# ---------- Part D bridge: train 1-head self-attention ----------
D4_CODE = '''# Editable training knobs (Karpathy video defaults)
batch_size = 32
block_size = 8
max_iters = 5000
eval_interval = 500
learning_rate = 1e-3
n_embd = 32

class SingleHeadLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.sa_head = Head(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
        x = self.sa_head(x)
        logits = self.lm_head(x)
        loss = None if targets is None else F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -block_size:])
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx

torch.manual_seed(1337)
m, before_txt, after_txt = run_train_loop(SingleHeadLM(), max_iters, eval_interval, learning_rate, batch_size, block_size)'''
D4_A1 = '        self.sa_head = Head(n_embd)'
D4_M1 = '        # your code: wire one Head of size n_embd into self.sa_head'
D4_A2 = '        x = self.sa_head(x)'
D4_M2 = '        # your code: pass x through self.sa_head before lm_head'
V.step(kind='train', id='d4', part='D', at='1:19:50', title='Train the 1-head self-attention model and beat bigram',
  say='Wire your <code>Head(n_embd)</code> into the model and run full M1 training (you can also edit the hyperparameters at the top). Compare the curve against your Bigram baseline (~2.49).',
  given=TRAIN_HARNESS + '\n' + HEAD,
  box=cut(cut(D4_CODE, D4_A1, D4_M1), D4_A2, D4_M2),
  blanks=[(D4_M1, D4_A1), (D4_M2, D4_A2)],
  hint='Create <code>self.sa_head = Head(n_embd)</code> in <code>__init__</code> and call <code>x = self.sa_head(x)</code> in <code>forward</code>.',
  holes='''        self.sa_head = Head(____)
        x = self.____(x)''',
  train_meta={
    'label': '1-Head',
    'order': 2,
    'mode': 'tune',
    'est_secs': 41,
    'ref_csv': '07-build-gpt/out/step04_single_head_loss.csv',
    'target_val': 2.41,
    'bridge_title': 'Why Part E adds multiple parallel heads',
    'bridge_body': 'One self-attention head beats Bigram (2.49 -> ~2.41) because tokens can finally query past context. Running 4 smaller heads in parallel lets each token attend to multiple patterns at once.',
  },
  checks='''
_sa_used = hasattr(m, 'sa_head') and isinstance(m.sa_head, Head) and all(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m.sa_head.parameters())
_chk('model wires Head(n_embd) as self.sa_head and uses it in forward', lambda: _sa_used)
_chk('training lowered val loss', lambda: _sa_used and len(_CA_HISTORY) >= 2 and _CA_HISTORY[-1]['val'] < _CA_HISTORY[0]['val'])
_chk('full run beats the Bigram 2.49 floor', lambda: _sa_used and (True if _CA_SELFTEST_STEPS else _CA_HISTORY[-1]['val'] < 2.47))
''')

# ---------- Part E: multi-head attention ----------
E1_A1 = '        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])'
E1_A2 = '        return torch.cat([h(x) for h in self.heads], dim=-1)'
E1_M1 = '        # your code: self.heads, num_heads heads in a ModuleList'
E1_M2 = '        # your code: run every head and join the outputs on the channel dimension\n        pass'
V.step(kind='mac', id='e1', part='E', at='1:22:11', title='MultiHeadAttention: heads side by side',
  say='Keep <code>num_heads</code> heads in an <code>nn.ModuleList</code>. In <code>forward</code>, run each head on <code>x</code> and join the outputs along the last dimension.',
  given=TINY + '\n' + HEAD,
  box=cut(cut(MHA5, E1_A1, E1_M1), E1_A2, E1_M2),
  blanks=[(E1_M1, E1_A1), (E1_M2, E1_A2)],
  hint='A list comprehension makes the heads. <code>torch.cat</code> joins a list of tensors.',
  holes='''        self.heads = nn.ModuleList([Head(____) for _ in range(____)])
        return torch.cat([h(x) for h in ____], dim=____)''',
  checks='''
torch.manual_seed(1337)
mh = MultiHeadAttention(4, 8)
_x = torch.randn(4, 8, 32)
_chk('4 heads of size 8 give 4 x 8 x 32', lambda: len(mh.heads) == 4 and all(isinstance(h, Head) and h.key.weight.shape == (8, 32) for h in mh.heads) and mh(_x).shape == (4, 8, 32))
_chk('the output matches all 4 heads concatenated on the last dim', lambda: len(mh.heads) == 4 and torch.allclose(mh(_x), torch.cat([h(_x) for h in mh.heads], dim=-1)))
''')

# ---------- Part E bridge: train multi-head attention ----------
E2_CODE = '''# Editable training knobs
batch_size = 32
block_size = 8
max_iters = 5000
eval_interval = 500
learning_rate = 1e-3
n_embd = 32
n_head = 4

class MultiHeadLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.sa_heads = MultiHeadAttention(n_head, n_embd // n_head)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
        x = self.sa_heads(x)
        logits = self.lm_head(x)
        loss = None if targets is None else F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -block_size:])
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx

torch.manual_seed(1337)
m, before_txt, after_txt = run_train_loop(MultiHeadLM(), max_iters, eval_interval, learning_rate, batch_size, block_size)'''
E2_A1 = '        self.sa_heads = MultiHeadAttention(n_head, n_embd // n_head)'
E2_M1 = '        # your code: replace single head with MultiHeadAttention(n_head, n_embd // n_head)'
V.step(kind='train', id='e2', part='E', at='1:23:40', title='Train 4-head MultiHeadAttention and compare',
  say='Swap in <code>MultiHeadAttention</code> with 4 parallel heads of size <code>n_embd // n_head</code> and train on M1 MPS. Watch the validation curve pull cleanly below 1-Head (~2.41 -> ~2.28).',
  given=TRAIN_HARNESS + '\n' + HEAD + '\n\n' + MHA5,
  box=cut(E2_CODE, E2_A1, E2_M1),
  blanks=[(E2_M1, E2_A1)],
  hint='Pass <code>n_head</code> and <code>n_embd // n_head</code> to <code>MultiHeadAttention</code>.',
  holes='''        self.sa_heads = MultiHeadAttention(____, ____ // ____)''',
  train_meta={
    'label': 'Multi-Head',
    'order': 3,
    'mode': 'tune',
    'est_secs': 60,
    'ref_csv': '07-build-gpt/out/step05_multi_head_loss.csv',
    'target_val': 2.28,
    'bridge_title': 'Why Part F adds a Feed-Forward MLP',
    'bridge_body': 'Four parallel heads drop val loss from ~2.41 to ~2.28. Tokens now gather information from multiple channels, but they go straight to logits without time to think per token — Part F adds FeedFoward.',
  },
  checks='''
_chk('model uses MultiHeadAttention with n_head parallel heads', lambda: isinstance(m.sa_heads, MultiHeadAttention) and len(m.sa_heads.heads) == n_head)
_chk('training lowered val loss', lambda: len(_CA_HISTORY) >= 2 and _CA_HISTORY[-1]['val'] < _CA_HISTORY[0]['val'])
_chk('full run beats 1-Head (< 2.36)', lambda: True if _CA_SELFTEST_STEPS else _CA_HISTORY[-1]['val'] < 2.36)
''')

# ---------- Part F: feed-forward ----------
F1_ANS = '''            nn.Linear(n_embd, n_embd),
            nn.ReLU(),'''
F1_MARK = '            # your code: a Linear from n_embd to n_embd, then a ReLU'
V.step(kind='mac', id='f1', part='F', at='1:24:50', title='FeedFoward: a Linear and a ReLU per token',
  say='Fill the <code>nn.Sequential</code>: a Linear layer from <code>n_embd</code> to <code>n_embd</code>, then a ReLU.',
  given=TINY.rstrip('\n'),
  box=cut(FF6, F1_ANS, F1_MARK),
  blanks=[(F1_MARK, F1_ANS)],
  hint='The layers go in as arguments, one after the other, with commas.',
  holes='''            nn.Linear(____, ____),
            nn.____(),''',
  checks='''
torch.manual_seed(1337)
ff = FeedFoward(32)
_x = torch.randn(4, 8, 32)
_chk('net is Linear(32, 32) followed by ReLU and outputs 4 x 8 x 32 >= 0', lambda: len(ff.net) == 2 and isinstance(ff.net[0], nn.Linear) and ff.net[0].weight.shape == (32, 32) and isinstance(ff.net[1], nn.ReLU) and ff(_x).shape == (4, 8, 32) and (ff(_x) >= 0).all().item())
_chk('the output is relu of the linear layer', lambda: isinstance(ff.net[0], nn.Linear) and torch.allclose(ff(_x), torch.relu(ff.net[0](_x))))
''')

# ---------- Part F bridge: train attention + feed-forward ----------
F2_CODE = '''# Editable training knobs
batch_size = 32
block_size = 8
max_iters = 5000
eval_interval = 500
learning_rate = 1e-3
n_embd = 32
n_head = 4

class AttnFfwdLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.sa_heads = MultiHeadAttention(n_head, n_embd // n_head)
        self.ffwd = FeedFoward(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
        x = self.sa_heads(x)
        x = self.ffwd(x)
        logits = self.lm_head(x)
        loss = None if targets is None else F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -block_size:])
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx

torch.manual_seed(1337)
m, before_txt, after_txt = run_train_loop(AttnFfwdLM(), max_iters, eval_interval, learning_rate, batch_size, block_size)'''
F2_A1 = '        self.ffwd = FeedFoward(n_embd)'
F2_M1 = '        # your code: attach FeedFoward(n_embd) as self.ffwd'
F2_A2 = '        x = self.ffwd(x)'
F2_M2 = '        # your code: run self.ffwd(x) right after attention'
V.step(kind='train', id='f2', part='F', at='1:25:45', title='Train Multi-Head + Feed-Forward and compare',
  say='Add <code>FeedFoward(n_embd)</code> right after multi-head attention and run full M1 training. Observe the gain (~2.28 -> ~2.25) when tokens compute on what they gathered.',
  given=TRAIN_HARNESS + '\n' + HEAD + '\n\n' + MHA5 + '\n\n' + FF6,
  box=cut(cut(F2_CODE, F2_A1, F2_M1), F2_A2, F2_M2),
  blanks=[(F2_M1, F2_A1), (F2_M2, F2_A2)],
  hint='Store <code>self.ffwd = FeedFoward(n_embd)</code> in <code>__init__</code> and apply <code>x = self.ffwd(x)</code> after <code>self.sa_heads(x)</code>.',
  holes='''        self.ffwd = FeedFoward(____)
        x = self.____(x)''',
  train_meta={
    'label': 'FFWD',
    'order': 4,
    'mode': 'tune',
    'est_secs': 63,
    'ref_csv': '07-build-gpt/out/step06_feed_forward_loss.csv',
    'target_val': 2.25,
    'bridge_title': 'Why Part G adds Residual Blocks',
    'bridge_body': 'A single attention + FFWD layer reaches ~2.25. If you simply stack many blocks deep, gradients vanish — Part G adds residual skip connections and a 4x wider FFWD projection.',
  },
  checks='''
_ff_used = hasattr(m, 'ffwd') and isinstance(m.ffwd, FeedFoward) and all(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m.ffwd.parameters())
_chk('model includes FeedFoward(n_embd) and uses it in forward', lambda: _ff_used)
_chk('training lowered val loss', lambda: _ff_used and len(_CA_HISTORY) >= 2 and _CA_HISTORY[-1]['val'] < _CA_HISTORY[0]['val'])
_chk('full run beats 2.30 val loss', lambda: _ff_used and (True if _CA_SELFTEST_STEPS else _CA_HISTORY[-1]['val'] < 2.30))
''')

# ---------- Part G: blocks with residual connections ----------
G1_A1 = '''        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)'''
G1_A2 = '''        x = x + self.sa(x)
        x = x + self.ffwd(x)'''
G1_M1 = '        # your code: head_size, self.sa and self.ffwd'
G1_M2 = '        # your code: attention, then feed-forward, each added back to x'
V.step(kind='mac', id='g1', part='G', at='1:26:51', title='Block: attention then feed-forward, with residuals',
  say='Split <code>n_embd</code> over <code>n_head</code> heads, and make <code>self.sa</code> and <code>self.ffwd</code>. Note that <code>MultiHeadAttention</code> now adds an output projection <code>self.proj</code> and <code>FeedFoward</code> widens to <code>4 * n_embd</code> before projecting back. In <code>forward</code>, add each one back to <code>x</code>: communication first, then computation.',
  given=G_BLOCK.rstrip('\n'),
  box=cut(cut(BLOCK7, G1_A1, G1_M1), G1_A2, G1_M2),
  blanks=[(G1_M1, G1_A1), (G1_M2, G1_A2)],
  hint='A residual connection keeps x and adds the output of the sublayer to it. Use integer division for the head size.',
  holes='''        head_size = ____ // ____
        self.sa = MultiHeadAttention(____, head_size)
        self.ffwd = FeedFoward(____)
        x = x + self.____(x)
        x = x + self.____(x)''',
  checks='''
torch.manual_seed(1337)
blk = Block(n_embd, n_head=4)
_x = torch.randn(4, 8, 32)
_y = blk(_x)
_x1 = _x + blk.sa(_x)
_ref = _x1 + blk.ffwd(_x1)
def _sa_zeroed():
    with torch.no_grad():
        for p in blk.sa.parameters():
            p.zero_()
    return blk(_x)
def _zeroed():
    with torch.no_grad():
        for p in blk.parameters():
            p.zero_()
    return blk(_x)
_chk('4 heads of size 8 inside the block', lambda: len(blk.sa.heads) == 4 and blk.sa.heads[0].key.weight.shape == (8, 32))
_chk('the output matches attention residual followed by feed-forward residual', lambda: _y.shape == (4, 8, 32) and torch.allclose(_y, _ref, atol=1e-5))
_chk('with only sa weights at 0, ffwd still runs and changes x', lambda: not torch.allclose(_sa_zeroed(), _x))
_chk('with every weight at 0, the block gives back x (the residual path)', lambda: len(list(blk.parameters())) > 0 and torch.allclose(_zeroed(), _x))
''')

# ---------- Part G bridge: train 3 residual blocks ----------
G2_CODE = '''# Editable training knobs
batch_size = 32
block_size = 8
max_iters = 5000
eval_interval = 500
learning_rate = 1e-3
n_embd = 32
n_head = 4
n_layer = 3

class ResidualBlocksLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
        x = self.blocks(x)
        logits = self.lm_head(x)
        loss = None if targets is None else F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -block_size:])
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx

torch.manual_seed(1337)
m, before_txt, after_txt = run_train_loop(ResidualBlocksLM(), max_iters, eval_interval, learning_rate, batch_size, block_size)'''
G2_A1 = '        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])'
G2_M1 = '        # your code: stack n_layer residual Blocks in nn.Sequential'
V.step(kind='train', id='g2', part='G', at='1:32:10', title='Train 3 Residual Blocks and see the big jump',
  say='Stack <code>n_layer</code> residual <code>Block</code>s (with output projections and 4x wide FFWD) and train on M1 MPS. Watch the huge drop in val loss (~2.25 -> ~2.07).',
  given=TRAIN_HARNESS + '\n' + HEAD + '\n\n' + MHA7 + '\n\n' + FF7 + '\n\n' + BLOCK7,
  box=cut(G2_CODE, G2_A1, G2_M1),
  blanks=[(G2_M1, G2_A1)],
  hint='Use <code>nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])</code>.',
  holes='''        self.blocks = nn.Sequential(*[Block(____, n_head=____) for _ in range(____)])''',
  train_meta={
    'label': '3-Block Res',
    'order': 5,
    'mode': 'tune',
    'est_secs': 158,
    'ref_csv': '07-build-gpt/out/step07_residual_loss.csv',
    'target_val': 2.07,
    'bridge_title': 'Why Part H adds Pre-Norm LayerNorm',
    'bridge_body': 'Three residual blocks jump from ~2.25 down to ~2.07. Adding Pre-Norm LayerNorm before every sublayer keeps activation scales steady so we can scale deeper and wider in Part I.',
  },
  checks='''
_blk_ok = isinstance(m.blocks, nn.Sequential) and len(m.blocks) == n_layer and all(isinstance(b, Block) and len(b.sa.heads) == n_head for b in m.blocks)
_chk('model stacks n_layer residual Blocks with n_head heads each', lambda: _blk_ok)
_chk('training lowered val loss', lambda: _blk_ok and len(_CA_HISTORY) >= 2 and _CA_HISTORY[-1]['val'] < _CA_HISTORY[0]['val'])
_chk('full run beats 2.16 val loss', lambda: _blk_ok and (True if _CA_SELFTEST_STEPS else _CA_HISTORY[-1]['val'] < 2.16))
''')

# ---------- Part H: LayerNorm ----------
LN1D = '''class LayerNorm1d:  # (used to be BatchNorm1d)

    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.gamma = torch.ones(dim)
        self.beta = torch.zeros(dim)

    def __call__(self, x):
        # calculate the forward pass
        xmean = x.mean(1, keepdim=True)  # batch mean
        xvar = x.var(1, keepdim=True)  # batch variance
        xhat = (x - xmean) / torch.sqrt(xvar + self.eps)  # normalize to unit variance
        self.out = self.gamma * xhat + self.beta
        return self.out

    def parameters(self):
        return [self.gamma, self.beta]'''
H1_ANS = '''        xmean = x.mean(1, keepdim=True)  # batch mean
        xvar = x.var(1, keepdim=True)  # batch variance'''
H1_MARK = '        # your code: xmean and xvar, now over each row'
V.step(kind='mac', id='h1', part='H', at='1:33:09', title='LayerNorm1d: normalize each row, not each column',
  say='This is BatchNorm1d with one change. Take the mean and the variance over dimension 1, so each example is normalized on its own.',
  given='import torch\nimport torch.nn.functional as F',
  box=cut(LN1D, H1_ANS, H1_MARK),
  blanks=[(H1_MARK, H1_ANS)],
  hint='BatchNorm1d reduced over dimension 0. Keep the dimension, so the subtraction broadcasts.',
  holes='''        xmean = x.mean(____, keepdim=____)
        xvar = x.var(____, keepdim=____)''',
  checks='''
torch.manual_seed(1337)
module = LayerNorm1d(100)
_x = torch.randn(32, 100) * 3 + 2
_y = module(_x)
_chk('each row now has mean 0 and std ~1 (unbiased or biased)', lambda: _y.mean(1).abs().max().item() < 1e-5 and (_y.std(1, unbiased=False) - 1).abs().max().item() < 0.01)
_chk('it is close to F.layer_norm', lambda: torch.allclose(_y, F.layer_norm(_x, (100,)), atol=0.02))
''')

H2_A1 = '''        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)'''
H2_A2 = '''        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))'''
H2_M1 = '        # your code: two LayerNorms, ln1 and ln2'
H2_M2 = '        # your code: the two residual steps, each with a LayerNorm first'
V.step(kind='mac', id='h2', part='H', at='1:35:46', title='Pre-norm: a LayerNorm before each sublayer',
  say='Add two <code>nn.LayerNorm</code> layers to the block. Apply <code>ln1</code> to <code>x</code> before attention and <code>ln2</code> before the feed-forward. The residual path itself is not normed.',
  given=G_BLOCK.rstrip('\n'),
  box=cut(cut(BLOCK8, H2_A1, H2_M1), H2_A2, H2_M2),
  blanks=[(H2_M1, H2_A1), (H2_M2, H2_A2)],
  hint='Norm what goes into each sublayer. Do not norm the sum that comes out.',
  holes='''        self.ln1 = nn.LayerNorm(____)
        self.ln2 = nn.LayerNorm(____)
        x = x + self.sa(self.____(x))
        x = x + self.ffwd(self.____(x))''',
  checks='''
torch.manual_seed(1337)
blk = Block(n_embd, n_head=4)
with torch.no_grad():
    blk.ln1.weight.fill_(1.7)
    blk.ln2.bias.fill_(0.4)
_x = torch.randn(4, 8, 32) * 5
def _ref(x):
    x = x + blk.sa(blk.ln1(x))
    return x + blk.ffwd(blk.ln2(x))
_chk('ln1 and ln2 are LayerNorms over 32 channels', lambda: isinstance(blk.ln1, nn.LayerNorm) and blk.ln2.normalized_shape == (32,))
_chk('the output matches attention on ln1(x) then feed-forward on ln2(x)', lambda: torch.allclose(blk(_x), _ref(_x), atol=1e-5))
''')

# ---------- Part H bridge: train pre-norm LayerNorm blocks ----------
H3_CODE = '''# Editable training knobs
batch_size = 32
block_size = 8
max_iters = 5000
eval_interval = 500
learning_rate = 1e-3
n_embd = 32
n_head = 4
n_layer = 3

class PreNormLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None if targets is None else F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -block_size:])
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx

torch.manual_seed(1337)
m, before_txt, after_txt = run_train_loop(PreNormLM(), max_iters, eval_interval, learning_rate, batch_size, block_size)'''
H3_A1 = '        self.ln_f = nn.LayerNorm(n_embd)'
H3_M1 = '        # your code: add the final LayerNorm self.ln_f'
H3_A2 = '        x = self.ln_f(x)'
H3_M2 = '        # your code: apply self.ln_f right before lm_head'
V.step(kind='train', id='h3', part='H', at='1:37:19', title='Train Pre-Norm LayerNorm Blocks and compare',
  say='Add the final <code>nn.LayerNorm(n_embd)</code> after the pre-norm blocks and train on M1 MPS (~2.06 val loss). Compare stability and convergence against un-normed residuals.',
  given=TRAIN_HARNESS + '\n' + HEAD + '\n\n' + MHA7 + '\n\n' + FF7 + '\n\n' + BLOCK8,
  box=cut(cut(H3_CODE, H3_A1, H3_M1), H3_A2, H3_M2),
  blanks=[(H3_M1, H3_A1), (H3_M2, H3_A2)],
  hint='Create <code>self.ln_f = nn.LayerNorm(n_embd)</code> and run <code>x = self.ln_f(x)</code> before <code>self.lm_head(x)</code>.',
  holes='''        self.ln_f = nn.LayerNorm(____)
        x = self.____(x)''',
  train_meta={
    'label': 'LayerNorm',
    'order': 6,
    'mode': 'tune',
    'est_secs': 181,
    'ref_csv': '07-build-gpt/out/step08_layernorm_loss.csv',
    'target_val': 2.06,
    'bridge_title': 'Why Part I scales up + adds Dropout',
    'bridge_body': 'With Pre-Norm LayerNorm the Transformer architecture is complete (~2.06 at tiny n_embd=32, block=8). Part I scales context, width, and depth — and adds dropout to curb overfitting.',
  },
  checks='''
_lnf_used = hasattr(m, 'ln_f') and isinstance(m.ln_f, nn.LayerNorm) and all(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m.ln_f.parameters())
_chk('model applies final LayerNorm ln_f in forward', lambda: _lnf_used)
_chk('training lowered val loss', lambda: _lnf_used and len(_CA_HISTORY) >= 2 and _CA_HISTORY[-1]['val'] < _CA_HISTORY[0]['val'])
_chk('full run beats 2.15 val loss', lambda: _lnf_used and (True if _CA_SELFTEST_STEPS else _CA_HISTORY[-1]['val'] < 2.15))
''')

# ---------- Part I: the full GPT ----------
I1_ANS = '''        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)  # final layer norm'''
I1_MARK = '        # your code: self.blocks, n_layer Blocks in a row, and self.ln_f'
V.step(kind='mac', id='i1', part='I', at='1:37:54', title='n_layer Blocks and a final LayerNorm',
  say='Make <code>self.blocks</code>: <code>n_layer</code> Blocks in an <code>nn.Sequential</code>, each with <code>n_head</code> heads. Then add the final LayerNorm <code>self.ln_f</code>.',
  given=G_GPT.rstrip('\n'),
  box=cut(GPT, I1_ANS, I1_MARK),
  blanks=[(I1_MARK, I1_ANS)],
  hint='Build a list of Blocks with a list comprehension. A star in front of a list passes its items one by one.',
  holes='''        self.blocks = nn.Sequential(*[Block(n_embd, n_head=____) for _ in range(____)])
        self.ln_f = nn.LayerNorm(____)''',
  checks='''
torch.manual_seed(1337)
m = GPTLanguageModel()
_np = sum(p.numel() for p in m.parameters())
_ref = 2 * sum(p.numel() for p in Block(32, 4).parameters()) + 65 * 32 + 8 * 32 + 2 * 32 + 32 * 65 + 65
_chk('blocks is an nn.Sequential of 2 Blocks with 4 heads each', lambda: isinstance(m.blocks, nn.Sequential) and len(m.blocks) == 2 and all(isinstance(b, Block) and len(b.sa.heads) == 4 for b in m.blocks))
_chk('ln_f is LayerNorm(32), forward runs, and parameter count is ' + str(_ref), lambda: isinstance(m.ln_f, nn.LayerNorm) and m.ln_f.normalized_shape == (32,) and m(xb)[0].shape == (4, 8, 65) and _np == _ref)
''')

I2_ANS = '''        tok_emb = self.token_embedding_table(idx)  # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T,C)
        x = tok_emb + pos_emb  # (B,T,C)
        x = self.blocks(x)  # (B,T,C)
        x = self.ln_f(x)  # (B,T,C)
        logits = self.lm_head(x)  # (B,T,vocab_size)'''
I2_MARK = '        # your code: embeddings, blocks, final norm, logits'
V.step(kind='mac', id='i2', part='I', at='1:38:05', title="The full model's forward pass",
  say='Write the forward pass of the whole GPT. Add the token and position embeddings. Run the blocks, then the final LayerNorm, then <code>lm_head</code> to get <code>logits</code>.',
  given=G_GPT.rstrip('\n'),
  box=cut(GPT, I2_ANS, I2_MARK),
  blanks=[(I2_MARK, I2_ANS)],
  hint='The first three lines are the same as in part D. Each later line feeds <code>x</code> to the next module.',
  holes='''        tok_emb = self.token_embedding_table(____)
        pos_emb = self.position_embedding_table(torch.arange(____, device=idx.device))
        x = tok_emb + ____
        x = self.____(x)
        x = self.____(x)
        logits = self.____(x)''',
  checks='''
torch.manual_seed(1337)
m = GPTLanguageModel()
with torch.no_grad():
    m.ln_f.weight.fill_(1.7)
    m.ln_f.bias.fill_(0.3)
def _ref(idx):
    T = idx.shape[1]
    x = m.token_embedding_table.weight[idx] + m.position_embedding_table.weight[:T]
    for blk in m.blocks:
        x = blk(x)
    return m.lm_head(m.ln_f(x))
_chk('a 4 x 5 batch gives 4 x 5 x 65 logits', lambda: m(xb[:, :5])[0].shape == (4, 5, 65))
_chk('logits match the modules run one by one (including self.ln_f)', lambda: torch.allclose(m(xb[:, :5])[0], _ref(xb[:, :5]), atol=1e-5))
_chk('with targets, the loss is cross-entropy of those logits', lambda: _close(m(xb, yb)[1].item(), F.cross_entropy(_ref(xb).view(-1, 65), yb.view(-1)).item(), 1e-5))
''')

GPT_GEN = GPT + '''

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]  # (B, C)
            probs = F.softmax(logits, dim=-1)  # (B, C)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx'''
I3_ANS = '''            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond)'''
I3_MARK = '            # your code: crop idx to the last block_size tokens and run self'
V.step(kind='mac', id='i3', part='I', at='1:38:28', title='generate: crop context to block_size',
  say='The position embedding table only has <code>block_size</code> rows. Crop <code>idx</code> to the last <code>block_size</code> tokens before calling <code>self</code>, while still appending new tokens to the full <code>idx</code>.',
  given=G_GPT.rstrip('\n'),
  box=cut(GPT_GEN, I3_ANS, I3_MARK),
  blanks=[(I3_MARK, I3_ANS)],
  hint='Slice the last <code>block_size</code> columns with a negative start index: <code>idx[:, -block_size:]</code>.',
  holes='''            idx_cond = idx[:, ____:]
            logits, loss = self(____)''',
  checks='''
torch.manual_seed(1337)
m = GPTLanguageModel()
_ctx = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
torch.manual_seed(42)
_gen = m.generate(_ctx.clone(), max_new_tokens=12)
torch.manual_seed(42)
_ref = _ctx.clone()
for _ in range(12):
    _l, _ = m(_ref[:, -block_size:])
    _p = F.softmax(_l[:, -1, :], dim=-1)
    _ref = torch.cat((_ref, torch.multinomial(_p, num_samples=1)), dim=1)
_chk('generates 12 new tokens past block_size=8 without crashing', lambda: _gen.shape == (2, 15))
_chk('preserves the prompt and matches cropped multinomial sampling', lambda: torch.equal(_gen[:, :3], _ctx) and torch.equal(_gen, _ref))
''')

DROP_CODE = '''class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


class FeedFoward(nn.Module):
    """ a simple linear layer followed by a non-linearity """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)'''
I4_A1 = '        self.dropout = nn.Dropout(dropout)'
I4_M1 = '        # your code: self.dropout on attention weights'
I4_A2 = '        wei = self.dropout(wei)'
I4_M2 = '        # your code: apply dropout to wei'
I4_A3 = '        out = self.dropout(self.proj(out))'
I4_M3 = '        # your code: project out and apply dropout'
I4_A4 = '            nn.Dropout(dropout),'
I4_M4 = '            # your code: dropout at the end of FeedFoward'
I4_BOX = DROP_CODE
I4_BOX = I4_BOX.replace(I4_A1, I4_M1, 1)
I4_BOX = cut(I4_BOX, I4_A2, I4_M2)
I4_BOX = cut(I4_BOX, I4_A3, I4_M3)
I4_BOX = cut(I4_BOX, I4_A4, I4_M4)
V.step(kind='mac', id='i4', part='I', at='1:40:10', title='Dropout in Head, MultiHeadAttention, and FeedFoward',
  say='Add <code>nn.Dropout(dropout)</code> in three places to prevent overfitting when scaling up: right after attention softmax in <code>Head</code>, after <code>self.proj</code> in <code>MultiHeadAttention</code>, and at the end of <code>FeedFoward</code>.',
  given=TINY + 'dropout = 0.2',
  box=I4_BOX,
  blanks=[(I4_M1, I4_A1), (I4_M2, I4_A2), (I4_M3, I4_A3), (I4_M4, I4_A4)],
  hint='Every dropout layer uses <code>nn.Dropout(dropout)</code>. In <code>MultiHeadAttention</code>, <code>self.dropout</code> is already created in <code>__init__</code>.',
  holes='''        self.dropout = nn.____(dropout)
        wei = self.____(wei)
        out = self.____(self.proj(out))
            nn.____(dropout),''',
  checks='''
torch.manual_seed(1337)
_h = Head(8)
_mh = MultiHeadAttention(4, 8)
_ff = FeedFoward(32)
_x = torch.randn(4, 8, 32)
_chk('Head, MultiHeadAttention, and FeedFoward all use nn.Dropout(0.2)', lambda: isinstance(_h.dropout, nn.Dropout) and _h.dropout.p == 0.2 and isinstance(_mh.dropout, nn.Dropout) and isinstance(_ff.net[-1], nn.Dropout) and _ff.net[-1].p == 0.2)
def _train_varies(mod):
    mod.train()
    torch.manual_seed(1); a = mod(_x)
    torch.manual_seed(2); b = mod(_x)
    return not torch.allclose(a, b)
def _eval_det(mod):
    mod.eval()
    torch.manual_seed(1); a = mod(_x)
    torch.manual_seed(2); b = mod(_x)
    return torch.allclose(a, b)
def _mha_own_dropout_varies():
    _mh.train()
    for _hd in _mh.heads:
        _hd.eval()
    torch.manual_seed(1); a = _mh(_x)
    torch.manual_seed(2); b = _mh(_x)
    _mh.train()
    return not torch.allclose(a, b)
def _mha_eval_uses_proj():
    _mh.eval()
    return torch.allclose(_mh(_x), _mh.proj(torch.cat([_hd(_x) for _hd in _mh.heads], dim=-1)), atol=1e-5)
_chk('in train() mode, dropout introduces stochasticity in all three modules (including MHA own dropout)', lambda: _train_varies(_h) and _mha_own_dropout_varies() and _train_varies(_ff))
_chk('in eval() mode, dropout turns off deterministically and MHA applies self.proj', lambda: _train_varies(_h) and _eval_det(_h) and _eval_det(_mh) and _mha_eval_uses_proj() and _eval_det(_ff))
''')

# ---------- Part I bridge: train scaled GPT with dropout ----------
I5_GIVEN = TRAIN_HARNESS + '\n' + '''def _build_scaled_gpt(n_embd, n_head, n_layer, block_size, dropout):
    class _Head(nn.Module):
        def __init__(self, head_size):
            super().__init__()
            self.key = nn.Linear(n_embd, head_size, bias=False)
            self.query = nn.Linear(n_embd, head_size, bias=False)
            self.value = nn.Linear(n_embd, head_size, bias=False)
            self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
            self.dropout = nn.Dropout(dropout)
        def forward(self, x):
            B, T, C = x.shape
            k, q = self.key(x), self.query(x)
            wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
            wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
            wei = self.dropout(F.softmax(wei, dim=-1))
            return wei @ self.value(x)

    class _MHA(nn.Module):
        def __init__(self, num_heads, head_size):
            super().__init__()
            self.heads = nn.ModuleList([_Head(head_size) for _ in range(num_heads)])
            self.proj = nn.Linear(head_size * num_heads, n_embd)
            self.dropout = nn.Dropout(dropout)
        def forward(self, x):
            return self.dropout(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))

    class _FF(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_embd, 4 * n_embd), nn.ReLU(),
                nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout),
            )
        def forward(self, x):
            return self.net(x)

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.sa = _MHA(n_head, n_embd // n_head)
            self.ffwd = _FF()
            self.ln1 = nn.LayerNorm(n_embd)
            self.ln2 = nn.LayerNorm(n_embd)
        def forward(self, x):
            x = x + self.sa(self.ln1(x))
            x = x + self.ffwd(self.ln2(x))
            return x

    class _GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
            self.position_embedding_table = nn.Embedding(block_size, n_embd)
            self.blocks = nn.Sequential(*[_Block() for _ in range(n_layer)])
            self.ln_f = nn.LayerNorm(n_embd)
            self.lm_head = nn.Linear(n_embd, vocab_size)
            self.apply(self._init_weights)
        def _init_weights(self, module):
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        def forward(self, idx, targets=None):
            B, T = idx.shape
            x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=idx.device))
            x = self.ln_f(self.blocks(x))
            logits = self.lm_head(x)
            loss = None if targets is None else F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
            return logits, loss
        def generate(self, idx, max_new_tokens):
            for _ in range(max_new_tokens):
                logits, _ = self(idx[:, -block_size:])
                probs = F.softmax(logits[:, -1, :], dim=-1)
                idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
            return idx
    return _GPT()'''
I5_CODE = '''# Editable scaled GPT config (tuned for 8 GB M1 Air, ~8 min full run)
batch_size = 32
block_size = 128
max_iters = 2000
eval_interval = 250
learning_rate = 3e-4
n_embd = 256
n_head = 4
n_layer = 4
dropout = 0.2

torch.manual_seed(1337)
model = _build_scaled_gpt(n_embd, n_head, n_layer, block_size, dropout)
m, before_txt, after_txt = run_train_loop(model, max_iters, eval_interval, learning_rate, batch_size, block_size, eval_iters=50)'''
I5_A1 = '''n_embd = 256
n_head = 4
n_layer = 4
dropout = 0.2'''
I5_M1 = '# your code: set scaled model knobs (n_embd=256, n_head=4, n_layer=4, dropout=0.2)'
V.step(kind='train', id='i5', part='I', at='1:40:49', title='Train the scaled GPT on M1 and compare the full ladder',
  say='Set the scaled GPT hyperparameters (M1-safe defaults: <code>n_embd=256</code>, <code>n_head=4</code>, <code>n_layer=4</code>, <code>dropout=0.2</code>) and run the full M1 training (~8 min, cancel anytime). Compare your full Video 7 progression from Bigram (2.49) down to Shakespeare-like GPT (~1.69).',
  given=I5_GIVEN,
  box=cut(I5_CODE, I5_A1, I5_M1),
  blanks=[(I5_M1, I5_A1)],
  hint='Assign <code>n_embd = 256</code>, <code>n_head = 4</code>, <code>n_layer = 4</code>, and <code>dropout = 0.2</code> (or lower <code>max_iters</code> to test faster first).',
  holes='''n_embd = ____
n_head = ____
n_layer = ____
dropout = ____''',
  train_meta={
    'label': 'Scaled GPT',
    'order': 7,
    'mode': 'tune',
    'est_secs': 487,
    'ref_csv': '07-build-gpt/out/step09_gpt_loss.csv',
    'ref_sample': 'ROMEO:\nAnd he we! sir: Villays here melo, mean; my hath my the sacress Nor\nGLOUCESTER:\nWhatorous will then; by will lay tees wonder would',
    'target_val': 1.69,
    'bridge_title': 'M1 ladder complete: Bigram (2.49) -> M1 GPT (~1.69)',
    'bridge_body': 'Character-level GPT now writes Shakespeare-style speakers and dialogue on your M1. Next in I6, rent an ephemeral Colab GPU to run Karpathy’s exact 10.7M-parameter Video 7 config and push val loss down to ~1.48.',
  },
  checks='''
_chk('scaled model uses n_layer >= 2 and dropout > 0', lambda: len(m.blocks) >= 2 and dropout > 0)
_chk('training lowered val loss', lambda: len(_CA_HISTORY) >= 2 and _CA_HISTORY[-1]['val'] < _CA_HISTORY[0]['val'])
_chk('full run beats LayerNorm (< 1.90 val loss)', lambda: True if _CA_SELFTEST_STEPS else _CA_HISTORY[-1]['val'] < 1.90)
''')

# ---------- Part I GPU finale: Karpathy's exact 10.7M Video 7 GPT on Colab GPU ----------
I6_CODE = '''# Karpathy's exact Video 7 GPU config (~10.7M params, ~2-4 min on Colab L4)
eval_interval = 500
learning_rate = 3e-4
batch_size = 64
block_size = 256
max_iters = 5000
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2

torch.manual_seed(1337)
model = _build_scaled_gpt(n_embd, n_head, n_layer, block_size, dropout)
m, before_txt, after_txt = run_train_loop(model, max_iters, eval_interval, learning_rate, batch_size, block_size, eval_iters=200)'''
I6_A1 = '''batch_size = 64
block_size = 256
max_iters = 5000
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2'''
I6_M1 = '# your code: set Karpathy full GPU knobs (batch_size=64, block_size=256, max_iters=5000, n_embd=384, n_head=6, n_layer=6, dropout=0.2)'
V.step(kind='train', id='i6', part='I', at='1:42:00', title="Train Karpathy's exact 10.7M GPT on Colab GPU",
  say="Set Karpathy's exact Video 7 GPU hyperparameters (<code>batch_size=64</code>, <code>block_size=256</code>, <code>max_iters=5000</code>, <code>n_embd=384</code>, <code>n_head=6</code>, <code>n_layer=6</code>, <code>dropout=0.2</code>) and run on an ephemeral Colab GPU (auto-killed right after results return). Push validation loss past the M1 ceiling (~1.69) down to Karpathy's ~1.48 Shakespeare result.",
  given=I5_GIVEN,
  box=cut(I6_CODE, I6_A1, I6_M1),
  blanks=[(I6_M1, I6_A1)],
  hint='Assign <code>batch_size = 64</code>, <code>block_size = 256</code>, <code>max_iters = 5000</code>, <code>n_embd = 384</code>, <code>n_head = 6</code>, <code>n_layer = 6</code>, and <code>dropout = 0.2</code>. Switch to Colab L4 or A100 before running.',
  holes='''batch_size = ____
block_size = ____
max_iters = ____
n_embd = ____
n_head = ____
n_layer = ____
dropout = ____''',
  train_meta={
    'label': 'Full GPT (GPU)',
    'order': 8,
    'mode': 'tune',
    'default_backend': 'colab',
    'default_gpu': 'L4',
    'est_secs': 1050,
    'target_val': 1.48,
    'bridge_title': 'Video 7 complete: Bigram (2.49) -> M1 GPT (~1.69) -> Karpathy 10.7M GPT (~1.48)',
    'bridge_body': 'Character-level GPT now matches Karpathy’s Video 7 Shakespeare dialogue. Next in Video 8, you replace character-by-character tokens with a real GPT-4-style BPE tokenizer before scaling to GPT-2 in Video 9.',
  },
  checks='''
_chk('full 10.7M architecture (block_size=256, n_embd=384, n_head=6, n_layer=6, dropout=0.2)', lambda: m.position_embedding_table.num_embeddings == 256 and len(m.blocks) == 6 and m.token_embedding_table.embedding_dim == 384 and len(m.blocks[0].sa.heads) == 6 and dropout > 0)
_chk('training lowered val loss', lambda: len(_CA_HISTORY) >= 2 and _CA_HISTORY[-1]['val'] < _CA_HISTORY[0]['val'])
_chk('full GPU run beats M1 GPT (best val < 1.55)', lambda: True if _CA_SELFTEST_STEPS else min(h['val'] for h in _CA_HISTORY if h.get('val') is not None) < 1.55)
''')
