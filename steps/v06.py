"""Video 6, makemore part 5 (WaveNet): 17 code-along steps from build-along 06-makemore-wavenet step02 to step06.

Times come from those files and from the chapter transcripts. Reference code is Andrej Karpathy's (MIT).
The step ids a1 ... g1 are keys in the owner's saved code (db codealong/code): do not rename them.
"""
from ca_lib import Video, cut

V = Video(n=6, vid='t3YJ5hKiMQ0', title='makemore 5: WaveNet', folder='06-makemore-wavenet')
V.part('A', 'Fix the loss plot', 'step02_pytorchify.py', '0:06:56')
V.part('B', 'Embedding, Flatten and Sequential', 'step02_pytorchify.py', '0:09:16')
V.part('C', 'A context of 8 characters', 'step03_context8.py', '0:19:34')
V.part('D', 'The hierarchical model', 'step04_hierarchical.py', '0:21:38')
V.part('E', 'Fix BatchNorm1d for 3-D input', 'step05_batchnorm_fix.py', '0:38:50')
V.part('F', 'Scale up, and a look at convolutions', 'step06_scale_up.py', '0:46:07')
V.part('G', 'Inspect the 3-D BatchNorm bug and PyTorch layout', 'step05_batchnorm_fix.py', '0:39:15')

# ---------- Reference code, as in build-along 06-makemore-wavenet ----------
DATA = '''import random
import torch
import torch.nn.functional as F

words = open('data/names.txt', 'r').read().splitlines()
chars = sorted(list(set(''.join(words))))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi['.'] = 0
itos = {i: s for s, i in stoi.items()}
vocab_size = len(itos)
random.seed(42)
random.shuffle(words)

def build_dataset(words, block_size):
  X, Y = [], []
  for w in words:
    context = [0] * block_size
    for ch in w + '.':
      ix = stoi[ch]
      X.append(context)
      Y.append(ix)
      context = context[1:] + [ix]  # crop and append
  X = torch.tensor(X)
  Y = torch.tensor(Y)
  return X, Y

# a cut-down training set: the first 200 shuffled names (the video uses 80% of all names)
'''
LINEAR = '''
class Linear:

  def __init__(self, fan_in, fan_out, bias=True):
    self.weight = torch.randn((fan_in, fan_out)) / fan_in**0.5  # note: kaiming init
    self.bias = torch.zeros(fan_out) if bias else None

  def __call__(self, x):
    self.out = x @ self.weight
    if self.bias is not None:
      self.out += self.bias
    return self.out

  def parameters(self):
    return [self.weight] + ([] if self.bias is None else [self.bias])
'''
BN_HEAD = '''
class BatchNorm1d:

  def __init__(self, dim, eps=1e-5, momentum=0.1):
    self.eps = eps
    self.momentum = momentum
    self.training = True
    # parameters (trained with backprop)
    self.gamma = torch.ones(dim)
    self.beta = torch.zeros(dim)
    # buffers (trained with a running 'momentum update')
    self.running_mean = torch.zeros(dim)
    self.running_var = torch.ones(dim)

  def __call__(self, x):
    # calculate the forward pass
    if self.training:
'''
BN_OLD_STATS = '''      xmean = x.mean(0, keepdim=True)  # batch mean
      xvar = x.var(0, keepdim=True)  # batch variance
'''
BN_NEW_STATS = '''      if x.ndim == 2:
        dim = 0
      elif x.ndim == 3:
        dim = (0, 1)
      xmean = x.mean(dim, keepdim=True)  # batch mean
      xvar = x.var(dim, keepdim=True)  # batch variance
'''
BN_TAIL = '''    else:
      xmean = self.running_mean
      xvar = self.running_var
    xhat = (x - xmean) / torch.sqrt(xvar + self.eps)  # normalize to unit variance
    self.out = self.gamma * xhat + self.beta
    # update the buffers
    if self.training:
      with torch.no_grad():
        self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * xmean
        self.running_var = (1 - self.momentum) * self.running_var + self.momentum * xvar
    return self.out

  def parameters(self):
    return [self.gamma, self.beta]
'''
TANH = '''
class Tanh:
  def __call__(self, x):
    self.out = torch.tanh(x)
    return self.out

  def parameters(self):
    return []
'''
LAYERS = LINEAR + BN_HEAD + BN_OLD_STATS + BN_TAIL + TANH
LAYERS_FIXED = LINEAR + BN_HEAD + BN_NEW_STATS + BN_TAIL + TANH

EMB = '''
class Embedding:

  def __init__(self, num_embeddings, embedding_dim):
    self.weight = torch.randn((num_embeddings, embedding_dim))

  def __call__(self, IX):
    self.out = self.weight[IX]
    return self.out

  def parameters(self):
    return [self.weight]
'''
FLAT = '''
class Flatten:

  def __call__(self, x):
    self.out = x.view(x.shape[0], -1)
    return self.out

  def parameters(self):
    return []
'''
SEQ = '''
class Sequential:

  def __init__(self, layers):
    self.layers = layers

  def __call__(self, x):
    for layer in self.layers:
      x = layer(x)
    self.out = x
    return self.out

  def parameters(self):
    # get parameters of all layers and stretch them out into one list
    return [p for layer in self.layers for p in layer.parameters()]
'''
FC = '''
class FlattenConsecutive:

  def __init__(self, n):
    self.n = n

  def __call__(self, x):
    B, T, C = x.shape
    x = x.view(B, T//self.n, C*self.n)
    if x.shape[1] == 1:
      x = x.squeeze(1)
    self.out = x
    return self.out

  def parameters(self):
    return []
'''
MODELS = EMB + FLAT + SEQ
G_B = DATA + "Xtr, Ytr = build_dataset(words[:200], 3)\n" + LAYERS          # part B
G_C = DATA + LAYERS + MODELS                                               # part C
G_D = DATA + "Xtr, Ytr = build_dataset(words[:200], 8)\n" + LAYERS + EMB + SEQ   # part D
G_F = DATA + "Xtr, Ytr = build_dataset(words[:200], 8)\n" + LAYERS_FIXED + EMB + SEQ + FC  # part F

FLAT_MODEL = '''model = Sequential([
  Embedding(vocab_size, n_embd),
  Flatten(),
  Linear(n_embd * block_size, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
  Linear(n_hidden, vocab_size),
])'''
TREE_MODEL = '''model = Sequential([
  Embedding(vocab_size, n_embd),
  FlattenConsecutive(2), Linear(n_embd * 2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
  FlattenConsecutive(2), Linear(n_hidden*2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
  FlattenConsecutive(2), Linear(n_hidden*2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
  Linear(n_hidden, vocab_size),
])
# parameter init
with torch.no_grad():
  model.layers[-1].weight *= 0.1  # last layer make less confident'''
NPARAMS = 'sum(p.nelement() for p in model.parameters())'

# ---------- Part A: the loss plot ----------
A1_ANS = 'lossm = torch.tensor(lossi).view(-1, 1000).mean(1)'
A1_MARK = '# your code: lossm, the mean of each run of 1000 losses'
V.step(kind='mac', id='a1', part='A', at='0:08:22', title='Average the losses in runs of 1000',
  say='The raw loss plot is too noisy. Turn <code>lossi</code> into a tensor, view it as rows of 1000, and take the mean of each row. Call it <code>lossm</code>.',
  given='''import torch
torch.manual_seed(42)
lossi = torch.rand(5000).tolist()  # stands in for 5000 training losses''',
  box=A1_MARK + '\n',
  blanks=[(A1_MARK, A1_ANS)],
  hint='<code>.view</code> takes -1 for the one size that PyTorch can work out. Then take the mean along dimension 1.',
  holes='lossm = torch.tensor(____).view(____, 1000).mean(____)',
  checks='''
_chk('lossm holds 5 numbers, one for each run of 1000', lambda: tuple(lossm.shape) == (5,))
_a1 = torch.rand(5000, generator=torch.Generator().manual_seed(42)).view(-1, 1000).mean(1)  # the given losses again: the code may reuse the name lossi
_chk('each number is the mean of its 1000 losses', lambda: all(_close(lossm[i].item(), _a1[i].item(), 1e-5) for i in range(5)))
''')

# ---------- Part B: Embedding, Flatten and Sequential ----------
B1_CODE = EMB.strip('\n')
B1_A1 = '    self.weight = torch.randn((num_embeddings, embedding_dim))'
B1_A2 = '''    self.out = self.weight[IX]
    return self.out'''
B1_M1 = '    # your code: a random weight table\n    pass'
B1_M2 = '    # your code: look up the rows for IX, keep them in self.out, return them\n    pass'
V.step(kind='mac', id='b1', part='B', at='0:10:40', title='Embedding: a lookup table as a layer',
  say='The table <code>C</code> becomes a layer. Make <code>self.weight</code> a random table with one row per character. Then index it with <code>IX</code>, keep the result in <code>self.out</code> and return it.',
  given='import torch\nimport torch.nn.functional as F',
  box=cut(cut(B1_CODE, B1_A1, B1_M1), B1_A2, B1_M2),
  blanks=[(B1_M1, B1_A1), (B1_M2, B1_A2)],
  hint='This is <code>C = torch.randn(...)</code> and <code>emb = C[Xb]</code> from before, now inside the class.',
  holes='''    self.weight = torch.randn((____, ____))
    self.out = self.weight[____]
    return ____''',
  checks='''
torch.manual_seed(1)
_e = Embedding(27, 10)
_IX = torch.tensor([[1, 2, 3], [0, 5, 26]])
_chk('the weight table is 27 x 10 with random values', lambda: tuple(_e.weight.shape) == (27, 10) and _e.weight.std().item() > 0.1)
_chk('a 2 x 3 batch of indices gives 2 x 3 x 10, the same as F.embedding', lambda: torch.equal(_e(_IX), F.embedding(_IX, _e.weight)))
_chk('the result is kept in .out', lambda: _e(_IX) is _e.out)
''')

B2_ANS = '''    self.out = x.view(x.shape[0], -1)
    return self.out'''
B2_MARK = '    # your code: stretch each example into one row, keep it in self.out, return it\n    pass'
V.step(kind='mac', id='b2', part='B', at='0:10:40', title='Flatten: one row per example',
  say='The <code>view</code> becomes a layer too. Keep the first dimension and stretch the rest into one row. Keep the result in <code>self.out</code> and return it.',
  given='import torch',
  box=cut(FLAT.strip('\n'), B2_ANS, B2_MARK),
  blanks=[(B2_MARK, B2_ANS)],
  hint='Keep <code>x.shape[0]</code> rows. Let PyTorch work out the row length.',
  holes='''    self.out = x.view(____, ____)
    return self.out''',
  checks='''
_x = torch.arange(4 * 3 * 10.).view(4, 3, 10)
_f = Flatten()
_o = _f(_x)
_chk('a 4 x 3 x 10 input becomes 4 x 30 (and general shapes work)', lambda: tuple(_o.shape) == (4, 30) and tuple(Flatten()(torch.randn(2, 5, 4)).shape) == (2, 20))
_chk('row 1 holds the 3 vectors of example 1 one after the other', lambda: torch.equal(_o[1], torch.cat([_x[1, 0], _x[1, 1], _x[1, 2]])))
_chk('the result is kept in .out', lambda: _o is _f.out)
''')

B3_ANS = '''    for layer in self.layers:
      x = layer(x)
    self.out = x
    return self.out'''
B3_MARK = '    # your code: pass x through every layer in order, keep the result in self.out, return it\n    pass'
B3_CODE = SEQ.strip('\n')
V.step(kind='mac', id='b3', part='B', at='0:13:23', title='Sequential: call the layers in order',
  say='Write the call of the container. Pass <code>x</code> through each layer in order. Keep the last result in <code>self.out</code> and return it.',
  given=G_B,
  box=cut(B3_CODE, B3_ANS, B3_MARK),
  blanks=[(B3_MARK, B3_ANS)],
  hint='This is the <code>for layer in layers</code> loop of the old forward pass, moved into the class.',
  holes='''    for layer in ____:
      x = ____(x)
    self.out = ____
    return self.out''',
  checks='''
torch.manual_seed(1)
_l1, _t, _l2 = Linear(30, 20), Tanh(), Linear(20, 27)
_s = Sequential([_l1, _t, _l2])
_x = torch.randn(4, 30)
_chk('the output is 4 x 27', lambda: tuple(_s(_x).shape) == (4, 27))
_chk('the output is the same as calling the 3 layers by hand', lambda: torch.allclose(_s(_x), _l2(_t(_l1(_x)))))
_chk('the result is kept in .out', lambda: _s(_x) is _s.out)
''')

B4_ANS = '    return [p for layer in self.layers for p in layer.parameters()]'
B4_MARK = '    # your code: return the parameters of all layers in one list\n    pass'
V.step(kind='mac', id='b4', part='B', at='0:13:43', title='Sequential: all the parameters in one list',
  say='Return the parameters of every layer, stretched out into one flat list.',
  given=G_B,
  box=cut(B3_CODE, B4_ANS, B4_MARK),
  blanks=[(B4_MARK, B4_ANS)],
  hint='Use a list comprehension with two <code>for</code> parts: first over the layers, then over the parameters of each layer.',
  holes='    return [p for layer in ____ for p in ____.parameters()]',
  checks='''
torch.manual_seed(1)
_l1, _l2 = Linear(30, 20), Linear(20, 27)
_s = Sequential([_l1, Tanh(), _l2])
_chk('the list holds 4 tensors: 2 for each Linear', lambda: len(_s.parameters()) == 4)
_chk('they are the real tensors of the layers, in order', lambda: all(a is b for a, b in zip(_s.parameters(), _l1.parameters() + _l2.parameters())))
''')

B5_ANS = '''  Embedding(vocab_size, n_embd),
  Flatten(),
  Linear(n_embd * block_size, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
  Linear(n_hidden, vocab_size),'''
B5_MARK = '  # your code: the six layers'
V.step(kind='mac', id='b5', part='B', at='0:13:43', title='The whole net as one Sequential model',
  say='Build <code>model</code>: an Embedding, a Flatten, then Linear, BatchNorm1d and Tanh, and a last Linear to 27 logits. The first Linear has no bias.',
  given=G_B + MODELS + '''
block_size = 3
torch.manual_seed(42)  # seed rng for reproducibility
n_embd = 10  # the dimensionality of the character embedding vectors
n_hidden = 200  # the number of neurons in the hidden layer of the MLP''',
  box=cut(FLAT_MODEL, B5_ANS, B5_MARK),
  blanks=[(B5_MARK, B5_ANS)],
  hint='The old list of layers stays the same. Add the two new layers at the front. The first Linear takes the flat row of 3 embeddings.',
  holes='''  Embedding(____, ____),
  Flatten(),
  Linear(____ * ____, n_hidden, bias=False), BatchNorm1d(____), Tanh(),
  Linear(____, ____),''',
  checks='''
_chk('the model has 12097 parameters', lambda: ''' + NPARAMS + ''' == 12097)
_chk('the model has all 6 layers in order (including Tanh)', lambda: [type(l) for l in model.layers] == [Embedding, Flatten, Linear, BatchNorm1d, Tanh, Linear])
_chk('a batch of 32 contexts gives 32 x 27 logits', lambda: tuple(model(Xtr[:32]).shape) == (32, 27))
''')

B6_CODE = '''# minibatch construct
ix = torch.randint(0, Xtr.shape[0], (batch_size,))
Xb, Yb = Xtr[ix], Ytr[ix]  # batch X,Y

# forward pass
logits = model(Xb)
loss = F.cross_entropy(logits, Yb)  # loss function'''
B6_ANS = '''logits = model(Xb)
loss = F.cross_entropy(logits, Yb)  # loss function'''
B6_MARK = '# your code: logits and loss'
V.step(kind='mac', id='b6', part='B', at='0:14:28', title='The forward pass is now one call',
  say='Write the new forward pass. Get <code>logits</code> from the model in one call. Then compute <code>loss</code> with cross-entropy.',
  given=G_B + MODELS + '''
block_size = 3
torch.manual_seed(42)  # seed rng for reproducibility
n_embd = 10  # the dimensionality of the character embedding vectors
n_hidden = 200  # the number of neurons in the hidden layer of the MLP
''' + FLAT_MODEL + '''
batch_size = 32''',
  box=cut(B6_CODE, B6_ANS, B6_MARK),
  blanks=[(B6_MARK, B6_ANS)],
  hint='The model is callable, like a layer. <code>F.cross_entropy</code> takes the logits and the targets.',
  holes='''logits = ____(Xb)
loss = F.cross_entropy(____, ____)''',
  checks='''
def _ref():
    x = model.layers[0].weight[Xb].view(32, -1)
    for layer in model.layers[2:]:
        x = layer(x)
    return F.cross_entropy(x, Yb).item()
_chk('logits are 32 x 27', lambda: tuple(logits.shape) == (32, 27))
_chk('loss is the same as the old forward pass, layer by layer', lambda: _close(loss.item(), _ref(), 1e-5))
''')

B7_CODE = '''# put layers into eval mode (needed for batchnorm especially)
for layer in model.layers:
  layer.training = False'''
B7_ANS = '''for layer in model.layers:
  layer.training = False'''
B7_MARK = '# your code: put every layer of the model in eval mode'
V.step(kind='mac', id='b7', part='B', at='0:15:50', title='Fix the bug: eval mode before sampling',
  say='Sampling gave garbage: BatchNorm1d was still in training mode, with a batch of one. Set <code>training</code> to False on every layer of the model.',
  given=G_B + MODELS + '''
block_size = 3
torch.manual_seed(42)  # seed rng for reproducibility
n_embd = 10
n_hidden = 200
''' + FLAT_MODEL,
  box=cut(B7_CODE, B7_ANS, B7_MARK),
  blanks=[(B7_MARK, B7_ANS)],
  hint='The layers are in <code>model.layers</code>. Layers that do not use the flag do not mind it.',
  holes='''for layer in ____:
  layer.____ = False''',
  checks='''
_chk('the BatchNorm1d layer is in eval mode', lambda: model.layers[3].training is False)
_chk('one context of 3 dots gives 27 logits with no nan', lambda: not torch.isnan(model(torch.tensor([[0, 0, 0]]))).any().item())
''')

# ---------- Part C: block_size 8 ----------
C1_CODE = '''block_size = 8
Xtr, Ytr = build_dataset(words[:200], block_size)
torch.manual_seed(42)  # seed rng for reproducibility
n_embd = 10
n_hidden = 200
model = Sequential([
  Embedding(vocab_size, n_embd),
  Flatten(),
  Linear(n_embd * block_size, n_hidden, bias=False),
  BatchNorm1d(n_hidden), Tanh(),
  Linear(n_hidden, vocab_size),
])'''
C1_A1 = 'block_size = 8'
C1_A2 = '  Linear(n_embd * block_size, n_hidden, bias=False),'
C1_M1 = '# your code: the context length'
C1_M2 = '  # your code: the first Linear, for the longer context'
V.step(kind='mac', id='c1', part='C', at='0:19:56', title='Take 8 characters of context',
  say='Make the context 8 characters long. Then write the first Linear so that it takes all 8 embeddings in one row.',
  given=G_C,
  box=cut(cut(C1_CODE, C1_A1, C1_M1), C1_A2, C1_M2),
  blanks=[(C1_M1, C1_A1), (C1_M2, C1_A2)],
  hint='Each character gives <code>n_embd</code> numbers. The first Linear still has no bias.',
  holes='''block_size = ____
  Linear(____ * ____, n_hidden, bias=False),''',
  checks='''
_chk('each example holds 8 characters', lambda: Xtr.shape[1] == 8)
_chk('the model has 22097 parameters', lambda: ''' + NPARAMS + ''' == 22097)
_chk('a batch of 32 gives 32 x 27 logits', lambda: tuple(model(Xtr[:32]).shape) == (32, 27))
''')

# ---------- Part D: the hierarchical model ----------
D1_ANS = 'explicit = torch.cat([e[:, ::2, :], e[:, 1::2, :]], dim=2)'
D1_MARK = '# your code: explicit, the even and the odd characters side by side'
V.step(kind='mac', id='d1', part='D', at='0:29:13', title='Pair up neighbours with even and odd slices',
  say='<code>e</code> holds 4 examples of 8 embeddings. Take the even positions and the odd positions, and join them on the last dimension. Call it <code>explicit</code>.',
  given='''import torch
torch.manual_seed(42)
e = torch.randn(4, 8, 10)  # goal: want this to be (4, 4, 20) where consecutive 10-d vectors get concatenated''',
  box=D1_MARK + '\n',
  blanks=[(D1_MARK, D1_ANS)],
  hint='A slice with a step of 2 starts at 0 for the even ones and at 1 for the odd ones. <code>torch.cat</code> joins a list of tensors.',
  holes='explicit = torch.cat([e[:, ____, :], e[:, ____, :]], dim=____)',
  checks='''
_chk('explicit is 4 x 4 x 20', lambda: tuple(explicit.shape) == (4, 4, 20))
_chk('it equals e.view(4, 4, 20)', lambda: torch.equal(explicit, e.view(4, 4, 20)))
''')

D2_CODE = '''class FlattenConsecutive:

  def __init__(self, n):
    self.n = n

  def __call__(self, x):
    B, T, C = x.shape
    x = x.view(B, T//self.n, C*self.n)
    self.out = x
    return self.out

  def parameters(self):
    return []'''
D2_ANS = '''    B, T, C = x.shape
    x = x.view(B, T//self.n, C*self.n)'''
D2_MARK = '    # your code: fuse each n neighbours into one vector'
V.step(kind='mac', id='d2', part='D', at='0:32:21', title='FlattenConsecutive: fuse n neighbours',
  say='Read <code>B</code>, <code>T</code> and <code>C</code> from the shape of <code>x</code>. Then view it so that each group of <code>n</code> neighbours becomes one longer vector.',
  given='import torch',
  box=cut(D2_CODE, D2_ANS, D2_MARK),
  blanks=[(D2_MARK, D2_ANS)],
  hint='The batch size stays. There are n times fewer positions, and each vector is n times longer.',
  holes='''    B, T, C = ____
    x = x.view(____, T//____, C*____)''',
  checks='''
torch.manual_seed(42)
_e = torch.randn(4, 8, 10)
_chk('n=2 turns 4 x 8 x 10 into 4 x 4 x 20', lambda: tuple(FlattenConsecutive(2)(_e).shape) == (4, 4, 20))
_chk('n=2 gives the same numbers as the even/odd torch.cat', lambda: torch.equal(FlattenConsecutive(2)(_e), torch.cat([_e[:, ::2, :], _e[:, 1::2, :]], dim=2)))
_chk('n=4 turns 4 x 8 x 10 into 4 x 2 x 40 (uses self.n)', lambda: tuple(FlattenConsecutive(4)(_e).shape) == (4, 2, 40) and torch.equal(FlattenConsecutive(4)(_e), _e.view(4, 2, 40)))
''')

D3_ANS = '''    if x.shape[1] == 1:
      x = x.squeeze(1)'''
D3_MARK = '    # your code: drop dimension 1 when it has size 1'
V.step(kind='mac', id='d3', part='D', at='0:33:25', title='Squeeze out a dimension of size 1',
  say='At the top of the tree only one position is left. When dimension 1 has size 1, squeeze it out, so the last Linear gets a plain 2-D input.',
  given='import torch',
  box=cut(FC.strip('\n'), D3_ANS, D3_MARK),
  blanks=[(D3_MARK, D3_ANS)],
  hint='Check <code>x.shape[1]</code>. <code>squeeze</code> takes the dimension to remove.',
  holes='''    if x.shape[____] == 1:
      x = x.squeeze(____)''',
  checks='''
torch.manual_seed(42)
_e = torch.randn(4, 8, 10)
_chk('n=8 turns 4 x 8 x 10 into 4 x 80', lambda: tuple(FlattenConsecutive(8)(_e).shape) == (4, 80))
_chk('n=2 on a 4 x 2 x 68 input gives 4 x 136', lambda: tuple(FlattenConsecutive(2)(torch.randn(4, 2, 68)).shape) == (4, 136))
_chk('B=1 stays 2-D: 1 x 2 x 68 gives 1 x 136 (must squeeze dim 1 only)', lambda: tuple(FlattenConsecutive(2)(torch.randn(1, 2, 68)).shape) == (1, 136))
''')

D4_ANS = '''  FlattenConsecutive(2), Linear(n_embd * 2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
  FlattenConsecutive(2), Linear(n_hidden*2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
  FlattenConsecutive(2), Linear(n_hidden*2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),'''
D4_MARK = '  # your code: three levels that each fuse 2 neighbours'
V.step(kind='mac', id='d4', part='D', at='0:35:33', title='The tree: three levels of 2',
  say='Write the three levels of the tree. Each level is FlattenConsecutive(2), a Linear with no bias, BatchNorm1d and Tanh. Level 1 fuses two embeddings, and the others fuse two hidden vectors.',
  given=G_D + FC + '''
block_size = 8
torch.manual_seed(42)  # seed rng for reproducibility
n_embd = 10
n_hidden = 68  # about the same 22K parameters as the flat model''',
  box=cut(TREE_MODEL, D4_ANS, D4_MARK),
  blanks=[(D4_MARK, D4_ANS)],
  hint='After a FlattenConsecutive(2), the vectors are twice as long. So each Linear takes twice the size that comes in.',
  holes='''  FlattenConsecutive(____), Linear(n_embd * ____, n_hidden, bias=False), BatchNorm1d(____), Tanh(),
  FlattenConsecutive(2), Linear(____*2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
  FlattenConsecutive(2), Linear(____*2, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),''',
  checks='''
_chk('the model has 22397 parameters', lambda: ''' + NPARAMS + ''' == 22397)
_chk('all 3 levels have FlattenConsecutive, Linear, BatchNorm1d and Tanh (14 layers)', lambda: [type(l) for l in model.layers] == [Embedding] + [FlattenConsecutive, Linear, BatchNorm1d, Tanh] * 3 + [Linear])
_chk('a batch of 4 gives 4 x 27 logits', lambda: tuple(model(Xtr[:4]).shape) == (4, 27))
_chk('after the second fuse, the shape is 4 x 2 x 136', lambda: (model(Xtr[:4]), tuple(model.layers[5].out.shape) == (4, 2, 136))[1])
''')

# ---------- Part E: the BatchNorm1d fix ----------
E1_MARK = '      # your code: dim, the dimensions to reduce over (0 for 2-D input, 0 and 1 for 3-D input)'
E1_ANS = '''      if x.ndim == 2:
        dim = 0
      elif x.ndim == 3:
        dim = (0, 1)'''
V.step(kind='mac', id='e1', part='E', at='0:42:58', title='BatchNorm1d: treat dims 0 and 1 as batch',
  say='With 3-D input, BatchNorm1d kept separate statistics for each position. Set <code>dim</code> to 0 for 2-D input and to (0, 1) for 3-D input.',
  given='import torch',
  box=cut((BN_HEAD + BN_NEW_STATS + BN_TAIL).strip('\n'), E1_ANS, E1_MARK),
  blanks=[(E1_MARK, E1_ANS)],
  hint='<code>x.ndim</code> is the number of dimensions. <code>mean</code> and <code>var</code> take a tuple of dimensions.',
  holes='''      if x.ndim == 2:
        dim = ____
      elif x.ndim == 3:
        dim = (____, ____)''',
  checks='''
torch.manual_seed(42)
_bn = BatchNorm1d(68)
_x = torch.randn(32, 4, 68) * 3 + 1
_y = _bn(_x)
_chk('after a 32 x 4 x 68 input, running_mean is 1 x 1 x 68', lambda: tuple(_bn.running_mean.shape) == (1, 1, 68))
_chk('each of the 68 channels comes out with mean 0 over all 128 vectors', lambda: _y.mean((0, 1)).abs().max().item() < 1e-5)
_chk('the running mean moved 0.1 of the way to the true channel means', lambda: torch.allclose(_bn.running_mean.view(68), 0.1 * _x.mean((0, 1)), atol=1e-6))
_chk('2-D input still works: 32 x 68 gives a 1 x 68 running_mean', lambda: tuple((lambda b: (b(torch.randn(32, 68)), b)[1])(BatchNorm1d(68)).running_mean.shape) == (1, 68))
_chk('2-D input is normalized per channel: each of the 68 columns has mean 0', lambda: BatchNorm1d(68)(torch.randn(32, 68) * 3 + torch.arange(68.)).mean(0).abs().max().item() < 1e-4)
''')

# ---------- Part F: scale up, and the convolution preview ----------
F1_CODE = '''torch.manual_seed(42)  # seed rng for reproducibility
n_embd = 24
n_hidden = 128
''' + TREE_MODEL
F1_ANS = '''n_embd = 24
n_hidden = 128'''
F1_MARK = '# your code: the bigger sizes, 24 and 128'
V.step(kind='mac', id='f1', part='F', at='0:46:07', title='Scale up: bigger embeddings, more hidden units',
  say='Keep the same tree. Make each embedding 24 numbers long and give each level 128 hidden units.',
  given=G_F + 'block_size = 8',
  box=cut(F1_CODE, F1_ANS, F1_MARK),
  blanks=[(F1_MARK, F1_ANS)],
  hint='Only two numbers change. The model code below reads them.',
  holes='''n_embd = ____
n_hidden = ____''',
  checks='''
_chk('the model has 76579 parameters', lambda: ''' + NPARAMS + ''' == 76579)
_chk('a batch of 4 gives 4 x 27 logits, and the top level is 4 x 128', lambda: tuple(model(Xtr[:4]).shape) == (4, 27) and tuple(model.layers[-2].out.shape) == (4, 128))
''')

F2_CODE = '''# forward all 8 with a Python loop; a convolution moves this loop into the kernel
logits = torch.zeros(8, 27)
for i in range(8):
  logits[i] = model(Xtr[[7+i]])'''
F2_ANS = '''logits = torch.zeros(8, 27)
for i in range(8):
  logits[i] = model(Xtr[[7+i]])'''
F2_MARK = '# your code: logits, an 8 x 27 tensor filled one row at a time'
V.step(kind='mac', id='f2', part='F', at='0:48:47', title='One name, 8 examples, forwarded in a loop',
  say='Rows 7 to 14 of <code>Xtr</code> are the 8 examples of one name. Forward them one at a time in a loop and fill an 8 x 27 <code>logits</code> tensor.',
  given=G_F + '''block_size = 8
''' + F1_CODE + '''
for layer in model.layers:
  layer.training = False  # the video uses the trained model; this one is not trained''',
  box=cut(F2_CODE, F2_ANS, F2_MARK),
  blanks=[(F2_MARK, F2_ANS)],
  hint='Start from zeros. <code>Xtr[[7]]</code> keeps a batch dimension of 1, so the model takes it.',
  holes='''logits = torch.zeros(____, ____)
for i in range(8):
  logits[i] = model(Xtr[[____]])''',
  checks='''
_chk('logits is 8 x 27', lambda: tuple(logits.shape) == (8, 27))
_chk('the rows match one batched call on rows 7 to 14', lambda: torch.allclose(logits, model(Xtr[7:15]), atol=1e-5))
''')

# ---------- Part G: inspect the (1, 4, 68) BatchNorm bug & nn.BatchNorm1d layout ----------
G1_ANS = '''bn_old(x)
bug_shape = tuple(bn_old.running_mean.shape)
y_torch = nn_bn(x.transpose(1, 2)).transpose(1, 2)'''
G1_MARK = '# your code: run bn_old(x), record bug_shape, and run nn_bn with (N, C, L) transpose'
V.step(kind='mac', id='g1', part='G', at='0:39:15', optional=True, title='Observe the (1, 4, 68) bug and PyTorch (N, C, L) layout',
  say='Before the Part E fix, feeding <code>(32, 4, 68)</code> into <code>bn_old</code> broadcasts <code>running_mean</code> to <code>(1, 4, 68)</code> instead of 68 channel means. Run <code>bn_old(x)</code> and record <code>bug_shape</code>. Then call PyTorch\'s <code>nn_bn</code> (which expects <code>(N, C, L)</code>, not <code>(N, L, C)</code>) and transpose back to <code>y_torch</code>.',
  given='import torch\nimport torch.nn as nn\n' + BN_HEAD + BN_OLD_STATS + BN_TAIL + '''
torch.manual_seed(42)
x = torch.randn(32, 4, 68) * 3 + 1
bn_old = BatchNorm1d(68)
nn_bn = nn.BatchNorm1d(68)''',
  box=G1_MARK + '\n',
  blanks=[(G1_MARK, G1_ANS)],
  hint='Swap dims 1 and 2 with <code>.transpose(1, 2)</code> before calling <code>nn_bn</code>, and swap them back on the output.',
  holes='''bn_old(____)
bug_shape = tuple(bn_old.____.shape)
y_torch = nn_bn(x.transpose(____, ____)).transpose(1, 2)''',
  checks='''
_chk('old BatchNorm1d silently grows running_mean to (1, 4, 68)', lambda: bug_shape == (1, 4, 68) and tuple(bn_old.running_mean.shape) == (1, 4, 68))
_chk('y_torch keeps shape (32, 4, 68)', lambda: tuple(y_torch.shape) == (32, 4, 68))
_chk('nn.BatchNorm1d normalized each of the 68 channels across N and L', lambda: y_torch.mean((0, 1)).abs().max().item() < 1e-5 and (y_torch.std((0, 1), unbiased=False) - 1).abs().max().item() < 1e-3)
''')
