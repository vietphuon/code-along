"""Video 4, makemore part 3: activations, gradients and BatchNorm. 23 code-along steps.

Steps follow build-along 04-makemore-batchnorm step01 to step07.
Times come from the # [h:mm:ss] comments in those files and from the chapter transcripts.
Reference code is Andrej Karpathy's (MIT). The step ids are keys in the owner's saved code: do not rename them.
"""
from ca_lib import Video, cut

V = Video(n=4, vid='P6sfmUTpUmc', title='makemore 3: activations and BatchNorm', folder='04-makemore-batchnorm')
V.part('A', 'The starter MLP', 'step01_starter.py', '0:01:23')
V.part('B', 'Fix the initial loss', 'step02_fix_initial_loss.py', '0:04:19')
V.part('C', 'Fix the saturated tanh', 'step03_fix_saturated_tanh.py', '0:13:00')
V.part('D', 'Kaiming init', 'step04_kaiming_init.py', '0:27:53')
V.part('E', 'Batch normalization by hand', 'step05_batchnorm.py', '0:40:41')
V.part('F', 'PyTorch-style layers', 'step06_pytorchify_diagnostics.py', '1:18:36')
V.part('G', 'Bring back BatchNorm', 'step07_bring_back_batchnorm.py', '1:46:05')
V.part('H', 'Deep-net diagnostics and bias cancellation', 'step06_pytorchify_diagnostics.py', '1:30:05')

# ---------- Given code, cut down from build-along 04-makemore-batchnorm ----------
DATA = '''import random
import torch
import torch.nn.functional as F

words = open('data/names.txt', 'r').read().splitlines()
chars = sorted(list(set(''.join(words))))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi['.'] = 0
itos = {i: s for s, i in stoi.items()}
vocab_size = len(itos)
block_size = 3

def build_dataset(words):
  X, Y = [], []
  for w in words:
    context = [0] * block_size
    for ch in w + '.':
      ix = stoi[ch]
      X.append(context)
      Y.append(ix)
      context = context[1:] + [ix]  # crop and append
  return torch.tensor(X), torch.tensor(Y)

random.seed(42)
random.shuffle(words)
n1 = int(0.8 * len(words))
Xtr, Ytr = build_dataset(words[:n1])  # only the train split, to keep the run short

n_embd = 10  # the dimensionality of the character embedding vectors
n_hidden = 200  # the number of neurons in the hidden layer of the MLP
g = torch.Generator().manual_seed(2147483647)  # for reproducibility
'''
BATCH = '''ix = torch.randint(0, Xtr.shape[0], (32,), generator=g)
Xb, Yb = Xtr[ix], Ytr[ix]  # batch X,Y
'''
FWD = '''emb = C[Xb]  # embed the characters into vectors
embcat = emb.view(emb.shape[0], -1)  # concatenate the vectors
hpreact = embcat @ W1 + b1  # hidden layer pre-activation
h = torch.tanh(hpreact)  # hidden layer
logits = h @ W2 + b2  # output layer
loss = F.cross_entropy(logits, Yb)  # loss function'''

C_LINE = 'C = torch.randn((vocab_size, n_embd), generator=g)\n'
W1_RAW = 'W1 = torch.randn((n_embd * block_size, n_hidden), generator=g)\n'
B1_RAW = 'b1 = torch.randn(n_hidden, generator=g)\n'
W2_RAW = 'W2 = torch.randn((n_hidden, vocab_size), generator=g)\n'
B2_RAW = 'b2 = torch.randn(vocab_size, generator=g)\n'
W1_FIX = 'W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * 0.2\nb1 = torch.randn(n_hidden, generator=g) * 0.01\n'
W2_FIX = 'W2 = torch.randn((n_hidden, vocab_size), generator=g) * 0.01\nb2 = torch.randn(vocab_size, generator=g) * 0\n'
W1_KAI = 'W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * (5/3)/((n_embd * block_size)**0.5)\n'

# ---------- Part A: the starter MLP ----------
V.step(kind='mac', id='a1', part='A', at='0:02:05', title='The forward pass of the part 2 MLP',
  say='Write the forward pass from part 2, one line each: embed, concatenate, hidden pre-activation, tanh, logits and the loss.',
  given=DATA + C_LINE + W1_RAW + B1_RAW + W2_RAW + B2_RAW + BATCH,
  box='# your code: emb, embcat, hpreact, h, logits and loss\n',
  blanks=[('# your code: emb, embcat, hpreact, h, logits and loss', FWD)],
  hint='Index <code>C</code> with the batch. Flatten with <code>.view</code>. Then a matmul plus bias, tanh, a second matmul plus bias, and <code>F.cross_entropy</code>.',
  holes='''emb = C[____]
embcat = emb.view(emb.shape[0], ____)
hpreact = ____ @ W1 + b1
h = torch.____(hpreact)
logits = ____ @ W2 + b2
loss = F.cross_entropy(____, Yb)''',
  checks='''
_chk('the loss matches the MLP computed the reference way', lambda: _close(loss.item(), F.cross_entropy(torch.tanh(C[Xb].view(32, -1) @ W1 + b1) @ W2 + b2, Yb).item(), 1e-4))
_chk('the loss at init is far too high: about 27.9', lambda: _close(loss.item(), 27.8817, 1e-2))
''')

# ---------- Part B: fix the initial loss ----------
V.step(kind='mac', id='b1', part='B', at='0:05:20', title='The loss we expect at init',
  say='At init, every one of the 27 characters should be equally likely. Compute the loss of that uniform guess as <code>expected</code>.',
  given='import torch',
  box='# your code: expected\nprint(expected)\n',
  blanks=[('# your code: expected', 'expected = -torch.tensor(1 / 27.0).log()')],
  hint='The loss is the negative log of the probability given to the right character. Here that probability is 1/27.',
  holes='expected = -torch.tensor(____).____()',
  checks='''
_chk('expected is about 3.2958', lambda: _close(float(expected), 3.2958, 1e-3))
''')

B2_ANS = '''probs = torch.softmax(logits, dim=0)
loss = -probs[1].log()'''
V.step(kind='mac', id='b2', part='B', at='0:06:01', title='A toy example: extreme logits, high loss',
  say='Here are 4 large random logits. Turn them into <code>probs</code> with a softmax. The right answer is index 1: make <code>loss</code> the negative log of its probability.',
  given='import torch\nimport torch.nn.functional as F',
  box='logits = torch.randn(4, generator=torch.Generator().manual_seed(2147483647)) * 10\n# your code: probs and loss\nprint(logits, loss.item())\n',
  blanks=[('# your code: probs and loss', B2_ANS)],
  hint='There is one row of 4 numbers, so the softmax runs over dimension 0.',
  holes='''probs = torch.softmax(logits, dim=____)
loss = -probs[____].log()''',
  checks='''
_chk('probs add up to 1', lambda: _close(probs.sum().item(), 1.0, 1e-5))
_chk('loss matches the reference cross entropy', lambda: _close(loss.item(), -F.log_softmax(logits, 0)[1].item(), 1e-4))
''')

V.step(kind='mac', id='b3', part='B', at='0:09:28', title='Start the logits near zero',
  say='Make the output layer start small, so the logits start near zero. Scale <code>W2</code> by 0.01 and multiply <code>b2</code> by 0.',
  given=DATA + C_LINE + W1_RAW + B1_RAW,
  box='# your code: W2 and b2, scaled down\n' + BATCH + FWD + '\nprint(loss.item())\n',
  blanks=[('# your code: W2 and b2, scaled down', W2_FIX.rstrip('\n'))],
  hint='Keep the same <code>torch.randn</code> calls as before. Multiply each result by a number at the end of the line.',
  holes='''W2 = torch.randn((n_hidden, vocab_size), generator=g) * ____
b2 = torch.randn(vocab_size, generator=g) * ____''',
  checks='''
_chk('b2 starts at all zeros', lambda: b2.abs().max().item() == 0)
_chk('W2 starts small with std about 0.01 (not 0 or 1)', lambda: _close(W2.std().item(), 0.01, 0.002))
_chk('the logits start close to zero', lambda: logits.abs().max().item() < 1.0)
_chk('the loss at init is near 3.30, not 27', lambda: _close(loss.item(), 3.2958, 0.1))
''')

# ---------- Part C: fix the saturated tanh ----------
V.step(kind='mac', id='c1', part='C', at='0:24:33', title='Shrink W1 and b1 so tanh is not saturated',
  say='Make the hidden pre-activations start small. Scale <code>W1</code> by 0.2 and <code>b1</code> by 0.01.',
  given=DATA + C_LINE,
  box='# your code: W1 and b1, scaled down\n' + W2_FIX + BATCH + FWD + '\nprint((h.abs() > 0.99).float().mean().item())\n',
  blanks=[('# your code: W1 and b1, scaled down', W1_FIX.rstrip('\n'))],
  hint='This is the same trick as for <code>W2</code> and <code>b2</code>. The video settles on 0.2 for the weights.',
  holes='''W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * ____
b1 = torch.randn(n_hidden, generator=g) * ____''',
  checks='''
_chk('hpreact starts with std about 1.00', lambda: _close(hpreact.std().item(), 1.0018, 1e-3))
_chk('b1 starts small with std about 0.01', lambda: _close(b1.std().item(), 0.01, 0.003))
_chk('fewer than 5% of the tanh outputs are saturated', lambda: (h.abs() > 0.99).float().mean().item() < 0.05)
''')

# ---------- Part D: Kaiming init ----------
V.step(kind='mac', id='d1', part='D', at='0:30:59', title='Keep the std at 1 through a matmul',
  say='<code>x @ w</code> has a std near 3, not 1. Divide <code>w</code> by the square root of its fan-in, which is 10.',
  given='''import torch
gd = torch.Generator().manual_seed(2147483647)
x = torch.randn(1000, 10, generator=gd)
w = torch.randn(10, 200, generator=gd)''',
  box="# your code: scale w\ny = x @ w\nprint(x.std().item(), y.std().item())\n",
  blanks=[('# your code: scale w', 'w = w / 10**0.5')],
  hint='Each output adds up 10 products. Dividing the weights by the square root of 10 cancels the growth.',
  holes='w = w / ____**0.5',
  checks='''
_chk('y keeps a std of about 1, like x', lambda: _close(y.std().item(), x.std().item(), 0.05))
''')

V.step(kind='mac', id='d2', part='D', at='0:39:18', title='Kaiming init for W1: gain 5/3',
  say='Replace the magic 0.2. Scale <code>W1</code> by the tanh gain 5/3 over the square root of the fan-in. The fan-in is <code>n_embd * block_size</code>.',
  given=DATA + C_LINE,
  box='# your code: W1 with the Kaiming scale\n' + 'b1 = torch.randn(n_hidden, generator=g) * 0.01\n' + W2_FIX + BATCH + FWD + '\nprint(hpreact.std().item())\n',
  blanks=[('# your code: W1 with the Kaiming scale', W1_KAI.rstrip('\n'))],
  hint='The scale is gain / sqrt(fan_in). Use <code>**0.5</code> for the square root.',
  holes='W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * (____)/((____)**0.5)',
  checks='''
_chk('W1 has std about (5/3)/sqrt(30) = 0.304', lambda: _close(W1.std().item(), (5/3)/30**0.5, 0.01))
_chk('hpreact starts with std about 1.52', lambda: _close(hpreact.std().item(), 1.5237, 1e-3))
''')

# ---------- Part E: batch normalization by hand ----------
E_GIVEN = DATA + C_LINE + W1_KAI + W2_FIX + 'W1.requires_grad = True\n' + BATCH + '''emb = C[Xb]  # embed the characters into vectors
embcat = emb.view(emb.shape[0], -1)  # concatenate the vectors
hpreact = embcat @ W1  # hidden layer pre-activation (no b1: batchnorm makes it useless)
'''
E1_ANS = '''bnmeani = hpreact.mean(0, keepdim=True)
bnstdi = hpreact.std(0, keepdim=True)'''
V.step(kind='mac', id='e1', part='E', at='0:42:47', title='The mean and std of each neuron',
  say='Compute the mean and the std of each hidden neuron over the batch. Keep the result 1 x 200, so it broadcasts later.',
  given=E_GIVEN,
  box='# your code: bnmeani and bnstdi\n',
  blanks=[('# your code: bnmeani and bnstdi', E1_ANS)],
  hint='The batch runs along dimension 0. <code>keepdim=True</code> keeps the shape 1 x 200.',
  holes='''bnmeani = hpreact.____(0, keepdim=____)
bnstdi = hpreact.____(0, keepdim=____)''',
  checks='''
_chk('bnmeani has shape 1 x 200', lambda: tuple(bnmeani.shape) == (1, 200))
_chk('bnmeani is the mean of each column', lambda: torch.allclose(bnmeani[0], hpreact.sum(0) / 32, atol=1e-5))
_chk('bnstdi is the std of each column', lambda: tuple(bnstdi.shape) == (1, 200) and torch.allclose(bnstdi[0], torch.stack([c.std() for c in hpreact.T]), atol=1e-5))
''')

E2_ANS1 = '''bngain = torch.ones((1, n_hidden))
bnbias = torch.zeros((1, n_hidden))'''
E2_ANS2 = 'hpreact = bngain * (hpreact - bnmeani) / bnstdi + bnbias'
V.step(kind='mac', id='e2', part='E', at='0:46:19', title='Normalize, then scale and shift',
  say='Make the gain <code>bngain</code> (all ones) and the bias <code>bnbias</code> (all zeros), both 1 x n_hidden. Then normalize <code>hpreact</code> with the batch stats, times the gain, plus the bias.',
  given=E_GIVEN + E1_ANS,
  box='# your code: bngain and bnbias\n# your code: normalize hpreact, then scale and shift\n',
  blanks=[('# your code: bngain and bnbias', E2_ANS1), ('# your code: normalize hpreact, then scale and shift', E2_ANS2)],
  hint='Subtract the mean and divide by the std. That gives a unit Gaussian. The gain and bias start at 1 and 0, so they change nothing yet.',
  holes='''bngain = torch.____((1, n_hidden))
bnbias = torch.____((1, n_hidden))
hpreact = ____ * (hpreact - ____) / ____ + ____''',
  checks='''
_chk('bngain is 1 x 200 ones and bnbias is 1 x 200 zeros', lambda: tuple(bngain.shape) == (1, 200) and tuple(bnbias.shape) == (1, 200) and torch.equal(bngain, torch.ones((1, 200))) and torch.equal(bnbias, torch.zeros((1, 200))))
_chk('every neuron now has mean 0 over the batch', lambda: hpreact.mean(0).abs().max().item() < 1e-5)
_chk('every neuron now has std ~1 over the batch (unbiased or biased)', lambda: (hpreact.std(0, unbiased=False) - 1).abs().max().item() < 0.025)
def _bn_scale_check():
    _raw_norm = (embcat @ W1 - bnmeani) / bnstdi
    if not torch.allclose(hpreact, _raw_norm, atol=1e-4):
        return False
    _o1, _o0 = torch.ones, torch.zeros
    _ns = dict(_g0)
    torch.ones = lambda *a, **kw: _o1(*a, **kw) * 2.0
    torch.zeros = lambda *a, **kw: _o0(*a, **kw) + 0.5
    try:
        exec(_src, _ns)
    finally:
        torch.ones, torch.zeros = _o1, _o0
    return torch.allclose(_ns['hpreact'], _ns['bngain'] * _raw_norm + _ns['bnbias'], atol=1e-4)
_chk('hpreact has the right sign and applies bngain and bnbias', _bn_scale_check)
''')

E3_BOX = '''with torch.no_grad():
  # pass the training set through
  emb = C[Xtr]
  embcat = emb.view(emb.shape[0], -1)
  hpreact = embcat @ W1  # + b1
  # your code: bnmean and bnstd over the entire training set
  pass
'''
E3_ANS = '''  bnmean = hpreact.mean(0, keepdim=True)
  bnstd = hpreact.std(0, keepdim=True)'''
V.step(kind='mac', id='e3', part='E', at='0:54:55', title='Calibrate the batchnorm after training',
  say='At test time there is no batch. Pass the whole training set through and measure <code>bnmean</code> and <code>bnstd</code> of each neuron once.',
  given=DATA + C_LINE + W1_KAI + 'W1.requires_grad = True',
  box=E3_BOX,
  blanks=[('  # your code: bnmean and bnstd over the entire training set\n  pass', E3_ANS)],
  hint='The same two lines as for the batch stats, now on all the training rows.',
  holes='''  bnmean = hpreact.____(0, keepdim=True)
  bnstd = hpreact.____(0, keepdim=True)''',
  checks='''
_ref = (C[Xtr].view(-1, 30) @ W1).detach()
_chk('bnmean is the mean of each neuron over all training rows', lambda: tuple(bnmean.shape) == (1, 200) and torch.allclose(bnmean[0], _ref.mean(0), atol=1e-4))
_chk('bnstd is the std of each neuron over all training rows', lambda: tuple(bnstd.shape) == (1, 200) and torch.allclose(bnstd[0], _ref.std(0), atol=1e-4))
_chk('no graph was built for them', lambda: not bnmean.requires_grad and not bnstd.requires_grad)
''')

E4_ANS = '''with torch.no_grad():
  bnmean_running = 0.999 * bnmean_running + 0.001 * bnmeani
  bnstd_running = 0.999 * bnstd_running + 0.001 * bnstdi'''
V.step(kind='mac', id='e4', part='E', at='0:57:37', title='Running mean and std, on the side',
  say='Skip the calibration: update running estimates in each training step. Keep 0.999 of the old value and add 0.001 of the batch value. Build no graph.',
  given=E_GIVEN + E1_ANS + '''
bnmean_running = torch.zeros((1, n_hidden))
bnstd_running = torch.ones((1, n_hidden))''',
  box='# your code: update bnmean_running and bnstd_running\n',
  blanks=[('# your code: update bnmean_running and bnstd_running', E4_ANS)],
  hint='Wrap the two updates in <code>torch.no_grad()</code>. Each update is a weighted sum of the old value and the new batch value.',
  holes='''with torch.____():
  bnmean_running = 0.999 * ____ + 0.001 * ____
  bnstd_running = 0.999 * ____ + 0.001 * ____''',
  checks='''
_chk('bnmean_running moved 0.001 of the way to the batch mean', lambda: torch.allclose(bnmean_running, 0.001 * bnmeani.detach(), atol=1e-7))
_chk('bnstd_running moved 0.001 of the way to the batch std', lambda: torch.allclose(bnstd_running, 0.999 + 0.001 * bnstdi.detach(), atol=1e-7))
_chk('no graph was built for them', lambda: bnmean_running.abs().sum().item() > 0 and not bnmean_running.requires_grad and not bnstd_running.requires_grad)
''')

# ---------- Part F: PyTorch-style layers ----------
LINEAR = '''class Linear:

  def __init__(self, fan_in, fan_out, bias=True):
    self.weight = torch.randn((fan_in, fan_out), generator=g) / fan_in**0.5
    self.bias = torch.zeros(fan_out) if bias else None

  def __call__(self, x):
    self.out = x @ self.weight
    if self.bias is not None:
      self.out += self.bias
    return self.out

  def parameters(self):
    return [self.weight] + ([] if self.bias is None else [self.bias])
'''
BN = '''class BatchNorm1d:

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
      xmean = x.mean(0, keepdim=True)  # batch mean
      xvar = x.var(0, keepdim=True)  # batch variance
    else:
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
TANH = '''class Tanh:
  def __call__(self, x):
    self.out = torch.tanh(x)
    return self.out

  def parameters(self):
    return []
'''
F_HEAD = '''import torch
import torch.nn.functional as F
g = torch.Generator().manual_seed(2147483647)  # for reproducibility
'''
LAYERS6 = '''n_embd = 10  # the dimensionality of the character embedding vectors
n_hidden = 100  # the number of neurons in the hidden layer of the MLP
C = torch.randn((vocab_size, n_embd), generator=g)
layers = [
  Linear(n_embd * block_size, n_hidden), Tanh(),
  Linear(           n_hidden, n_hidden), Tanh(),
  Linear(           n_hidden, n_hidden), Tanh(),
  Linear(           n_hidden, n_hidden), Tanh(),
  Linear(           n_hidden, n_hidden), Tanh(),
  Linear(           n_hidden, vocab_size),
]
'''
INIT6 = '''with torch.no_grad():
  # last layer: make less confident
  layers[-1].weight *= 0.1
  # all other layers: apply gain
  for layer in layers[:-1]:
    if isinstance(layer, Linear):
      layer.weight *= 5/3
'''

F1_ANS = '''    self.weight = torch.randn((fan_in, fan_out), generator=g) / fan_in**0.5
    self.bias = torch.zeros(fan_out) if bias else None'''
F1_MARK = '    # your code: self.weight and self.bias\n    pass'
V.step(kind='mac', id='f1', part='F', at='1:20:02', title='Linear: the weight and the bias',
  say='In <code>__init__</code>, make a fan_in x fan_out weight from a Gaussian, divided by the square root of fan_in. Make the bias zeros, or <code>None</code> when <code>bias</code> is False.',
  given=F_HEAD,
  box=cut(LINEAR, F1_ANS, F1_MARK),
  blanks=[(F1_MARK, F1_ANS)],
  hint='Use the shared generator <code>g</code>. A one-line <code>... if bias else None</code> picks the bias.',
  holes='''    self.weight = torch.randn((____, ____), generator=g) / ____**0.5
    self.bias = torch.____(fan_out) if bias else ____''',
  checks='''
_chk('Linear(30, 200) has a 30 x 200 weight with std about 1/sqrt(30)', lambda: (lambda l: tuple(l.weight.shape) == (30, 200) and _close(l.weight.std().item(), 30**-0.5, 0.01))(Linear(30, 200)))
_chk('the bias is 200 zeros', lambda: (lambda l: tuple(l.bias.shape) == (200,) and l.bias.abs().sum().item() == 0)(Linear(30, 200)))
_chk('with bias=False the bias is None', lambda: Linear(30, 200, bias=False).bias is None)
''')

F2_ANS1 = '''    self.out = x @ self.weight
    if self.bias is not None:
      self.out += self.bias
    return self.out'''
F2_MARK1 = '    # your code: compute self.out and return it\n    pass'
F2_ANS2 = '    return [self.weight] + ([] if self.bias is None else [self.bias])'
F2_MARK2 = '    # your code: return the list of parameters\n    pass'
V.step(kind='mac', id='f2', part='F', at='1:20:18', title='Linear: the forward pass and parameters()',
  say='In <code>__call__</code>, compute x times the weight, plus the bias if there is one. Keep it in <code>self.out</code> and return it. <code>parameters()</code> returns the weight, and the bias if there is one.',
  given=F_HEAD,
  box=cut(cut(LINEAR, F2_ANS1, F2_MARK1), F2_ANS2, F2_MARK2),
  blanks=[(F2_MARK1, F2_ANS1), (F2_MARK2, F2_ANS2)],
  hint='Test <code>self.bias is not None</code>. For the list, add an empty list or a one-item list.',
  holes='''    self.out = x @ ____
    if self.bias is not ____:
      self.out += ____
    return ____
    return [self.weight] + ([] if self.bias is None else [____])''',
  checks='''
_x = torch.randn(32, 30)
_l = Linear(30, 200)
_l.bias = torch.randn(200)
_chk('Linear(30, 200)(x) is x @ weight + bias', lambda: torch.allclose(_l(_x), _x @ _l.weight + _l.bias, atol=1e-5))
_chk('the output is kept in .out', lambda: (lambda o: o is _l.out)(_l(_x)))
_chk('Linear(30, 200, bias=False)(x) works and equals x @ weight', lambda: (lambda l0: torch.allclose(l0(_x), _x @ l0.weight, atol=1e-5))(Linear(30, 200, bias=False)))
_chk('parameters() gives 2 tensors, or 1 when bias=False', lambda: len(_l.parameters()) == 2 and len(Linear(30, 200, bias=False).parameters()) == 1)
''')

BN_CHECK = '''
_x = torch.randn(32, 100) * 3 + 2
'''
F3_ANS = '''    if self.training:
      xmean = x.mean(0, keepdim=True)  # batch mean
      xvar = x.var(0, keepdim=True)  # batch variance
    else:
      xmean = self.running_mean
      xvar = self.running_var'''
F3_MARK = '    # your code: xmean and xvar, from the batch or from the buffers\n    pass'
V.step(kind='mac', id='f3', part='F', at='1:22:55', title='BatchNorm1d: batch stats or running stats',
  say='In training mode, take the mean and the variance of the batch. Follow the paper: keep the variance, not the std. In eval mode, use the running buffers.',
  given=F_HEAD,
  box=cut(BN, F3_ANS, F3_MARK),
  blanks=[(F3_MARK, F3_ANS)],
  hint='Test <code>self.training</code>. The batch stats run over dimension 0 with <code>keepdim=True</code>.',
  holes='''    if self.____:
      xmean = x.____(0, keepdim=True)
      xvar = x.____(0, keepdim=True)
    else:
      xmean = self.____
      xvar = self.____''',
  checks=BN_CHECK + '''
_chk('training mode: each output column has mean 0 and std ~1 (unbiased or biased)', lambda: (lambda o: o.mean(0).abs().max().item() < 1e-4 and (o.std(0, unbiased=False) - 1).abs().max().item() < 0.025)(BatchNorm1d(100)(_x)))
def _ev():
    bn = BatchNorm1d(100)
    bn.training = False
    bn.running_mean = torch.full((100,), 2.0)
    bn.running_var = torch.full((100,), 9.0)
    return torch.allclose(bn(_x), (_x - 2) / (9 + 1e-5)**0.5, atol=1e-5)
_chk('eval mode: it uses the running mean and variance', _ev)
''')

F4_ANS = '''    xhat = (x - xmean) / torch.sqrt(xvar + self.eps)  # normalize to unit variance
    self.out = self.gamma * xhat + self.beta'''
F4_MARK = '    # your code: xhat, then self.out\n    pass'
V.step(kind='mac', id='f4', part='F', at='1:23:34', title='BatchNorm1d: normalize, then gamma and beta',
  say='Normalize <code>x</code> to <code>xhat</code>: subtract the mean, divide by the square root of the variance plus eps. Then scale by gamma, shift by beta, and keep it in <code>self.out</code>.',
  given=F_HEAD,
  box=cut(BN, F4_ANS, F4_MARK),
  blanks=[(F4_MARK, F4_ANS)],
  hint='eps goes inside the square root, so a variance of zero cannot divide by zero.',
  holes='''    xhat = (x - ____) / torch.sqrt(____ + self.eps)
    self.out = ____ * xhat + ____''',
  checks=BN_CHECK + '''
def _bn():
    bn = BatchNorm1d(100)
    bn.gamma = torch.full((100,), 2.0)
    bn.beta = torch.full((100,), 0.5)
    return bn(_x)
_ref = 2.0 * (_x - _x.mean(0, keepdim=True)) / torch.sqrt(_x.var(0, keepdim=True) + 1e-5) + 0.5
_chk('with gamma 2 and beta 0.5 the output matches the formula', lambda: torch.allclose(_bn(), _ref, atol=1e-5))
_chk('each column has mean 0.5 and std 2', lambda: (lambda o: (o.mean(0) - 0.5).abs().max().item() < 1e-4 and (o.std(0) - 2).abs().max().item() < 1e-3)(_bn()))
def _eps_check():
    _z = torch.tensor([[1.0, 2.0], [1.0, 2.0 + 2e-3]])
    _o = BatchNorm1d(2)(_z)
    _r = (_z - _z.mean(0, keepdim=True)) / torch.sqrt(_z.var(0, keepdim=True) + 1e-5)
    return torch.isfinite(_o).all().item() and torch.allclose(_o, _r, atol=1e-4)
_chk('eps goes inside sqrt so zero and tiny variance stay finite and accurate', _eps_check)
''')

F5_ANS = '''      with torch.no_grad():
        self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * xmean
        self.running_var = (1 - self.momentum) * self.running_var + self.momentum * xvar'''
F5_MARK = '      # your code: update running_mean and running_var, with no graph\n      pass'
V.step(kind='mac', id='f5', part='F', at='1:24:05', title='BatchNorm1d: update the running buffers',
  say='In training mode, update <code>running_mean</code> and <code>running_var</code> with the momentum. Keep 1 - momentum of the old value. Do it without building a graph.',
  given=F_HEAD,
  box=cut(BN, F5_ANS, F5_MARK),
  blanks=[(F5_MARK, F5_ANS)],
  hint='This is the running update from part E, written with <code>self.momentum</code> in place of 0.001.',
  holes='''      with torch.____():
        self.running_mean = (1 - self.momentum) * ____ + self.momentum * ____
        self.running_var = (1 - self.momentum) * ____ + self.momentum * ____''',
  checks=BN_CHECK + '''
def _run():
    bn = BatchNorm1d(100)
    xg = _x.clone().requires_grad_()
    bn(xg)
    return bn
_chk('after one batch, running_mean is 0.1 of the batch mean', lambda: torch.allclose(_run().running_mean.view(-1), 0.1 * _x.mean(0), atol=1e-5))
_chk('after one batch, running_var is 0.9 + 0.1 of the batch variance', lambda: torch.allclose(_run().running_var.view(-1), 0.9 + 0.1 * _x.var(0), atol=1e-4))
_chk('no graph was built for the buffers', lambda: (lambda bn: bn.running_mean.abs().sum().item() > 0 and not bn.running_mean.requires_grad and not bn.running_var.requires_grad)(_run()))
def _mom_check():
    bn = BatchNorm1d(100, momentum=0.2)
    bn(_x)
    return torch.allclose(bn.running_mean.view(-1), 0.2 * _x.mean(0), atol=1e-5) and torch.allclose(bn.running_var.view(-1), 0.8 + 0.2 * _x.var(0), atol=1e-4)
_chk('update uses self.momentum (checked with momentum=0.2)', _mom_check)
''')

F6_ANS1 = '''    self.out = torch.tanh(x)
    return self.out'''
F6_MARK1 = '    # your code: self.out, then return it\n    pass'
F6_ANS2 = '    return []'
F6_MARK2 = '    # your code: the parameters\n    pass'
V.step(kind='mac', id='f6', part='F', at='1:24:48', title='Tanh as a layer',
  say='Write the Tanh layer. <code>__call__</code> keeps the tanh of x in <code>self.out</code> and returns it. It has no parameters.',
  given=F_HEAD,
  box=cut(cut(TANH, F6_ANS1, F6_MARK1), F6_ANS2, F6_MARK2),
  blanks=[(F6_MARK1, F6_ANS1), (F6_MARK2, F6_ANS2)],
  hint='The same shape as <code>Linear.__call__</code>, with <code>torch.tanh</code>. A layer with no parameters returns an empty list.',
  holes='''    self.out = torch.____(x)
    return ____
    return ____''',
  checks='''
_x = torch.randn(4, 5)
_t = Tanh()
_chk('Tanh()(x) is tanh of x', lambda: torch.allclose(_t(_x), torch.tanh(_x)))
_chk('the output is kept in .out', lambda: (lambda o: o is _t.out)(_t(_x)))
_chk('parameters() is an empty list', lambda: Tanh().parameters() == [])
''')

F_GIVEN = DATA.replace("n_embd = 10  # the dimensionality of the character embedding vectors\nn_hidden = 200  # the number of neurons in the hidden layer of the MLP\n", '') + '\n' + LINEAR + '\n' + BN + '\n' + TANH + '\n' + LAYERS6
F7_ANS = INIT6.split('\n', 1)[1].rstrip('\n')
F7_MARK = '  # your code: last layer less confident, gain 5/3 on the other Linear layers\n  pass'
V.step(kind='mac', id='f7', part='F', at='1:25:24', title='Init the 6-layer net: 0.1 and gain 5/3',
  say='Make the last layer less confident: multiply its weight by 0.1. Multiply the weight of every other Linear layer by the tanh gain 5/3.',
  given=F_GIVEN,
  box=cut(INIT6, F7_ANS, F7_MARK),
  blanks=[(F7_MARK, F7_ANS)],
  hint='<code>layers[-1]</code> is the last layer. Loop over <code>layers[:-1]</code> and use <code>isinstance</code> to skip the Tanh layers.',
  holes='''  layers[____].weight *= 0.1
  for layer in layers[____]:
    if isinstance(layer, ____):
      layer.weight *= ____''',
  checks='''
_chk('the last weight has std about 0.1/sqrt(100) = 0.01', lambda: _close(layers[-1].weight.std().item(), 0.01, 0.001))
_chk('the first weight has std about (5/3)/sqrt(30) = 0.304', lambda: _close(layers[0].weight.std().item(), (5/3)/30**0.5, 0.01))
_chk('a middle weight has std about (5/3)/sqrt(100) = 0.167', lambda: _close(layers[4].weight.std().item(), 1/6, 0.005))
''')

F8_BOX = '''emb = C[Xb]  # embed the characters into vectors
x = emb.view(emb.shape[0], -1)  # concatenate the vectors
# your code: pass x through every layer
loss = F.cross_entropy(x, Yb)  # loss function
print(loss.item())
'''
F8_ANS = '''for layer in layers:
  x = layer(x)'''
V.step(kind='mac', id='f8', part='F', at='1:26:10', title='The forward pass is a loop over layers',
  say='Run <code>x</code> through each layer in order. The output of one layer is the input of the next.',
  given=F_GIVEN + INIT6 + BATCH,
  box=F8_BOX,
  blanks=[('# your code: pass x through every layer', F8_ANS)],
  hint='Two lines: a <code>for</code> loop, and one call of the layer that replaces <code>x</code>.',
  holes='''for layer in ____:
  x = ____(x)''',
  checks='''
_chk('x ends as 32 x 27 logits', lambda: tuple(x.shape) == (32, 27))
_chk('x is the output of the last layer', lambda: x is layers[-1].out)
_chk('the loss at init is about 3.30', lambda: _close(loss.item(), 3.2958, 0.1))
''')

F9_ANS = '''with torch.no_grad():
  ud.append([((lr*p.grad).std() / p.data.std()).log10().item() for p in parameters])'''
V.step(kind='mac', id='f9', part='F', at='1:40:21', title='Track the update:data ratio',
  say='After the update, append one list to <code>ud</code>. For each parameter, take the std of the update over the std of the data, then log10.',
  given=F_GIVEN + INIT6 + BATCH + '''parameters = [C] + [p for layer in layers for p in layer.parameters()]
for p in parameters:
  p.requires_grad = True
emb = C[Xb]
x = emb.view(emb.shape[0], -1)
for layer in layers:
  x = layer(x)
loss = F.cross_entropy(x, Yb)
loss.backward()
lr = 0.1
for p in parameters:
  p.data += -lr * p.grad''',
  box='ud = []\n# your code: append the log10 update:data ratios\n',
  blanks=[('# your code: append the log10 update:data ratios', F9_ANS)],
  hint='The update is <code>lr * p.grad</code>. Use a list comprehension over <code>parameters</code>, and <code>.item()</code> for plain numbers.',
  holes='''with torch.no_grad():
  ud.append([((____*p.grad).std() / p.data.____()).log10().item() for p in ____])''',
  checks='''
_chk('ud has one list with a number for each parameter', lambda: len(ud) == 1 and len(ud[0]) == len(parameters))
_chk('the ratio for C matches the reference', lambda: _close(ud[0][0], torch.log10((lr * C.grad).std() / C.data.std()).item(), 1e-4))
_chk('the ratio for the first weight matches the reference', lambda: _close(ud[0][1], torch.log10((lr * layers[0].weight.grad).std() / layers[0].weight.data.std()).item(), 1e-4))
''')

# ---------- Part G: bring back BatchNorm ----------
G1_BOX = '''layers = [
  # your code: the first block
  Linear(           n_hidden, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
  Linear(           n_hidden, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
  Linear(           n_hidden, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
  Linear(           n_hidden, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),
  # your code: the last block
]

with torch.no_grad():
  # your code: last layer less confident, through the batchnorm
  pass
'''
G1_A1 = '  Linear(n_embd * block_size, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),'
G1_A2 = '  Linear(           n_hidden, vocab_size, bias=False), BatchNorm1d(vocab_size),'
G1_A3 = '  layers[-1].gamma *= 0.1'
V.step(kind='mac', id='g1', part='G', at='1:46:26', title='A BatchNorm1d after every Linear',
  say='Write the first and the last block of the net. Each Linear has no bias and a BatchNorm1d after it. Then make the output less confident through the last gamma.',
  given=F_GIVEN.replace(LAYERS6, '') + '''n_embd = 10  # the dimensionality of the character embedding vectors
n_hidden = 100  # the number of neurons in the hidden layer of the MLP
C = torch.randn((vocab_size, n_embd), generator=g)''',
  box=G1_BOX,
  blanks=[('  # your code: the first block', G1_A1), ('  # your code: the last block', G1_A2),
          ('  # your code: last layer less confident, through the batchnorm\n  pass', G1_A3)],
  hint='Copy the shape of the middle blocks. The first takes the 30 inputs. The last gives 27 logits and has no Tanh. The last layer is now a BatchNorm1d.',
  holes='''  Linear(____, n_hidden, bias=False), BatchNorm1d(____), Tanh(),
  Linear(           n_hidden, ____, bias=False), BatchNorm1d(____),
  layers[-1].____ *= 0.1''',
  checks=BATCH + '''
_chk('the net has 17 layers, and no Linear layer has a bias', lambda: len(layers) == 17 and all(l.bias is None for l in layers if isinstance(l, Linear)))
_chk('the last layer is a BatchNorm1d with gamma 0.1', lambda: isinstance(layers[-1], BatchNorm1d) and torch.allclose(layers[-1].gamma, torch.full((27,), 0.1)))
def _fw():
    x = C[Xb].view(32, -1)
    for layer in layers:
        x = layer(x)
    return tuple(x.shape)
_chk('a batch goes through to 32 x 27 logits', lambda: _fw() == (32, 27))
''')

# ---------- Part H: deep-net diagnostics & bias cancellation ----------
H1_BOX = '''for layer in layers:
  # your code: retain gradients on layer.out
  pass
loss.backward()
# your code: sat (fraction |t| > 0.97) and gstd (grad std) for each Tanh layer
'''
H1_M1 = '  # your code: retain gradients on layer.out\n  pass'
H1_A1 = '  layer.out.retain_grad()'
H1_M2 = '# your code: sat (fraction |t| > 0.97) and gstd (grad std) for each Tanh layer'
H1_A2 = '''sat = [(layer.out.abs() > 0.97).float().mean().item() for layer in layers if isinstance(layer, Tanh)]
gstd = [layer.out.grad.std().item() for layer in layers if isinstance(layer, Tanh)]'''
V.step(kind='mac', id='h1', part='H', at='1:30:05', optional=True, title='Diagnose deep Tanh layers with retain_grad()',
  say='PyTorch discards gradients of intermediate tensors unless you call <code>retain_grad()</code>. Retain gradients on every <code>layer.out</code>, backpropagate, then compute <code>sat</code> (fraction with <code>|out| &gt; 0.97</code>) and <code>gstd</code> (gradient std) for each <code>Tanh</code> layer.',
  given=F_GIVEN + INIT6 + BATCH + '''parameters = [C] + [p for layer in layers for p in layer.parameters()]
for p in parameters:
  p.requires_grad = True
emb = C[Xb]
x = emb.view(emb.shape[0], -1)
for layer in layers:
  x = layer(x)
loss = F.cross_entropy(x, Yb)''',
  box=H1_BOX,
  blanks=[(H1_M1, H1_A1), (H1_M2, H1_A2)],
  hint='Call <code>layer.out.retain_grad()</code> before <code>loss.backward()</code>. Filter layers with <code>isinstance(layer, Tanh)</code>.',
  holes='''  layer.out.____()
sat = [(layer.out.abs() > ____).float().mean().item() for layer in layers if isinstance(layer, ____)]
gstd = [layer.out.____.std().item() for layer in layers if isinstance(layer, Tanh)]''',
  checks='''
_tanhs = [l for l in layers if isinstance(l, Tanh)]
_chk('all 5 Tanh layers retained non-None gradients', lambda: len(_tanhs) == 5 and all(l.out.grad is not None for l in _tanhs))
_chk('sat holds the saturation fraction for all 5 Tanh layers', lambda: len(sat) == 5 and all(_close(a, (l.out.abs() > 0.97).float().mean().item(), 1e-6) for a, l in zip(sat, _tanhs)))
_chk('gstd holds the backward gradient std for all 5 Tanh layers', lambda: len(gstd) == 5 and all(_close(a, l.out.grad.std().item(), 1e-6) for a, l in zip(gstd, _tanhs)))
''')

H2_M = '# your code: forward through lin -> bn -> tanh -> head, backward, then b_grad_max and w_grad_max'
H2_ANS = '''x = C[Xb].view(32, -1)
for layer in net:
  x = layer(x)
loss = F.cross_entropy(x, Yb)
loss.backward()
b_grad_max = lin.bias.grad.abs().max().item()
w_grad_max = lin.weight.grad.abs().max().item()'''
V.step(kind='mac', id='h2', part='H', at='0:49:10', optional=True, title='Prove why bias=False before BatchNorm1d',
  say='When a <code>Linear</code> layer feeds straight into <code>BatchNorm1d</code>, subtracting the batch mean cancels the linear bias completely. Run forward and backward through <code>net</code> (where <code>lin</code> still has <code>bias=True</code>), then measure <code>b_grad_max</code> and <code>w_grad_max</code> to verify <code>lin.bias.grad</code> is zero.',
  given=F_GIVEN.replace(LAYERS6, '') + '''n_embd = 10
n_hidden = 100
C = torch.randn((vocab_size, n_embd), generator=g)
lin = Linear(n_embd * block_size, n_hidden, bias=True)
net = [lin, BatchNorm1d(n_hidden), Tanh(), Linear(n_hidden, vocab_size)]
for p in [C] + [p for l in net for p in l.parameters()]:
  p.requires_grad = True
''' + BATCH,
  box=H2_M + '\n',
  blanks=[(H2_M, H2_ANS)],
  hint='Loop over <code>net</code>, compute <code>F.cross_entropy(x, Yb)</code>, call <code>loss.backward()</code>, then check <code>lin.bias.grad.abs().max().item()</code>.',
  holes='''x = C[Xb].view(32, -1)
for layer in ____:
  x = layer(x)
loss = F.cross_entropy(x, Yb)
loss.____()
b_grad_max = lin.____.grad.abs().max().item()
w_grad_max = lin.____.grad.abs().max().item()''',
  checks='''
_chk('forward ran through all layers of net to 32 x 27 logits', lambda: tuple(x.shape) == (32, 27))
_chk('lin.bias received a gradient tensor and it is essentially zero (< 1e-6)', lambda: lin.bias.grad is not None and b_grad_max < 1e-6 and _close(b_grad_max, lin.bias.grad.abs().max().item(), 1e-9))
_chk('lin.weight still received a real non-zero gradient (> 1e-4)', lambda: lin.weight.grad is not None and w_grad_max > 1e-4 and _close(w_grad_max, lin.weight.grad.abs().max().item(), 1e-9))
''')
