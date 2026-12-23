"""Video 5, makemore part 4: becoming a backprop ninja. 22 code-along steps.

Steps follow build-along 05-makemore-backprop-ninja step01 to step05.
Times come from the # [h:mm:ss] comments in those files. Reference code is Andrej Karpathy's (MIT).
Each manual gradient is checked against the .grad that torch autograd puts on the tensor, as the video's cmp() does.
The step ids are keys in the owner's saved code: do not rename them.
"""
from ca_lib import Video, cut

V = Video(n=5, vid='q8SA3rM6ckI', title='makemore 4: backprop ninja', folder='05-makemore-backprop-ninja')
V.part('A', 'The starter code and cmp()', 'step01_setup.py', '0:07:26')
V.part('B', 'Exercise 1: backprop line by line', 'step02_exercise1_atomic_backprop.py', '0:13:01')
V.part('C', 'Exercise 2: cross entropy in one line', 'step03_exercise2_cross_entropy.py', '1:26:31')
V.part('D', 'Exercise 3: batchnorm in one line', 'step04_exercise3_batchnorm.py', '1:36:38')
V.part('E', 'Exercise 4: train with your own backward', 'step05_exercise4_train_manual_backprop.py', '1:50:03')

# ---------- Given code, cut down from build-along 05-makemore-backprop-ninja step01 ----------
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
'''
INIT = '''n_embd = 10  # the dimensionality of the character embedding vectors
n_hidden = {nh}  # the number of neurons in the hidden layer of the MLP

g = torch.Generator().manual_seed(2147483647)  # for reproducibility
torch.manual_seed(2147483647)  # bngain and bnbias use the global RNG
C = torch.randn((vocab_size, n_embd), generator=g)
# Layer 1
W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * (5/3)/((n_embd * block_size)**0.5)
b1 = torch.randn(n_hidden, generator=g) * 0.1  # useless because of batchnorm, here just for fun
# Layer 2
W2 = torch.randn((n_hidden, vocab_size), generator=g) * 0.1
b2 = torch.randn(vocab_size, generator=g) * 0.1
# BatchNorm parameters
bngain = torch.randn((1, n_hidden))*0.1 + 1.0
bnbias = torch.randn((1, n_hidden))*0.1

parameters = [C, W1, b1, W2, b2, bngain, bnbias]
for p in parameters:
  p.requires_grad = True
'''
FORWARD = '''batch_size = 32
n = batch_size  # a shorter variable also, for convenience
ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
Xb, Yb = Xtr[ix], Ytr[ix]  # batch X,Y

# forward pass, chunked into smaller steps that we can backward one at a time
emb = C[Xb]  # embed the characters into vectors
embcat = emb.view(emb.shape[0], -1)  # concatenate the vectors
# Linear layer 1
hprebn = embcat @ W1 + b1  # hidden layer pre-activation
# BatchNorm layer
bnmeani = 1/n*hprebn.sum(0, keepdim=True)
bndiff = hprebn - bnmeani
bndiff2 = bndiff**2
bnvar = 1/(n-1)*(bndiff2).sum(0, keepdim=True)  # note: Bessel's correction (dividing by n-1, not n)
bnvar_inv = (bnvar + 1e-5)**-0.5
bnraw = bndiff * bnvar_inv
hpreact = bngain * bnraw + bnbias
# Non-linearity
h = torch.tanh(hpreact)  # hidden layer
# Linear layer 2
logits = h @ W2 + b2  # output layer
# cross entropy loss (same as F.cross_entropy(logits, Yb))
logit_maxes = logits.max(1, keepdim=True).values
norm_logits = logits - logit_maxes  # subtract max for numerical stability
counts = norm_logits.exp()
counts_sum = counts.sum(1, keepdims=True)
counts_sum_inv = counts_sum**-1
probs = counts * counts_sum_inv
logprobs = probs.log()
loss = -logprobs[range(n), Yb].mean()

# PyTorch backward pass: keep .grad on every intermediate tensor, to compare with
for p in parameters:
  p.grad = None
for t in [logprobs, probs, counts, counts_sum, counts_sum_inv,
          norm_logits, logit_maxes, logits, h, hpreact, bnraw,
          bnvar_inv, bnvar, bndiff2, bndiff, hprebn, bnmeani,
          embcat, emb]:
  t.retain_grad()
loss.backward()
'''
SETUP = DATA + '\n' + INIT.format(nh=64) + '\n' + FORWARD

# ---------- Part A: cmp() ----------
CMP = '''def cmp(s, dt, t):
  ex = torch.all(dt == t.grad).item()
  app = torch.allclose(dt, t.grad)
  maxdiff = (dt - t.grad).abs().max().item()
  print(f'{s:15s} | exact: {str(ex):5s} | approximate: {str(app):5s} | maxdiff: {maxdiff}')
'''
CMP_ANS = '''  ex = torch.all(dt == t.grad).item()
  app = torch.allclose(dt, t.grad)
  maxdiff = (dt - t.grad).abs().max().item()'''
CMP_MARK = '  # your code: ex, app and maxdiff'
V.step(kind='mac', id='a1', part='A', at='0:07:46', title='cmp(): compare your gradient with PyTorch',
  say='Write the three numbers that <code>cmp</code> prints. <code>ex</code>: is <code>dt</code> exactly equal to <code>t.grad</code>? <code>app</code>: is it close? <code>maxdiff</code>: the largest absolute difference.',
  given='import torch',
  box=cut(CMP, CMP_ANS, CMP_MARK),
  blanks=[(CMP_MARK, CMP_ANS)],
  hint='<code>torch.all</code> of an elementwise <code>==</code> gives exact equality. <code>torch.allclose</code> allows a tiny difference. Use <code>.item()</code> to get plain Python values.',
  holes='''  ex = torch.____(dt == t.grad).item()
  app = torch.____(dt, t.grad)
  maxdiff = (dt - t.grad).____().max().item()''',
  checks='''
import io, contextlib
_t = torch.randn(5, requires_grad=True)
(_t * 3).sum().backward()
def _say(dt):
    _buf = io.StringIO()
    with contextlib.redirect_stdout(_buf):
        cmp('t', dt, _t)
    return _buf.getvalue()
_chk('the exact gradient prints exact True', lambda: 'exact: True ' in _say(torch.full((5,), 3.0)))
_chk('a gradient off by 1e-6 at one entry prints exact False, approximate True', lambda: (lambda o: 'exact: False' in o and 'approximate: True' in o)(_say(torch.tensor([3.0, 3.0, 3.0 + 1e-6, 3.0, 3.0]))))
_chk('a gradient off by -0.5 prints approximate False and maxdiff 0.5', lambda: (lambda o: 'approximate: False' in o and o.strip().endswith('maxdiff: 0.5'))(_say(torch.tensor([3.1, 2.5, 3.2, 3.0, 3.3]))))
''')

# ---------- Part B: Exercise 1, one line of the forward pass at a time ----------
EX1 = []  # (id, at, title, say, answer, hint, holes, [(manual name, tensor name), ...])
EX1.append(('b1', '0:16:45', 'dlogprobs: the gradient of the mean',
  'The loss is minus the mean of the log probs picked out by <code>Yb</code>. Make <code>dlogprobs</code>: zeros, with -1/n at each picked spot.',
  '''dlogprobs = torch.zeros_like(logprobs)
dlogprobs[range(n), Yb] = -1.0/n''',
  'Only n of the numbers in <code>logprobs</code> reach the loss. The others get gradient 0.',
  '''dlogprobs = torch.____(logprobs)
dlogprobs[range(n), ____] = ____''',
  [('dlogprobs', 'logprobs')]))
EX1.append(('b2', '0:19:08', 'dprobs: back through the log',
  'Go back through <code>logprobs = probs.log()</code>. Multiply the local derivative by <code>dlogprobs</code>.',
  'dprobs = (1.0 / probs) * dlogprobs',
  'The derivative of log(x) is 1/x.',
  'dprobs = (1.0 / ____) * ____',
  [('dprobs', 'probs')]))
EX1.append(('b3', '0:22:17', 'dcounts_sum_inv: a broadcast column',
  'In <code>probs = counts * counts_sum_inv</code>, <code>counts_sum_inv</code> is 32 x 1 and is copied across 27 columns. Find its gradient.',
  'dcounts_sum_inv = (counts * dprobs).sum(1, keepdim=True)',
  'The local derivative is the other factor. A tensor that was broadcast across columns sums its gradient over those columns.',
  'dcounts_sum_inv = (____ * dprobs).sum(____, keepdim=True)',
  [('dcounts_sum_inv', 'counts_sum_inv')]))
EX1.append(('b4', '0:26:32', 'dcounts: two branches add up',
  'Find the first branch of <code>dcounts</code> from <code>probs</code>. Then <code>dcounts_sum</code> from the power -1. Then add the second branch, through the row sum, into <code>dcounts</code>.',
  '''dcounts = counts_sum_inv * dprobs
dcounts_sum = (-counts_sum**-2) * dcounts_sum_inv
dcounts += torch.ones_like(counts) * dcounts_sum''',
  'The derivative of x**-1 is -x**-2. A sum gives its gradient to every item it added. Use <code>+=</code> for the second branch.',
  '''dcounts = ____ * dprobs
dcounts_sum = (-counts_sum**____) * dcounts_sum_inv
dcounts += torch.ones_like(counts) * ____''',
  [('dcounts_sum', 'counts_sum'), ('dcounts', 'counts')]))
EX1.append(('b5', '0:32:29', 'dnorm_logits: back through exp',
  'Go back through <code>counts = norm_logits.exp()</code>.',
  'dnorm_logits = counts * dcounts',
  'The derivative of exp(x) is exp(x). You already have that value in a variable.',
  'dnorm_logits = ____ * dcounts',
  [('dnorm_logits', 'norm_logits')]))
EX1.append(('b6', '0:34:50', 'dlogits and dlogit_maxes: the max trick',
  'In <code>norm_logits = logits - logit_maxes</code>, copy the gradient to <code>dlogits</code>. <code>dlogit_maxes</code> gets minus it, summed over the row. Then route <code>dlogit_maxes</code> back to the max in each row.',
  '''dlogits = dnorm_logits.clone()
dlogit_maxes = (-dnorm_logits).sum(1, keepdim=True)
dlogits += F.one_hot(logits.max(1).indices, num_classes=logits.shape[1]) * dlogit_maxes''',
  '<code>.clone()</code> makes a copy you can add to. <code>logits.max(1).indices</code> says where each max was. <code>F.one_hot</code> turns that into a 32 x 27 mask.',
  '''dlogits = dnorm_logits.____()
dlogit_maxes = (-dnorm_logits).sum(____, keepdim=True)
dlogits += F.one_hot(logits.max(1).____, num_classes=logits.shape[1]) * ____''',
  [('dlogit_maxes', 'logit_maxes'), ('dlogits', 'logits')]))
EX1.append(('b7', '0:50:09', 'dh, dW2, db2: back through a matmul',
  'Go back through <code>logits = h @ W2 + b2</code>. Find <code>dh</code>, <code>dW2</code> and <code>db2</code>.',
  '''dh = dlogits @ W2.T
dW2 = h.T @ dlogits
db2 = dlogits.sum(0)''',
  'The backward of a matmul is a matmul with a transpose. Let the shapes tell you which: dh must be 32 x 64. The bias was broadcast down the rows.',
  '''dh = dlogits @ ____
dW2 = ____ @ dlogits
db2 = dlogits.sum(____)''',
  [('dh', 'h'), ('dW2', 'W2'), ('db2', 'b2')]))
EX1.append(('b8', '0:54:49', 'dhpreact: back through tanh',
  'Go back through <code>h = torch.tanh(hpreact)</code>.',
  'dhpreact = (1.0 - h**2) * dh',
  'The derivative of tanh is 1 minus tanh squared, and you already have tanh as <code>h</code>.',
  'dhpreact = (1.0 - ____**2) * ____',
  [('dhpreact', 'hpreact')]))
EX1.append(('b9', '0:55:09', 'dbngain, dbnraw, dbnbias: scale and shift',
  'Go back through <code>hpreact = bngain * bnraw + bnbias</code>. <code>bngain</code> and <code>bnbias</code> are 1 x 64 and were broadcast down the rows.',
  '''dbngain = (bnraw * dhpreact).sum(0, keepdim=True)
dbnraw = bngain * dhpreact
dbnbias = dhpreact.sum(0, keepdim=True)''',
  'Each local derivative is the other factor. Anything that was broadcast down the rows sums its gradient over dimension 0.',
  '''dbngain = (____ * dhpreact).sum(0, keepdim=True)
dbnraw = ____ * dhpreact
dbnbias = dhpreact.____(0, keepdim=True)''',
  [('dbngain', 'bngain'), ('dbnraw', 'bnraw'), ('dbnbias', 'bnbias')]))
EX1.append(('b10', '1:01:43', 'dbndiff (first branch) and dbnvar_inv',
  'Go back through <code>bnraw = bndiff * bnvar_inv</code>. <code>dbndiff</code> is only its first branch for now. <code>bnvar_inv</code> is 1 x 64.',
  '''dbndiff = bnvar_inv * dbnraw
dbnvar_inv = (bndiff * dbnraw).sum(0, keepdim=True)''',
  'The same product rule as before. The 1 x 64 factor sums over the rows.',
  '''dbndiff = ____ * dbnraw
dbnvar_inv = (____ * dbnraw).sum(____, keepdim=True)''',
  [('dbnvar_inv', 'bnvar_inv')]))
EX1.append(('b11', '1:04:11', 'dbnvar: the power rule',
  'Go back through <code>bnvar_inv = (bnvar + 1e-5)**-0.5</code>.',
  'dbnvar = (-0.5*(bnvar + 1e-5)**-1.5) * dbnvar_inv',
  'Bring the power down and lower it by 1. The 1e-5 stays inside.',
  'dbnvar = (____*(bnvar + 1e-5)**____) * dbnvar_inv',
  [('dbnvar', 'bnvar')]))
EX1.append(('b12', '1:09:03', 'dbndiff2: the sum with 1/(n-1)',
  'Go back through <code>bnvar = 1/(n-1) * bndiff2.sum(0)</code>. The sum turns into a broadcast: every row gets the same gradient.',
  'dbndiff2 = (1.0/(n-1))*torch.ones_like(bndiff2) * dbnvar',
  'Keep the 1/(n-1) factor: that is Bessel\'s correction. <code>torch.ones_like</code> gives the 32 x 64 shape.',
  'dbndiff2 = (1.0/____)*torch.ones_like(____) * dbnvar',
  [('dbndiff2', 'bndiff2')]))
EX1.append(('b13', '1:12:52', 'dbndiff: the second branch, through the square',
  'Go back through <code>bndiff2 = bndiff**2</code>. Add this second branch to <code>dbndiff</code>.',
  'dbndiff += (2*bndiff) * dbndiff2',
  'The derivative of x squared is 2x. Use <code>+=</code>, because <code>dbndiff</code> already holds the first branch.',
  'dbndiff += (____*bndiff) * ____',
  [('dbndiff', 'bndiff')]))
EX1.append(('b14', '1:13:55', 'dhprebn and dbnmeani: through the mean',
  'In <code>bndiff = hprebn - bnmeani</code>, copy the gradient to <code>dhprebn</code>. <code>dbnmeani</code> gets minus it, summed down the rows. Then add the branch through the mean: 1/n to every row.',
  '''dhprebn = dbndiff.clone()
dbnmeani = (-dbndiff).sum(0)
dhprebn += 1.0/n * (torch.ones_like(hprebn) * dbnmeani)''',
  'This is the same pattern as the max trick, now down dimension 0. The mean is a sum times 1/n.',
  '''dhprebn = dbndiff.____()
dbnmeani = (-dbndiff).sum(____)
dhprebn += 1.0/____ * (torch.ones_like(hprebn) * ____)''',
  [('dbnmeani', 'bnmeani'), ('dhprebn', 'hprebn')]))
EX1.append(('b15', '1:18:48', 'dembcat, dW1, db1: the first linear layer',
  'Go back through <code>hprebn = embcat @ W1 + b1</code>. It has the same pattern as the second layer.',
  '''dembcat = dhprebn @ W1.T
dW1 = embcat.T @ dhprebn
db1 = dhprebn.sum(0)''',
  'Copy the shape of your <code>dh</code>, <code>dW2</code> and <code>db2</code> lines.',
  '''dembcat = dhprebn @ ____
dW1 = ____ @ dhprebn
db1 = dhprebn.sum(____)''',
  [('dembcat', 'embcat'), ('dW1', 'W1'), ('db1', 'b1')]))
EX1.append(('b16', '1:21:11', 'demb: back through the view',
  'Go back through <code>embcat = emb.view(emb.shape[0], -1)</code>. A view only moves the numbers around.',
  'demb = dembcat.view(emb.shape)',
  'View the gradient back in the old shape, 32 x 3 x 10.',
  'demb = dembcat.view(____)',
  [('demb', 'emb')]))
EX1.append(('b17', '1:24:19', 'dC: back through the embedding lookup',
  'Go back through <code>emb = C[Xb]</code>. Start <code>dC</code> at zeros. For each row and position in <code>Xb</code>, add that gradient into the row of C it came from.',
  '''dC = torch.zeros_like(C)
for k in range(Xb.shape[0]):
  for j in range(Xb.shape[1]):
    ix = Xb[k, j]
    dC[ix] += demb[k, j]''',
  'Two loops, over the 32 examples and the 3 positions. One row of C can be used many times, so use <code>+=</code>.',
  '''dC = torch.____(C)
for k in range(Xb.shape[____]):
  for j in range(Xb.shape[____]):
    ix = Xb[____, ____]
    dC[____] += demb[k, j]''',
  [('dC', 'C')]))

# b6: the rows of dnorm_logits sum to zero, so dlogit_maxes is about 1e-9 and allclose cannot see lines 2 and 3.
# These checks run the box again on a test dnorm_logits whose rows do not sum to zero.
EXTRA = {'b6': '''
def _b6_test():
    import contextlib, io
    _t = torch.randn(dnorm_logits.shape, generator=torch.Generator().manual_seed(7))
    _ns = dict(_g0, dnorm_logits=_t.clone())
    with contextlib.redirect_stdout(io.StringIO()):
        exec(_src, _ns)
    _m = -_t.sum(1, keepdim=True)
    _l = _t.clone()
    _l[range(n), logits.max(1).indices] += _m[:, 0]
    return _ns, _m, _l
_chk('on a test dnorm_logits with nonzero row sums, dlogit_maxes is minus each row sum', lambda: torch.allclose(_b6_test()[0]['dlogit_maxes'], _b6_test()[1], atol=1e-5))
_chk('on the same test, dlogits adds dlogit_maxes only at the max of each row', lambda: torch.allclose(_b6_test()[0]['dlogits'], _b6_test()[2], atol=1e-5))''',
'b9': '''
_chk('dbngain and dbnbias keep shape (1, 64)', lambda: tuple(dbngain.shape) == (1, 64) and tuple(dbnbias.shape) == (1, 64))''',
'b10': '''
_chk('dbndiff holds the first branch (bnvar_inv * dbnraw)', lambda: tuple(dbndiff.shape) == tuple(bndiff.shape) and torch.allclose(dbndiff, bnvar_inv * dbnraw))''',
# b15: batchnorm takes the mean out, so the columns of dhprebn sum to about 0 and db1 = zeros passes.
# This check runs the box again on a test dhprebn whose columns do not sum to zero.
'b15': '''
def _b15_test():
    import contextlib, io
    _t = torch.randn(dhprebn.shape, generator=torch.Generator().manual_seed(7))
    _ns = dict(_g0, dhprebn=_t.clone())
    with contextlib.redirect_stdout(io.StringIO()):
        exec(_src, _ns)
    return _ns, _t.sum(0)
_chk('on a test dhprebn with nonzero column sums, db1 is the sum of each column', lambda: torch.allclose(_b15_test()[0]['db1'], _b15_test()[1], atol=1e-5))'''}

_done = []
for sid, at, title, say, ans, hint, holes, pairs in EX1:
    names = [l.split()[0].split('[')[0] for l in ans.split('\n') if l.startswith('d')]
    mark = '# your code: ' + ', '.join(dict.fromkeys(names))
    checks = '\n'.join("_chk('%s matches %s.grad from autograd', lambda: torch.allclose(%s, %s.grad))" % (d, t, d, t) for d, t in pairs) + EXTRA.get(sid, '')
    V.step(kind='mac', id=sid, part='B', at=at, title=title, say=say,
           given=SETUP + '\n' + '\n'.join(_done),
           box=mark + '\n',
           blanks=[(mark, ans)],
           hint=hint, holes=holes, checks='\n' + checks + '\n')
    _done.append(ans)
EX1_TO_DHPREACT = '\n'.join(_done[:8])  # b1 ... b8, up to dhpreact

# ---------- Part C: Exercise 2 ----------
C1_ANS = '''dlogits = F.softmax(logits, 1)
dlogits[range(n), Yb] -= 1
dlogits /= n'''
V.step(kind='mac', id='c1', part='C', at='1:31:18', title='dlogits in one go: softmax minus one-hot',
  say='Skip the 8 small steps. <code>dlogits</code> is the softmax of the logits, minus 1 at the right label, divided by n.',
  given=SETUP,
  box='# your code: dlogits in 3 lines\n',
  blanks=[('# your code: dlogits in 3 lines', C1_ANS)],
  hint='Take the softmax over dimension 1. Index with <code>range(n)</code> and <code>Yb</code> to reach the right label in each row.',
  holes='''dlogits = F.softmax(logits, ____)
dlogits[range(n), ____] -= 1
dlogits /= ____''',
  checks='''
_chk('dlogits matches logits.grad from autograd (approximately)', lambda: torch.allclose(dlogits, logits.grad))
_chk('each row of dlogits sums to zero', lambda: dlogits.sum(1).abs().max().item() < 1e-6)
''')

# ---------- Part D: Exercise 3 ----------
D1_ANS = 'hpreact_fast = bngain * (hprebn - hprebn.mean(0, keepdim=True)) / torch.sqrt(hprebn.var(0, keepdim=True, unbiased=True) + 1e-5) + bnbias'
V.step(kind='mac', id='d1', part='D', at='1:37:18', title='The batchnorm forward pass in one line',
  say='Write the batchnorm layer as one line, <code>hpreact_fast</code>. Use the mean and the unbiased variance of <code>hprebn</code> over the batch.',
  given=SETUP,
  box="# your code: hpreact_fast\nprint('max diff:', (hpreact_fast - hpreact).abs().max())\n",
  blanks=[('# your code: hpreact_fast', D1_ANS)],
  hint='Gain times (x minus mean) over the square root of (variance plus 1e-5), plus bias. <code>unbiased=True</code> divides by n-1.',
  holes='hpreact_fast = ____ * (hprebn - hprebn.____(0, keepdim=True)) / torch.sqrt(hprebn.____(0, keepdim=True, unbiased=True) + ____) + ____',
  checks='''
_chk('hpreact_fast equals the chunked hpreact', lambda: (hpreact_fast - hpreact).abs().max().item() < 1e-5)
''')

D2_ANS = 'dhprebn = bngain*bnvar_inv/n * (n*dhpreact - dhpreact.sum(0) - n/(n-1)*bnraw*(dhpreact*bnraw).sum(0))'
V.step(kind='mac', id='d2', part='D', at='1:48:02', title='The batchnorm backward pass in one line',
  say='Get <code>dhprebn</code> from <code>dhpreact</code> in one line, with the formula derived on paper. It runs on all 64 neurons at once.',
  given=SETUP + '\n' + EX1_TO_DHPREACT,
  box='# your code: dhprebn\n',
  blanks=[('# your code: dhprebn', D2_ANS)],
  hint='Outside the bracket: gain times bnvar_inv over n. Inside: n times dhpreact, minus its sum, minus n/(n-1) times bnraw times the sum of dhpreact times bnraw. Sums go over dimension 0.',
  holes='dhprebn = bngain*____/n * (n*dhpreact - dhpreact.sum(____) - n/(____)*bnraw*(dhpreact*____).sum(0))',
  checks='''
_chk('dhprebn matches hprebn.grad from autograd (approximately)', lambda: torch.allclose(dhprebn, hprebn.grad))
''')

# ---------- Part E: Exercise 4 ----------
E1_BOX = '''max_steps = 5  # the video runs 200,000; a few are enough here
batch_size = 32
n = batch_size  # convenience
lossi = []

with torch.no_grad():
  for i in range(max_steps):

    # minibatch construct
    ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
    Xb, Yb = Xtr[ix], Ytr[ix]  # batch X,Y

    # forward pass
    emb = C[Xb]  # embed the characters into vectors
    embcat = emb.view(emb.shape[0], -1)  # concatenate the vectors
    hprebn = embcat @ W1 + b1  # hidden layer pre-activation
    bnmean = hprebn.mean(0, keepdim=True)
    bnvar = hprebn.var(0, keepdim=True, unbiased=True)
    bnvar_inv = (bnvar + 1e-5)**-0.5
    bnraw = (hprebn - bnmean) * bnvar_inv
    hpreact = bngain * bnraw + bnbias
    h = torch.tanh(hpreact)  # hidden layer
    logits = h @ W2 + b2  # output layer
    loss = F.cross_entropy(logits, Yb)  # loss function

    # manual backprop, no loss.backward()
    dlogits = F.softmax(logits, 1)
    dlogits[range(n), Yb] -= 1
    dlogits /= n
    dh = dlogits @ W2.T
    dW2 = h.T @ dlogits
    db2 = dlogits.sum(0)
    dhpreact = (1.0 - h**2) * dh
    dbngain = (bnraw * dhpreact).sum(0, keepdim=True)
    dbnbias = dhpreact.sum(0, keepdim=True)
    dhprebn = bngain*bnvar_inv/n * (n*dhpreact - dhpreact.sum(0) - n/(n-1)*bnraw*(dhpreact*bnraw).sum(0))
    dembcat = dhprebn @ W1.T
    dW1 = embcat.T @ dhprebn
    db1 = dhprebn.sum(0)
    demb = dembcat.view(emb.shape)
    dC = torch.zeros_like(C)
    for k in range(Xb.shape[0]):
      for j in range(Xb.shape[1]):
        ix = Xb[k, j]
        dC[ix] += demb[k, j]

    lr = 0.1
    # your code: the list of grads, then the update with them
    pass

    lossi.append(loss.item())
print(lossi)
'''
E1_ANS = '''    grads = [dC, dW1, db1, dW2, db2, dbngain, dbnbias]
    for p, grad in zip(parameters, grads):
      p.data += -lr * grad'''
E1_MARK = '    # your code: the list of grads, then the update with them\n    pass'
V.step(kind='mac', id='e1', part='E', at='1:52:27', title='Train with your own gradients',
  say='Put your gradients in a list <code>grads</code>, in the same order as <code>parameters</code>. Then step each parameter with its own gradient. No <code>loss.backward()</code>.',
  given=DATA + '\n' + INIT.format(nh=200) + 'W2_init = W2.detach().clone()  # kept for the checks\n',
  box=E1_BOX,
  blanks=[(E1_MARK, E1_ANS)],
  hint='<code>parameters</code> is C, W1, b1, W2, b2, bngain, bnbias. <code>zip</code> pairs each one with its gradient. Change <code>.data</code>.',
  holes='''    grads = [dC, ____, ____, ____, ____, ____, ____]
    for p, grad in zip(____, ____):
      p.data += -lr * ____''',
  checks='''
_chk('the loss at step 5 matches the seeded run: 3.6363', lambda: len(lossi) == 5 and _close(lossi[-1], 3.6363, 1e-3))
_chk('W2 moved from its init by the seeded amount: 23.86', lambda: _close((W2 - W2_init).abs().sum().item(), 23.8611, 1e-2))
''')
