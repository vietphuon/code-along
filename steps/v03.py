"""Video 3, makemore 2 (MLP): 19 code-along steps from build-along 03-makemore-mlp step01 to step07.

Times come from those files and from the chapter transcripts. Reference code is Andrej Karpathy's (MIT).
The step ids a1 ... g2 are keys in the owner's saved code (db codealong/code): do not rename them.
Step06 (300 hidden neurons and the embedding plot) has no step: it changes sizes only.
"""
from ca_lib import Video, cut

V = Video(n=3, vid='TCH_1BHY58I', title='makemore 2: MLP', folder='03-makemore-mlp')
V.part('A', 'The dataset: 3 characters of context', 'step01_dataset.py', '0:09:04')
V.part('B', 'Embedding, hidden layer and output', 'step02_forward.py', '0:12:19')
V.part('C', 'Cross-entropy and a training loop', 'step03_overfit_batch.py', '0:32:50')
V.part('D', 'Minibatches and the learning rate', 'step04_lr_finder.py', '0:41:25')
V.part('E', 'Train, dev and test splits', 'step05_split.py', '0:53:20')
V.part('F', 'A bigger net, then sampling', 'step07_final.py', '1:07:16')
V.part('G', 'Train vs. dev check and LR decay', 'step07_final.py', '1:00:22')

# ---------- Shared code ----------
WORDS40 = '''words = ['emma', 'olivia', 'ava', 'isabella', 'sophia', 'charlotte', 'mia', 'amelia', 'harper', 'evelyn',
         'abigail', 'emily', 'elizabeth', 'mila', 'ella', 'avery', 'sofia', 'camila', 'aria', 'scarlett',
         'victoria', 'madison', 'luna', 'grace', 'chloe', 'penelope', 'layla', 'riley', 'zoey', 'nora',
         'lily', 'eleanor', 'hannah', 'lillian', 'addison', 'aubrey', 'ellie', 'stella', 'natalie', 'zoe']'''
# On all of names.txt, sorted(list(set(''.join(words)))) gives the 26 letters a to z.
STOI_HERE = '''chars = list('abcdefghijklmnopqrstuvwxyz')  # what sorted(list(set(''.join(words)))) gives on names.txt
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}
block_size = 3'''

# 'mac' steps: the working folder is build-along/03-makemore-mlp.
BASE = '''import torch
import torch.nn.functional as F
words = open('data/names.txt', 'r').read().splitlines()
chars = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}
block_size = 3 # context length: how many characters do we take to predict the next one?

def make_xy(words):
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + '.':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix] # crop and append
    X = torch.tensor(X)
    Y = torch.tensor(Y)
    return X, Y

torch.manual_seed(2147483647)'''
SMALL = BASE + '''
X, Y = make_xy(words[:5]) # 32 examples from the first five words'''
PARAMS = '''g = torch.Generator().manual_seed(2147483647) # for reproducibility
C = torch.randn((27, 2), generator=g)
W1 = torch.randn((6, 100), generator=g)
b1 = torch.randn(100, generator=g)
W2 = torch.randn((100, 27), generator=g)
b2 = torch.randn(27, generator=g)'''
PLIST = '''parameters = [C, W1, b1, W2, b2]'''
GRAD_ON = '''for p in parameters:
    p.requires_grad = True'''
FWD_SMALL = '''emb = C[X] # (32, 3, 2)
h = torch.tanh(emb.view(-1, 6) @ W1 + b1) # (32, 100)
logits = h @ W2 + b2 # (32, 27)'''
BACK = '''    for p in parameters:
        p.grad = None
    loss.backward()'''

# ---------- Part A: the dataset ----------
A1_BOX = '''X, Y = [], []
for w in words[:5]:
    context = [0] * block_size
    for ch in w + '.':
        ix = stoi[ch]
        # your code: add the example (context, then ix) to X and Y, then crop context and append ix
        pass'''
A1_M = '        # your code: add the example (context, then ix) to X and Y, then crop context and append ix\n        pass'
A1_ANS = '''        X.append(context)
        Y.append(ix)
        context = context[1:] + [ix] # crop and append'''
V.step(kind='here', id='a1', part='A', at='0:10:17', title='Examples: 3 characters in, the next one out',
  say='Each example is the last 3 characters and the character that comes next. Append <code>context</code> to <code>X</code> and <code>ix</code> to <code>Y</code>. Then drop the oldest character of the context and add <code>ix</code> at the end.',
  given=WORDS40 + '\n' + STOI_HERE, box=A1_BOX,
  blanks=[(A1_M, A1_ANS)],
  hint='The context starts as three 0s, which is <code>...</code>. A slice from 1 drops the first item. Add a list of one item to put <code>ix</code> at the end.',
  holes='''        X.append(____)
        Y.append(____)
        context = context[____] + [____] # crop and append''',
  checks='''
_chk('the first 5 names give 32 examples', lambda: len(X) == 32 and len(Y) == 32)
_chk('the contexts for emma start ..., ..e, .em, emm', lambda: X[:4] == [[0, 0, 0], [0, 0, 5], [0, 5, 13], [5, 13, 13]])
_chk('the labels for emma are e m m a .', lambda: Y[:5] == [5, 13, 13, 1, 0])
''')

# ---------- Part B: the forward pass ----------
B1_M = '# your code: C, a random 27 x 2 table, then emb, the rows of C for every index in X'
B1_ANS = '''C = torch.randn((27, 2))
emb = C[X]'''
V.step(kind='mac', id='b1', part='B', at='0:12:19', title='The embedding table C and the lookup C[X]',
  say='Make <code>C</code>: a random table with one row of 2 numbers for each of the 27 characters. Then look up every index in <code>X</code> at once.',
  given=SMALL, box=B1_M + '\n',
  blanks=[(B1_M, B1_ANS)],
  hint='<code>torch.randn</code> takes a shape. You can index a tensor with a whole tensor of integers.',
  holes='''C = torch.____((____, ____))
emb = C[____]''',
  checks='''
_chk('C is 27 x 2 with random values', lambda: C.shape == (27, 2) and C.std().item() > 0.1)
_chk('emb is 32 x 3 x 2', lambda: emb.shape == (32, 3, 2))
_chk('each entry of emb is the row of C for that character', lambda: all(torch.equal(emb[i, j], C[X[i, j]]) for i in range(32) for j in range(3)))
''')

B_GIVEN = SMALL + '''
C = torch.randn((27, 2))
emb = C[X]
W1 = torch.randn((6, 100))
b1 = torch.randn(100)'''
B2_M = '# your code: x, the three (32, 2) slices of emb side by side as one (32, 6) tensor'
B2_ANS = 'x = torch.cat([emb[:, 0, :], emb[:, 1, :], emb[:, 2, :]], 1)'
V.step(kind='mac', id='b2', part='B', at='0:20:36', title='Concatenate the 3 embeddings with torch.cat',
  say='The hidden layer wants 6 numbers per example. Take the embeddings of character 0, 1 and 2 from <code>emb</code>, and put them side by side as <code>x</code>.',
  given=B_GIVEN, box=B2_M + '\n',
  blanks=[(B2_M, B2_ANS)],
  hint='<code>emb[:, 0, :]</code> is the first character of every example. <code>torch.cat</code> takes a list of tensors and the dimension to join on.',
  holes='x = torch.cat([emb[:, ____, :], emb[:, ____, :], emb[:, ____, :]], ____)',
  checks='''
_chk('x is 32 x 6', lambda: x.shape == (32, 6))
_chk('columns hold characters 0, 1 and 2 in order', lambda: torch.equal(x, emb.view(32, 6)))
''')

B3_M = '# your code: h, the hidden layer: emb seen as (32, 6), times W1, plus b1, through tanh'
B3_ANS = 'h = torch.tanh(emb.view(-1, 6) @ W1 + b1)'
V.step(kind='mac', id='b3', part='B', at='0:23:54', title='The hidden layer: view, then tanh',
  say='<code>view</code> gives the same numbers in a new shape and copies nothing. Make <code>h</code>: <code>emb</code> as 6 numbers per row, times <code>W1</code>, plus <code>b1</code>, through tanh.',
  given=B_GIVEN, box=B3_M + '\n',
  blanks=[(B3_M, B3_ANS)],
  hint='Use -1 in <code>view</code> and PyTorch works out that size for you. <code>b1</code> broadcasts over the rows.',
  holes='h = torch.____(emb.view(____, ____) @ ____ + ____)',
  checks='''
_chk('h is 32 x 100', lambda: h.shape == (32, 100))
_chk('h matches tanh of the concatenated embeddings times W1 plus b1', lambda: torch.allclose(h, torch.tanh(torch.cat(torch.unbind(emb, 1), 1) @ W1 + b1)))
''')

B4_GIVEN = B_GIVEN + '\n' + B3_ANS
B4_M = '# your code: W2 and b2 for 100 inputs and 27 outputs, then logits'
B4_ANS = '''W2 = torch.randn((100, 27))
b2 = torch.randn(27)
logits = h @ W2 + b2'''
V.step(kind='mac', id='b4', part='B', at='0:29:19', title='The output layer: 27 logits',
  say='Make the output layer: <code>W2</code> takes the 100 hidden numbers to 27 outputs, and <code>b2</code> has one bias per output. Then compute <code>logits</code> from <code>h</code>.',
  given=B4_GIVEN, box=B4_M + '\n',
  blanks=[(B4_M, B4_ANS)],
  hint='Same shape of code as the hidden layer, with no tanh.',
  holes='''W2 = torch.randn((____, ____))
b2 = torch.randn(____)
logits = h ____ W2 + ____''',
  checks='''
_chk('W2 is 100 x 27 and b2 has 27 numbers', lambda: W2.shape == (100, 27) and b2.shape == (27,))
_chk('logits is 32 x 27', lambda: logits.shape == (32, 27))
_chk('logits is h @ W2 + b2, with no tanh', lambda: torch.allclose(logits, h @ W2 + b2, atol=1e-5))
''')

B5_GIVEN = B4_GIVEN + '\n' + B4_ANS
B5_M = '# your code: counts, prob (each row adds up to 1), then loss'
B5_ANS = '''counts = logits.exp()
prob = counts / counts.sum(1, keepdims=True)
loss = -prob[torch.arange(32), Y].log().mean()'''
V.step(kind='mac', id='b5', part='B', at='0:29:54', title='The loss by hand',
  say='Turn <code>logits</code> into probabilities: take the exponent, then normalise each row. Then take the mean negative log probability of the right label <code>Y</code>.',
  given=B5_GIVEN, box=B5_M + '\n',
  blanks=[(B5_M, B5_ANS)],
  hint='This is the softmax and the loss from video 2. There are 32 rows now.',
  holes='''counts = logits.____()
prob = counts / counts.sum(____, keepdims=True)
loss = -prob[torch.arange(____), ____].log().mean()''',
  checks='''
_chk('prob matches softmax(logits, dim=1) and each row adds up to 1', lambda: torch.allclose(prob.sum(1), torch.ones(32)) and torch.allclose(prob, F.softmax(logits, dim=1), atol=1e-5))
_chk('loss matches the cross-entropy that PyTorch computes', lambda: _close(loss.item(), F.cross_entropy(logits, Y).item(), 1e-4))
''')

# ---------- Part C: cross-entropy and training ----------
C1_M = '# your code: C, W1, b1, W2 and b2, each from torch.randn with generator g'
V.step(kind='mac', id='c1', part='C', at='0:32:18', title='All parameters from one seeded generator',
  say='Make the five parameters again, with the same shapes as before. Pass <code>generator=g</code> to each, so the run is the same each time.',
  given=SMALL, box='g = torch.Generator().manual_seed(2147483647) # for reproducibility\n' + C1_M + '\n' + PLIST + '\n',
  blanks=[(C1_M, PARAMS.split('\n', 1)[1])],
  hint='C is 27 x 2. W1 is 6 x 100. W2 is 100 x 27. The biases match the second size of their weights.',
  holes='''C = torch.randn((____, ____), generator=g)
W1 = torch.randn((____, ____), generator=g)
b1 = torch.randn(____, generator=g)
W2 = torch.randn((____, ____), generator=g)
b2 = torch.randn(____, generator=g)''',
  checks='''
def _same():
    _g = torch.Generator().manual_seed(2147483647)
    ref = [torch.randn(s, generator=_g) for s in [(27, 2), (6, 100), (100,), (100, 27), (27,)]]
    return all(torch.equal(a, b) for a, b in zip(parameters, ref)) and torch.equal(g.get_state(), _g.get_state())
_chk('the net has 3481 parameters', lambda: sum(p.nelement() for p in parameters) == 3481)
_chk('the numbers are the ones this seed gives, in this order', _same)
_h = torch.tanh(C[X].view(-1, 6) @ W1 + b1)
if 'h' in globals():   # only when the box also writes the forward pass (the given code has no h or logits)
    _chk('h is tanh(emb.view(-1, 6) @ W1 + b1)', lambda: h.shape == _h.shape and torch.allclose(h, _h, atol=1e-5))
if 'logits' in globals():
    _chk('logits is h @ W2 + b2, with no tanh', lambda: logits.shape == (32, 27) and torch.allclose(logits, _h @ W2 + b2, atol=1e-4))
''')

C2_GIVEN = SMALL + '\n' + PARAMS + '\n' + PLIST + '\n' + FWD_SMALL
C2_M = '# your code: loss, from the logits and the labels Y, with PyTorch'
C2_ANS = 'loss = F.cross_entropy(logits, Y)'
V.step(kind='mac', id='c2', part='C', at='0:33:11', title='F.cross_entropy does the softmax and the loss',
  say='Replace the three lines of the hand-made loss with one call. It is faster, and it does not overflow when a logit is big.',
  given=C2_GIVEN, box=C2_M + '\n',
  blanks=[(C2_M, C2_ANS)],
  hint='The function is in <code>torch.nn.functional</code>, imported as F. It takes the logits first, then the labels.',
  holes='loss = F.____(____, ____)',
  checks='''
_chk('loss is a single number', lambda: loss.dim() == 0)
_chk('loss matches the hand-made loss', lambda: _close(loss.item(), -(logits.exp() / logits.exp().sum(1, keepdims=True))[torch.arange(32), Y].log().mean().item(), 1e-4))
''')

C3_GIVEN = SMALL + '\n' + PARAMS + '\n' + PLIST
C3_BOX = '''for p in parameters:
    # your code: ask PyTorch to track gradients for p
    pass

# 100 steps here. The video runs 1,000.
for i in range(100):
    # forward pass
    emb = C[X] # (32, 3, 2)
    h = torch.tanh(emb.view(-1, 6) @ W1 + b1) # (32, 100)
    logits = h @ W2 + b2 # (32, 27)
    loss = F.cross_entropy(logits, Y)

    # your code: backward pass (reset every grad, then backward) and update (step 0.1)
    pass'''
C3_M1 = '    # your code: ask PyTorch to track gradients for p\n    pass'
C3_M2 = '    # your code: backward pass (reset every grad, then backward) and update (step 0.1)\n    pass'
C3_ANS2 = BACK + '''
    for p in parameters:
        p.data += -0.1 * p.grad'''
V.step(kind='mac', id='c3', part='C', at='0:37:56', title='Train on one batch of 32',
  say='First turn on gradients for every parameter. Then, in the loop, reset every grad, run backward, and move each parameter 0.1 against its gradient.',
  given=C3_GIVEN, box=C3_BOX,
  blanks=[(C3_M1, '    p.requires_grad = True'), (C3_M2, C3_ANS2)],
  hint='<code>requires_grad</code> is a flag on the tensor. The update is the one from video 2, once for each tensor in <code>parameters</code>.',
  holes='''    p.requires_grad = ____

    for p in parameters:
        p.grad = ____
    loss.____()
    for p in parameters:
        p.data += ____ * p.grad''',
  checks='''
_chk('C has a gradient', lambda: C.grad is not None)
_chk('the loss at step 100 is about 0.337', lambda: _close(loss.item(), 0.3367388, 1e-3))
''')

# ---------- Part D: minibatches and the learning rate ----------
FULL = BASE + '''
X, Y = make_xy(words) # all 228146 examples
''' + PARAMS + '\n' + PLIST + '\n' + GRAD_ON
D1_BOX = '''# your code: ix, 32 random row numbers of X
# your code: emb, the embeddings of those rows only
h = torch.tanh(emb.view(-1, 6) @ W1 + b1) # (32, 100)
logits = h @ W2 + b2 # (32, 27)
loss = F.cross_entropy(logits, Y[ix])'''
D1_M1 = '# your code: ix, 32 random row numbers of X'
D1_M2 = '# your code: emb, the embeddings of those rows only'
V.step(kind='mac', id='d1', part='D', at='0:42:43', title='A minibatch of 32 random examples',
  say='A forward pass on all 228146 examples is slow. Pick 32 random row numbers <code>ix</code>, and embed only those rows of <code>X</code>.',
  given=FULL, box=D1_BOX,
  blanks=[(D1_M1, 'ix = torch.randint(0, X.shape[0], (32,))'), (D1_M2, 'emb = C[X[ix]] # (32, 3, 2)')],
  hint='<code>torch.randint</code> takes a low, a high and a shape tuple. Index <code>X</code> with <code>ix</code> first, then index <code>C</code>.',
  holes='''ix = torch.____(0, X.shape[____], (____,))
emb = C[X[____]] # (32, 3, 2)''',
  checks='''
_chk('ix holds 32 random row numbers across X', lambda: ix.shape == (32,) and 0 <= ix.min().item() and ix.max().item() < X.shape[0] and ix.max().item() >= 1000 and ix.unique().numel() > 1)
_chk('emb is 32 x 3 x 2', lambda: emb.shape == (32, 3, 2))
_chk('the loss is the cross-entropy of those 32 rows', lambda: _close(loss.item(), F.cross_entropy(torch.tanh(torch.cat(torch.unbind(C[X[ix]], 1), 1) @ W1 + b1) @ W2 + b2, Y[ix]).item(), 1e-4))
''')

D2_M = '# your code: lre, 1000 steps from -3 to 0, then lrs, 10 to the power of each'
D2_ANS = '''lre = torch.linspace(-3, 0, 1000)
lrs = 10**lre'''
V.step(kind='mac', id='d2', part='D', at='0:47:35', title='1,000 learning rates from 0.001 to 1',
  say='Make <code>lre</code>: 1000 exponents evenly spaced from -3 to 0. Then make <code>lrs</code>: 10 to the power of each one. The rates are spaced evenly on a log scale.',
  given=BASE, box=D2_M + '\n',
  blanks=[(D2_M, D2_ANS)],
  hint='<code>torch.linspace</code> takes the start, the end and the number of points. <code>**</code> works on a tensor too.',
  holes='''lre = torch.____(____, ____, ____)
lrs = ____**lre''',
  checks='''
_chk('there are 1000 rates', lambda: lrs.shape == (1000,))
_chk('the first rate is 0.001 and the last is 1', lambda: _close(lrs[0].item(), 0.001, 1e-7) and _close(lrs[-1].item(), 1.0, 1e-6))
_chk('the middle rate is about 0.0316', lambda: _close(lrs[500].item(), 10 ** (-3 + 3 * 500 / 999), 1e-5))
''')

D3_GIVEN = FULL + '\n' + D2_ANS
D3_BOX = '''lri = []
lossi = []
for i in range(1000):
    ix = torch.randint(0, X.shape[0], (32,))
    emb = C[X[ix]] # (32, 3, 2)
    h = torch.tanh(emb.view(-1, 6) @ W1 + b1) # (32, 100)
    logits = h @ W2 + b2 # (32, 27)
    loss = F.cross_entropy(logits, Y[ix])
''' + BACK + '''

    # your code: lr, the rate for step i, then update every parameter
    pass
    # your code: track stats: the exponent of this rate, and the loss as a number
    pass'''
D3_M1 = '    # your code: lr, the rate for step i, then update every parameter\n    pass'
D3_M2 = '    # your code: track stats: the exponent of this rate, and the loss as a number\n    pass'
D3_A1 = '''    lr = lrs[i]
    for p in parameters:
        p.data += -lr * p.grad'''
D3_A2 = '''    lri.append(lre[i])
    lossi.append(loss.item())'''
V.step(kind='mac', id='d3', part='D', at='0:49:12', title='Sweep the rate and track the loss',
  say='At step <code>i</code>, use the rate <code>lrs[i]</code> for the update. Keep the exponent of the rate and the loss, so a plot can show where the loss is lowest.',
  given=D3_GIVEN, box=D3_BOX,
  blanks=[(D3_M1, D3_A1), (D3_M2, D3_A2)],
  hint='The update is the one from part C with <code>lr</code> in place of 0.1. Append to <code>lri</code> and <code>lossi</code>.',
  holes='''    lr = lrs[____]
    for p in parameters:
        p.data += ____ * p.grad
    lri.append(lre[____])
    lossi.append(loss.____())''',
  checks='''
_chk('1000 rates and 1000 losses are tracked', lambda: len(lri) == 1000 and len(lossi) == 1000)
_chk('the last exponent is 0', lambda: _close(float(lri[-1]), 0.0, 1e-6))
_chk('the loss at the last step is about 5.88: a rate of 1 is too big', lambda: _close(lossi[-1], 5.8763537, 1e-2))
''')

# ---------- Part E: train, dev and test splits ----------
E1_GIVEN = 'import random\n' + WORDS40 + '\nbefore = list(words) # a copy, so the checks can see the shuffle'
E1_M = '# your code: shuffle words with seed 42, then n1 at 80% and n2 at 90% of the words'
E1_ANS = '''random.seed(42)
random.shuffle(words)
n1 = int(0.8*len(words))
n2 = int(0.9*len(words))'''
V.step(kind='here', id='e1', part='E', at='0:56:56', title='Shuffle the names and pick two cut points',
  say='Shuffle <code>words</code> with seed 42. Then set <code>n1</code> at 80% and <code>n2</code> at 90% of the number of words, as whole numbers.',
  given=E1_GIVEN, box=E1_M + '\n',
  blanks=[(E1_M, E1_ANS)],
  hint='<code>random.shuffle</code> changes the list in place. <code>int(...)</code> cuts off the fraction.',
  holes='''random.seed(____)
random.____(words)
n1 = int(____*len(words))
n2 = int(____*len(words))''',
  checks='''
_chk('n1 is 32 and n2 is 36 as ints for 40 names', lambda: type(n1) is int and type(n2) is int and n1 == 32 and n2 == 36)
def _seed42():
    _r = list(before)
    random.seed(42)
    random.shuffle(_r)
    return words == _r
_chk('words holds the same names shuffled with seed 42', _seed42)
''')

SPLIT = BASE + '''
import random

def build_dataset(words):
    X, Y = make_xy(words)
    return X, Y

random.seed(42)
random.shuffle(words)
n1 = int(0.8*len(words))
n2 = int(0.9*len(words))'''
E2_M = '# your code: Xtr, Ytr from the first 80%, Xdev, Ydev from the next 10%, Xte, Yte from the rest'
E2_ANS = '''Xtr, Ytr = build_dataset(words[:n1])
Xdev, Ydev = build_dataset(words[n1:n2])
Xte, Yte = build_dataset(words[n2:])'''
V.step(kind='mac', id='e2', part='E', at='0:57:28', title='Build the three splits',
  say='Call <code>build_dataset</code> three times. The train split gets the words before <code>n1</code>. The dev split gets the words from <code>n1</code> to <code>n2</code>, and the test split gets the rest.',
  given=SPLIT, box=E2_M + '\n',
  blanks=[(E2_M, E2_ANS)],
  hint='Slice the list of words. A slice with no end goes to the end of the list.',
  holes='''Xtr, Ytr = build_dataset(words[____])
Xdev, Ydev = build_dataset(words[____])
Xte, Yte = build_dataset(words[____])''',
  checks='''
_chk('the train split has 182625 examples', lambda: Xtr.shape == (182625, 3) and Ytr.shape == (182625,))
_chk('the dev split has 22655 examples', lambda: Xdev.shape == (22655, 3) and Ydev.shape == (22655,))
_chk('the test split has 22866 examples', lambda: Xte.shape == (22866, 3) and Yte.shape == (22866,))
''')

TRAIN_SPLIT = '''# 200 steps here. The video runs tens of thousands.
for i in range(200):
    ix = torch.randint(0, Xtr.shape[0], (32,))
    emb = C[Xtr[ix]] # (32, 3, 2)
    h = torch.tanh(emb.view(-1, 6) @ W1 + b1) # (32, 100)
    logits = h @ W2 + b2 # (32, 27)
    loss = F.cross_entropy(logits, Ytr[ix])
''' + BACK + '''
    for p in parameters:
        p.data += -0.1 * p.grad'''
E3_GIVEN = SPLIT + '\n' + E2_ANS + '\n' + PARAMS + '\n' + PLIST + '\n' + GRAD_ON + '\n' + TRAIN_SPLIT
E3_M = '# your code: dev_loss, the loss on the whole dev split, as a plain number'
E3_ANS = '''emb = C[Xdev]
h = torch.tanh(emb.view(-1, 6) @ W1 + b1)
logits = h @ W2 + b2
dev_loss = F.cross_entropy(logits, Ydev).item()'''
V.step(kind='mac', id='e3', part='E', at='0:59:39', title='The loss on the dev split',
  say='The net trained on the train split only. Run the forward pass on all of <code>Xdev</code> and compute the loss against <code>Ydev</code>.',
  given=E3_GIVEN, box=E3_M + '\n',
  blanks=[(E3_M, E3_ANS)],
  hint='This is the forward pass from part C with <code>Xdev</code> in place of the minibatch. <code>.item()</code> gives the number.',
  holes='''emb = C[____]
h = torch.tanh(emb.view(-1, 6) @ W1 + b1)
logits = h @ W2 + b2
dev_loss = F.cross_entropy(logits, ____).item()''',
  checks='''
_chk('dev_loss is a plain number', lambda: type(dev_loss) is float)
_chk('dev_loss is the loss of the net on all of the dev split', lambda: _close(dev_loss, F.cross_entropy(torch.tanh(torch.cat(torch.unbind(C[Xdev], 1), 1) @ W1 + b1) @ W2 + b2, Ydev).item(), 1e-4))
''')

# ---------- Part F: a bigger net, then sampling ----------
PARAMS10 = '''g = torch.Generator().manual_seed(2147483647) # for reproducibility
C = torch.randn((27, 10), generator=g)
W1 = torch.randn((30, 200), generator=g)
b1 = torch.randn(200, generator=g)
W2 = torch.randn((200, 27), generator=g)
b2 = torch.randn(27, generator=g)
parameters = [C, W1, b1, W2, b2] # 11897 parameters
for p in parameters:
    p.requires_grad = True'''
F_GIVEN = SPLIT + '\n' + E2_ANS + '\n' + PARAMS10
F1_BOX = '''ix = torch.randint(0, Xtr.shape[0], (32,))
# your code: emb, h and logits for the 10-D embeddings and 200 hidden neurons
loss = F.cross_entropy(logits, Ytr[ix])'''
F1_M = '# your code: emb, h and logits for the 10-D embeddings and 200 hidden neurons'
F1_ANS = '''emb = C[Xtr[ix]] # (32, 3, 10)
h = torch.tanh(emb.view(-1, 30) @ W1 + b1) # (32, 200)
logits = h @ W2 + b2 # (32, 27)'''
V.step(kind='mac', id='f1', part='F', at='1:07:21', title='The forward pass of the bigger net',
  say='Each character now has 10 numbers, so 3 characters give 30 inputs. Write the forward pass for this minibatch with the new sizes.',
  given=F_GIVEN, box=F1_BOX,
  blanks=[(F1_M, F1_ANS)],
  hint='The same three lines as before. Only the size in <code>view</code> changes: 3 times 10.',
  holes='''emb = C[Xtr[____]] # (32, 3, 10)
h = torch.tanh(emb.view(-1, ____) @ W1 + b1) # (32, 200)
logits = h @ ____ + ____ # (32, 27)''',
  checks='''
_chk('h is 32 x 200', lambda: h.shape == (32, 200))
_chk('logits is 32 x 27', lambda: logits.shape == (32, 27))
_chk('logits is h @ W2 + b2, with no tanh', lambda: torch.allclose(logits, h @ W2 + b2, atol=1e-5))
_chk('the loss matches a forward pass that PyTorch checks', lambda: _close(loss.item(), F.cross_entropy(torch.tanh(torch.cat(torch.unbind(C[Xtr[ix]], 1), 1) @ W1 + b1) @ W2 + b2, Ytr[ix]).item(), 1e-4))
''')

TRAIN10 = '''# 200 steps here. The video runs 200,000.
for i in range(200):
    ix = torch.randint(0, Xtr.shape[0], (32,))
    emb = C[Xtr[ix]] # (32, 3, 10)
    h = torch.tanh(emb.view(-1, 30) @ W1 + b1) # (32, 200)
    logits = h @ W2 + b2 # (32, 27)
    loss = F.cross_entropy(logits, Ytr[ix])
''' + BACK + '''
    for p in parameters:
        p.data += -0.1 * p.grad'''
F2_BOX = '''g = torch.Generator().manual_seed(2147483647 + 10)
samples = []
for _ in range(5):
    out = []
    context = [0] * block_size # initialize with all ...
    while True:
        # your code: probs, the net's probabilities for the next character after context
        pass
        ix = torch.multinomial(probs, num_samples=1, generator=g).item()
        context = context[1:] + [ix]
        out.append(ix)
        if ix == 0:
            break
    samples.append(''.join(itos[i] for i in out))'''
F2_M = "        # your code: probs, the net's probabilities for the next character after context\n        pass"
F2_ANS = '''        emb = C[torch.tensor([context])] # (1,block_size,d)
        h = torch.tanh(emb.view(1, -1) @ W1 + b1)
        logits = h @ W2 + b2
        probs = F.softmax(logits, dim=1)'''
V.step(kind='mac', id='f2', part='F', at='1:13:24', title='Sample names from the MLP',
  say='Run the net on one example: the current <code>context</code>. Turn its logits into <code>probs</code> with the softmax. The loop then draws the next character and shifts the context.',
  given=F_GIVEN + '\n' + TRAIN10, box=F2_BOX,
  blanks=[(F2_M, F2_ANS)],
  hint='Wrap <code>context</code> in a list to make a batch of one. <code>F.softmax</code> needs the dimension to normalise over.',
  holes='''        emb = C[torch.tensor([____])] # (1,block_size,d)
        h = torch.tanh(emb.view(1, ____) @ W1 + b1)
        logits = h @ W2 + b2
        probs = F.____(logits, dim=____)''',
  checks='''
def _ref():
    g = torch.Generator().manual_seed(2147483647 + 10)
    res = []
    with torch.no_grad():
        for _ in range(5):
            out, context = [], [0] * block_size
            while True:
                x = torch.cat(torch.unbind(C[torch.tensor([context])], 1), 1)
                p = (torch.tanh(x @ W1 + b1) @ W2 + b2).softmax(1)
                ix = torch.multinomial(p, num_samples=1, generator=g).item()
                context = context[1:] + [ix]
                out.append(ix)
                if ix == 0:
                    break
            res.append(''.join(itos[i] for i in out))
    return res
_chk('5 names, each one ends with .', lambda: len(samples) == 5 and all(s.endswith('.') for s in samples))
_chk('the names match the net with the same seed', lambda: samples == _ref())
''')

# ---------- Part G: train vs dev + LR decay ----------
G1_M = '# your code: compute train_loss and dev_loss inside torch.no_grad()'
G1_ANS = '''with torch.no_grad():
    emb = C[Xtr]
    h = torch.tanh(emb.view(-1, 6) @ W1 + b1)
    train_loss = F.cross_entropy(h @ W2 + b2, Ytr).item()
    emb = C[Xdev]
    h = torch.tanh(emb.view(-1, 6) @ W1 + b1)
    dev_loss = F.cross_entropy(h @ W2 + b2, Ydev).item()'''
V.step(kind='mac', id='g1', part='G', at='1:00:22', optional=True, title='Compare train_loss and dev_loss under torch.no_grad()',
  say='Compare <code>train_loss</code> and <code>dev_loss</code> side by side under <code>torch.no_grad()</code>. When both losses are nearly equal, the net is underfitting rather than overfitting, which justifies scaling up.',
  given=E3_GIVEN, box=G1_M + '\n',
  blanks=[(G1_M, G1_ANS)],
  hint='Wrap both forward passes in <code>with torch.no_grad():</code> and convert each loss to a plain float with <code>.item()</code>.',
  holes='''with torch.____():
    emb = C[____]
    h = torch.tanh(emb.view(-1, 6) @ W1 + b1)
    train_loss = F.cross_entropy(h @ W2 + b2, ____).item()
    emb = C[____]
    h = torch.tanh(emb.view(-1, 6) @ W1 + b1)
    dev_loss = F.cross_entropy(h @ W2 + b2, ____).item()''',
  checks='''
def _eval_ref(X, Y):
    with torch.no_grad():
        return F.cross_entropy(torch.tanh(C[X].view(-1, 6) @ W1 + b1) @ W2 + b2, Y).item()
_chk('train_loss and dev_loss are plain floats', lambda: type(train_loss) is float and type(dev_loss) is float)
_chk('train_loss matches the full training split', lambda: _close(train_loss, _eval_ref(Xtr, Ytr), 1e-4))
def _no_grad_both():
    _orig = F.cross_entropy
    _flags = []
    def _wrap(*a, **kw):
        _flags.append(torch.is_grad_enabled())
        return _orig(*a, **kw)
    _ns = dict(_g0)
    F.cross_entropy = _wrap
    try:
        exec(_src, _ns)
    finally:
        F.cross_entropy = _orig
    return len(_flags) >= 2 and not any(_flags)
_chk('dev_loss matches the full dev split (and no grad graph was built for either pass)', lambda: _close(dev_loss, _eval_ref(Xdev, Ydev), 1e-4) and not h.requires_grad and _no_grad_both())
''')

G2_BOX = '''torch.manual_seed(42)
lrs = []
for i in range(200):
    ix = torch.randint(0, Xtr.shape[0], (32,))
    emb = C[Xtr[ix]]
    h = torch.tanh(emb.view(-1, 30) @ W1 + b1)
    logits = h @ W2 + b2
    loss = F.cross_entropy(logits, Ytr[ix])
    for p in parameters:
        p.grad = None
    loss.backward()
    # your code: 2-stage LR decay (0.1 for i < 100, then 0.01), track in lrs, and update parameters
    pass
'''
G2_M = '    # your code: 2-stage LR decay (0.1 for i < 100, then 0.01), track in lrs, and update parameters\n    pass'
G2_ANS = '''    lr = 0.1 if i < 100 else 0.01
    lrs.append(lr)
    for p in parameters:
        p.data += -lr * p.grad'''
V.step(kind='mac', id='g2', part='G', at='1:09:40', optional=True, title='2-stage learning rate decay (0.1 -> 0.01)',
  say='Run a 2-stage learning rate schedule: use <code>lr = 0.1</code> for the first 100 steps (<code>i &lt; 100</code>), then decay to <code>0.01</code> for the last 100 steps. Append each <code>lr</code> to <code>lrs</code> and update every parameter.',
  given=F_GIVEN, box=G2_BOX,
  blanks=[(G2_M, G2_ANS)],
  hint='Use a conditional expression <code>0.1 if i &lt; 100 else 0.01</code>, then loop over <code>parameters</code> with <code>p.data += -lr * p.grad</code>.',
  holes='''    lr = ____ if i < ____ else ____
    lrs.append(____)
    for p in parameters:
        p.data += -____ * p.grad''',
  checks='''
_chk('lrs holds 100 steps at 0.1 followed by 100 steps at 0.01', lambda: len(lrs) == 200 and all(x == 0.1 for x in lrs[:100]) and all(x == 0.01 for x in lrs[100:]))
def _ref_decay():
    g2 = torch.Generator().manual_seed(2147483647)
    _C = torch.randn((27, 10), generator=g2)
    _W1 = torch.randn((30, 200), generator=g2)
    _b1 = torch.randn(200, generator=g2)
    _W2 = torch.randn((200, 27), generator=g2)
    _b2 = torch.randn(27, generator=g2)
    _ps = [_C, _W1, _b1, _W2, _b2]
    for _p in _ps:
        _p.requires_grad = True
    torch.manual_seed(42)
    for _i in range(200):
        _ix = torch.randint(0, Xtr.shape[0], (32,))
        _l = F.cross_entropy(torch.tanh(_C[Xtr[_ix]].view(-1, 30) @ _W1 + _b1) @ _W2 + _b2, Ytr[_ix])
        for _p in _ps:
            _p.grad = None
        _l.backward()
        _lr = 0.1 if _i < 100 else 0.01
        for _p in _ps:
            _p.data += -_lr * _p.grad
    return _C
_chk('parameters match a seeded 2-stage decay run (not constant 0.1)', lambda: torch.allclose(C, _ref_decay(), atol=1e-4))
''')
