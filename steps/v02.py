"""Video 2, makemore 1 (bigrams): 19 code-along steps from build-along 02-makemore-bigram step02 to step08.

Times come from those files and from the chapter transcripts. Reference code is Andrej Karpathy's (MIT).
The step ids a1 ... g2 are keys in the owner's saved code (db codealong/code): do not rename them.
"""
from ca_lib import Video, cut

V = Video(n=2, vid='PaCmpygFfXo', title='makemore 1: bigrams', folder='02-makemore-bigram')
V.part('A', 'Counting bigrams in a dict', 'step02_bigram_dict.py', '0:06:24')
V.part('B', 'Counting bigrams in a tensor', 'step03_bigram_tensor.py', '0:12:45')
V.part('C', 'Sampling names', 'step04_sampling.py', '0:24:02')
V.part('D', 'The loss: negative log likelihood', 'step05_loss.py', '0:50:14')
V.part('E', 'A neural net: one-hot inputs and softmax', 'step06_nn_forward.py', '1:02:57')
V.part('F', 'Backward pass and update', 'step07_nn_backward.py', '1:35:49')
V.part('G', 'Train on all bigrams, then sample', 'step08_nn_train.py', '1:42:56')

# ---------- Shared code ----------
# 'here' steps: the page cannot read names.txt, so the first names go inline.
WORDS10 = "words = ['emma', 'olivia', 'ava', 'isabella', 'sophia', 'charlotte', 'mia', 'amelia', 'harper', 'evelyn']"
WORDS40 = '''words = ['emma', 'olivia', 'ava', 'isabella', 'sophia', 'charlotte', 'mia', 'amelia', 'harper', 'evelyn',
         'abigail', 'emily', 'elizabeth', 'mila', 'ella', 'avery', 'sofia', 'camila', 'aria', 'scarlett',
         'victoria', 'madison', 'luna', 'grace', 'chloe', 'penelope', 'layla', 'riley', 'zoey', 'nora',
         'lily', 'eleanor', 'hannah', 'lillian', 'addison', 'aubrey', 'ellie', 'stella', 'natalie', 'zoe']'''
# On all of names.txt, sorted(list(set(''.join(words)))) gives the 26 letters a to z.
CHARS_HERE = "chars = list('abcdefghijklmnopqrstuvwxyz')  # what sorted(list(set(''.join(words)))) gives on names.txt"
STOI_ANS = '''stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}'''
STOI_HERE = CHARS_HERE + '\n' + STOI_ANS

# 'mac' steps: the working folder is build-along/02-makemore-bigram.
STOI = '''import torch
words = open('data/names.txt', 'r').read().splitlines()
chars = sorted(list(set(''.join(words))))
''' + STOI_ANS
COUNT_T = '''N = torch.zeros((27, 27), dtype=torch.int32)
for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        N[ix1, ix2] += 1'''
NORM = '''P = N.float()
P /= P.sum(1, keepdims=True)'''

# ---------- Part A: counting bigrams in a dict ----------
A1_BOX = '''pairs = []
for w in words:
    # your code: chs, the name as a list of characters with '<S>' before and '<E>' after
    # your code: add each pair (ch1, ch2) of neighbours in chs to pairs
    pass'''
A1_M1 = "    # your code: chs, the name as a list of characters with '<S>' before and '<E>' after"
A1_A1 = "    chs = ['<S>'] + list(w) + ['<E>']"
A1_M2 = '    # your code: add each pair (ch1, ch2) of neighbours in chs to pairs\n    pass'
A1_A2 = '''    for ch1, ch2 in zip(chs, chs[1:]):
        pairs.append((ch1, ch2))'''
V.step(kind='here', id='a1', part='A', at='0:06:52', title='Pairs of neighbours, with start and end tokens',
  say='Make <code>chs</code>: a start token, the letters of the name, then an end token. Then walk over each pair of neighbours in <code>chs</code> and append it to <code>pairs</code>.',
  given=WORDS10, box=A1_BOX,
  blanks=[(A1_M1, A1_A1), (A1_M2, A1_A2)],
  hint='Add lists with <code>+</code>. <code>zip</code> of a list and the same list shifted by one gives each pair of neighbours.',
  holes='''    chs = [____] + list(w) + [____]
    for ch1, ch2 in zip(chs, ____):
        pairs.append((____, ____))''',
  checks='''
_chk("the first pair is ('<S>', 'e'): emma starts with e", lambda: pairs[0] == ('<S>', 'e'))
_chk("the last pair is ('n', '<E>'): evelyn ends with n", lambda: pairs[-1] == ('n', '<E>'))
_chk('10 names give 67 pairs: one per letter, plus one per name', lambda: len(pairs) == 67)
''')

COUNT_DICT = '''b = {}
for w in words:
    chs = ['<S>'] + list(w) + ['<E>']
    for ch1, ch2 in zip(chs, chs[1:]):
        bigram = (ch1, ch2)
        b[bigram] = b.get(bigram, 0) + 1'''
A2_ANS = '        b[bigram] = b.get(bigram, 0) + 1'
A2_M = '        # your code: add 1 to the count of this bigram in b\n        pass'
V.step(kind='here', id='a2', part='A', at='0:09:25', title='Count each bigram in a dict',
  say='Add 1 to the count of <code>bigram</code> in the dict <code>b</code>. A bigram that is not in <code>b</code> yet starts at 0.',
  given=WORDS10, box=cut(COUNT_DICT, A2_ANS, A2_M),
  blanks=[(A2_M, A2_ANS)],
  hint='<code>b.get(key, 0)</code> gives the count, or 0 when the key is not there.',
  holes='        b[bigram] = b.____(bigram, ____) + 1',
  checks='''
_chk("('a', '<E>') is counted 7 times: 7 names end in a", lambda: b[('a', '<E>')] == 7)
_chk('the counts add up to 67 pairs', lambda: sum(b.values()) == 67)
''')

A3_M = '# your code: top, the items of b as a list, biggest count first'
A3_ANS = 'top = sorted(b.items(), key = lambda kv: -kv[1])'
V.step(kind='here', id='a3', part='A', at='0:11:35', title='Sort the bigrams, most common first',
  say='Make <code>top</code>: the (bigram, count) items of <code>b</code>, sorted so that the biggest count comes first.',
  given=WORDS10 + '\n' + COUNT_DICT, box=A3_M + '\n',
  blanks=[(A3_M, A3_ANS)],
  hint='<code>sorted</code> takes a <code>key</code> function. Each item is a pair, and the count is its second part. Sort on minus the count.',
  holes='top = sorted(b.____(), key = lambda kv: ____)',
  checks='''
_chk("the most common bigram is ('a', '<E>'), 7 times", lambda: top[0] == (('a', '<E>'), 7))
_chk('the counts go down the list', lambda: all(top[i][1] >= top[i+1][1] for i in range(len(top) - 1)))
_chk('every bigram is in the list once', lambda: len(top) == len(b))
''')

# ---------- Part B: counting bigrams in a tensor ----------
B1Z_M = '# your code: N, a 27 x 27 tensor of zeros that holds integers'
B1Z_ANS = 'N = torch.zeros((27, 27), dtype=torch.int32)'
V.step(kind='mac', id='b1', part='B', at='0:15:26', title='A 27 x 27 tensor of zero counts',
  say='Make <code>N</code>: a 27 by 27 tensor of zeros. Counts are whole numbers, so give it a 32-bit integer dtype. The loop below fills it.',
  given=STOI, box=cut(COUNT_T, B1Z_ANS, B1Z_M),
  blanks=[(B1Z_M, B1Z_ANS)],
  hint='<code>torch.zeros</code> takes the shape as a tuple and a <code>dtype</code> keyword.',
  holes='N = torch.____((____, ____), dtype=torch.____)',
  checks='''
_chk('N is 27 x 27 and holds 32-bit integers', lambda: tuple(N.shape) == (27, 27) and N.dtype == torch.int32)
_chk('the counts add up to 228146 pairs', lambda: N.sum().item() == 228146)
''')

B2S_M = "# your code: stoi from chars (a is 1, z is 26) with '.' at 0, then itos the other way"
V.step(kind='here', id='b2', part='B', at='0:16:49', title='Lookup tables stoi and itos',
  say='Make <code>stoi</code>, a dict from each character to an integer: a is 1 and z is 26. The token <code>\'.\'</code> is 0. Then make <code>itos</code>, the same dict turned around.',
  given=CHARS_HERE, box=B2S_M + '\n',
  blanks=[(B2S_M, STOI_ANS)],
  hint='<code>enumerate(chars)</code> gives (index, character) pairs, and the index starts at 0. A dict comprehension can swap the key and the value.',
  holes='''stoi = {s:____ for i,s in enumerate(____)}
stoi['.'] = ____
itos = {____:____ for s,i in stoi.items()}''',
  checks='''
_chk("stoi['a'] is 1 and stoi['z'] is 26", lambda: stoi['a'] == 1 and stoi['z'] == 26)
_chk("stoi['.'] is 0", lambda: stoi['.'] == 0)
_chk("itos[0] is '.' and itos[5] is 'e'", lambda: itos[0] == '.' and itos[5] == 'e')
_chk('both tables have 27 entries', lambda: len(stoi) == 27 and len(itos) == 27)
''')

B3_ANS = '''        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        N[ix1, ix2] += 1'''
B3_M = '        # your code: ix1 and ix2 from the two characters, then add 1 to that count in N\n        pass'
V.step(kind='mac', id='b3', part='B', at='0:17:42', title='Count bigrams in the tensor',
  say='Turn both characters into integers with <code>stoi</code>. Then add 1 to the count in row <code>ix1</code>, column <code>ix2</code> of <code>N</code>.',
  given=STOI, box=cut(COUNT_T, B3_ANS, B3_M),
  blanks=[(B3_M, B3_ANS)],
  hint='Index a 2D tensor with both numbers inside one pair of brackets.',
  holes='''        ix1 = ____[ch1]
        ix2 = ____[ch2]
        N[____, ____] += 1''',
  checks='''
_chk('N[0, 1] is 4410: names that start with a', lambda: N[0, 1].item() == 4410)
_chk('N[1, 0] is 6640: names that end with a', lambda: N[1, 0].item() == 6640)
_chk('the counts add up to 228146 pairs', lambda: N.sum().item() == 228146)
''')

# ---------- Part C: sampling ----------
# The counts N of part B. A list counts much faster than a tensor, so the run stays short.
GIVEN_N = STOI + '''
counts = [[0] * 27 for _ in range(27)]
for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        counts[stoi[ch1]][stoi[ch2]] += 1
N = torch.tensor(counts, dtype=torch.int32)'''
C1_M = '# your code: p, the first row of N as floats, divided by its sum'
C1_ANS = '''p = N[0].float()
p = p / p.sum()'''
V.step(kind='mac', id='c1', part='C', at='0:25:45', title='The first row as probabilities',
  say='Row 0 of <code>N</code> counts the first letter of every name. Make <code>p</code>: that row as floats, divided by its sum, so it adds up to 1.',
  given=GIVEN_N, box=C1_M + '\n',
  blanks=[(C1_M, C1_ANS)],
  hint='An integer tensor divides badly, so call <code>.float()</code> first. <code>.sum()</code> gives the total.',
  holes='''p = N[____].____()
p = p / p.____()''',
  checks='''
_chk('p adds up to 1', lambda: _close(p.sum().item(), 1.0, 1e-5))
_chk('p[1] is 4410 / 32033: the chance that a name starts with a', lambda: _close(p[1].item(), 4410 / 32033, 1e-6))
''')

C2_M = '# your code: ix, one index drawn from p with the generator g, as a plain int'
C2_ANS = 'ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()'
V.step(kind='mac', id='c2', part='C', at='0:26:32', title='Draw one character with torch.multinomial',
  say='Draw one index from the distribution <code>p</code>. Pass the seeded generator <code>g</code>, so the draw is the same each run. Turn the result into a plain int.',
  given=GIVEN_N + '\n' + C1_ANS, box='g = torch.Generator().manual_seed(2147483647)\n' + C2_M + '\n',
  blanks=[(C2_M, C2_ANS)],
  hint='<code>torch.multinomial</code> takes the probabilities, the number of samples, <code>replacement</code> and a <code>generator</code>. <code>.item()</code> gives the int.',
  holes='ix = torch.____(p, num_samples=____, replacement=True, generator=____).____()',
  checks='''
_chk('ix is a plain int', lambda: type(ix) is int)
_chk('ix is the draw that this seed gives', lambda: ix == torch.multinomial(p, 1, True, generator=torch.Generator().manual_seed(2147483647)).item())
''')

C3_GIVEN = '''import random
''' + WORDS40 + '\n' + STOI_HERE + '''
# counts as a list of 27 rows, as N is in the video
N = [[0] * 27 for _ in range(27)]
for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        N[stoi[ch1]][stoi[ch2]] += 1
random.seed(2147483647)'''
C3_BOX = '''names = []
for i in range(5):
    out = []
    ix = 0
    while True:
        # your code: draw the next ix from row ix of N, then append its character to out
        pass
        if ix == 0:
            break
    names.append(''.join(out))'''
C3_M = '        # your code: draw the next ix from row ix of N, then append its character to out\n        pass'
C3_ANS = '''        p = N[ix]
        ix = random.choices(range(27), weights=p)[0]
        out.append(itos[ix])'''
V.step(kind='here', id='c3', part='C', at='0:32:02', title='Sample a name, one character at a time',
  say='Draw the next index from row <code>ix</code> of the counts, then append its character. The loop stops when <code>.</code> comes back. Here <code>random.choices</code> stands in for <code>torch.multinomial</code>.',
  given=C3_GIVEN, box=C3_BOX,
  blanks=[(C3_M, C3_ANS)],
  hint='The current row is <code>N[ix]</code>. <code>random.choices(population, weights=...)</code> returns a list with one item. <code>itos</code> turns the index back into a character.',
  holes='''        p = N[____]
        ix = random.choices(range(27), weights=____)[0]
        out.append(____[ix])''',
  checks='''
_chk('every name ends with the . token', lambda: all(n.endswith('.') for n in names))
_chk('every pair in every name was seen in the data', lambda: all(n and all(N[stoi[a]][stoi[c]] > 0 for a, c in zip('.' + n, n)) for n in names))
_chk('sampling draws 5 varied names (not one repeated greedy pick)', lambda: len(names) == 5 and len(set(names)) > 1)
''')

C4_M = '# your code: P, the counts N as floats, with each row divided by its own sum'
V.step(kind='mac', id='c4', part='C', at='0:38:08', title='Normalise every row at once',
  say='Make <code>P</code>: <code>N</code> as floats, with each row divided by the sum of that row. Keep the summed dimension, so that broadcasting divides along rows.',
  given=GIVEN_N, box=C4_M + '\n',
  blanks=[(C4_M, NORM)],
  hint='Sum over dimension 1 to get one total per row. Without <code>keepdims=True</code> the shape is (27,), and the division goes down the columns.',
  holes='''P = N.____()
P /= P.sum(____, keepdims=____)''',
  checks='''
_chk('every row of P adds up to 1', lambda: torch.allclose(P.sum(1), torch.ones(27)))
_chk('P[0, 1] is 4410 / 32033', lambda: _close(P[0, 1].item(), 4410 / 32033, 1e-6))
''')

# ---------- Part D: the loss ----------
D1_BOX = '''log_likelihood = 0.0
n = 0
for w in words[:3]:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        # your code: add the log of this pair's probability to log_likelihood, and count it in n
        pass
nll = -log_likelihood
loss = nll/n'''
D1_M = "        # your code: add the log of this pair's probability to log_likelihood, and count it in n\n        pass"
D1_ANS = '''        prob = P[ix1, ix2]
        logprob = torch.log(prob)
        log_likelihood += logprob
        n += 1'''
V.step(kind='mac', id='d1', part='D', at='0:55:42', title='Add up the log likelihood of every bigram',
  say='Take the log of the probability of this pair in <code>P</code>, and add it to <code>log_likelihood</code>. Add 1 to <code>n</code>. As in the video, this runs on the first 3 names.',
  given=GIVEN_N + '\n' + NORM, box=D1_BOX,
  blanks=[(D1_M, D1_ANS)],
  hint='A log of a product is the sum of the logs, so add one log for each pair. <code>torch.log</code> works on a one-number tensor.',
  holes='''        prob = P[____, ____]
        logprob = torch.____(prob)
        log_likelihood += ____
        n += ____''',
  checks='''
def _ref():
    xs = [stoi[c] for w in words[:3] for c in '.' + w]
    ys = [stoi[c] for w in words[:3] for c in w + '.']
    return -torch.log(P[xs, ys]).mean().item()
_chk('n counts the 16 pairs of emma, olivia and ava', lambda: n == 16)
_chk('the average negative log likelihood is about 2.4241', lambda: _close(loss.item(), _ref(), 1e-5))
''')

D2_GIVEN = 'import math\n' + GIVEN_N + '''

def evaluate(P, words):
    log_likelihood = 0.0
    n = 0
    for w in words:
        chs = ['.'] + list(w) + ['.']
        for ch1, ch2 in zip(chs, chs[1:]):
            prob = P[stoi[ch1], stoi[ch2]]
            log_likelihood += torch.log(prob)
            n += 1
    return (-log_likelihood/n).item()'''
D2_M = '# your code: P, the counts N plus 1 fake count each, as floats'
D2_BOX = D2_M + '\nP /= P.sum(1, keepdims=True)\n'
V.step(kind='mac', id='d2', part='D', at='1:01:53', title='Smoothing: add a fake count of 1',
  say='The pair jq is never in the data, so <code>andrejq</code> gets an infinite loss. Add 1 to every count before you make <code>P</code>. The next line normalises the rows.',
  given=D2_GIVEN, box=D2_BOX,
  blanks=[(D2_M, 'P = (N+1).float()')],
  hint='Adding a number to a tensor adds it to every entry. Then turn the result into floats.',
  holes='P = (N____).____()',
  checks='''
_chk("the loss of 'andrejq' is now a finite number", lambda: math.isfinite(evaluate(P, ['andrejq'])))
_chk('the chance of q after j is 1 over (the j row total + 27)', lambda: _close(P[stoi['j'], stoi['q']].item(), 1 / (N[stoi['j']].sum().item() + 27), 1e-7))
''')

# ---------- Part E: a neural net ----------
E1_BOX = '''xs, ys = [], []
for w in words[:1]:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        # your code: put the input ix1 in xs and the label ix2 in ys
        pass'''
E1_M = '        # your code: put the input ix1 in xs and the label ix2 in ys\n        pass'
E1_ANS = '''        xs.append(ix1)
        ys.append(ix2)'''
V.step(kind='here', id='e1', part='E', at='1:05:26', title='The training set: inputs xs, labels ys',
  say='Each bigram is one example. The first character is the input, and the next character is the label. Append each to its list.',
  given=WORDS10 + '\n' + STOI_HERE, box=E1_BOX,
  blanks=[(E1_M, E1_ANS)],
  hint='Two <code>append</code> calls: the input index goes to <code>xs</code>, the label index goes to <code>ys</code>.',
  holes='''        xs.____(ix1)
        ys.____(ix2)''',
  checks='''
_chk('xs is [0, 5, 13, 13, 1]: . e m m a', lambda: xs == [0, 5, 13, 13, 1])
_chk('ys is [5, 13, 13, 1, 0]: e m m a .', lambda: ys == [5, 13, 13, 1, 0])
''')

EMMA = STOI + '''
import torch.nn.functional as F
xs, ys = [], []
for w in words[:1]:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        xs.append(stoi[ch1])
        ys.append(stoi[ch2])
xs = torch.tensor(xs)
ys = torch.tensor(ys)'''
E2_M = '# your code: xenc, xs as one-hot rows of 27 floats'
E2_ANS = 'xenc = F.one_hot(xs, num_classes=27).float()'
V.step(kind='mac', id='e2', part='E', at='1:10:44', title='One-hot encode the inputs',
  say='A net cannot take an index as it is. Make <code>xenc</code>: each index in <code>xs</code> as a row of 27 numbers, a 1 at that index and 0 elsewhere. Make it float.',
  given=EMMA, box=E2_M + '\n',
  blanks=[(E2_M, E2_ANS)],
  hint='<code>F.one_hot</code> takes the tensor and <code>num_classes</code>. It gives integers, so cast the result.',
  holes='xenc = F.____(xs, num_classes=____).____()',
  checks='''
_chk('xenc has 5 rows of 27', lambda: xenc.shape == (5, 27))
_chk('xenc holds floats', lambda: xenc.dtype == torch.float32)
_chk('the 1 in each row is at the input index', lambda: torch.equal(xenc.argmax(1), xs) and xenc.sum().item() == 5)
''')

E3_GIVEN = EMMA + '''
g = torch.Generator().manual_seed(2147483647)
W = torch.randn((27, 27), generator=g)
xenc = F.one_hot(xs, num_classes=27).float()'''
E3_M = '# your code: logits, counts and probs (the softmax)'
E3_ANS = '''logits = xenc @ W
counts = logits.exp()
probs = counts / counts.sum(1, keepdims=True)'''
V.step(kind='mac', id='e3', part='E', at='1:20:57', title='Forward pass: logits, then softmax',
  say='Multiply the inputs by <code>W</code> to get <code>logits</code>, read as log-counts. Take the exponent to get <code>counts</code>. Normalise each row to get <code>probs</code>.',
  given=E3_GIVEN, box=E3_M + '\n',
  blanks=[(E3_M, E3_ANS)],
  hint='<code>@</code> is matrix multiply. The row normalisation is the same as for <code>P</code> in part C.',
  holes='''logits = xenc ____ W
counts = logits.____()
probs = counts / counts.sum(____, keepdims=True)''',
  checks='''
_chk('probs has 5 rows of 27', lambda: probs.shape == (5, 27))
_chk('each row of probs adds up to 1', lambda: torch.allclose(probs.sum(1), torch.ones(5)))
_chk('probs is the softmax of the inputs times W', lambda: torch.allclose(probs, F.softmax(xenc @ W, dim=1)))
''')

# ---------- Part F: backward and update ----------
F1_GIVEN = E3_GIVEN + '\n' + E3_ANS
F1_M = '# your code: loss, minus the mean log probability of the right label in each row'
F1_ANS = 'loss = -probs[torch.arange(5), ys].log().mean()'
V.step(kind='mac', id='f1', part='F', at='1:37:29', title='The loss in one line',
  say='From each row of <code>probs</code>, take the probability of the right label in <code>ys</code>. Take the log, then the mean, then the minus.',
  given=F1_GIVEN, box=F1_M + '\n',
  blanks=[(F1_M, F1_ANS)],
  hint='Index with two tensors: the row numbers 0 to 4 from <code>torch.arange</code>, and the labels.',
  holes='loss = -probs[torch.____(5), ____].log().____()',
  checks='''
_chk('loss is a single number', lambda: loss.dim() == 0)
_chk('loss matches the cross-entropy that PyTorch computes', lambda: _close(loss.item(), F.cross_entropy(xenc @ W, ys).item(), 1e-5))
''')

F2_GIVEN = EMMA + '''
g = torch.Generator().manual_seed(2147483647)
W = torch.randn((27, 27), generator=g, requires_grad=True)'''
F2_BOX = '''for k in range(10):
    # forward pass
    xenc = F.one_hot(xs, num_classes=27).float()
    logits = xenc @ W
    counts = logits.exp()
    probs = counts / counts.sum(1, keepdims=True)
    loss = -probs[torch.arange(5), ys].log().mean()

    # your code: backward pass and update (reset the grad, backward, step 0.1)
    pass'''
F2_M = '    # your code: backward pass and update (reset the grad, backward, step 0.1)\n    pass'
F2_ANS = '''    W.grad = None
    loss.backward()
    W.data += -0.1 * W.grad'''
V.step(kind='mac', id='f2', part='F', at='1:41:37', title='Backward and update, 10 times',
  say='Reset the gradient of <code>W</code>, then run backward from the loss. Then move <code>W.data</code> a step of 0.1 against its gradient.',
  given=F2_GIVEN, box=F2_BOX,
  blanks=[(F2_M, F2_ANS)],
  hint='Setting the grad to <code>None</code> resets it. A step against the gradient means minus the rate times the grad.',
  holes='''    W.grad = ____
    loss.____()
    W.data += ____ * W.grad''',
  checks='''
_chk('W has a gradient', lambda: W.grad is not None)
_chk('the loss at step 10 is 3.5900, down from 3.7693', lambda: _close(loss.item(), 3.5900159, 1e-4))
''')

# ---------- Part G: train on all bigrams ----------
ALL = STOI + '''
import torch.nn.functional as F
xs, ys = [], []
for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        xs.append(stoi[ch1])
        ys.append(stoi[ch2])
xs = torch.tensor(xs)
ys = torch.tensor(ys)
num = xs.nelement()

g = torch.Generator().manual_seed(2147483647)
W = torch.randn((27, 27), generator=g, requires_grad=True)'''
TRAIN = '''# 20 steps here. The video runs 200.
for k in range(20):
    xenc = F.one_hot(xs, num_classes=27).float()
    logits = xenc @ W
    counts = logits.exp()
    probs = counts / counts.sum(1, keepdims=True)
    loss = -probs[torch.arange(num), ys].log().mean() + 0.01*(W**2).mean()
    W.grad = None
    loss.backward()
    W.data += -50 * W.grad'''
G1_ANS = '    loss = -probs[torch.arange(num), ys].log().mean() + 0.01*(W**2).mean()'
G1_M = '    # your code: loss, the mean NLL of the labels plus 0.01 times the mean of W squared\n    pass'
V.step(kind='mac', id='g1', part='G', at='1:53:02', title='The loss with regularisation',
  say='Write the loss on all <code>num</code> examples. Add a regularisation term: 0.01 times the mean of <code>W</code> squared. It pulls the weights towards 0, like fake counts do.',
  given=ALL, box=cut(TRAIN, G1_ANS, G1_M),
  blanks=[(G1_M, G1_ANS)],
  hint='The first part is the loss from part F, with <code>num</code> rows. <code>W**2</code> squares each weight.',
  holes='    loss = -probs[torch.arange(____), ys].log().mean() + ____*(W**____).mean()',
  checks='''
_chk('the loss at step 20 is 2.5887', lambda: _close(loss.item(), 2.5886810, 1e-3))
_chk('the trained W gives a data loss of 2.5727', lambda: _close(F.cross_entropy(F.one_hot(xs, num_classes=27).float() @ W, ys).item(), 2.5726812, 1e-3))
''')

G2_BOX = '''g = torch.Generator().manual_seed(2147483647)
samples = []
for i in range(5):
    out = []
    ix = 0
    while True:
        # your code: p, the net's probabilities for the character after ix
        pass
        ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        out.append(itos[ix])
        if ix == 0:
            break
    samples.append(''.join(out))'''
G2_M = "        # your code: p, the net's probabilities for the character after ix\n        pass"
G2_ANS = '''        xenc = F.one_hot(torch.tensor([ix]), num_classes=27).float()
        logits = xenc @ W
        counts = logits.exp()
        p = counts / counts.sum(1, keepdims=True)'''
V.step(kind='mac', id='g2', part='G', at='1:54:33', title='Sample names from the net',
  say='Run the net on one input: the index <code>ix</code>, one-hot encoded. Turn its logits into the probabilities <code>p</code> with the softmax. The loop then draws from <code>p</code>.',
  given=ALL + '\n' + TRAIN, box=G2_BOX,
  blanks=[(G2_M, G2_ANS)],
  hint='This is the forward pass of part E for a batch of one. Wrap <code>ix</code> in a list before you make a tensor.',
  holes='''        xenc = F.one_hot(torch.tensor([____]), num_classes=27).float()
        logits = xenc @ ____
        counts = logits.____()
        p = counts / counts.sum(1, keepdims=____)''',
  checks='''
def _ref():
    g = torch.Generator().manual_seed(2147483647)
    res = []
    for i in range(5):
        out, ix = [], 0
        while True:
            p = F.softmax(F.one_hot(torch.tensor([ix]), num_classes=27).float() @ W, dim=1)
            ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
            out.append(itos[ix])
            if ix == 0:
                break
        res.append(''.join(out))
    return res
_chk('5 names, each one ends with .', lambda: len(samples) == 5 and all(s.endswith('.') for s in samples))
_chk('the names match a softmax of the net with the same seed', lambda: samples == _ref())
''')
