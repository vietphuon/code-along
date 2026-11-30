"""Video 8 on the page (build-along folder 09-gpt-tokenizer): 18 code-along steps from step01 to step07.

Times come from the build-along step files and the chapter transcripts. Reference code is Andrej Karpathy's (MIT).
The step ids a1 ... g2 are keys in the owner's saved code: do not rename them.
Parts A to D are plain Python ('here'). Parts E, F and G need regex or tiktoken ('mac').
The training text is one short inline sentence pair, with 10 merges instead of the video's 20, so Brython stays fast.
"""
from ca_lib import Video, cut

V = Video(n=8, vid='zduSFxRajkE', title='GPT tokenizer', folder='09-gpt-tokenizer')
V.part('A', 'Strings, code points and UTF-8 bytes', 'step01_unicode_bytes.py', '0:14:56')
V.part('B', 'Count pairs and merge the top pair', 'step02_get_stats_merge.py', '0:27:03')
V.part('C', 'The BPE training loop', 'step03_train_bpe.py', '0:34:58')
V.part('D', 'decode and encode', 'step04_decode_encode.py', '0:42:48')
V.part('E', 'The GPT-2 regex split and tiktoken', 'step05_regex_split.py', '0:57:37')
V.part('F', 'Special tokens', 'step06_special_tokens.py', '1:18:26')
V.part('G', 'minbpe: train and encode chunk by chunk', 'step07_minbpe.py', '1:25:29')

# ---------- Reference code, as in build-along 09-gpt-tokenizer ----------
KOREAN = 's = "안녕하세요 👋 (hello in Korean!)"'
TEXT = 'text = "the cat sat on the mat. the cat ate the rat, then the rat sat on the hat. 안녕하세요 👋"'
TOKENS = '''tokens = text.encode("utf-8")
tokens = list(map(int, tokens))'''
GET_STATS = '''def get_stats(ids):
    counts = {}
    for pair in zip(ids, ids[1:]):  # iterate consecutive elements
        counts[pair] = counts.get(pair, 0) + 1
    return counts'''
MERGE = '''def merge(ids, pair, idx):
    newids = []
    i = 0
    while i < len(ids):
        # if not at the very last position AND the pair matches, replace it
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids'''
SETUP = '''vocab_size = 266  # the video uses 276 on a longer text
num_merges = vocab_size - 256
ids = list(tokens)  # copy so we don't destroy the original list'''
TRAIN = '''merges = {}  # (int, int) -> int
for i in range(num_merges):
    stats = get_stats(ids)
    pair = max(stats, key=stats.get)
    idx = 256 + i
    ids = merge(ids, pair, idx)
    merges[pair] = idx'''
# The merges that TRAIN learns on TEXT, written out so part D has no training run
MERGES = '''# the 10 merges that part C learned on this text
merges = {(97, 116): 256, (116, 104): 257, (257, 101): 258, (258, 32): 259, (256, 32): 260,
          (32, 259): 261, (110, 261): 262, (99, 260): 263, (115, 260): 264, (264, 111): 265}'''
VOCAB = '''vocab = {idx: bytes([idx]) for idx in range(256)}
for (p0, p1), idx in merges.items():
    vocab[idx] = vocab[p0] + vocab[p1]'''
DECODE = '''def decode(ids):
    # given ids (list of integers), return Python string
    tokens = b"".join(vocab[idx] for idx in ids)
    text = tokens.decode("utf-8", errors="replace")
    return text'''
ENCODE = '''def encode(text):
    # given a string, return list of integers (the tokens)
    tokens = list(text.encode("utf-8"))
    while len(tokens) >= 2:
        stats = get_stats(tokens)
        pair = min(stats, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break  # nothing else can be merged
        idx = merges[pair]
        tokens = merge(tokens, pair, idx)
    return tokens'''
PART_B = TEXT + '\n' + TOKENS + '\n\n' + GET_STATS + '\n\n' + MERGE
PART_D = TEXT + '\n\n' + GET_STATS + '\n\n' + MERGE + '\n\n' + MERGES

# A hidden reference for the training checks: the same algorithm, written another way
REF_TRAIN = '''
def _ref_train(toks, n):
    out, cur = {}, list(toks)
    for k in range(n):
        c = {}
        for a, b in zip(cur, cur[1:]):
            c[(a, b)] = c.get((a, b), 0) + 1
        best = max(c, key=c.get)
        out[best] = 256 + k
        cur = merge(cur, best, 256 + k)
    return out, cur
'''

# ---------- Part A: strings, code points and bytes ----------
A1_ANS = 'cps = [ord(x) for x in s]'
A1_MARK = '# your code: cps, the code point of every character in s'
V.step(kind='here', id='a1', part='A', at='0:17:30', title='The code point of every character',
  say='A Python string is a list of Unicode code points. Make the list <code>cps</code> with the code point of each character in <code>s</code>.',
  given=KOREAN,
  box=cut(A1_ANS, A1_ANS, A1_MARK),
  blanks=[(A1_MARK, A1_ANS)],
  hint='<code>ord()</code> gives the code point of one character. Use a list comprehension over the string.',
  holes='cps = [____(x) for x in ____]',
  checks='''
_chk('cps has one number for each character', lambda: len(cps) == len(s))
_chk('the first Korean syllable is code point 50504', lambda: cps[0] == 50504)
_chk('the waving hand emoji is code point 128075', lambda: 128075 in cps)
''')

A2_ANS = 'b = list(s.encode("utf-8"))'
A2_MARK = '# your code: b, the UTF-8 bytes of s as a list of integers'
V.step(kind='here', id='a2', part='A', at='0:20:06', title='Encode the string to UTF-8 bytes',
  say='Encode <code>s</code> with UTF-8 and turn the bytes into a list of integers <code>b</code>. Each Korean syllable takes 3 bytes.',
  given=KOREAN,
  box=cut(A2_ANS, A2_ANS, A2_MARK),
  blanks=[(A2_MARK, A2_ANS)],
  hint='Strings have an <code>.encode()</code> method that takes the name of the encoding. <code>list()</code> of a bytes object gives integers.',
  holes='b = ____(s.____("utf-8"))',
  checks='''
_chk('b is a list of integers from 0 to 255', lambda: isinstance(b, list) and all(0 <= x < 256 for x in b))
_chk('the first syllable is the 3 bytes 236, 149, 136', lambda: b[:3] == [236, 149, 136])
_chk('the 26 characters take 39 bytes', lambda: len(b) == 39)
''')

# ---------- Part B: count pairs, merge the top pair ----------
B1_MARK = '# your code: tokens, the text as a list of byte values'
V.step(kind='here', id='b1', part='B', at='0:27:17', title='Turn the text into a list of byte values',
  say='Encode <code>text</code> to UTF-8 bytes. Then turn them into a list of integers called <code>tokens</code>.',
  given=TEXT,
  box=cut(TOKENS, TOKENS, B1_MARK),
  blanks=[(B1_MARK, TOKENS)],
  hint='Strings have a method that gives their bytes in an encoding. Then turn each byte into an int, with <code>map</code> or a comprehension.',
  holes='''tokens = text.____("utf-8")
tokens = list(map(____, tokens))''',
  checks='''
_chk('tokens is a list of integers', lambda: isinstance(tokens, list) and all(isinstance(x, int) for x in tokens))
_chk('the 81 characters give 94 bytes matching UTF-8', lambda: len(tokens) == 94 and tokens == list(text.encode('utf-8')))
_chk('the first byte is 116, the letter t', lambda: tokens[0] == 116)
''')

B2_ANS = '''    for pair in zip(ids, ids[1:]):  # iterate consecutive elements
        counts[pair] = counts.get(pair, 0) + 1'''
B2_MARK = '    # your code: count each consecutive pair in ids\n    pass'
V.step(kind='here', id='b2', part='B', at='0:28:40', title='get_stats: count each consecutive pair',
  say='Fill in <code>get_stats</code>. Go over each pair of neighbours in <code>ids</code> and add 1 to its count in <code>counts</code>.',
  given=TEXT + '\n' + TOKENS,
  box=cut(GET_STATS, B2_ANS, B2_MARK),
  blanks=[(B2_MARK, B2_ANS)],
  hint='<code>zip</code> of a list and the same list shifted by one gives the neighbour pairs. Then count as in the bigram video.',
  holes='''    for pair in zip(ids, ____):
        counts[pair] = counts.____(pair, 0) + 1''',
  checks='''
_chk('[1, 2, 3, 1, 2] gives (1, 2) twice, (2, 3) once and (3, 1) once', lambda: get_stats([1, 2, 3, 1, 2]) == {(1, 2): 2, (2, 3): 1, (3, 1): 1})
_chk('the 94 tokens give 93 pairs in all', lambda: sum(get_stats(tokens).values()) == 93)
_chk("the pair 'a', 't' comes 9 times", lambda: get_stats(tokens)[(97, 116)] == 9)
''')

B3_ANS = 'top_pair = max(stats, key=stats.get)'
B3_MARK = '# your code: top_pair, the most common pair'
V.step(kind='here', id='b3', part='B', at='0:30:34', title='Find the most common pair',
  say='Find the pair with the highest count in <code>stats</code>. Call it <code>top_pair</code>.',
  given=PART_B.split('\n\ndef merge')[0],
  box='stats = get_stats(tokens)\n' + B3_MARK,
  blanks=[(B3_MARK, B3_ANS)],
  hint='<code>max</code> over a dict goes over its keys. Give it a <code>key</code> function that looks up the count.',
  holes='top_pair = max(stats, key=____)',
  checks='''
_chk('top_pair has the highest count', lambda: stats[top_pair] == max(stats.values()))
_chk("top_pair is 'a', 't'", lambda: top_pair == (97, 116))
''')

B4_ANS = '''    while i < len(ids):
        # if not at the very last position AND the pair matches, replace it
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1'''
B4_MARK = '    # your code: the while loop that swaps each match of pair for idx\n    pass'
V.step(kind='here', id='b4', part='B', at='0:31:45', title='merge: swap each match of the pair for a new id',
  say='Walk along <code>ids</code> with the index <code>i</code>. Where the two items at <code>i</code> match <code>pair</code>, append <code>idx</code> and skip 2. Otherwise copy one item and step 1.',
  given=TEXT + '\n' + TOKENS,
  box=cut(MERGE, B4_ANS, B4_MARK),
  blanks=[(B4_MARK, B4_ANS)],
  hint='Use a <code>while</code> loop, not a <code>for</code> loop, because a match moves <code>i</code> by 2. Check that <code>i</code> is not the last index before you look at <code>ids[i + 1]</code>.',
  holes='''    while i < ____:
        if i < len(ids) - 1 and ids[i] == ____ and ids[i + 1] == ____:
            newids.append(____)
            i += ____
        else:
            newids.append(____)
            i += 1''',
  checks='''
_chk('[5, 6, 6, 7, 9, 1] with (6, 7) as 99 gives [5, 6, 99, 9, 1]', lambda: merge([5, 6, 6, 7, 9, 1], (6, 7), 99) == [5, 6, 99, 9, 1])
_chk('[1, 2, 1, 2] with (1, 2) as 9 gives [9, 9]', lambda: merge([1, 2, 1, 2], (1, 2), 9) == [9, 9])
_chk('overlapping identical pairs merge left-to-right: [1, 1, 1] -> [9, 1]', lambda: merge([1, 1, 1], (1, 1), 9) == [9, 1])
_chk('a lone last item is kept', lambda: merge([1, 2, 3], (3, 4), 9) == [1, 2, 3])
_chk("merging 'a', 't' in the text makes 94 tokens into 85", lambda: len(merge(tokens, (97, 116), 256)) == 85)
''')

# ---------- Part C: the training loop ----------
C1_MARK = '# your code: vocab_size, num_merges and a copy of tokens called ids'
V.step(kind='here', id='c1', part='C', at='0:36:08', title='Pick the vocab size and copy the tokens',
  say='Set <code>vocab_size</code> to 266, so we make 10 new tokens. Work out <code>num_merges</code>. Make <code>ids</code> a copy of <code>tokens</code>.',
  given=PART_B,
  box=C1_MARK,
  blanks=[(C1_MARK, SETUP)],
  hint='The 256 byte values are already tokens. Each merge adds one more. <code>list(...)</code> makes a new list.',
  holes='''vocab_size = ____
num_merges = vocab_size - ____
ids = ____(tokens)''',
  checks='''
_chk('num_merges is 10', lambda: num_merges == 10)
_chk('ids has the same values as tokens', lambda: ids == tokens)
_chk('ids is a copy, not the same list', lambda: ids is not tokens)
''')

C2_ANS = '''    stats = get_stats(ids)
    pair = max(stats, key=stats.get)
    idx = 256 + i
    ids = merge(ids, pair, idx)
    merges[pair] = idx'''
C2_MARK = '    # your code: count, pick the top pair, merge it into a new id, and save the merge\n    pass'
V.step(kind='here', id='c2', part='C', at='0:36:42', title='The training loop: merge the top pair again and again',
  say='In each round, count the pairs in <code>ids</code> and pick the top one. Merge it into the new id <code>256 + i</code>. Save the merge in <code>merges</code>.',
  given=PART_B + '\n\n' + SETUP,
  box=cut(TRAIN, C2_ANS, C2_MARK),
  blanks=[(C2_MARK, C2_ANS)],
  hint='Use <code>get_stats</code>, then <code>max</code> as in part B, then <code>merge</code>. The key in <code>merges</code> is the pair and the value is the new id.',
  holes='''    stats = get_stats(____)
    pair = max(stats, key=____)
    idx = ____ + i
    ids = merge(ids, ____, ____)
    merges[____] = idx''',
  checks=REF_TRAIN + '''
_chk('there are 10 merges', lambda: len(merges) == 10)
_chk("the first merge is 'a', 't' into 256", lambda: merges.get((97, 116)) == 256)
_chk('the merges match a reference run', lambda: merges == _ref_train(tokens, 10)[0])
_chk('ids is the merged text', lambda: ids == _ref_train(tokens, 10)[1])
''')

C3_ANS = 'ratio = len(tokens) / len(ids)'
C3_MARK = '# your code: ratio, the compression ratio'
V.step(kind='here', id='c3', part='C', at='0:38:44', title='The compression ratio',
  say='Work out the compression ratio: the number of bytes before training, divided by the number of tokens after it. Call it <code>ratio</code>.',
  given=PART_B + '\n\n' + SETUP + '\n' + TRAIN,
  box=C3_MARK,
  blanks=[(C3_MARK, C3_ANS)],
  hint='<code>tokens</code> holds the bytes and <code>ids</code> holds the merged tokens.',
  holes='ratio = len(____) / len(____)',
  checks='''
_chk('94 bytes become 46 tokens: a ratio of about 2.04', lambda: _close(ratio, 94 / 46, 1e-9))
''')

# ---------- Part D: decode and encode ----------
D1_MARK = '# your code: vocab, from id to bytes'
V.step(kind='here', id='d1', part='D', at='0:43:21', title='Build the vocab from the merges',
  say='Make <code>vocab</code>, a dict from each id to its bytes. Ids 0 to 255 are single bytes. Each merged id is the bytes of its two children joined.',
  given=PART_D,
  box=D1_MARK,
  blanks=[(D1_MARK, VOCAB)],
  hint='<code>bytes([65])</code> is one byte. Go over the merges in the order they were made, so the children are always in the vocab already.',
  holes='''vocab = {idx: ____ for idx in range(256)}
for (p0, p1), idx in merges.____():
    vocab[idx] = ____ + ____''',
  checks='''
_chk('there are 266 tokens', lambda: len(vocab) == 266)
_chk('id 104 is the byte h', lambda: vocab[104] == b'h')
_chk("id 256 is 'at'", lambda: vocab[256] == b'at')
_chk("id 265 is 'sat o'", lambda: vocab[265] == b'sat o')
''')

D2_ANS = '''    tokens = b"".join(vocab[idx] for idx in ids)
    text = tokens.decode("utf-8", errors="replace")'''
D2_MARK = '    # your code: join the bytes of each id, then decode them to text\n    pass'
V.step(kind='here', id='d2', part='D', at='0:44:51', title='decode: from ids to text',
  say='Join the bytes of each id. Then decode them as UTF-8. Bytes that are not valid UTF-8 must turn into the replacement character, not an error.',
  given=PART_D + '\n\n' + VOCAB,
  box=cut(DECODE, D2_ANS, D2_MARK),
  blanks=[(D2_MARK, D2_ANS)],
  hint='<code>b"".join(...)</code> joins bytes. The <code>.decode()</code> method of bytes takes an <code>errors</code> argument.',
  holes='''    tokens = b"".____(vocab[idx] for idx in ids)
    text = tokens.decode("utf-8", errors=____)''',
  checks='''
_chk("[104, 105] decodes to 'hi'", lambda: decode([104, 105]) == 'hi')
_chk("[263, 264] decodes to 'cat sat '", lambda: decode([263, 264]) == 'cat sat ')
_chk('the lone byte 128 gives the replacement character', lambda: decode([128]) == '\\ufffd')
''')

D3_ANS = '''        pair = min(stats, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break  # nothing else can be merged'''
D3_MARK = '        # your code: pair, the pair with the lowest merge id; stop when it is not a merge'
V.step(kind='here', id='d3', part='D', at='0:51:11', title='encode: merge the earliest learned pair first',
  say='Pick the pair whose merge was learned first, so it has the lowest id in <code>merges</code>. A pair that is not a merge counts as infinity. Stop when the best pair is not a merge.',
  given=PART_D + '\n\n' + VOCAB + '\n\n' + DECODE,
  box=cut(ENCODE, D3_ANS, D3_MARK),
  blanks=[(D3_MARK, D3_ANS)],
  hint='Use <code>min</code> over <code>stats</code> with a <code>key</code> that looks the pair up in <code>merges</code>, with infinity as the default. If even the best pair is not in <code>merges</code>, leave the loop.',
  holes='''        pair = min(stats, key=lambda p: merges.get(p, ____))
        if pair not in ____:
            ____''',
  checks='''
def _ref_encode(t):
    out = list(t.encode('utf-8'))
    for p, i in merges.items():
        out = merge(out, p, i)
    return out
_chk('the training text encodes like a reference run', lambda: encode(text) == _ref_encode(text))
_chk('decode gives the training text back', lambda: decode(encode(text)) == text)
_chk('new text comes back too', lambda: decode(encode('the bat sat on a hat!')) == 'the bat sat on a hat!')
_chk("'the ' is the one token 259", lambda: encode('the ') == [259])
_chk("earliest merge wins on overlapping pairs ('at the ')", lambda: encode('at the ') == [260, 259])
_chk('empty and single-byte strings do not crash', lambda: encode('the ') == [259] and encode('') == [] and encode('a') == [97])
''')

# ---------- Part E: the GPT-2 regex split, and tiktoken ----------
E1_ANS = '''gpt2pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+""")'''
E1_MARK = '# your code: gpt2pat, the GPT-2 split pattern'
V.step(kind='mac', id='e1', part='E', at='0:59:51', title='The GPT-2 split pattern',
  say='Compile the GPT-2 pattern as <code>gpt2pat</code>. It cuts text into apostrophe endings, runs of letters, runs of digits, runs of other marks, and white space. A word may take one space in front.',
  given='import regex as re',
  box=E1_MARK,
  blanks=[(E1_MARK, E1_ANS)],
  hint='Use alternatives with <code>|</code>, in this order: the 7 apostrophe endings, then letters <code>\\p{L}</code>, digits <code>\\p{N}</code>, anything else that is not a space, then white space. Use a raw triple-quoted string.',
  holes='''gpt2pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?____+| ?____+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+""")''',
  checks='''
import tiktoken as _tk
_ref = re.compile(_tk.get_encoding('gpt2')._pat_str)
_s1 = "Hello've world123 how's are you!!!?"
_s2 = 'for i in range(1, 101):\\n    if i % 3 == 0:\\n        print("Fizz")'
_chk('the words, numbers and marks split as in GPT-2', lambda: re.findall(gpt2pat, _s1) == re.findall(_ref, _s1))
_chk('the code indents split as in GPT-2', lambda: re.findall(gpt2pat, _s2) == re.findall(_ref, _s2))
_chk("HOW'S keeps the S with the apostrophe apart", lambda: re.findall(gpt2pat, "HOW'S") == ['HOW', "'", 'S'])
_chk('standalone newline before a word is kept by the trailing \\s+ branch', lambda: re.findall(gpt2pat, "a\\nfor") == re.findall(_ref, "a\\nfor"))
''')

E2_ANS = '''enc = tiktoken.get_encoding("gpt2")
ids_gpt2 = enc.encode("    hello world!!!")
enc = tiktoken.get_encoding("cl100k_base")
ids_gpt4 = enc.encode("    hello world!!!")'''
E2_MARK = '# your code: ids_gpt2 and ids_gpt4, the same string in both tokenizers'
V.step(kind='mac', id='e2', part='E', at='1:11:38', title='tiktoken: GPT-2 and GPT-4 on the same string',
  say='Load the <code>gpt2</code> and <code>cl100k_base</code> encodings from tiktoken. Encode the same string with each one. The GPT-4 one merges the run of spaces.',
  given='import tiktoken',
  box=E2_MARK,
  blanks=[(E2_MARK, E2_ANS)],
  hint='tiktoken has a loader that takes the name of an encoding. The encoding it gives has a method that turns text into ids.',
  holes='''enc = tiktoken.____("gpt2")
ids_gpt2 = enc.____("    hello world!!!")
enc = tiktoken.get_encoding("____")
ids_gpt4 = enc.encode("    hello world!!!")''',
  checks='''
_chk('GPT-2 gives 6 tokens: 3 of them are single spaces', lambda: ids_gpt2 == [220, 220, 220, 23748, 995, 10185])
_chk('GPT-4 gives 4 tokens', lambda: ids_gpt4 == [262, 24748, 1917, 12340])
''')

# ---------- Part F: special tokens ----------
F1_ANS = 'ids = enc.encode("hello<|endoftext|>world", allowed_special="all")'
F1_MARK = '# your code: ids, with the special token allowed'
V.step(kind='mac', id='f1', part='F', at='1:21:47', title='Encode text that holds the end-of-text token',
  say='Encode <code>"hello&lt;|endoftext|&gt;world"</code> with GPT-2 so that the special token becomes its own single id. tiktoken refuses this unless you allow it.',
  given='import tiktoken\nenc = tiktoken.get_encoding("gpt2")',
  box=F1_MARK,
  blanks=[(F1_MARK, F1_ANS)],
  hint='<code>enc.encode</code> takes a keyword argument that says which special tokens are allowed. The value <code>"all"</code> allows every one.',
  holes='ids = enc.encode("hello<|endoftext|>world", ____="all")',
  checks='''
_chk('the special token is the last GPT-2 id, 50256', lambda: 50256 in ids)
_chk('the result is 3 tokens', lambda: ids == [31373, 50256, 6894])
''')

F2_BOX = '''enc = tiktoken.Encoding(
    name="cl100k_im",
    pat_str=cl100k_base._pat_str,
    mergeable_ranks=cl100k_base._mergeable_ranks,
    special_tokens={
        **cl100k_base._special_tokens,
        "<|im_start|>": 100264,
        "<|im_end|>": 100265,
    },
)'''
F2_ANS = '''    special_tokens={
        **cl100k_base._special_tokens,
        "<|im_start|>": 100264,
        "<|im_end|>": 100265,
    },'''
F2_MARK = '    # your code: special_tokens, the old ones plus <|im_start|> = 100264 and <|im_end|> = 100265'
V.step(kind='mac', id='f2', part='F', at='1:23:06', title='Fork cl100k_base and add two special tokens',
  say='Give the new encoding the special tokens of <code>cl100k_base</code>, plus <code>&lt;|im_start|&gt;</code> as 100264 and <code>&lt;|im_end|&gt;</code> as 100265.',
  given='import tiktoken\ncl100k_base = tiktoken.get_encoding("cl100k_base")',
  box=cut(F2_BOX, F2_ANS, F2_MARK),
  blanks=[(F2_MARK, F2_ANS)],
  hint='Pass a dict as the <code>special_tokens</code> argument. <code>**</code> unpacks the old dict into the new one.',
  holes='''    special_tokens={
        **____,
        "<|im_start|>": ____,
        "<|im_end|>": ____,
    },''',
  checks='''
_e = lambda: enc.encode("<|im_start|>user hi<|im_end|>", allowed_special="all")
_chk('<|im_start|> becomes 100264', lambda: _e()[0] == 100264)
_chk('<|im_end|> becomes 100265', lambda: _e()[-1] == 100265)
_chk('<|endoftext|> is still 100257', lambda: enc.encode("<|endoftext|>", allowed_special="all") == [100257])
''')

# ---------- Part G: minbpe, chunk by chunk ----------
G_HEAD = '''import regex as re

# minbpe/base.py, cut down
def get_stats(ids, counts=None):
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]): # iterate consecutive elements
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, pair, idx):
    newids = []
    i = 0
    while i < len(ids):
        if ids[i] == pair[0] and i < len(ids) - 1 and ids[i+1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids

class Tokenizer:
    """Base class for Tokenizers"""

    def __init__(self):
        self.merges = {} # (int, int) -> int
        self.pattern = "" # str
        self.special_tokens = {} # str -> int
        self.vocab = self._build_vocab() # int -> bytes

    def _build_vocab(self):
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in self.merges.items():
            vocab[idx] = vocab[p0] + vocab[p1]
        for special, idx in self.special_tokens.items():
            vocab[idx] = special.encode("utf-8")
        return vocab

GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"""

text = "the cat sat on the mat. the cat ate the rat, then the rat sat on the hat. 안녕하세요 👋"'''

G_INIT = '''class RegexTokenizer(Tokenizer):

    def __init__(self, pattern=None):
        super().__init__()
        self.pattern = GPT4_SPLIT_PATTERN if pattern is None else pattern
        self.compiled_pattern = re.compile(self.pattern)
        self.special_tokens = {}
        self.inverse_special_tokens = {}
'''
G_TRAIN = '''
    def train(self, text, vocab_size, verbose=False):
        assert vocab_size >= 256
        num_merges = vocab_size - 256

        # split the text up into text chunks
        text_chunks = re.findall(self.compiled_pattern, text)

        # input text preprocessing
        ids = [list(ch.encode("utf-8")) for ch in text_chunks]

        # iteratively merge the most common pairs to create new tokens
        merges = {} # (int, int) -> int
        vocab = {idx: bytes([idx]) for idx in range(256)} # idx -> bytes
        for i in range(num_merges):
            # count the number of times every consecutive pair appears
            stats = {}
            for chunk_ids in ids:
                # passing in stats will update it in place, adding up counts
                get_stats(chunk_ids, stats)
            # find the pair with the highest count
            pair = max(stats, key=stats.get)
            # mint a new token: assign it the next available id
            idx = 256 + i
            # replace all occurrences of pair in ids with idx
            ids = [merge(chunk_ids, pair, idx) for chunk_ids in ids]
            # save the merge
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]

        # save class variables
        self.merges = merges # used in encode()
        self.vocab = vocab   # used in decode()
'''
G_DECODE = '''
    def decode(self, ids):
        # given ids (list of integers), return Python string
        part_bytes = []
        for idx in ids:
            if idx in self.vocab:
                part_bytes.append(self.vocab[idx])
            elif idx in self.inverse_special_tokens:
                part_bytes.append(self.inverse_special_tokens[idx].encode("utf-8"))
            else:
                raise ValueError(f"invalid token id: {idx}")
        text_bytes = b"".join(part_bytes)
        text = text_bytes.decode("utf-8", errors="replace")
        return text
'''
G_CHUNK = '''
    def _encode_chunk(self, text_bytes):
        # return the token ids
        # let's begin. first, convert all bytes to integers in range 0..255
        ids = list(text_bytes)
        while len(ids) >= 2:
            # find the pair with the lowest merge index
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break # nothing else can be merged anymore
            # otherwise let's merge the best pair (lowest merge index)
            idx = self.merges[pair]
            ids = merge(ids, pair, idx)
        return ids
'''
G_ORDINARY = '''
    def encode_ordinary(self, text):
        """Encoding that ignores any special tokens."""
        # split text into chunks of text by categories defined in regex pattern
        text_chunks = re.findall(self.compiled_pattern, text)
        # all chunks of text are encoded separately, then results are joined
        ids = []
        for chunk in text_chunks:
            chunk_bytes = chunk.encode("utf-8") # raw bytes
            chunk_ids = self._encode_chunk(chunk_bytes)
            ids.extend(chunk_ids)
        return ids
'''

G1_ANS1 = '''            stats = {}
            for chunk_ids in ids:
                # passing in stats will update it in place, adding up counts
                get_stats(chunk_ids, stats)'''
G1_MARK1 = '            # your code: stats, the pair counts added up over all chunks'
G1_ANS2 = '            ids = [merge(chunk_ids, pair, idx) for chunk_ids in ids]'
G1_MARK2 = '            # your code: merge the pair inside each chunk'
G1_BOX = cut(G_INIT + G_TRAIN, G1_ANS1, G1_MARK1).replace(G1_ANS2, G1_MARK2)
V.step(kind='mac', id='g1', part='G', at='1:25:29', title='Train BPE chunk by chunk',
  say='Here <code>ids</code> is a list of chunks, one list of bytes per regex chunk. Add up the pair counts over all chunks in one dict. Then merge the top pair inside each chunk.',
  given=G_HEAD,
  box=G1_BOX,
  blanks=[(G1_MARK1, G1_ANS1), (G1_MARK2, G1_ANS2)],
  hint='This <code>get_stats</code> takes a second argument: a dict that it adds the counts into. A merge never joins two chunks, so call <code>merge</code> on each chunk.',
  holes='''            stats = ____
            for chunk_ids in ids:
                get_stats(chunk_ids, ____)
            ids = [merge(____, pair, idx) for chunk_ids in ____]''',
  checks='''
def _ref_merges(t, n):
    chunks = [list(c.encode('utf-8')) for c in re.findall(GPT4_SPLIT_PATTERN, t)]
    out = {}
    for k in range(n):
        c = {}
        for ch in chunks:
            for a, b in zip(ch, ch[1:]):
                c[(a, b)] = c.get((a, b), 0) + 1
        best = max(c, key=c.get)
        out[best] = 256 + k
        chunks = [merge(ch, best, 256 + k) for ch in chunks]
    return out
_tok = RegexTokenizer()
_tok.train(text, 266)
_chk('training makes 10 merges', lambda: len(_tok.merges) == 10)
_chk('the merges match a reference run', lambda: _tok.merges == _ref_merges(text, 10))
_chk('on this text, no token holds a space after its first byte', lambda: all(b' ' not in v[1:] for v in _tok.vocab.values()))
''')

G2_ANS = '''        for chunk in text_chunks:
            chunk_bytes = chunk.encode("utf-8") # raw bytes
            chunk_ids = self._encode_chunk(chunk_bytes)
            ids.extend(chunk_ids)'''
G2_MARK = '        # your code: encode each chunk on its own and add its ids to ids\n        pass'
V.step(kind='mac', id='g2', part='G', at='1:26:39', title='Encode chunk by chunk, then join the ids',
  say='Cut the text into chunks with the regex. Encode each chunk to bytes, run BPE on it with <code>self._encode_chunk</code>, and add its ids to <code>ids</code>.',
  given=G_HEAD,
  box=cut(G_INIT + G_TRAIN + G_DECODE + G_CHUNK + G_ORDINARY, G2_ANS, G2_MARK),
  blanks=[(G2_MARK, G2_ANS)],
  hint='Loop over <code>text_chunks</code>. A list has a method that adds all items of another list to its end.',
  holes='''        for chunk in ____:
            chunk_bytes = chunk.____("utf-8")
            chunk_ids = self.____(chunk_bytes)
            ids.____(chunk_ids)''',
  checks='''
_tok = RegexTokenizer()
_tok.train(text, 266)
_s = "the bat sat on the cat's hat, 123456!"
_ref = [x for c in re.findall(GPT4_SPLIT_PATTERN, _s) for x in _tok._encode_chunk(c.encode('utf-8'))]
_chk('new text encodes chunk by chunk like a reference run', lambda: _tok.encode_ordinary(_s) == _ref)
_chk('decode gives the training text back', lambda: _tok.decode(_tok.encode_ordinary(text)) == text)
_chk('the training text takes fewer tokens than bytes', lambda: 0 < len(_tok.encode_ordinary(text)) < 94)
_chk("regex boundary blocks cross-chunk merge on 'the", lambda: _tok.encode_ordinary("'the") == [39, 116, 104, 101])
''')
