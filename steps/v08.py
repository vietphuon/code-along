"""Video 8 on the page (build-along folder 09-gpt-tokenizer): 26 code-along steps from step01 to step08 plus Step 5 SentencePiece.

Times come from the build-along step files and the chapter transcripts. Reference code is Andrej Karpathy's (MIT).
The step ids a1 ... i3 are keys in the owner's saved code: do not rename them.
Parts A to D and I are plain Python ('here'). Parts E, F, G and H need regex or tiktoken ('mac').
The training text is one short inline sentence pair, with 10 merges instead of the video's 20, so Brython stays fast.
"""
from ca_lib import Video, cut

V = Video(n=8, vid='zduSFxRajkE', title='GPT tokenizer', folder='09-gpt-tokenizer')
V.part('A', 'Strings, code points and UTF-8 bytes', 'step01_unicode_bytes.py', '0:14:56')
V.part('B', 'Count pairs and merge the top pair', 'step02_get_stats_merge.py', '0:27:03', visual={'live': 'v8_bpe'})
V.part('C', 'The BPE training loop', 'step03_train_bpe.py', '0:34:58')
V.part('D', 'decode and encode', 'step04_decode_encode.py', '0:42:48')
V.part('E', 'GPT-2 vs GPT-4 regex split and tiktoken', 'step05_regex_split.py', '0:57:37', visual={'live': 'v8_regex'})
V.part('F', 'Special tokens', 'step06_special_tokens.py', '1:18:26')
V.part('G', 'minbpe: train and encode chunk by chunk', 'step07_minbpe.py', '1:25:29')
V.part('H', 'GPT4Tokenizer: recover merges and byte shuffle', 'step08_gpt4_tokenizer.py', '1:25:51')
V.part('I', 'Step 5 · SentencePiece: code-point BPE and byte fallback', 'README.md', '1:28:43')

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
_chk('cps has the exact code point of every character in s', lambda: cps == [ord(x) for x in s])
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
_chk('b is a list of integers from 0 to 255', lambda: isinstance(b, list) and all(isinstance(x, int) and 0 <= x < 256 for x in b))
_chk('the first syllable is the 3 bytes 236, 149, 136', lambda: b[:3] == [236, 149, 136])
_chk('all 39 bytes match the UTF-8 encoding of s', lambda: len(b) == 39 and b == list(s.encode('utf-8')))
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
_chk('vocab_size is 266 and num_merges is 10', lambda: vocab_size == 266 and num_merges == 10)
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
_vref = {idx: bytes([idx]) for idx in range(256)}
for (_p0, _p1), _idx in merges.items():
    _vref[_idx] = _vref[_p0] + _vref[_p1]
_chk('there are 266 tokens matching all 256 bytes and 10 merges', lambda: len(vocab) == 266 and vocab == _vref)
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
_chk("multi-byte UTF-8 bytes join before decoding ('안녕 👋')", lambda: decode(list("안녕 👋".encode("utf-8"))) == "안녕 👋")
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
_s1 = "Hello've world123 how's are you!!!? I'm you're they'll he'd isn't"
_s2 = 'for i in range(1, 101):\\n    if i % 3 == 0:\\n        print("Fizz")'
_s3 = "café 안녕 ١٢٣"
_chk('the words, contractions, numbers and marks split as in GPT-2', lambda: re.findall(gpt2pat, _s1) == re.findall(_ref, _s1) and re.findall(gpt2pat, _s3) == re.findall(_ref, _s3))
_chk('the code indents split as in GPT-2', lambda: re.findall(gpt2pat, _s2) == re.findall(_ref, _s2))
_chk("HOW'S keeps the S with the apostrophe apart", lambda: re.findall(gpt2pat, "HOW'S") == ['HOW', "'", 'S'])
_chk('standalone newline before a word is kept by the trailing \\s+ branch', lambda: re.findall(gpt2pat, "a\\nfor") == re.findall(_ref, "a\\nfor"))
''')

E2_ANS = '''enc = tiktoken.get_encoding("gpt2")
ids_gpt2 = enc.encode(text)
enc = tiktoken.get_encoding("cl100k_base")
ids_gpt4 = enc.encode(text)'''
E2_MARK = '# your code: ids_gpt2 and ids_gpt4, encoding text with both tokenizers'
V.step(kind='mac', id='e2', part='E', at='1:11:38', title='tiktoken: GPT-2 and GPT-4 on the same string',
  say='Load the <code>gpt2</code> and <code>cl100k_base</code> encodings from tiktoken. Encode <code>text</code> with each one into <code>ids_gpt2</code> and <code>ids_gpt4</code>. The GPT-4 one merges the run of spaces.',
  given='import tiktoken\ntext = "    hello world!!!"  # 4 leading spaces',
  box=E2_MARK,
  blanks=[(E2_MARK, E2_ANS)],
  hint='tiktoken has a loader that takes the name of an encoding. The encoding it gives has a method that turns text into ids.',
  holes='''enc = tiktoken.____("gpt2")
ids_gpt2 = enc.____(text)
enc = tiktoken.get_encoding("____")
ids_gpt4 = enc.encode(text)''',
  checks='''
_chk('GPT-2 gives 6 tokens: 3 of them are single spaces', lambda: ids_gpt2 == [220, 220, 220, 23748, 995, 10185])
_chk('GPT-4 gives 4 tokens', lambda: ids_gpt4 == [262, 24748, 1917, 12340])
''')

E3_ANS = '''gpt4pat = re.compile(r"""'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+""")'''
E3_MARK = '# your code: gpt4pat, the GPT-4 (cl100k_base) split pattern'
V.step(kind='mac', id='e3', part='E', at='1:13:48', title='Upgrade GPT-2 regex to GPT-4 (cl100k_base)',
  say='Compile the GPT-4 split pattern as <code>gpt4pat</code>. Five upgrades over GPT-2: (1) case-insensitive contractions <code>(?i:...)</code>, (2) words accept any single non-newline, non-alnum prefix with possessive <code>?+</code>, (3) numbers cap at 1–3 digits with no leading space, (4) punctuation eats trailing newlines <code>[\\r\\n]*</code> with possessive <code>++</code>, and (5) <code>\\s*[\\r\\n]</code> splits pre-newline whitespace from next-line indents.',
  given='import regex as re',
  box=E3_MARK,
  blanks=[(E3_MARK, E3_ANS)],
  hint='Possessive quantifiers (<code>?+</code>, <code>++</code>) prevent regex backtracking. Start with <code>\'(?i:[sdmt]|ll|ve|re)</code>, then <code>[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+</code>, <code>\\p{N}{1,3}</code>, <code> ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*</code>, <code>\\s*[\\r\\n]</code>, <code>\\s+(?!\\S)</code>, and <code>\\s+</code>.',
  holes='''gpt4pat = re.compile(r"""'(____:[sdmt]|ll|ve|re)|[____]?+\\p{L}+|\\p{N}{____}| ?[^\\s\\p{L}\\p{N}]++[____]*|____|\\s+(?!\\S)|\\s+""")''',
  checks='''
import tiktoken as _tk
_ref = re.compile(_tk.get_encoding('cl100k_base')._pat_str)
_chk("case-insensitive contractions split cleanly: HOW'S I'Mx he'Dx isn'Tx you'REx we'VEx they'LLx", lambda: re.findall(gpt4pat, "HOW'S") == ['HOW', "'S"] and re.findall(gpt4pat, "I'Mx he'Dx isn'Tx you'REx we'VEx they'LLx") == re.findall(_ref, "I'Mx he'Dx isn'Tx you'REx we'VEx they'LLx"))
_chk('non-space prefix on words and Unicode letters: foo.bar(baz) café.안녕', lambda: re.findall(gpt4pat, "foo.bar(baz)") == ['foo', '.bar', '(baz', ')'] and re.findall(gpt4pat, "café.안녕") == re.findall(_ref, "café.안녕"))
_chk('digits cap at 1-3 with no leading space: a 1234567', lambda: re.findall(gpt4pat, "a 1234567") == ['a', ' ', '123', '456', '7'])
_chk('punctuation eats trailing newline/CRLF: if x:\\n    y and a:\\r\\nb', lambda: re.findall(gpt4pat, "if x:\\n    y") == ['if', ' x', ':\\n', '   ', ' y'] and re.findall(gpt4pat, "a\\r\\nb:\\r\\n  c\\r\\n") == re.findall(_ref, "a\\r\\nb:\\r\\n  c\\r\\n"))
_chk('whitespace + newline splits before next-line indent', lambda: re.findall(gpt4pat, "a   \\n    b") == ['a', '   \\n', '   ', ' b'])
_s = 'for i in range(1, 101):\\n    if i % 3 == 0:\\n        print("Fizz")\\n\\n'
_chk('matches tiktoken cl100k_base on full Python code', lambda: re.findall(gpt4pat, _s) == re.findall(_ref, _s))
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
_chk('<|endoftext|> and all original cl100k_base special tokens are preserved', lambda: all(enc.encode(k, allowed_special="all") == [v] for k, v in cl100k_base._special_tokens.items()))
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

G2B_GIVEN = '''import os, regex as re, tiktoken

def get_stats(ids, counts=None):
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, pair, idx):
    newids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids

GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+"""
GPT4_PAT = re.compile(GPT4_SPLIT_PATTERN)
PUNCT = set(".,!?;:")

if os.path.exists("data/taylorswift.txt"):
    with open("data/taylorswift.txt", encoding="utf-8") as _f:
        _raw = _f.read()
    _i = _raw.find("Taylor Alison Swift")
    prose_ts = _raw[_i:_i + 4000] if _i >= 0 else _raw[:4000]
else:
    prose_ts = ("Taylor Alison Swift is an American singer-songwriter. "
                "Her songwriting, artistry, and entrepreneurship have influenced the music industry. ") * 25

_dog_sentences = "\\n".join([
    "She adopted a dog. Next door lived another dog, a noisy dog! Who owns that dog?",
    "Feed the dog. Walk the dog, brush the dog! Never forget the dog?",
    "Watch that dog. Call the dog, pet the dog! Where is my dog?",
    "I saw a dog. You saw a dog, we saw a dog! Did you see the dog?",
    "A fast dog. A slow dog, a happy dog! Is it a good dog?",
    "One brown dog. Two white dog, three black dog! Which dog?",
    "Near the dog. Behind the dog, beside the dog! Under the dog?",
    "My loyal dog. Her gentle dog, his clever dog! Whose dog?",
])
train_corpus = (_dog_sentences + "\\n") * 4 + prose_ts[:1200]

py_code = """def train_bpe(text, vocab_size):
    num_merges = vocab_size - 256
    ids = list(text.encode("utf-8"))
    merges = {}
    for i in range(num_merges):
        stats = {}
        for pair in zip(ids, ids[1:]):
            stats[pair] = stats.get(pair, 0) + 1
        if not stats:
            break
        top_pair = max(stats, key=stats.get)
        idx = 256 + i
        new_ids = []
        j = 0
        while j < len(ids):
            if j < len(ids) - 1 and ids[j] == top_pair[0] and ids[j + 1] == top_pair[1]:
                new_ids.append(idx)
                j += 2
            else:
                new_ids.append(ids[j])
                j += 1
        ids = new_ids
        merges[top_pair] = idx
    return merges
"""

ko_text = (
    "안녕하세요 👋 오늘은 바이트 페어 인코딩(BPE) 토크나이저를 공부합니다! 🚀\\n"
    "한국어 음절 하나는 UTF-8에서 3바이트를 차지하고, 이모지 👋🔥✨ 는 4바이트입니다.\\n"
    "같은 문장이라도 영어보다 토큰 수가 훨씬 많이 늘어나므로 컨텍스트 창이 빨리 찹니다. 💡\\n"
) * 4

def train_naive_bpe(text, num_merges):
    ids = list(text.encode("utf-8"))
    vocab = {i: bytes([i]) for i in range(256)}
    merges = {}
    for i in range(num_merges):
        stats = get_stats(ids)
        pair = max(stats, key=stats.get)
        idx = 256 + i
        ids = merge(ids, pair, idx)
        merges[pair] = idx
        vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
    return merges, vocab'''

G2B_CODE = '''def train_regex_bpe(text, num_merges):
    chunks = [list(ch.encode("utf-8")) for ch in re.findall(GPT4_PAT, text)]
    vocab = {i: bytes([i]) for i in range(256)}
    merges = {}
    for i in range(num_merges):
        stats = {}
        for ch in chunks:
            get_stats(ch, stats)
        pair = max(stats, key=stats.get)
        idx = 256 + i
        chunks = [merge(ch, pair, idx) for ch in chunks]
        merges[pair] = idx
        vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
    return merges, vocab

def count_polluted(vocab):
    total = 0
    for idx, b in vocab.items():
        if idx >= 256:
            s = b.decode("utf-8", errors="ignore")
            if any(c.isalpha() for c in s) and any(c in PUNCT for c in s):
                total += 1
    return total

def compression_stats(text, enc):
    n_bytes = len(text.encode("utf-8"))
    n_tokens = len(enc.encode(text))
    return n_bytes, n_tokens, n_bytes / n_tokens'''

G2B_ANS1 = '''        stats = {}
        for ch in chunks:
            get_stats(ch, stats)
        pair = max(stats, key=stats.get)
        idx = 256 + i
        chunks = [merge(ch, pair, idx) for ch in chunks]'''
G2B_MARK1 = '        # your code: sum get_stats over all chunks, pick top pair, merge inside each chunk\n        return {}, vocab'
G2B_ANS2 = '''    for idx, b in vocab.items():
        if idx >= 256:
            s = b.decode("utf-8", errors="ignore")
            if any(c.isalpha() for c in s) and any(c in PUNCT for c in s):
                total += 1'''
G2B_MARK2 = '    # your code: count merged tokens (idx >= 256) with both a letter and punctuation in PUNCT\n    pass'
G2B_ANS3 = '''    n_bytes = len(text.encode("utf-8"))
    n_tokens = len(enc.encode(text))
    return n_bytes, n_tokens, n_bytes / n_tokens'''
G2B_MARK3 = '    # your code: return (n_bytes, n_tokens, bytes_per_token)\n    return 0, 1, 0.0'
G2B_BOX = (
    cut(G2B_CODE, G2B_ANS1, G2B_MARK1)
    .replace(G2B_ANS2, G2B_MARK2)
    .replace(G2B_ANS3, G2B_MARK3)
)

V.step(kind='mac', id='g2b', part='G', at='1:26:45', optional=True, title='BPE regex pre-split pollution & real corpus compression',
  say='Contrast naive byte-level BPE (<code>train_naive_bpe</code>) with regex pre-split BPE (<code>train_regex_bpe</code>) on real English prose, then measure compression ratios for <code>gpt2</code> vs <code>cl100k_base</code> across English prose, indented Python code, and Korean + emoji text.',
  given=G2B_GIVEN,
  box=G2B_BOX,
  blanks=[(G2B_MARK1, G2B_ANS1), (G2B_MARK2, G2B_ANS2), (G2B_MARK3, G2B_ANS3)],
  hint='Sum <code>get_stats(ch, stats)</code> across every chunk in <code>chunks</code>, pick <code>max(stats, key=stats.get)</code>, and apply <code>merge(ch, pair, idx)</code> per chunk so merges never cross regex boundaries. Decode each merged token with <code>errors="ignore"</code> to test <code>isalpha()</code> and membership in <code>PUNCT</code>.',
  holes='''        stats = {}
        for ch in ____:
            get_stats(ch, ____)
        pair = max(stats, key=____)
        idx = 256 + i
        chunks = [merge(ch, ____, ____) for ch in chunks]
    ...
        if idx >= ____:
            s = b.decode("utf-8", errors="ignore")
            if any(c.____() for c in s) and any(c in ____ for c in s):
                total += 1
    ...
    n_bytes = len(text.____("utf-8"))
    n_tokens = len(enc.____(text))
    return n_bytes, n_tokens, ____ / ____''',
  checks='''
import json as _json
_m_naive, _v_naive = train_naive_bpe(train_corpus, 45)
_m_regex, _v_regex = train_regex_bpe(train_corpus, 45)
_p_naive = count_polluted(_v_naive)
_p_regex = count_polluted(_v_regex)
def _ref_regex_bpe(t, n):
    ch = [list(c.encode("utf-8")) for c in re.findall(GPT4_PAT, t)]
    v = {i: bytes([i]) for i in range(256)}
    m = {}
    for i in range(n):
        st = {}
        for c in ch:
            get_stats(c, st)
        p = max(st, key=st.get)
        idx = 256 + i
        ch = [merge(c, p, idx) for c in ch]
        m[p] = idx
        v[idx] = v[p[0]] + v[p[1]]
    return m, v
_rm_ref, _rv_ref = _ref_regex_bpe(train_corpus, 45)
_chk('train_regex_bpe learns all 45 merges matching reference BPE per chunk', lambda: len(_m_regex) == 45 and len(_v_regex) == 301 and _m_regex == _rm_ref and _v_regex == _rv_ref)
_chk('naive BPE produces cross-boundary letter+punctuation polluted tokens (> 0)', lambda: _p_naive > 0)
_chk('regex pre-split BPE produces 0 polluted letter+punctuation merges (ignoring idx < 256)', lambda: _p_regex == 0 and count_polluted({100: b"a.", 256: b"dog.", 257: b"dog"}) == 1)
_enc_g2 = tiktoken.get_encoding("gpt2")
_enc_g4 = tiktoken.get_encoding("cl100k_base")
_en_b, _en_t4, _en_r4 = compression_stats(prose_ts, _enc_g4)
_py_b, _py_t2, _py_r2 = compression_stats(py_code, _enc_g2)
_py_b4, _py_t4, _py_r4 = compression_stats(py_code, _enc_g4)
_ko_b, _ko_t4, _ko_r4 = compression_stats(ko_text, _enc_g4)
_chk('cl100k_base achieves > 2.5x compression over UTF-8 bytes on English prose', lambda: _en_b == len(prose_ts.encode("utf-8")) and _en_t4 == len(_enc_g4.encode(prose_ts)) and _close(_en_r4, _en_b / _en_t4, 1e-9) and _en_r4 > 2.5)
_chk('cl100k_base uses strictly fewer tokens than gpt2 on indented Python code', lambda: _py_t2 == len(_enc_g2.encode(py_code)) and _py_t4 == len(_enc_g4.encode(py_code)) and 0 < _py_t4 < _py_t2)
_chk('Korean + emoji UTF-8 byte expansion lowers compression vs English prose', lambda: _ko_b == len(ko_text.encode("utf-8")) and _ko_t4 == len(_enc_g4.encode(ko_text)) and _ko_b > len(ko_text) and 1.0 < _ko_r4 < _en_r4)
if all(_r[1] for _r in _out):
    _ab = {
        "title": "BPE regex pre-split & real compression",
        "subtitle": "Pollution count + effective context across 3 domains",
        "metrics": [
            {"label": "Cross-boundary polluted merges", "broken": int(_p_naive), "fixed": int(_p_regex), "unit": " tokens", "better": "low", "broken_label": "Naive BPE", "fixed_label": "Regex BPE"},
            {"label": "Python tokens (gpt2 vs cl100k)", "broken": int(_py_t2), "fixed": int(_py_t4), "unit": " toks", "better": "low", "broken_label": "gpt2", "fixed_label": "cl100k_base"},
            {"label": "English bytes/token", "broken": 1.0, "fixed": round(float(_en_r4), 2), "unit": "x", "better": "high", "broken_label": "UTF-8 bytes", "fixed_label": "cl100k_base"},
            {"label": "Korean+emoji bytes/token", "broken": 1.0, "fixed": round(float(_ko_r4), 2), "unit": "x", "better": "high", "broken_label": "UTF-8 bytes", "fixed_label": "cl100k_base"},
        ],
        "note": "Regex pre-splitting blocks punctuation pollution and cl100k_base collapses Python indentation into far fewer tokens.",
    }
    print("@@ABLATION@@" + _json.dumps(_ab, separators=(",", ":")))
''')

G_REGISTER = '''
    def register_special_tokens(self, special_tokens):
        self.special_tokens = special_tokens
        self.inverse_special_tokens = {v: k for k, v in special_tokens.items()}
'''
G_ENCODE = '''
    def encode(self, text, allowed_special="none_raise"):
        special = None
        if allowed_special == "all":
            special = self.special_tokens
        elif allowed_special == "none":
            special = {}
        elif allowed_special == "none_raise":
            special = {}
            assert all(token not in text for token in self.special_tokens)
        elif isinstance(allowed_special, set):
            special = {k: v for k, v in self.special_tokens.items() if k in allowed_special}
        else:
            raise ValueError(f"allowed_special={allowed_special} not understood")
        if not special:
            return self.encode_ordinary(text)
        special_pattern = "(" + "|".join(re.escape(k) for k in special) + ")"
        special_chunks = re.split(special_pattern, text)
        ids = []
        for part in special_chunks:
            if part in special:
                ids.append(special[part])
            else:
                ids.extend(self.encode_ordinary(part))
        return ids
'''

G3_ANS = '''        special_pattern = "(" + "|".join(re.escape(k) for k in special) + ")"
        special_chunks = re.split(special_pattern, text)
        ids = []
        for part in special_chunks:
            if part in special:
                ids.append(special[part])
            else:
                ids.extend(self.encode_ordinary(part))'''
G3_MARK = '        # your code: split text on the escaped special tokens, then encode each part\n        ids = []'
V.step(kind='mac', id='g3', part='G', at='1:25:51', title='encode: split out special tokens before BPE',
  say='Build a capturing regex that matches any allowed special token (escaped with <code>re.escape</code> because tokens like <code>&lt;|endoftext|&gt;</code> contain <code>|</code>). Split <code>text</code> with <code>re.split</code>, map special parts directly to their id, and pass ordinary parts to <code>self.encode_ordinary</code>.',
  given=G_HEAD,
  box=cut(G_INIT + G_TRAIN + G_REGISTER + G_DECODE + G_CHUNK + G_ORDINARY + G_ENCODE, G3_ANS, G3_MARK),
  blanks=[(G3_MARK, G3_ANS)],
  hint='Wrap <code>"|".join(re.escape(k) for k in special)</code> in parentheses so <code>re.split</code> keeps the matched special tokens in the result list. Use <code>ids.append(...)</code> for a special token and <code>ids.extend(...)</code> for an ordinary chunk.',
  holes='''        special_pattern = "(" + "|".join(re.____(k) for k in ____) + ")"
        special_chunks = re.____(special_pattern, text)
        ids = []
        for part in special_chunks:
            if part in ____:
                ids.____(special[part])
            else:
                ids.____(self.encode_ordinary(part))''',
  checks='''
_tok = RegexTokenizer()
_tok.train(text, 266)
_tok.register_special_tokens({"<|endoftext|>": 266, "<|im_start|>": 267})
_chk('allowed_special="all" maps <|endoftext|> to 266 between ordinary chunks', lambda: _tok.encode("the cat<|endoftext|>the hat", allowed_special="all") == _tok.encode_ordinary("the cat") + [266] + _tok.encode_ordinary("the hat"))
_chk('decode recovers text with multiple special tokens', lambda: _tok.decode(_tok.encode("a<|endoftext|>b<|im_start|>c", allowed_special="all")) == "a<|endoftext|>b<|im_start|>c")
_chk('a custom set allows only the named special tokens', lambda: 266 in _tok.encode("<|endoftext|><|im_start|>", allowed_special={"<|endoftext|>"}) and 267 not in _tok.encode("<|endoftext|><|im_start|>", allowed_special={"<|endoftext|>"}))
_chk('special tokens with | do not break ordinary text (re.escape)', lambda: _tok.encode("cat", allowed_special="all") == _tok.encode_ordinary("cat"))
_chk('ordinary segments around special tokens still respect regex chunk boundaries', lambda: _tok.encode("'the<|endoftext|>'the", allowed_special="all") == [39, 116, 104, 101, 266, 39, 116, 104, 101])
def _raises_on_special():
    try:
        _tok.encode("hi<|endoftext|>")
        return False
    except AssertionError:
        return True
_chk('default none_raise blocks unexpected special tokens while "all" allows them', lambda: _raises_on_special() and _tok.encode("<|endoftext|>", allowed_special="all") == [266])
''')

# ---------- Part H: GPT4Tokenizer, recover merges and byte shuffle ----------
H_BPE = '''import tiktoken

def bpe(mergeable_ranks, token, max_rank):
    # helper used to reconstruct the merge tree of a merged byte sequence
    parts = [bytes([b]) for b in token]
    while True:
        min_idx = None
        min_rank = None
        for i, pair in enumerate(zip(parts[:-1], parts[1:])):
            rank = mergeable_ranks.get(pair[0] + pair[1])
            if rank is not None and (min_rank is None or rank < min_rank):
                min_idx = i
                min_rank = rank
        if min_rank is None or (max_rank is not None and min_rank >= max_rank):
            break
        parts = parts[:min_idx] + [parts[min_idx] + parts[min_idx + 1]] + parts[min_idx + 2:]
    return parts'''

H_RECOVER = '''def recover_merges(mergeable_ranks):
    merges = {}
    for token, rank in mergeable_ranks.items():
        if len(token) == 1:
            continue  # skip raw bytes
        pair = tuple(bpe(mergeable_ranks, token, max_rank=rank))
        assert len(pair) == 2
        ix0 = mergeable_ranks[pair[0]]
        ix1 = mergeable_ranks[pair[1]]
        merges[(ix0, ix1)] = rank
    return merges'''

H1_ANS = '''    for token, rank in mergeable_ranks.items():
        if len(token) == 1:
            continue  # skip raw bytes
        pair = tuple(bpe(mergeable_ranks, token, max_rank=rank))
        assert len(pair) == 2
        ix0 = mergeable_ranks[pair[0]]
        ix1 = mergeable_ranks[pair[1]]
        merges[(ix0, ix1)] = rank'''
H1_MARK = '    # your code: recover each (ix0, ix1) -> rank merge from mergeable_ranks\n    pass'
V.step(kind='mac', id='h1', part='H', at='1:25:51', title='recover_merges: rebuild GPT-4 merges from tiktoken',
  say='tiktoken stores merged byte strings mapped to ranks, not the original <code>(ix0, ix1) -> rank</code> pairs. For each multi-byte token in <code>mergeable_ranks</code>, run <code>bpe(mergeable_ranks, token, max_rank=rank)</code> to split it back into its two parent pieces, look up their ranks, and store the merge.',
  given=H_BPE + '\n\nenc = tiktoken.get_encoding("cl100k_base")',
  box=cut(H_RECOVER, H1_ANS, H1_MARK),
  blanks=[(H1_MARK, H1_ANS)],
  hint='Skip tokens with <code>len(token) == 1</code>. <code>bpe(..., max_rank=rank)</code> stops right before the final merge, so it returns the 2 parent byte strings; look both up in <code>mergeable_ranks</code>.',
  holes='''    for token, rank in mergeable_ranks.____():
        if len(token) == ____:
            continue
        pair = tuple(bpe(mergeable_ranks, ____, max_rank=____))
        assert len(pair) == 2
        ix0 = mergeable_ranks[pair[0]]
        ix1 = mergeable_ranks[pair[1]]
        merges[(____, ____)] = rank''',
  checks='''
_mr = enc._mergeable_ranks
_m = recover_merges(_mr)
_chk('recovers all 100,000 non-byte merges from cl100k_base', lambda: len(_m) == len(_mr) - 256)
_chk('the very first GPT-4 merge (rank 256) is two spaces', lambda: _m.get((_mr[b" "], _mr[b" "])) == 256)
_chk('every recovered merge combines two earlier ranks into a higher rank', lambda: bool(_m) and all(p0 < r and p1 < r for (p0, p1), r in _m.items()))
_mini = {b"a": 0, b"b": 1, b"c": 2, b"ab": 3, b"abc": 4}
_chk('works on a custom mini merge table too', lambda: recover_merges(_mini) == {(0, 1): 3, (3, 2): 4})
''')

H_GPT4_HEAD = G_HEAD + '\n\n' + H_BPE + '\n\n' + H_RECOVER + '\n\n' + G_INIT + G_TRAIN + G_REGISTER + G_DECODE + G_CHUNK + G_ORDINARY + G_ENCODE + '''
GPT4_SPECIAL_TOKENS = {
    '<|endoftext|>': 100257,
    '<|fim_prefix|>': 100258,
    '<|fim_middle|>': 100259,
    '<|fim_suffix|>': 100260,
    '<|endofprompt|>': 100276,
}'''

H_GPT4_CLASS = '''class GPT4Tokenizer(RegexTokenizer):

    def __init__(self):
        super().__init__(pattern=GPT4_SPLIT_PATTERN)
        enc = tiktoken.get_encoding("cl100k_base")
        mergeable_ranks = enc._mergeable_ranks
        self.merges = recover_merges(mergeable_ranks)
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in self.merges.items():
            vocab[idx] = vocab[p0] + vocab[p1]
        self.vocab = vocab
        self.byte_shuffle = {i: mergeable_ranks[bytes([i])] for i in range(256)}
        self.inverse_byte_shuffle = {v: k for k, v in self.byte_shuffle.items()}
        self.register_special_tokens(GPT4_SPECIAL_TOKENS)

    def _encode_chunk(self, text_bytes):
        text_bytes = bytes(self.byte_shuffle[b] for b in text_bytes)
        ids = super()._encode_chunk(text_bytes)
        return ids

    def decode(self, ids):
        text_bytes = b"".join(self.vocab[idx] for idx in ids)
        text_bytes = bytes(self.inverse_byte_shuffle[b] for b in text_bytes)
        text = text_bytes.decode("utf-8", errors="replace")
        return text'''

H2_ANS1 = '''        self.byte_shuffle = {i: mergeable_ranks[bytes([i])] for i in range(256)}
        self.inverse_byte_shuffle = {v: k for k, v in self.byte_shuffle.items()}'''
H2_MARK1 = '        # your code: byte_shuffle and inverse_byte_shuffle for raw bytes 0..255'
H2_ANS2 = '''        text_bytes = bytes(self.byte_shuffle[b] for b in text_bytes)
        ids = super()._encode_chunk(text_bytes)'''
H2_MARK2 = '        # your code: permute text_bytes with byte_shuffle, then run super()._encode_chunk\n        ids = []'
H2_ANS3 = '''        text_bytes = b"".join(self.vocab[idx] for idx in ids)
        text_bytes = bytes(self.inverse_byte_shuffle[b] for b in text_bytes)'''
H2_MARK3 = '        # your code: join vocab bytes, then un-permute with inverse_byte_shuffle\n        text_bytes = b""'
H2_BOX = (
    cut(H_GPT4_CLASS, H2_ANS1, H2_MARK1)
    .replace(H2_ANS2, H2_MARK2)
    .replace(H2_ANS3, H2_MARK3)
)
V.step(kind='mac', id='h2', part='H', at='1:26:32', title='GPT4Tokenizer: byte shuffle to match tiktoken',
  say='GPT-4 permutes the 256 raw byte ids before BPE merges. Map each raw byte <code>i</code> to <code>mergeable_ranks[bytes([i])]</code> in <code>self.byte_shuffle</code> (and build its inverse). Permute bytes in <code>_encode_chunk</code> before calling <code>super()._encode_chunk</code>, and un-permute them in <code>decode</code> before UTF-8 decoding.',
  given=H_GPT4_HEAD,
  box=H2_BOX,
  blanks=[(H2_MARK1, H2_ANS1), (H2_MARK2, H2_ANS2), (H2_MARK3, H2_ANS3)],
  hint='<code>bytes(self.byte_shuffle[b] for b in text_bytes)</code> turns the permuted ints back into a <code>bytes</code> object. In <code>decode</code>, join <code>self.vocab[idx]</code> first, then apply <code>self.inverse_byte_shuffle</code> to every byte.',
  holes='''        self.byte_shuffle = {i: mergeable_ranks[bytes([____])] for i in range(256)}
        self.inverse_byte_shuffle = {v: k for k, v in self.byte_shuffle.____()}
        # in _encode_chunk:
        text_bytes = bytes(self.____[b] for b in text_bytes)
        ids = super().____(text_bytes)
        # in decode:
        text_bytes = b"".join(self.vocab[idx] for idx in ____)
        text_bytes = bytes(self.____[b] for b in text_bytes)''',
  checks='''
_enc = tiktoken.get_encoding("cl100k_base")
_g4 = GPT4Tokenizer()
_s1 = "hello world!!!? (안녕하세요!) lol123 😉"
_s2 = "    hello world!!!"
_sp = "<|endoftext|>Hello<|fim_prefix|>mid<|fim_suffix|>end<|endofprompt|>"
_chk('matches tiktoken cl100k_base on mixed English, Korean and emoji', lambda: _g4.encode(_s1) == _enc.encode(_s1))
_chk('matches tiktoken cl100k_base on leading spaces', lambda: _g4.encode(_s2) == _enc.encode(_s2))
_chk('matches tiktoken cl100k_base on special tokens', lambda: _g4.encode(_sp, allowed_special="all") == _enc.encode(_sp, allowed_special="all"))
_chk('decode round-trips back to the exact original string', lambda: _g4.decode(_g4.encode(_s1)) == _s1 and _g4.decode(_g4.encode("")) == "")
''')

# ---------- Part I: Step 5 — SentencePiece: code-point BPE and byte fallback ----------
I_TRAIN_TEXT = 'train_text = "the cat sat on the mat. the cat ate the rat, then the rat sat on the hat."'
I_PRE_VOCAB = '''SPACE = "\\u2581"  # SentencePiece meta symbol '▁'

def sp_preprocess(text, add_dummy_prefix=True):
    if not text:
        return ""
    if add_dummy_prefix:
        text = " " + text
    return text.replace(" ", SPACE)

def build_sp_vocab(text):
    # Llama 2 layout: 0=<unk>, 1=<s>, 2=</s>, 3..258=<0x00>..<0xFF>, 259+=seen code points
    id_to_piece = {0: "<unk>", 1: "<s>", 2: "</s>"}
    for b in range(256):
        id_to_piece[3 + b] = f"<0x{b:02X}>"
    char_to_id = {}
    for ch in sorted(set(sp_preprocess(text))):
        idx = len(id_to_piece)
        id_to_piece[idx] = ch
        char_to_id[ch] = idx
    return id_to_piece, char_to_id'''

I1_ANS1 = '''    if not text:
        return ""
    if add_dummy_prefix:
        text = " " + text
    return text.replace(" ", SPACE)'''
I1_MARK1 = '    # your code: prepend one space if add_dummy_prefix (for non-empty text), then replace " " with SPACE\n    pass'
I1_ANS2 = '''    id_to_piece = {0: "<unk>", 1: "<s>", 2: "</s>"}
    for b in range(256):
        id_to_piece[3 + b] = f"<0x{b:02X}>"
    char_to_id = {}
    for ch in sorted(set(sp_preprocess(text))):
        idx = len(id_to_piece)
        id_to_piece[idx] = ch
        char_to_id[ch] = idx'''
I1_MARK2 = '    # your code: populate 0..2 special tokens, 3..258 byte tokens <0x00>..<0xFF>, and 259+ sorted unique chars\n    id_to_piece = {}\n    char_to_id = {}'
I1_BOX = cut(I_PRE_VOCAB, I1_ANS1, I1_MARK1).replace(I1_ANS2, I1_MARK2)

V.step(kind='here', id='i1', part='I', at='1:36:16', optional=True, title='SentencePiece preprocess and Llama 2 vocab layout',
  say='SentencePiece replaces spaces with <code>▁</code> (<code>SPACE</code>) and adds a dummy prefix space so <code>"world"</code> at the start and <code>" world"</code> inside text share one token. Write <code>sp_preprocess</code> and <code>build_sp_vocab</code> using Llama 2\'s id order: <code>0=&lt;unk&gt;</code>, <code>1=&lt;s&gt;</code>, <code>2=&lt;/s&gt;</code>, <code>3..258=&lt;0x00&gt;..&lt;0xFF&gt;</code>, then sorted unique characters seen in <code>sp_preprocess(text)</code>.',
  given=I_TRAIN_TEXT,
  box=I1_BOX,
  blanks=[(I1_MARK1, I1_ANS1), (I1_MARK2, I1_ANS2)],
  hint='For non-empty text, prepend <code>" "</code> when <code>add_dummy_prefix</code> is True, then call <code>.replace(" ", SPACE)</code>. Byte <code>b</code> lives at id <code>3 + b</code> with piece string <code>f"&lt;0x{b:02X}&gt;"</code>.',
  holes='''def sp_preprocess(text, add_dummy_prefix=True):
    if not text:
        return ""
    if add_dummy_prefix:
        text = ____ + text
    return text.replace(" ", ____)

def build_sp_vocab(text):
    id_to_piece = {0: "<unk>", 1: "<s>", 2: "</s>"}
    for b in range(256):
        id_to_piece[____ + b] = f"<0x{b:02X}>"
    char_to_id = {}
    for ch in sorted(set(____(text))):
        idx = len(id_to_piece)
        id_to_piece[idx] = ____
        char_to_id[ch] = ____
    return id_to_piece, char_to_id''',
  checks='''
_chk('sp_preprocess adds dummy prefix and replaces every space with ▁', lambda: sp_preprocess("hello world") == "\\u2581hello\\u2581world" and sp_preprocess("hello world", add_dummy_prefix=False) == "hello\\u2581world" and sp_preprocess("a  b") == "\\u2581a\\u2581\\u2581b")
_chk('sp_preprocess returns empty string for empty input', lambda: sp_preprocess("") == "" and sp_preprocess("a") == "\\u2581a")
_id2p, _c2i = build_sp_vocab(train_text)
_chk('special tokens sit at ids 0, 1, 2', lambda: _id2p.get(0) == "<unk>" and _id2p.get(1) == "<s>" and _id2p.get(2) == "</s>")
_chk('256 byte-fallback tokens sit at ids 3..258 formatted as <0x00>..<0xFF>', lambda: _id2p.get(3) == "<0x00>" and _id2p.get(3 + 65) == "<0x41>" and _id2p.get(258) == "<0xFF>")
_seen = sorted(set((" " + train_text).replace(" ", SPACE)))
_chk('seen code points start at id 259 in sorted order and invert cleanly', lambda: len(_c2i) == len(_seen) and all(_c2i[c] == 259 + i and _id2p[259 + i] == c for i, c in enumerate(_seen)))
''')

I_CLASS = '''class CodePointTokenizer:
    def __init__(self):
        self.id_to_piece = {}
        self.char_to_id = {}
        self.merges = {}

    def train(self, text, num_merges):
        self.id_to_piece, self.char_to_id = build_sp_vocab(text)
        self.merges = {}
        ids = [self.char_to_id[ch] for ch in sp_preprocess(text)]
        for _ in range(num_merges):
            stats = get_stats(ids)
            if not stats:
                break
            pair = max(stats, key=stats.get)
            idx = len(self.id_to_piece)
            ids = merge(ids, pair, idx)
            self.merges[pair] = idx
            self.id_to_piece[idx] = self.id_to_piece[pair[0]] + self.id_to_piece[pair[1]]

    def encode(self, text, byte_fallback=True, add_dummy_prefix=True):
        ids = []
        for ch in sp_preprocess(text, add_dummy_prefix=add_dummy_prefix):
            if ch in self.char_to_id:
                ids.append(self.char_to_id[ch])
            elif byte_fallback:
                ids.extend(3 + b for b in ch.encode("utf-8"))
            else:
                ids.append(0)  # <unk>
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids'''

I2_ANS1 = '''        ids = [self.char_to_id[ch] for ch in sp_preprocess(text)]
        for _ in range(num_merges):
            stats = get_stats(ids)
            if not stats:
                break
            pair = max(stats, key=stats.get)
            idx = len(self.id_to_piece)
            ids = merge(ids, pair, idx)
            self.merges[pair] = idx
            self.id_to_piece[idx] = self.id_to_piece[pair[0]] + self.id_to_piece[pair[1]]'''
I2_MARK1 = '        # your code: encode training chars to ids and run num_merges BPE steps on code points\n        pass'
I2_ANS2 = '''        for ch in sp_preprocess(text, add_dummy_prefix=add_dummy_prefix):
            if ch in self.char_to_id:
                ids.append(self.char_to_id[ch])
            elif byte_fallback:
                ids.extend(3 + b for b in ch.encode("utf-8"))
            else:
                ids.append(0)  # <unk>
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])'''
I2_MARK2 = '        # your code: map known chars to char_to_id, unknown chars to shifted UTF-8 bytes or <unk> (0), then apply merges\n        pass'
I2_BOX = cut(I_CLASS, I2_ANS1, I2_MARK1).replace(I2_ANS2, I2_MARK2)

V.step(kind='here', id='i2', part='I', at='1:38:11', optional=True, title='CodePointTokenizer: train and encode with byte fallback',
  say='Unlike tiktoken (byte-level BPE first), SentencePiece runs BPE on Unicode code-point ids and falls back to UTF-8 bytes only for unseen characters. Complete <code>train</code> (BPE over code-point ids) and <code>encode</code>: emit <code>3 + b</code> for each UTF-8 byte of an unseen char when <code>byte_fallback=True</code>, or <code>0</code> (<code>&lt;unk&gt;</code>) when <code>False</code>, then merge earliest learned pairs first.',
  given=I_TRAIN_TEXT + '\n\n' + GET_STATS + '\n\n' + MERGE + '\n\n' + I_PRE_VOCAB,
  box=I2_BOX,
  blanks=[(I2_MARK1, I2_ANS1), (I2_MARK2, I2_ANS2)],
  hint='In <code>train</code>, start each new merge at <code>idx = len(self.id_to_piece)</code> and store the concatenated string piece in <code>self.id_to_piece[idx]</code>. In <code>encode</code>, use <code>ids.extend(3 + b for b in ch.encode("utf-8"))</code> for byte fallback, then apply the standard <code>min(stats, key=lambda p: self.merges.get(p, float("inf")))</code> loop.',
  holes='''        # in train:
        ids = [self.char_to_id[ch] for ch in sp_preprocess(text)]
        for _ in range(num_merges):
            stats = get_stats(ids)
            if not stats:
                break
            pair = max(stats, key=stats.get)
            idx = len(self.id_to_piece)
            ids = merge(ids, pair, idx)
            self.merges[____] = ____
            self.id_to_piece[idx] = self.id_to_piece[pair[0]] + self.id_to_piece[pair[1]]
        # in encode:
        for ch in sp_preprocess(text, add_dummy_prefix=add_dummy_prefix):
            if ch in self.char_to_id:
                ids.append(self.char_to_id[ch])
            elif byte_fallback:
                ids.extend(____ + b for b in ch.encode("utf-8"))
            else:
                ids.append(____)''',
  checks='''
_tok = CodePointTokenizer()
_ref_p, _ref_c = build_sp_vocab(train_text)
_base_n = len(_ref_p)
_ref_m = {}
_rids = [_ref_c[ch] for ch in sp_preprocess(train_text)]
for _ in range(10):
    _st = get_stats(_rids)
    _bp = max(_st, key=_st.get)
    _ni = len(_ref_p)
    _rids = merge(_rids, _bp, _ni)
    _ref_m[_bp] = _ni
    _ref_p[_ni] = _ref_p[_bp[0]] + _ref_p[_bp[1]]
def _ref_enc(t):
    out = [_ref_c[ch] for ch in sp_preprocess(t)]
    for _p, _i in _ref_m.items():
        out = merge(out, _p, _i)
    return out
_tok.train(train_text, 10)
_chk('train learns 10 code-point merges and piece strings matching reference', lambda: len(_tok.merges) == 10 and len(_tok.id_to_piece) == _base_n + 10 and _tok.merges == _ref_m and _tok.id_to_piece == _ref_p)
_chk('dummy prefix makes "cat" at start match " cat" without dummy prefix', lambda: len(_tok.encode("cat")) > 0 and _tok.encode("cat") == _tok.encode(" cat", add_dummy_prefix=False) and _tok.encode("on cat")[-len(_tok.encode("cat")):] == _tok.encode("cat"))
_ko_bytes = [3 + b for b in "안".encode("utf-8")]
_chk('unseen Korean char with byte_fallback=True emits ▁ plus UTF-8 bytes shifted by +3', lambda: _tok.encode("안", byte_fallback=True) == [_tok.char_to_id[SPACE]] + _ko_bytes)
_chk('unseen Korean char with byte_fallback=False emits <unk> (id 0)', lambda: _tok.encode("안", byte_fallback=False) == [_tok.char_to_id[SPACE], 0])
_chk('encode applies earliest merges first matching reference on train_text and overlapping pairs', lambda: _tok.encode(train_text) == _ref_enc(train_text) and _tok.encode("n the cat ") == _ref_enc("n the cat "))
''')

I_DECODE = '''    def decode(self, ids, strip_dummy_prefix=True):
        out = []
        buf = bytearray()
        for idx in ids:
            if 3 <= idx <= 258:
                buf.append(idx - 3)
            else:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                if idx not in (1, 2):  # skip <s>, </s>
                    out.append(self.id_to_piece[idx])
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        text = "".join(out).replace(SPACE, " ")
        if strip_dummy_prefix and text.startswith(" "):
            text = text[1:]
        return text'''

I3_ANS = '''        for idx in ids:
            if 3 <= idx <= 258:
                buf.append(idx - 3)
            else:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                if idx not in (1, 2):  # skip <s>, </s>
                    out.append(self.id_to_piece[idx])
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        text = "".join(out).replace(SPACE, " ")
        if strip_dummy_prefix and text.startswith(" "):
            text = text[1:]'''
I3_MARK = '        # your code: buffer consecutive byte ids (3..258) to decode as UTF-8, join pieces, replace SPACE, strip one dummy prefix space\n        text = ""'
I3_BOX = cut(I_CLASS + '\n\n' + I_DECODE, I3_ANS, I3_MARK)

V.step(kind='here', id='i3', part='I', at='1:40:18', optional=True, title='decode: stitch code-point pieces and UTF-8 byte runs',
  say='Regular tokens (<code>&gt;= 259</code>) hold strings while byte-fallback tokens (<code>3..258</code>) hold single raw bytes. Buffer consecutive byte-fallback ids into <code>buf</code> and decode each run together as UTF-8 before appending regular pieces (skipping <code>&lt;s&gt;</code>/<code>&lt;/s&gt;</code>). Then replace <code>SPACE</code> with <code>" "</code> and strip at most one leading dummy space.',
  given=I_TRAIN_TEXT + '\n\n' + GET_STATS + '\n\n' + MERGE + '\n\n' + I_PRE_VOCAB,
  box=I3_BOX,
  blanks=[(I3_MARK, I3_ANS)],
  hint='For <code>3 &lt;= idx &lt;= 258</code>, call <code>buf.append(idx - 3)</code>. Flush <code>buf.decode("utf-8", errors="replace")</code> both before a non-byte token and once after the loop. Strip only one space with <code>text[1:]</code> (not <code>lstrip</code>) so real leading spaces survive.',
  holes='''        for idx in ids:
            if 3 <= idx <= 258:
                buf.append(idx - ____)
            else:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                if idx not in (1, 2):
                    out.append(self.id_to_piece[idx])
        if ____:
            out.append(buf.decode("utf-8", errors="replace"))
        text = "".join(out).replace(____, " ")
        if strip_dummy_prefix and text.startswith(" "):
            text = text[____:]''',
  checks='''
_tok = CodePointTokenizer()
_tok.train(train_text, 10)
_chk('round-trips the English training text', lambda: _tok.decode(_tok.encode(train_text)) == train_text)
_mix = "the cat 안녕하세요 👋!"
_chk('round-trips mixed English, unseen Korean and emoji via byte fallback', lambda: _tok.decode(_tok.encode(_mix)) == _mix)
_chk('flushes a trailing byte-fallback run and replaces invalid UTF-8 bytes', lambda: _tok.decode(_tok.encode("cat 안")) == "cat 안" and _tok.decode([3 + 0x80], strip_dummy_prefix=False) == "\\ufffd")
_chk('maps <unk> (0) to "<unk>" and skips <s> (1) and </s> (2)', lambda: _tok.decode([1] + _tok.encode("cat 안", byte_fallback=False) + [2]) == "cat <unk>")
_chk('strips only one dummy prefix space when enabled and keeps it when False', lambda: _tok.decode(_tok.encode(" the cat")) == " the cat" and _tok.decode(_tok.encode("cat"), strip_dummy_prefix=False) == " cat" and _tok.decode([]) == "")
''')
