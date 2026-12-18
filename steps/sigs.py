"""Signature hints for the code box: run with the build-along venv (it needs torch).

Reads a JSON list of call names on stdin ('torch.multinomial', 'F.cross_entropy', 'len', '.sum' for a method)
and prints {name: [[where, signature, description, [arg lines]], ...]} for each name it can find.
"""
import builtins, importlib, inspect, json, re, sys

ALIAS = {'F': 'torch.nn.functional', 'nn': 'torch.nn', 'dist': 'torch.distributed', 'np': 'numpy'}
METHOD_TYPES = (
    'torch.Tensor',
    'str',
    'bytes',
    'list',
    'dict',
    'set',
    'torch.Generator',
    'torch.nn.Module',
    'torch.optim.Optimizer',
    'tiktoken.Encoding',
    're.Pattern',
    'io.TextIOWrapper',
)  # where '.name(' is looked up, in this order
SKIP_METHODS = {('io.TextIOWrapper', '.detach')}
DESC_MAX, ARG_MAX, ARGS_MAX = 360, 240, 8

# Supplemental contract hints for high-use APIs whose upstream docstrings are empty or bury key arguments.
SUPPLEMENT = {
    ('tiktoken', 'get_encoding'): (
        None,
        'Load a built-in tiktoken BPE encoding by name.',
        ["encoding_name (str): Encoding name such as 'gpt2', 'r50k_base', 'p50k_base', 'cl100k_base' (GPT-4), or 'o200k_base'."],
    ),
    ('tiktoken', 'Encoding'): (
        None,
        'Create a custom tiktoken BPE Encoding from a split regex, mergeable token ranks, and special tokens.',
        [
            'name (str): Unique name for this encoding.',
            'pat_str (str): Regex pattern used to split input text into chunks before BPE.',
            'mergeable_ranks (dict[bytes, int]): Mapping from token bytes to integer token id.',
            'special_tokens (dict[str, int]): Mapping from special token string to integer token id.',
        ],
    ),
    ('Encoding', 'encode'): (
        "encode(text: str, *, allowed_special=set(), disallowed_special='all') -> list[int]",
        None,
        [
            'text (str): Input string to encode into token ids.',
            "allowed_special (set[str] | 'all'): Special tokens allowed in text (default set(); pass 'all' to allow every special token).",
            "disallowed_special (Collection[str] | 'all'): Special tokens that raise ValueError if seen (default 'all'; pass () to disable).",
        ],
    ),
    ('Encoding', 'decode'): (
        None,
        None,
        [
            'tokens (Sequence[int]): Sequence of integer token ids to decode.',
            "errors (str): UTF-8 error handling scheme. Defaults to 'replace' (lossy for invalid bytes); pass 'strict' to raise.",
        ],
    ),
    ('re', 'findall'): (
        None,
        None,
        [
            'pattern (str | Pattern): Regular expression to search for.',
            'string (str): Input text to search.',
            'flags (int, optional): Regex flags such as re.IGNORECASE (default 0).',
        ],
    ),
    ('re', 'split'): (
        None,
        None,
        [
            'pattern (str | Pattern): Regular expression delimiter. Wrap in (...) to keep matched delimiters in the result.',
            'string (str): Input text to split.',
            'maxsplit (int, optional): Maximum number of splits (0 means no limit).',
        ],
    ),
    ('', 'bytes'): (
        None,
        'Construct an immutable sequence of byte values (integers 0–255).',
        [
            'iterable_of_ints: e.g. bytes([65]) -> b"A" (each int must be in 0..255).',
            'string, encoding[, errors]: e.g. bytes("hi", "utf-8") -> b"hi".',
            'int: e.g. bytes(4) -> b"\\x00\\x00\\x00\\x00" (zero-filled).',
        ],
    ),
    ('dist', 'all_reduce'): (
        'all_reduce(tensor: Tensor, op=dist.ReduceOp.SUM, group=None, async_op=False) -> Work | None',
        None,
        [
            'tensor (Tensor): Input and output of the collective. Operates in-place so every rank gets the same final result.',
            'op (ReduceOp, optional): Element-wise reduction from dist.ReduceOp (SUM, AVG, PRODUCT, MIN, MAX). Defaults to ReduceOp.SUM.',
            'group (ProcessGroup, optional): Process group to work on. Uses the default process group if None.',
            'async_op (bool, optional): Whether this op should be asynchronous (default False).',
        ],
    ),
}


def clean(t):
    t = re.sub(r':(?:func|meth|attr|class|mod|ref|math|obj|data):`~?([^`<]*?)(?:<[^>]*>)?`', r'\1', t)
    return re.sub(r'``([^`]*)``', r'\1', t).replace('`', '')


def resolve(dotted):
    parts = dotted.split('.')
    head = ALIAS.get(parts[0], parts[0])
    try:
        obj = importlib.import_module(head)
    except ImportError:
        obj = getattr(builtins, head, None)
        if obj is None:
            return None
    for p in parts[1:]:
        obj = getattr(obj, p, None)
        if obj is None:
            return None
    return obj


def describe(obj, name, where=''):
    doc = inspect.getdoc(obj) or ''
    sig = ''
    lines = doc.split('\n')
    first = lines[0].strip() if lines else ''
    if re.match(r'[\w.]+\(.*\)', first):          # C functions put the signature on the first line(s)
        sig = first
        idx = 1
        while idx < len(lines) and re.match(r'[\w.]+\(.*\)', lines[idx].strip()):
            idx += 1
        doc = '\n'.join(lines[idx:])
    else:
        try:
            sig = name.split('.')[-1] + str(inspect.signature(obj))
        except (TypeError, ValueError):
            sig = name.split('.')[-1] + '(...)'
    ref = re.match(r'\s*(?:See|Out-of-place version of) :(?:func|meth):`~?([\w.]+)`', doc)
    if ref and resolve(ref.group(1)) is not None:  # Tensor.sum says only "See torch.sum"
        doc = inspect.getdoc(resolve(ref.group(1))) or ''
        if re.match(r'[\w.]+\(.*\)', doc.split('\n', 1)[0].strip()):
            doc = doc.split('\n', 1)[1] if '\n' in doc else ''
    paras = [
        p for p in re.split(r'\n\s*\n', doc.strip())
        if p.strip() and not p.lstrip().startswith(('..', '>>>', '```'))
    ]
    desc = clean(' '.join(paras[0].split())) if paras else ''
    if not desc and ' -> ' in sig:
        lhs, rhs = sig.split(' -> ', 1)
        if len(rhs.split()) >= 3:                 # e.g. D.items() -> a set-like object providing a view on D's items
            sig, desc = lhs.strip(), rhs.strip()
    if len(desc) > DESC_MAX:
        desc = desc[:DESC_MAX].rsplit(' ', 1)[0] + ' …'
    args = []
    for m in re.finditer(r'^(?:Args|Arguments|Keyword args|Keyword arguments|Parameters):\s*\n((?:[ \t]+.*\n?|\s*\n)+)', doc, re.M):
        block_lines = [l for l in m.group(1).split('\n') if l.strip()]
        ind = len(block_lines[0]) - len(block_lines[0].lstrip()) if block_lines else 0
        items = []                                  # one entry per argument, with its continuation lines
        for line in block_lines:
            if len(line) - len(line.lstrip()) <= ind:
                items.append(line.strip())
            elif items:
                items[-1] += ' ' + line.strip()
        for it in items:
            a = re.match(r'(\*{0,2}\w+)\s*(\([^)]*\))?\s*:\s*(.*)', it)
            if a and len(args) < ARGS_MAX:
                txt = clean(a.group(1) + (' ' + a.group(2) if a.group(2) else '') + ': ' + ' '.join(a.group(3).split()))
                txt = txt if len(txt) <= ARG_MAX else txt[:ARG_MAX].rsplit(' ', 1)[0] + ' …'
                if txt not in args:
                    args.append(txt)
    if not args:                                    # CPython style: "param\n  description..." or "  param\n    description..."
        for m in re.finditer(r'(?m)^([ \t]{0,2})([A-Za-z_]\w*)\n((?:\1[ \t]+\S.*\n?)+)', doc):
            pname = m.group(2)
            if pname in ('Example', 'Examples', 'Note', 'Notes', 'Warning', 'Returns', 'Raises'):
                continue
            pdesc = clean(' '.join(m.group(3).split()))
            txt = f'{pname}: {pdesc}'
            txt = txt if len(txt) <= ARG_MAX else txt[:ARG_MAX].rsplit(' ', 1)[0] + ' …'
            if txt not in args and len(args) < ARGS_MAX:
                args.append(txt)
    if not args:                                    # Fallback: surface inline Example: line (e.g. str.join / bytes.join)
        ex = re.search(r'(?m)^(Example:\s*.+)$', doc)
        if ex:
            txt = clean(' '.join(ex.group(1).split()))
            args.append(txt if len(txt) <= ARG_MAX else txt[:ARG_MAX].rsplit(' ', 1)[0] + ' …')
    sig = re.sub(r'\(self,?\s*', '(', clean(sig))
    sig = re.sub(r'\(\s*/\s*,?\s*', '(', sig)       # drop dangling leading '/' left after removing self
    sig = re.sub(r": '([^']+)'", r': \1', sig)      # unwrap stringified type annotations
    sig = re.sub(r"-> '([^']+)'", r'-> \1', sig)
    sig = re.sub(r'^(?:\w+\.)+', '', sig)           # the page adds the module or type
    short = name.split('.')[-1]
    sup = SUPPLEMENT.get((where, short))
    if sup:
        s_sig, s_desc, s_args = sup
        if s_sig is not None:
            sig = s_sig
        if s_desc is not None:
            desc = s_desc
        if s_args is not None:
            args = list(s_args)
    return [sig, desc, args]


def main():
    out = {}
    for name in json.load(sys.stdin):
        found = []
        if name.startswith('.'):
            for t in METHOD_TYPES:
                if (t, name) in SKIP_METHODS:
                    continue
                obj = resolve(t + name)
                if obj is not None:
                    where = t.split('.')[-1]
                    found.append([where, *describe(obj, name[1:], where=where)])
            found = found[:3]
        else:
            obj = resolve(name)
            if obj is not None and callable(obj):
                where = name.rsplit('.', 1)[0] if '.' in name else ''
                found.append([where, *describe(obj, name, where=where)])
        if found:
            out[name] = found
    json.dump(out, sys.stdout, ensure_ascii=False)


if __name__ == '__main__':
    main()
