"""Signature hints for the code box: run with the build-along venv (it needs torch).

Reads a JSON list of call names on stdin ('torch.multinomial', 'F.cross_entropy', 'len', '.sum' for a method)
and prints {name: [[where, signature, description, [arg lines]], ...]} for each name it can find.
"""
import builtins, importlib, inspect, json, re, sys

ALIAS = {'F': 'torch.nn.functional', 'nn': 'torch.nn', 'np': 'numpy'}
METHOD_TYPES = ('torch.Tensor', 'str', 'list', 'dict', 'torch.Generator', 'torch.nn.Module', 'torch.optim.Optimizer')  # where '.name(' is looked up, in this order
DESC_MAX, ARG_MAX, ARGS_MAX = 360, 150, 8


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


def describe(obj, name):
    doc = inspect.getdoc(obj) or ''
    sig = ''
    first = doc.split('\n', 1)[0].strip()
    if re.match(r'[\w.]+\(.*\)', first):          # C functions put the signature on the first line
        sig, doc = first, doc.split('\n', 1)[1] if '\n' in doc else ''
    else:
        try:
            sig = name.split('.')[-1] + str(inspect.signature(obj))
        except (TypeError, ValueError):
            sig = name.split('.')[-1] + '(...)'
    ref = re.match(r'\s*See :(?:func|meth):`~?([\w.]+)`', doc)
    if ref and resolve(ref.group(1)) is not None:  # Tensor.sum says only "See torch.sum"
        doc = inspect.getdoc(resolve(ref.group(1))) or ''
        if re.match(r'[\w.]+\(.*\)', doc.split('\n', 1)[0].strip()):
            doc = doc.split('\n', 1)[1] if '\n' in doc else ''
    paras = [p for p in re.split(r'\n\s*\n', doc.strip()) if p.strip() and not p.lstrip().startswith('..')]
    desc = clean(' '.join(paras[0].split())) if paras else ''
    if len(desc) > DESC_MAX:
        desc = desc[:DESC_MAX].rsplit(' ', 1)[0] + ' …'
    args = []
    for m in re.finditer(r'^(?:Args|Arguments|Keyword args|Keyword arguments|Parameters):\s*\n((?:[ \t]+.*\n?|\s*\n)+)', doc, re.M):
        lines = [l for l in m.group(1).split('\n') if l.strip()]
        ind = len(lines[0]) - len(lines[0].lstrip()) if lines else 0
        items = []                                  # one entry per argument, with its continuation lines
        for line in lines:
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
    sig = re.sub(r'^(?:\w+\.)+', '', re.sub(r'\(self,?\s*', '(', clean(sig)))   # the page adds the module or type
    return [sig, desc, args]


def main():
    out = {}
    for name in json.load(sys.stdin):
        found = []
        if name.startswith('.'):
            for t in METHOD_TYPES:
                obj = resolve(t + name)
                if obj is not None:
                    found.append([t.split('.')[-1], *describe(obj, name[1:])])
            found = found[:2]
        else:
            obj = resolve(name)
            if obj is not None and callable(obj):
                found.append([name.rsplit('.', 1)[0] if '.' in name else '', *describe(obj, name)])
        if found:
            out[name] = found
    json.dump(out, sys.stdout, ensure_ascii=False)


if __name__ == '__main__':
    main()
