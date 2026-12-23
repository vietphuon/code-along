"""Shared parts of the Zero to Hero code-along: the step format, the check harness and the self-test.

One module per video (v01.py ... v09.py) builds a Video:

    from ca_lib import Video, cut
    V = Video(n=2, vid='PaCmpygFfXo', title='makemore 1: bigrams', folder='02-makemore-bigram')
    V.part('A', 'Counting bigrams', 'step02_bigram_dict.py', '0:06:24')
    V.step(id='a1', part='A', kind='here', at='0:07:30', title='...', say='...',
           given='...', box=cut(CODE, ANS, MARKER), blanks=[(MARKER, ANS)],
           hint='...', holes='...', checks='''_chk('label', lambda: ...)''')

Step kinds:
- 'here': plain Python. The page runs it with Brython (no numpy, no torch, no file reads).
- 'mac':  PyTorch. The page only checks the syntax. The Mac grader runs it with the build-along venv,
          with the working folder at ~/code/ml-wiki/build-along/<folder>, so 'data/names.txt' opens.

The program that runs is: given + box (with the owner's code) + CHECK_HEAD + checks + a tail.
Checks call _chk(label, fn): fn() must return True. _close(a, b, tol) compares two numbers.

Self-test (python3 speedrun-codealong-build.py --test v02): every answer passes all checks,
and every blank box passes none (or the program fails). PyTorch runs go one at a time (file lock).
"""
import fcntl, json, os, pathlib, re, subprocess, sys, tempfile, time

HOME = pathlib.Path.home()
BA = pathlib.Path(os.environ.get('CODEALONG_BUILD_ALONG_DIR', str(HOME / 'code/ml-wiki/build-along')))
VENV_PY = BA / '.venv/bin/python'
LOCK = pathlib.Path(os.environ.get('CODEALONG_LOCK', str(pathlib.Path(__file__).resolve().parent.parent / 'data/.torch.lock')))

CHECK_HEAD = '''
_out = []
def _chk(label, fn):
    try:
        _out.append([label, bool(fn()), ''])
    except Exception as _e:
        _out.append([label, False, type(_e).__name__ + ': ' + str(_e)])
def _close(a, b, tol=1e-6):
    return abs(a - b) <= tol
'''
TRAIN_HEAD = '''
import json as _ca_json, math as _ca_math, os as _ca_os, time as _ca_time
_CA_SELFTEST_STEPS = int(_ca_os.environ.get('CODEALONG_SELFTEST_STEPS', '0') or '0')
_CA_T0 = _ca_time.time()
_CA_HISTORY = []
def _ca_device():
    import torch as _t
    if _t.cuda.is_available():
        try:
            _t.set_float32_matmul_precision('high')
        except Exception:
            pass
        try:
            _name = _t.cuda.get_device_name(0)
        except Exception:
            _name = 'GPU'
        print('@@DEVICE@@cuda (' + _name + ')', flush=True)
        return 'cuda'
    if getattr(_t.backends, 'mps', None) and _t.backends.mps.is_available():
        print('@@DEVICE@@mps (Apple M1)', flush=True)
        return 'mps'
    print('@@DEVICE@@cpu', flush=True)
    return 'cpu'
def _ca_tick(step, max_iters, train_loss, val_loss=None):
    tl = float(train_loss)
    if not _ca_math.isfinite(tl):
        return
    vl = None if val_loss is None else float(val_loss)
    if vl is not None and not _ca_math.isfinite(vl):
        vl = None
    rec = {
        'step': int(step),
        'max_iters': int(max_iters),
        'train': round(tl, 4),
        'val': None if vl is None else round(vl, 4),
        'elapsed': round(_ca_time.time() - _CA_T0, 2),
    }
    _CA_HISTORY.append(rec)
    print('@@TICK@@' + _ca_json.dumps(rec, allow_nan=False), flush=True)
def _ca_sample(before, after):
    print('@@SAMPLE@@' + _ca_json.dumps({'before': str(before), 'after': str(after)}, allow_nan=False), flush=True)
'''
TAIL_PAGE = '\nfrom browser import window as _w\n_w.DRILL_OUT = _out\n_w.CA_NAMES = _names\n'
TAIL_TEST = "\nimport json as _j\nprint('\\n@@NAMES@@' + _j.dumps(_names, allow_nan=False))\nprint('@@STEP@@' + _j.dumps(_out, allow_nan=False))\n"

# Debug help, shared by the Code-Along and Code Drills pages and their Mac graders.
# MARK goes between the given code and the box: it keeps the globals before the box,
# and its printed marker splits the given code's output from the box's output.
MARK = "_g0 = dict(globals()); print('\\n@@BOX@@')\n"
# NAMES goes after the box, with _src = the box text: _names lists each name the box set or changed.
NAMES = r'''
import re as _re
def _desc(_v):
    _t = type(_v).__name__
    try:
        if hasattr(_v, 'shape') and hasattr(_v, 'dtype'):
            _d = '%s %s %s' % ('tensor' if _t == 'Tensor' else _t, tuple(_v.shape), str(_v.dtype).replace('torch.', ''))
            if (_v.numel() if hasattr(_v, 'numel') else _v.size) <= 8:
                _d += ' = ' + str(_v.tolist())
        elif isinstance(_v, type):
            _d = 'class'
        elif _t in ('function', 'method', 'builtin_function_or_method'):
            _d = 'function'
        elif isinstance(_v, (list, tuple, dict, set)) and len(_v) > 4:
            _h = []
            for _x in _v:
                if len(_h) == 3:
                    break
                _h.append(repr(_x)[:24] + (': ' + repr(_v[_x])[:24] if isinstance(_v, dict) else ''))
            _d = '%s of %d: %s, ...' % (_t, len(_v), ', '.join(_h))
        else:
            _d = repr(_v)
    except Exception as _e:
        _d = _t + ' (' + type(_e).__name__ + ')'
    return _d if len(_d) <= 100 else _d[:97] + '...'
def _vals(_v):
    # a small tensor's values ride along as a third entry, for the live visuals in the page
    try:
        if type(_v).__name__ == 'Tensor' and _v.numel() <= 64:
            import math as _math
            _fs = [float(_x) for _x in _v.detach().flatten().tolist()]
            if all(_math.isfinite(_x) for _x in _fs):
                return [[round(_x, 5) for _x in _fs]]
    except Exception:
        pass
    return []
_g0 = globals().get('_g0') or {}
_seen = set()
for _l in _src.split('\n'):
    _m = _re.match(r'[ \t]*(?:for[ \t]+)?([A-Za-z]\w*)\s*(?:\[[^\n]*?\]|\.\w+)*\s*(?:[-+*/@%&|^]|//|\*\*|<<|>>)?(?:=(?!=)|[ \t]in\b)', _l)
    if _m:
        _seen.add(_m.group(1))
_names = []
for _k, _v in list(globals().items()):
    if _k.startswith('_') or not _k.isidentifier() or type(_v).__name__ == 'module' or (_k in _g0 and _g0[_k] is _v and _k not in _seen):
        continue
    _names.append([_k, _desc(_v)] + _vals(_v))
if len(_names) > 20:
    _names = _names[:20] + [['...', '%d more names' % (len(_names) - 20)]]
'''
OUT_MAX = 3000


def printed(stdout):
    """What the box printed: the text after the marker line, up to the last names line, at most OUT_MAX characters."""
    i = stdout.find('@@BOX@@\n')
    t = stdout[i + 8:] if i >= 0 else stdout
    j = t.rfind('\n@@NAMES@@')
    t = (t[:j] if j >= 0 else t).rstrip('\n')
    return t if len(t) <= OUT_MAX else t[:OUT_MAX] + '\n... %d more characters' % (len(t) - OUT_MAX)


def debug_parts(stdout):
    lines = [l for l in stdout.splitlines() if l.startswith('@@NAMES@@')]
    names = json.loads(lines[-1][9:]) if lines else []
    return {'out': printed(stdout), 'names': names}


# The page side: sys.stdout goes to caWrite, and showDebug puts the output and the names under a result.
STDOUT_PY = "import sys\nfrom browser import window\nclass _W:\n    def write(self, t):\n        window.caWrite(t)\n        return len(t)\n    def flush(self):\n        pass\nsys.stdout = _W()\n"
DEBUG_JS = r'''
// print() output: sys.stdout writes here (STDOUT_PY), capped so that a printing loop cannot fill the memory
const OUT_MAX = %d;
let PR = '', PRCUT = 0;
window.caWrite = t => { t = String(t); const room = 100000 - PR.length; PR += t.slice(0, Math.max(room, 0)); PRCUT += Math.max(t.length - Math.max(room, 0), 0); };
function printed() {
  let t = PR; const i = t.indexOf('@@BOX@@\n'); if (i >= 0) t = t.slice(i + 8);
  t = t.replace(/\n+$/, '');
  return t.length <= OUT_MAX && !PRCUT ? t : t.slice(0, OUT_MAX) + '\n... ' + (t.length - OUT_MAX + PRCUT) + ' more characters';
}
function showDebug(box, out, names) {
  if (out) { box.appendChild(el('span', 'label', 'Output')); box.appendChild(el('pre', 'printed', esc(out))); }
  if (names && names.length) {
    box.appendChild(el('span', 'label', 'Names your code set'));
    const ul = el('ul', 'names');
    names.forEach(x => ul.appendChild(el('li', null, '<code>' + esc(x[0]) + '</code><span>' + esc(x[1]) + '</span>')));
    box.appendChild(ul);
  }
}
''' % OUT_MAX
DEBUG_CSS = '''
.printed{font-family:var(--mono);font-size:12px;line-height:1.45;white-space:pre;overflow:auto;max-width:100%;max-height:18em;margin:0;padding:8px 10px;border:1px solid var(--line);border-radius:8px;color:var(--fg)}
.names{display:grid;gap:3px;margin:0;padding:0;list-style:none;font-size:13px;min-width:0}
.names li{display:flex;gap:8px;align-items:baseline;min-width:0}
.names code{font-family:var(--mono);font-weight:600;flex:none}
.names span{font-family:var(--mono);font-size:12px;color:var(--muted);overflow-wrap:anywhere;min-width:0}
'''
# The page side of a PyTorch run: the codealong extension (ca_server.py) on the Mac, reached through the Claude app.
# macRun resolves {r: result} or {off: why the Mac check is off}. It never retries by itself.
MAC_JS = r'''
const mcpReady = Promise.resolve().then(() => claude.use('mcp')).catch(() => null);
async function macRun(args) {
  const m = await mcpReady;
  if (!m) return {off: 'It works only when this page is open in the Claude app on the Mac.'};
  try {
    const res = await m.callTool('host:codealong', 'run_step', args, {cache: false});
    let r = res && (res.payload ?? res.structuredContent);
    if (typeof r === 'string') try { r = JSON.parse(r); } catch (e) {}
    if (!r || typeof r !== 'object') return {off: 'The Mac ran the code, but no result came back to the page. Click Run checks again.'};
    return {r};
  }
  catch (e) {
    if (e.code === 'server_not_connected') return {off: 'The Claude app on this Mac is not running the codealong extension. Click Run checks again. If it stays off, turn codealong on in Settings, Extensions.'};
    if (e.code === 'cancelled' || e.code === 'approval_required') return {off: 'The app did not allow the run.'};
    if (e.code === 'tool_error') return {off: 'The Mac server answered with an error: ' + e.message};
    return {off: 'The run failed (' + (e.code || 'error') + '): ' + e.message};
  }
}
'''

# Signature hints: while the cursor is inside a call, the box under the code shows that function's
# signature, first paragraph and arguments, from the docs of the build-along venv (sigs.py).
SIG_MODS = ['torch', 'F', 'nn', 'dist', 'np', 'math', 'random', 're', 'json', 'string', 'collections', 'itertools', 'tiktoken', 'regex', 'os']


def sig_names(texts):
    """Call names in code: 'torch.multinomial', 'len', and '.sum' for a method on anything else."""
    names = set()
    for t in texts:
        for m in re.finditer(r'(\.?)([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\(', t):
            parts = m.group(2).split('.')
            if parts[-1].startswith('__'):
                continue                            # dunder calls such as super().__init__( get no hint
            if m.group(1) or (len(parts) > 1 and parts[0] not in SIG_MODS):
                names.add('.' + parts[-1])
            else:
                names.add(m.group(2))
    return sorted(names)


def sig_table(names):
    """{name: [[where, signature, description, [args]], ...]} from sigs.py in the build-along venv."""
    r = subprocess.run([str(VENV_PY), '-I', str(pathlib.Path(__file__).with_name('sigs.py'))],
                       input=json.dumps(names), capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout)


SIG_JS = r'''
// the name of the call the cursor is in: 'torch.multinomial', 'len', or '.sum' for a method
function sigKey(text, pos) {
  for (let i = pos - 1, depth = 0; i >= 0 && i > pos - 2000; i--) {
    const ch = text[i];
    if (')]}'.includes(ch)) depth++;
    else if ('([{'.includes(ch)) {
      if (depth > 0) { depth--; continue; }
      const before = text.slice(Math.max(0, i - 120), i), m = ch === '(' && before.match(/([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*$/);
      if (!m) continue;   // a tuple, list or dict bracket: look further out
      const parts = m[1].split('.');
      if (before[m.index - 1] === '.' || (parts.length > 1 && !SIG_MODS.includes(parts[0]))) return '.' + parts[parts.length - 1];
      return m[1];
    }
  }
  return null;
}
function showSig(box, ta) {
  const k = document.activeElement === ta ? sigKey(ta.value, ta.selectionStart) : null, e = k && SIGS[k];
  if (!e) { box.hidden = true; return; }
  box.innerHTML = e.map(([where, sig, desc, args]) => '<code>' + esc((where ? where + '.' : '') + sig) + '</code>'
    + (desc ? '<p>' + esc(desc) + '</p>' : '') + (args.length ? '<ul>' + args.map(a => '<li>' + esc(a) + '</li>').join('') + '</ul>' : '')).join('<hr>');
  box.hidden = false;
}
function sigHints(ta) {
  const box = document.createElement('div'); box.className = 'sig'; box.hidden = true;
  const upd = () => showSig(box, ta);
  ['input', 'keyup', 'click', 'focus'].forEach(ev => ta.addEventListener(ev, upd));
  ta.addEventListener('blur', () => setTimeout(upd, 150));
  return box;
}
'''
SIG_CSS = '''
.sig{margin-top:6px;padding:8px 12px;border:1px solid var(--line);border-radius:8px;background:var(--bg);font-size:13px;max-width:100%;box-sizing:border-box;overflow-wrap:anywhere}
.sig code{font-family:var(--mono);font-size:12.5px;white-space:pre-wrap}
.sig p{margin:6px 0 0}
.sig ul{margin:6px 0 0;padding-left:18px;font-family:var(--mono);font-size:12px}
.sig hr{border:0;border-top:1px solid var(--line);margin:8px 0}
'''

FIELDS = ('id', 'part', 'kind', 'at', 'title', 'say', 'box', 'blanks', 'hint', 'holes', 'checks')


def secs(hms):
    if not hms:
        return 0
    h, m, s = map(int, hms.split(':'))
    return h * 3600 + m * 60 + s


def cut(code, ref, marker):
    """The box: the reference code with one block swapped for a marker comment."""
    assert code.count(ref) == 1, ref
    return code.replace(ref, marker)


def discover_video_numbers(steps_dir=None):
    """Return sorted chapter numbers for all steps/vNN.py modules present."""
    d = pathlib.Path(steps_dir) if steps_dir is not None else pathlib.Path(__file__).resolve().parent
    nums = []
    for p in sorted(d.glob('v[0-9][0-9].py')):
        m = re.fullmatch(r'v(\d{2})', p.stem)
        if m:
            n = int(m.group(1))
            if n >= 1:
                nums.append(n)
    return sorted(nums)


def resolve_run_cwd(folder, tmp_dir=None):
    """Resolve PyTorch working dir, falling back cleanly when BA/folder does not exist."""
    if folder:
        cand = BA / folder
        if cand.is_dir():
            return str(cand)
    if BA.is_dir():
        return str(BA)
    return str(tmp_dir) if tmp_dir is not None else tempfile.gettempdir()


class Video:
    def __init__(self, n, vid, title, folder, track=None, badge=None):
        self.n, self.vid, self.title, self.folder = n, vid, title, folder
        self.track = track if track is not None else ('speedrun' if n >= 13 else 'curriculum')
        self.badge = badge
        self.parts, self.steps = {}, []

    def part(self, key, title, file, at, visual=None):
        """visual: {'clip': mp4 published next to the page, 'live': a key in visuals.LIVE_JS}, shown above the part's steps."""
        self.parts[key] = (title, file, at, visual)

    def step(self, **k):
        miss = [f for f in FIELDS if f not in k]
        assert not miss, (k.get('id'), 'missing', miss)
        assert k['kind'] in ('here', 'mac', 'train'), (k['id'], k['kind'])
        assert k['part'] in self.parts, (k['id'], 'unknown part', k['part'])
        assert k['at'] == '' or re.fullmatch(r'\d:\d\d:\d\d', k['at']), (k['id'], k['at'])
        assert all(s['id'] != k['id'] for s in self.steps), ('duplicate id', k['id'])
        k['given'] = k.get('given', '').rstrip('\n')
        k['optional'] = bool(k.get('optional', False))
        if k['kind'] == 'train':
            assert isinstance(k.get('train_meta'), dict), (k['id'], 'train step requires train_meta')
        code = k['box']
        for marker, ans in k['blanks']:
            assert code.count(marker) == 1, (k['id'], 'marker must be in the box once', marker)
            code = code.replace(marker, ans)
        k['ref'] = code
        k['answer'] = '\n'.join(a for _, a in k['blanks'])
        k['t'] = secs(k['at'])
        self.steps.append(k)

    def data(self):
        """What the page needs for this video."""
        keep = ('id', 'part', 'kind', 'at', 't', 'title', 'say', 'given', 'box', 'hint', 'holes', 'answer', 'checks')
        steps_out = []
        for s in self.steps:
            item = {k: s[k] for k in keep}
            if s.get('optional'):
                item['optional'] = True
            if s.get('train_meta'):
                item['train_meta'] = dict(s['train_meta'])
            steps_out.append(item)
        out = {'n': self.n, 'vid': self.vid, 'title': self.title, 'folder': self.folder,
               'track': self.track,
               'parts': {k: [v[0], v[1], v[2], secs(v[2]), v[3]] for k, v in self.parts.items()},
               'steps': steps_out}
        if self.badge is not None:
            out['badge'] = self.badge
        return out


def program(s, code):
    head = TRAIN_HEAD if s.get('kind') == 'train' else ''
    pre = (s['given'] + '\n') if s['given'] else ''
    return head + pre + MARK + code + '\n_src = ' + json.dumps(code) + '\n' + NAMES + CHECK_HEAD + s['checks'] + TAIL_TEST


def run_program(src, kind, folder, timeout=60, extra_env=None):
    """Run one step program. Returns (checks or None, error text, seconds, {out, names})."""
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp, 'step.py')
        p.write_text(src)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONHASHSEED='0')
        if extra_env:
            env.update(extra_env)
        uses_torch = kind in ('mac', 'train')
        if uses_torch:
            cmd, cwd = [str(VENV_PY), '-I', str(p)], resolve_run_cwd(folder, tmp)
        else:
            cmd, cwd = [sys.executable, '-I', str(p)], tmp
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        lock = open(LOCK, 'w') if uses_torch else None
        try:
            if lock:
                fcntl.flock(lock, fcntl.LOCK_EX)   # one PyTorch process at a time on this 8 GB Mac
            t0 = time.time()
            try:
                r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                return None, 'Timed out after %d s.' % timeout, time.time() - t0, {'out': '', 'names': []}
            dt = time.time() - t0
        finally:
            if lock:
                fcntl.flock(lock, fcntl.LOCK_UN)
                lock.close()
        step_lines = [l for l in r.stdout.splitlines() if l.startswith('@@STEP@@')]
        line = step_lines[-1] if step_lines else None
        if line is None:
            return None, (r.stderr or r.stdout).strip().replace(str(p), 'step.py')[-1500:], dt, debug_parts(r.stdout)
        return json.loads(line[8:]), '', dt, debug_parts(r.stdout)


def selftest(video, ids=None):
    bad = []
    for s in video.steps:
        if ids and s['id'] not in ids:
            continue
        xenv = {'CODEALONG_SELFTEST_STEPS': os.environ.get('CODEALONG_SELFTEST_STEPS', '5')} if s['kind'] == 'train' else None
        ok, err_ok, t1, _ = run_program(program(s, s['ref']), s['kind'], video.folder, extra_env=xenv)
        st, _, t2, _ = run_program(program(s, s['box']), s['kind'], video.folder, extra_env=xenv)
        ref_ok = ok is not None and len(ok) > 0 and all(c[1] for c in ok)
        blank_fails = st is None or not any(c[1] for c in st)
        slow = ' SLOW' if max(t1, t2) > 10 else ''
        print('v%02d %s %-4s answer %s | blank %s | %.1fs %.1fs%s' % (
            video.n, s['id'], s['kind'], 'pass' if ref_ok else 'FAIL', 'fails' if blank_fails else 'PASSES SOME', t1, t2, slow))
        if not ref_ok:
            print('   answer:', ok if ok is not None else err_ok[-800:])
        if not blank_fails:
            print('   blank:', st)
        if not (ref_ok and blank_fails):
            bad.append(s['id'])
    print('v%02d self-test:' % video.n, 'all good' if not bad else 'problems in ' + ', '.join(bad))
    return not bad


if __name__ == '__main__':
    # python3 ca_lib.py v02 [a1 a2 ...]   self-test one video, or only some steps of it
    import importlib
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    mod = importlib.import_module(sys.argv[1])
    sys.exit(0 if selftest(mod.V, set(sys.argv[2:]) or None) else 1)
