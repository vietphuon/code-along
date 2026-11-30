"""Local Python/PyTorch grader for all 175 Karpathy Code-Along steps.

Runs both plain-Python ('here') and PyTorch ('mac') steps locally on Mac using
steps/ca_lib.py, with fast pre-compile syntax checking before spawning PyTorch.
"""
from __future__ import annotations

import importlib
import pathlib
import re
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
STEPS_DIR = ROOT / 'steps'
if str(STEPS_DIR) not in sys.path:
    sys.path.insert(0, str(STEPS_DIR))

import ca_lib  # noqa: E402

VIDEO_RE = re.compile(r'^v0[1-9]$')


def readable(err: str, s: dict[str, Any], code: str) -> str:
    """Turn a traceback inside step.py into box-relative line numbers."""
    off = (len(s['given'].splitlines()) if s['given'] else 0) + 1
    end = off + len(code.splitlines())

    def fix(m: re.Match[str]) -> str:
        n = int(m.group(1))
        if n <= off:
            return 'in the code from earlier steps'
        if n <= end:
            return f'on line {n - off}'
        return 'in the check'

    err = re.sub(r'File "[^"]*step\.py", line (\d+)', lambda m: 'your code, ' + fix(m), err)
    return re.sub(r'line (\d+)', fix, err).strip()


def _fast_syntax_error(s: dict[str, Any], code: str) -> str | None:
    pre = (s['given'] + '\n') if s['given'] else ''
    off = len(s['given'].splitlines()) if s['given'] else 0
    try:
        compile(pre + code, 'step.py', 'exec')
        return None
    except SyntaxError as e:
        ln = (e.lineno or 0) - off
        where = f'on line {ln}' if ln > 0 else 'in the code from earlier steps'
        txt = (e.text or '').rstrip()
        detail = f'{e.msg}\n{txt}' if txt else (e.msg or 'invalid syntax')
        return f'SyntaxError {where}: {detail}'


def get_video(video: str):
    if not isinstance(video, str) or not VIDEO_RE.fullmatch(video):
        raise ValueError(f'Invalid video {video!r}. Expected v01..v09.')
    importlib.reload(ca_lib)
    if video in sys.modules:
        mod = importlib.reload(sys.modules[video])
    else:
        mod = importlib.import_module(video)
    return mod.V


def run_step(video: str, step: str, code: str) -> dict[str, Any]:
    """Run one Code-Along step locally and return {pass, total, checks, error, out, names, secs}."""
    t0 = time.time()
    if not isinstance(code, str):
        raise ValueError('code must be a string.')
    v = get_video(video)
    s = next((x for x in v.steps if x['id'] == step), None)
    if s is None:
        raise ValueError(f'No step {step!r} in {video}.')

    syn_err = _fast_syntax_error(s, code)
    if syn_err is not None:
        return {
            'checks': [],
            'error': syn_err,
            'out': '',
            'names': [],
            'pass': 0,
            'total': 0,
            'secs': round(time.time() - t0, 2),
        }

    checks, err, _, dbg = ca_lib.run_program(ca_lib.program(s, code), s['kind'], v.folder)
    r: dict[str, Any] = dict(dbg)
    if checks is None:
        r['error'] = readable(err, s, code)
        r['checks'] = []
    else:
        r['checks'] = checks
        r['error'] = ''
    r['pass'] = sum(1 for x in r['checks'] if x[1])
    r['total'] = len(r['checks'])
    r['secs'] = round(time.time() - t0, 2)
    return r
