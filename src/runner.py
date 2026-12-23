"""Local Python/PyTorch grader and async training runner (Local M1 + ephemeral Colab GPU).

Runs plain-Python ('here'), PyTorch ('mac'), and full live training ('train')
steps locally on Mac using steps/ca_lib.py, or on an ephemeral Google Colab GPU VM
via `google-colab-cli` with guaranteed teardown on finish, error, cancel, or timeout.
"""
from __future__ import annotations

import atexit
import datetime
import fcntl
import importlib
import json
import math
import os
import pathlib
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
STEPS_DIR = ROOT / 'steps'
if str(STEPS_DIR) not in sys.path:
    sys.path.insert(0, str(STEPS_DIR))

import ca_lib  # noqa: E402

VIDEO_RE = re.compile(r'^(?:v0[1-9]|v1[0-9])$')
ANSI_RE = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')
MAX_RAW_STDOUT = 400_000
MAX_LOG_LINES = 120
MAX_RETAINED_JOBS = 20

VALID_BACKENDS = ('local', 'colab')
VALID_COLAB_GPUS = ('T4', 'L4', 'A100')
DEFAULT_COLAB_MAX_SECS = 1800  # Default 30-minute safety cap (live-extendable up to 2h)
MIN_COLAB_MAX_SECS = 300
MAX_COLAB_MAX_SECS = 7200
SOFT_STOP_GRACE_SECS = 60  # Graceful exit window before hard kill (final eval + Drive ckpt + sample)
DEFAULT_COLAB_IDLE_SECS = 180  # Fail fast after 3 minutes of zero kernel output
DEFAULT_COLAB_STARTUP_SECS = 90  # Fail fast if kernel never emits @@DEVICE@@ or a tick within 90s
# Live-measured on owner's Tier 2 account (2026-12-08): T4=1.32/hr, L4=2.73/hr; A100=11.77/hr est
COLAB_GPU_CU_PER_HR: dict[str, float] = {'T4': 1.32, 'L4': 2.73, 'A100': 11.77}
DEFAULT_COLAB_LEDGER = pathlib.Path.home() / '.config/code-along/colab_usage.jsonl'

_COLAB_USAGE_LOCK = threading.Lock()
_COLAB_USAGE_CACHE: dict[str, Any] | None = None
_COLAB_USAGE_TTL_SECS = 30.0
_COLAB_LEDGER_LOCK = threading.Lock()


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, '').strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def colab_ledger_path() -> pathlib.Path:
    override = os.environ.get('CODEALONG_COLAB_LEDGER', '').strip()
    return pathlib.Path(override) if override else DEFAULT_COLAB_LEDGER


def append_colab_ledger(rec: dict[str, Any]) -> None:
    p = colab_ledger_path()
    try:
        with _COLAB_LEDGER_LOCK:
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open('a', encoding='utf-8') as fh:
                fh.write(json.dumps(rec, separators=(',', ':')) + '\n')
    except Exception:
        pass


def summarize_colab_ledger(now_utc: datetime.datetime | None = None) -> dict[str, Any]:
    now = now_utc or datetime.datetime.now(datetime.timezone.utc)
    month_prefix = now.strftime('%Y-%m-')
    day_prefix = now.strftime('%Y-%m-%d')
    p = colab_ledger_path()
    mtd_cu, today_cu, total_cu = 0.0, 0.0, 0.0
    mtd_runs, today_runs, total_runs = 0, 0, 0
    if p.is_file():
        try:
            lines = p.read_text(encoding='utf-8').splitlines()
        except Exception:
            lines = []
        for line in lines:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not isinstance(r, dict):
                continue
            try:
                cu = float(r.get('cu_spent') or 0.0)
            except (TypeError, ValueError):
                cu = 0.0
            if not math.isfinite(cu):
                cu = 0.0
            ts = str(r.get('ts') or '')
            total_cu += cu
            total_runs += 1
            if ts.startswith(month_prefix):
                mtd_cu += cu
                mtd_runs += 1
            if ts.startswith(day_prefix):
                today_cu += cu
                today_runs += 1
    return {
        'mtd_cu_spent': round(mtd_cu, 4),
        'mtd_runs': mtd_runs,
        'today_cu_spent': round(today_cu, 4),
        'today_runs': today_runs,
        'total_cu_spent': round(total_cu, 4),
        'total_runs': total_runs,
        'ledger_path': str(p),
    }


def find_colab_bin() -> str | None:
    """Locate the google-colab-cli binary even when MCP servers lack ~/.local/bin in PATH."""
    found = shutil.which('colab')
    if found:
        return found
    for candidate in (
        pathlib.Path.home() / '.local/bin/colab',
        pathlib.Path('/opt/homebrew/bin/colab'),
        pathlib.Path('/usr/local/bin/colab'),
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _find_colab_python() -> str | None:
    """Locate the Python interpreter that owns the `colab_cli` package."""
    colab_bin = find_colab_bin()
    if colab_bin:
        try:
            with open(colab_bin, 'r', encoding='utf-8', errors='ignore') as fh:
                first = fh.readline().strip()
            if first.startswith('#!'):
                parts = first[2:].strip().split()
                if parts:
                    cand = pathlib.Path(parts[0])
                    if cand.name != 'env' and cand.is_file() and os.access(cand, os.X_OK):
                        return str(cand)
        except Exception:
            pass
    fallback = pathlib.Path.home() / '.local/share/uv/tools/google-colab-cli/bin/python'
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)
    return None


_COLAB_CLIENT_HELPER = """
import json, sys
import colab_cli.common as cm

action = sys.argv[1]
targets = json.loads(sys.argv[2]) if len(sys.argv) > 2 else None

cls = next(
    getattr(cm, k)
    for k in dir(cm)
    if isinstance(getattr(cm, k), type) and hasattr(getattr(cm, k), 'client')
)
client = cls().client

def _ser(assigns):
    out = []
    for a in assigns or []:
        out.append({
            'endpoint': str(getattr(a, 'endpoint', '') or ''),
            'accelerator': str(getattr(a, 'accelerator', '') or ''),
            'variant': str(getattr(a, 'variant', '') or ''),
            'machine_shape': str(getattr(a, 'machine_shape', '') or ''),
        })
    return [x for x in out if x['endpoint']]

if action == 'list':
    print(json.dumps({'ok': True, 'assignments': _ser(client.list_assignments())}))
elif action == 'unassign':
    if targets is None:
        to_kill = [a['endpoint'] for a in _ser(client.list_assignments())]
    else:
        to_kill = [str(ep).strip() for ep in targets if str(ep).strip()]
    killed, errors = [], []
    for ep in to_kill:
        try:
            client.unassign(ep)
            killed.append(ep)
        except Exception as exc:
            errors.append(f'{ep}: {exc}')
    rem = _ser(client.list_assignments())
    u = client.get_consumption_user_info()
    print(json.dumps({
        'ok': len(errors) == 0,
        'killed': killed,
        'errors': errors,
        'remaining': rem,
        'balance': float(getattr(u, 'paid_compute_units_balance', 0.0) or 0.0),
        'rate': float(getattr(u, 'consumption_rate_hourly', 0.0) or 0.0),
        'active': int(getattr(u, 'assignments_count', 0) or 0),
    }))
else:
    raise SystemExit(f'unknown action: {action}')
""".strip()


def _call_colab_client(action: str, targets: list[str] | None = None, timeout: float = 20.0) -> dict[str, Any]:
    py = _find_colab_python()
    if not py:
        return {'ok': False, 'error': 'colab-cli Python runtime not found'}
    cmd = [py, '-c', _COLAB_CLIENT_HELPER, action]
    if targets is not None:
        cmd.append(json.dumps(targets))
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=_colab_env(),
        )
        lines = [ln.strip() for ln in (proc.stdout or '').splitlines() if ln.strip()]
        if proc.returncode == 0 and lines:
            return json.loads(lines[-1])
        err = (proc.stderr or proc.stdout or f'exit {proc.returncode}').strip()[-300:]
        return {'ok': False, 'error': err}
    except Exception as exc:
        return {'ok': False, 'error': str(exc)}


def list_colab_assignments_result() -> dict[str, Any]:
    """Query Google's Colab backend directly, preserving ok/error vs empty assignments."""
    res = _call_colab_client('list', timeout=15.0)
    if res.get('ok') and isinstance(res.get('assignments'), list):
        return {'ok': True, 'assignments': res['assignments'], 'error': ''}
    return {'ok': False, 'assignments': [], 'error': str(res.get('error') or 'failed to list assignments')}


def list_colab_assignments() -> list[dict[str, Any]]:
    """Query Google's Colab backend directly for all active VM assignments (including orphans)."""
    res = list_colab_assignments_result()
    return res['assignments'] if res.get('ok') else []


def _read_session_endpoint(cfg_path: pathlib.Path, session_name: str) -> str | None:
    """Extract the assigned Google Colab endpoint ID from a colab-cli sessions.json file."""
    try:
        if not cfg_path.is_file():
            return None
        data = json.loads(cfg_path.read_text(encoding='utf-8'))
        if isinstance(data, dict):
            sess = data.get(session_name)
            if isinstance(sess, dict) and sess.get('endpoint'):
                return str(sess['endpoint'])
            for v in data.values():
                if isinstance(v, dict) and v.get('endpoint'):
                    return str(v['endpoint'])
    except Exception:
        pass
    return None


def _start_caffeinate() -> subprocess.Popen[Any] | None:
    """Prevent macOS idle sleep while an ephemeral Colab GPU VM is active."""
    caf = shutil.which('caffeinate')
    if not caf:
        return None
    try:
        return subprocess.Popen(
            [caf, '-i'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return None


def _stop_caffeinate(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=1.0)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def unassign_colab_endpoints(endpoints: list[str] | None = None) -> dict[str, Any]:
    """Directly unassign specified Colab endpoints (or ALL active VMs when endpoints is None)."""
    global _COLAB_USAGE_CACHE
    res = _call_colab_client('unassign', targets=endpoints, timeout=30.0)
    if 'balance' in res:
        with _COLAB_USAGE_LOCK:
            _COLAB_USAGE_CACHE = {
                'available': True,
                'balance': res.get('balance'),
                'rate': res.get('rate'),
                'active': res.get('active'),
                'gpus': list(VALID_COLAB_GPUS),
                'max_secs': _env_int('CODEALONG_COLAB_MAX_SECS', DEFAULT_COLAB_MAX_SECS),
                'error': '',
                'checked_at': time.time(),
            }
    return res


def _colab_env() -> dict[str, str]:
    env = dict(os.environ)
    local_bin = str(pathlib.Path.home() / '.local/bin')
    path = env.get('PATH', '')
    if local_bin not in path.split(os.pathsep):
        env['PATH'] = local_bin + os.pathsep + path if path else local_bin
    env.setdefault('NO_COLOR', '1')
    env.setdefault('TERM', 'dumb')
    return env


def _parse_colab_usage(text: str) -> tuple[float | None, float | None, int | None]:
    clean = ANSI_RE.sub('', text)
    bal_m = re.search(r'Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units', clean, re.IGNORECASE)
    rate_m = re.search(r'Usage rate:\s*([0-9]+(?:\.[0-9]+)?)/hr', clean, re.IGNORECASE)
    act_m = re.search(r'Active assignments:\s*(\d+)', clean, re.IGNORECASE)
    bal = float(bal_m.group(1)) if bal_m else None
    rate = float(rate_m.group(1)) if rate_m else None
    act = int(act_m.group(1)) if act_m else None
    return bal, rate, act


def get_colab_usage(refresh: bool = False) -> dict[str, Any]:
    """Query remaining Colab compute units and active VM assignments via `colab usage`."""
    global _COLAB_USAGE_CACHE
    now = time.time()
    with _COLAB_USAGE_LOCK:
        if (
            not refresh
            and _COLAB_USAGE_CACHE is not None
            and (now - float(_COLAB_USAGE_CACHE.get('checked_at', 0))) < _COLAB_USAGE_TTL_SECS
        ):
            cached = dict(_COLAB_USAGE_CACHE)
            cached['ledger'] = summarize_colab_ledger()
            return cached

    colab_bin = find_colab_bin()
    if not colab_bin:
        info = {
            'available': False,
            'balance': None,
            'rate': None,
            'active': None,
            'gpus': list(VALID_COLAB_GPUS),
            'max_secs': _env_int('CODEALONG_COLAB_MAX_SECS', DEFAULT_COLAB_MAX_SECS),
            'error': 'colab CLI not installed (run: uv tool install google-colab-cli)',
            'checked_at': now,
        }
        with _COLAB_USAGE_LOCK:
            _COLAB_USAGE_CACHE = info
        out = dict(info)
        out['ledger'] = summarize_colab_ledger()
        return out

    try:
        proc = subprocess.run(
            [colab_bin, 'usage'],
            capture_output=True,
            text=True,
            timeout=15,
            env=_colab_env(),
        )
        combined = (proc.stdout or '') + '\n' + (proc.stderr or '')
        bal, rate, act = _parse_colab_usage(combined)
        if proc.returncode != 0 and bal is None:
            err_lines = [
                ANSI_RE.sub('', ln).strip()
                for ln in combined.splitlines()
                if ln.strip() and not ln.strip().startswith('[colab]')
            ]
            err = ' '.join(err_lines)[-240:] or f'colab usage exited with code {proc.returncode}'
            info = {
                'available': False,
                'balance': None,
                'rate': None,
                'active': None,
                'gpus': list(VALID_COLAB_GPUS),
                'max_secs': _env_int('CODEALONG_COLAB_MAX_SECS', DEFAULT_COLAB_MAX_SECS),
                'error': err,
                'checked_at': time.time(),
            }
        else:
            info = {
                'available': True,
                'balance': bal,
                'rate': rate,
                'active': act,
                'gpus': list(VALID_COLAB_GPUS),
                'max_secs': _env_int('CODEALONG_COLAB_MAX_SECS', DEFAULT_COLAB_MAX_SECS),
                'error': '',
                'checked_at': time.time(),
            }
    except Exception as e:
        info = {
            'available': False,
            'balance': None,
            'rate': None,
            'active': None,
            'gpus': list(VALID_COLAB_GPUS),
            'max_secs': _env_int('CODEALONG_COLAB_MAX_SECS', DEFAULT_COLAB_MAX_SECS),
            'error': str(e),
            'checked_at': time.time(),
        }

    with _COLAB_USAGE_LOCK:
        _COLAB_USAGE_CACHE = info
    out = dict(info)
    out['ledger'] = summarize_colab_ledger()
    return out


def readable(err: str, s: dict[str, Any], code: str) -> str:
    """Turn a traceback inside step.py into box-relative line numbers."""
    head = ca_lib.TRAIN_HEAD if s.get('kind') == 'train' else ''
    pre = (s['given'] + '\n') if s['given'] else ''
    off = (head + pre + ca_lib.MARK).count('\n')
    end = off + len(code.splitlines())

    def fix(m: re.Match[str]) -> str:
        n = int(m.group(1))
        if n <= off:
            return 'in the code from earlier steps'
        if n <= end:
            return f'on line {n - off}'
        return 'in the check'

    err = ANSI_RE.sub('', err)
    err = re.sub(r'^@@BOX@@\r?\n?', '', err, flags=re.MULTILINE)
    err = re.sub(r'File "[^"]*step\.py", line (\d+)', lambda m: 'your code, ' + fix(m), err)
    err = re.sub(r'\([^()\n]*step\.py, line (\d+)\)', lambda m: '(your code, ' + fix(m) + ')', err)
    return err.strip()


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
        raise ValueError(f'Invalid video {video!r}. Expected v01..v19.')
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


class TrainJobManager:
    """Manages one live streaming PyTorch training job at a time (Local M1 or ephemeral Colab GPU)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._active_job_id: str | None = None

    def _prune_unlocked(self) -> None:
        if len(self._jobs) <= MAX_RETAINED_JOBS:
            return
        finished = sorted(
            (jid for jid, j in self._jobs.items() if j['status'] != 'running'),
            key=lambda jid: self._jobs[jid]['started_at'],
        )
        for jid in finished[: max(0, len(self._jobs) - MAX_RETAINED_JOBS)]:
            self._jobs.pop(jid, None)

    def _append_log(self, job: dict[str, Any], msg: str) -> None:
        with self._lock:
            job['logs'].append(msg)
            if len(job['logs']) > MAX_LOG_LINES:
                job['logs'] = job['logs'][-MAX_LOG_LINES:]

    def _snapshot(self, job: dict[str, Any]) -> dict[str, Any]:
        elapsed = (
            round(job['finished_at'] - job['started_at'], 2)
            if job['finished_at'] is not None
            else round(time.time() - job['started_at'], 2)
        )
        ticks = list(job['ticks'])
        max_secs = int(job.get('max_secs') or DEFAULT_COLAB_MAX_SECS)
        eta_rem: float | None = None
        proj_total: float | None = None
        over_cap = False
        if job['status'] == 'running' and len(ticks) >= 2:
            # Use the last two distinct-step ticks with positive elapsed delta (handles resumed curves cleanly)
            try:
                t1 = ticks[-1]
                t1_step = int(t1.get('step') or 0)
                t1_el = float(t1.get('elapsed') or 0.0)
                t0 = None
                for cand in reversed(ticks[:-1]):
                    if not isinstance(cand, dict):
                        continue
                    c_step = int(cand.get('step') or 0)
                    c_el = float(cand.get('elapsed') or 0.0)
                    if t1_step > c_step and t1_el > c_el:
                        t0 = cand
                        break
                if t0 is not None:
                    d_steps = t1_step - int(t0.get('step') or 0)
                    d_secs = t1_el - float(t0.get('elapsed') or 0.0)
                    rem_steps = max(0, int(t1.get('max_iters') or 0) - 1 - t1_step)
                    if d_steps > 0 and d_secs > 0 and math.isfinite(d_secs):
                        eta_rem = round((d_secs / d_steps) * rem_steps, 1)
                        proj_total = round(elapsed + eta_rem, 1)
                        over_cap = bool(
                            job['backend'] == 'colab'
                            and rem_steps > 0
                            and proj_total > max(60, max_secs - SOFT_STOP_GRACE_SECS)
                        )
            except (TypeError, ValueError, AttributeError):
                eta_rem = None
                proj_total = None
                over_cap = False
        return {
            'job_id': job['id'],
            'status': job['status'],
            'phase': job['phase'],
            'backend': job['backend'],
            'gpu': job['gpu'],
            'device': job['device'],
            'video': job['video'],
            'step': job['step'],
            'elapsed': elapsed,
            'max_secs': max_secs,
            'eta_remaining_secs': eta_rem,
            'projected_total_secs': proj_total,
            'over_cap': over_cap,
            'finish_requested': bool(job.get('finish_requested')),
            'drive_mounted': bool(job.get('drive_mounted')),
            'fresh_run': bool(job.get('fresh_run')),
            'ticks': ticks,
            'sample': job['sample'],
            'logs': list(job['logs'][-40:]),
            'result': job['result'],
            'error': job['error'],
            'colab_usage': job['colab_usage'],
            'cu': job.get('cu'),
        }

    def start(
        self,
        video: str,
        step: str,
        code: str,
        extra_env: dict[str, str] | None = None,
        backend: str = 'local',
        gpu: str = 'T4',
        max_secs: int | None = None,
        fresh_run: bool = False,
    ) -> dict[str, Any]:
        t0 = time.time()
        if not isinstance(code, str):
            raise ValueError('code must be a string.')
        backend_norm = (backend or 'local').strip().lower()
        if backend_norm not in VALID_BACKENDS:
            raise ValueError(f'Invalid backend {backend!r}. Expected one of {VALID_BACKENDS}.')
        gpu_norm = (gpu or 'T4').strip().upper()
        if backend_norm == 'colab' and gpu_norm not in VALID_COLAB_GPUS:
            raise ValueError(f'Invalid Colab GPU {gpu!r}. Expected one of {VALID_COLAB_GPUS}.')
        default_cap = _env_int('CODEALONG_COLAB_MAX_SECS', DEFAULT_COLAB_MAX_SECS)
        if isinstance(max_secs, bool):
            raise ValueError('max_secs must be an integer.')
        cap_secs = default_cap if max_secs is None else max(MIN_COLAB_MAX_SECS, min(MAX_COLAB_MAX_SECS, int(max_secs)))

        v = get_video(video)
        s = next((x for x in v.steps if x['id'] == step), None)
        if s is None:
            raise ValueError(f'No step {step!r} in {video}.')
        if s['kind'] != 'train':
            raise ValueError(f'Step {video}:{step} is not a training step.')

        syn_err = _fast_syntax_error(s, code)
        if syn_err is not None:
            res = {
                'checks': [],
                'error': syn_err,
                'out': '',
                'names': [],
                'pass': 0,
                'total': 0,
                'secs': round(time.time() - t0, 2),
                'ticks': [],
                'sample': None,
                'backend': backend_norm,
                'gpu': gpu_norm if backend_norm == 'colab' else None,
            }
            return {
                'job_id': None,
                'status': 'done',
                'phase': 'done',
                'backend': backend_norm,
                'gpu': gpu_norm if backend_norm == 'colab' else None,
                'device': '',
                'video': video,
                'step': step,
                'elapsed': res['secs'],
                'ticks': [],
                'sample': None,
                'logs': [],
                'result': res,
                'error': '',
                'colab_usage': None,
                'cu': None,
            }

        if backend_norm == 'colab' and not find_colab_bin():
            raise RuntimeError('colab CLI is not installed on this Mac (run: uv tool install google-colab-cli).')

        src = ca_lib.program(s, code)
        job_id = 'tr_' + secrets.token_hex(6)

        with self._lock:
            if self._active_job_id is not None:
                cur = self._jobs.get(self._active_job_id)
                if cur and cur['status'] == 'running':
                    raise RuntimeError(
                        f"Training job {cur['video']}:{cur['step']} is already running ({cur['backend']}, job_id: {cur['id']}). "
                        'Cancel it or wait for it to finish.'
                    )
            job: dict[str, Any] = {
                'id': job_id,
                'video': video,
                'step': step,
                'code': code,
                'backend': backend_norm,
                'gpu': gpu_norm if backend_norm == 'colab' else None,
                'device': '',
                'phase': 'provisioning' if backend_norm == 'colab' else 'starting',
                'status': 'running',
                'started_at': time.time(),
                'finished_at': None,
                'max_secs': cap_secs,
                'fresh_run': bool(fresh_run),
                'finish_requested': False,
                'drive_mounted': False,
                'control_path': None,
                'session_name': None,
                'colab_cfg_path': None,
                'ticks': [],
                'sample': None,
                'logs': [],
                'result': None,
                'error': '',
                'proc': None,
                'cancel_requested': False,
                'timed_out': False,
                'colab_usage': None,
                'cu': None,
            }
            self._jobs[job_id] = job
            self._active_job_id = job_id
            self._prune_unlocked()

        target = self._run_colab_worker if backend_norm == 'colab' else self._run_local_worker
        t = threading.Thread(
            target=target,
            args=(job, s, v.folder, src, extra_env),
            daemon=True,
        )
        t.start()
        with self._lock:
            return self._snapshot(job)

    def _consume_stream_line(
        self,
        job: dict[str, Any],
        raw_line: str,
        step_lines: list[str],
        names_lines: list[str],
        raw_parts: list[str],
        raw_len: int,
        strip_colab_chatter: bool = False,
    ) -> int:
        line = ANSI_RE.sub('', raw_line).rstrip('\r\n')
        if line.startswith('@@DEVICE@@'):
            dev = line[10:].strip()
            with self._lock:
                job['device'] = dev
                job['phase'] = 'training'
            self._append_log(job, f'Device: {dev}')
            return raw_len
        if line.startswith('@@LOG@@'):
            self._append_log(job, line[7:].strip())
            return raw_len
        if line.startswith('@@TICK@@'):
            try:
                tick = json.loads(line[8:])
                val_txt = '' if tick.get('val') is None else f", val {tick['val']:.4f}"
                log_msg = f"step {tick['step']}/{tick['max_iters']}: train {tick['train']:.4f}{val_txt} ({tick.get('elapsed', 0):.1f}s)"
                with self._lock:
                    job['phase'] = 'training'
                    job['ticks'].append(tick)
                    job['logs'].append(log_msg)
                    if len(job['logs']) > MAX_LOG_LINES:
                        job['logs'] = job['logs'][-MAX_LOG_LINES:]
            except Exception:
                pass
            return raw_len
        if line.startswith('@@SAMPLE@@'):
            try:
                samp = json.loads(line[10:])
                with self._lock:
                    job['sample'] = samp
            except Exception:
                pass
            return raw_len
        if strip_colab_chatter and line.startswith('[colab]'):
            return raw_len
        if line.startswith('@@STEP@@'):
            step_lines.append(line)
        if line.startswith('@@NAMES@@'):
            names_lines.append(line)
        if raw_len < MAX_RAW_STDOUT:
            clean_raw = ANSI_RE.sub('', raw_line) if strip_colab_chatter else raw_line
            chunk = clean_raw[: MAX_RAW_STDOUT - raw_len]
            raw_parts.append(chunk)
            raw_len += len(chunk)
        return raw_len

    def _finalize_output(
        self,
        job: dict[str, Any],
        s: dict[str, Any],
        script_path: pathlib.Path,
        full_out: str,
        step_lines: list[str],
        names_lines: list[str],
        returncode: int | None,
        secs: float,
    ) -> dict[str, Any]:
        names: list[Any] = []
        for nl in reversed(names_lines):
            try:
                parsed_n = json.loads(nl[9:])
                if isinstance(parsed_n, list):
                    names = parsed_n
                    break
            except Exception:
                continue
        checks: list[Any] | None = None
        for sl in reversed(step_lines):
            try:
                parsed_c = json.loads(sl[8:])
                if isinstance(parsed_c, list):
                    checks = parsed_c
                    break
            except Exception:
                continue
        dbg = {'out': ca_lib.printed(full_out), 'names': names}
        if checks is None:
            box_i = full_out.find('@@BOX@@\n')
            raw_box = full_out[box_i + 8:] if box_i >= 0 else full_out
            names_j = raw_box.rfind('\n@@NAMES@@')
            if names_j >= 0:
                raw_box = raw_box[:names_j]
            tb_i = raw_box.find('Traceback (most recent call last):')
            if tb_i >= 0:
                out_pre = raw_box[:tb_i].rstrip('\n')
                out_clean = (
                    out_pre
                    if len(out_pre) <= ca_lib.OUT_MAX
                    else out_pre[: ca_lib.OUT_MAX] + f'\n... {len(out_pre) - ca_lib.OUT_MAX} more characters'
                )
                err_src = raw_box[tb_i:]
            else:
                out_clean = dbg['out']
                err_src = raw_box
            err_txt = err_src.strip().replace(str(script_path), 'step.py')[-1500:]
            err_msg = readable(err_txt, s, job['code']) if err_txt else f'Training process exited with code {returncode}.'
            return {
                'checks': [],
                'error': err_msg,
                'out': out_clean,
                'names': dbg['names'],
                'pass': 0,
                'total': 0,
                'secs': secs,
                'ticks': list(job['ticks']),
                'sample': job['sample'],
                'backend': job['backend'],
                'gpu': job['gpu'],
                'device': job['device'],
            }
        return {
            'checks': checks,
            'error': '',
            'out': dbg['out'],
            'names': dbg['names'],
            'pass': sum(1 for c in checks if c[1]),
            'total': len(checks),
            'secs': secs,
            'ticks': list(job['ticks']),
            'sample': job['sample'],
            'backend': job['backend'],
            'gpu': job['gpu'],
            'device': job['device'],
        }

    def _run_local_worker(
        self,
        job: dict[str, Any],
        s: dict[str, Any],
        folder: str,
        src: str,
        extra_env: dict[str, str] | None,
    ) -> None:
        raw_parts: list[str] = []
        raw_len = 0
        step_lines: list[str] = []
        names_lines: list[str] = []
        lock_file = None
        proc: subprocess.Popen[str] | None = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                p = pathlib.Path(tmp, 'step.py')
                p.write_text(src, encoding='utf-8')
                ctrl_path = pathlib.Path(tmp, 'ca_control.json')
                with self._lock:
                    job['control_path'] = str(ctrl_path)
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES='',
                    PYTHONHASHSEED='0',
                    PYTHONUNBUFFERED='1',
                    CODEALONG_CONTROL_FILE=str(ctrl_path),
                    CODEALONG_FRESH_RUN='1' if job.get('fresh_run') else '0',
                )
                if extra_env:
                    env.update(extra_env)
                cmd = [str(ca_lib.VENV_PY), '-u', '-I', str(p)]
                cwd = ca_lib.resolve_run_cwd(folder, tmp)

                ca_lib.LOCK.parent.mkdir(parents=True, exist_ok=True)
                lock_file = open(ca_lib.LOCK, 'w')
                fcntl.flock(lock_file, fcntl.LOCK_EX)

                with self._lock:
                    if job['cancel_requested']:
                        job['status'] = 'cancelled'
                        job['phase'] = 'cancelled'
                        job['finished_at'] = time.time()
                        return

                proc = subprocess.Popen(
                    cmd,
                    cwd=cwd,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                with self._lock:
                    job['proc'] = proc

                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    raw_len = self._consume_stream_line(job, raw_line, step_lines, names_lines, raw_parts, raw_len)

                proc.wait()
                try:
                    proc.stdout.close()
                except Exception:
                    pass
                full_out = ''.join(raw_parts)
                finished = time.time()
                secs = round(finished - job['started_at'], 2)

                with self._lock:
                    cancelled = job['cancel_requested']

                if cancelled:
                    with self._lock:
                        job['status'] = 'cancelled'
                        job['phase'] = 'cancelled'
                        job['finished_at'] = finished
                        job['logs'].append(f'Cancelled after {secs:.1f}s.')
                    return

                res = self._finalize_output(job, s, p, full_out, step_lines, names_lines, proc.returncode, secs)
                with self._lock:
                    job['result'] = res
                    job['status'] = 'done'
                    job['phase'] = 'done'
                    job['finished_at'] = finished
        except Exception as e:
            finished = time.time()
            with self._lock:
                job['error'] = str(e)
                job['result'] = {
                    'checks': [],
                    'error': str(e),
                    'out': '',
                    'names': [],
                    'pass': 0,
                    'total': 0,
                    'secs': round(finished - job['started_at'], 2),
                    'ticks': list(job['ticks']),
                    'sample': job['sample'],
                    'backend': job['backend'],
                    'gpu': job['gpu'],
                    'device': job['device'],
                }
                job['status'] = 'done'
                job['phase'] = 'done'
                job['finished_at'] = finished
        finally:
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            if proc is not None and proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            if lock_file is not None:
                try:
                    fcntl.flock(lock_file, fcntl.LOCK_UN)
                    lock_file.close()
                except Exception:
                    pass
            with self._lock:
                job['proc'] = None
                if self._active_job_id == job['id']:
                    self._active_job_id = None

    def _run_colab_subproc(
        self,
        job: dict[str, Any],
        cmd: list[str],
        env: dict[str, str],
        stdin_text: str | None = None,
        timeout: float = 120.0,
    ) -> tuple[int, str]:
        """Run a short colab CLI control command (new/upload/mkdir) with cancel support."""
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.PIPE if stdin_text is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        with self._lock:
            job['proc'] = proc
        try:
            out, _ = proc.communicate(input=stdin_text, timeout=timeout)
            return proc.returncode, out or ''
        except subprocess.TimeoutExpired:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            raise TimeoutError(f'Colab command timed out after {int(timeout)}s: {" ".join(cmd[:4])}') from None
        finally:
            with self._lock:
                if job['proc'] is proc:
                    job['proc'] = None

    def _schedule_offline_unassign(
        self,
        *,
        job: dict[str, Any],
        session_name: str,
        assigned_endpoint: str | None,
        pre_endpoints: set[str],
    ) -> threading.Thread:
        """Retry unassigning a Colab VM in the background once network returns after sleep/disconnect."""
        retry_secs = float(os.environ.get('CODEALONG_COLAB_RETRY_SECS', '15') or '15')
        max_attempts = int(os.environ.get('CODEALONG_COLAB_RETRY_MAX', '120') or '120')

        def _retry_loop() -> None:
            for _ in range(max(1, max_attempts)):
                time.sleep(max(0.01, retry_secs))
                try:
                    if assigned_endpoint:
                        res = unassign_colab_endpoints([assigned_endpoint])
                        if res.get('ok'):
                            rem_eps = [
                                str(a.get('endpoint') or '')
                                for a in (res.get('remaining') or [])
                                if isinstance(a, dict)
                            ]
                            if assigned_endpoint not in rem_eps:
                                self._append_log(
                                    job,
                                    f"[colab] Wake-retry unassigned {assigned_endpoint} · {res.get('active', len(rem_eps))} active VMs",
                                )
                                return
                    else:
                        lr = list_colab_assignments_result()
                        if not lr.get('ok'):
                            continue
                        leaked = [
                            str(a['endpoint'])
                            for a in (lr.get('assignments') or [])
                            if isinstance(a, dict) and a.get('endpoint') and str(a['endpoint']) not in pre_endpoints
                        ]
                        if not leaked:
                            self._append_log(job, f'[colab] Wake-retry verified 0 leaked VMs for {session_name}')
                            return
                        res = unassign_colab_endpoints(leaked)
                        if res.get('ok') and not res.get('errors'):
                            self._append_log(
                                job,
                                f"[colab] Wake-retry unassigned {', '.join(res.get('killed') or leaked)} · {res.get('active', 0)} active VMs",
                            )
                            return
                except Exception:
                    continue

        t = threading.Thread(target=_retry_loop, daemon=True)
        t.start()
        return t

    def _run_colab_worker(
        self,
        job: dict[str, Any],
        s: dict[str, Any],
        folder: str,
        src: str,
        extra_env: dict[str, str] | None,
    ) -> None:
        colab_bin = find_colab_bin()
        assert colab_bin is not None
        env = _colab_env()
        gpu = str(job['gpu'] or 'T4')
        session_name = 'ca_' + job['id'][3:]
        idle_secs = _env_int('CODEALONG_COLAB_IDLE_SECS', DEFAULT_COLAB_IDLE_SECS)
        startup_secs = _env_int('CODEALONG_COLAB_STARTUP_SECS', DEFAULT_COLAB_STARTUP_SECS)
        with self._lock:
            init_max_secs = int(job.get('max_secs') or DEFAULT_COLAB_MAX_SECS)
            job['session_name'] = session_name
            job['control_path'] = '/content/.ca_control.json'

        raw_parts: list[str] = []
        raw_len = 0
        step_lines: list[str] = []
        names_lines: list[str] = []
        proc: subprocess.Popen[str] | None = None
        caf_proc: subprocess.Popen[Any] | None = None
        vm_maybe_created = False
        vm_assigned = False
        assigned_endpoint: str | None = None
        vm_started_at: float | None = None
        exec_started_at: float | None = None
        stalled_reason: str | None = None
        pre_endpoints: set[str] = set()
        cu_before: float | None = None
        rate_observed: float | None = None
        stop_watchdog = threading.Event()

        def _watchdog() -> None:
            nonlocal stalled_reason
            while not stop_watchdog.wait(1.0):
                now = time.time()
                with self._lock:
                    cur_max_secs = int(job.get('max_secs') or DEFAULT_COLAB_MAX_SECS)
                    cur_proc = job['proc']
                if now - job['started_at'] >= cur_max_secs:
                    with self._lock:
                        job['timed_out'] = True
                        cur_proc = job['proc']
                    self._append_log(job, f'[colab] Hit hard {cur_max_secs}s safety cap — killing VM {session_name}…')
                    if cur_proc is not None and cur_proc.poll() is None:
                        try:
                            cur_proc.terminate()
                        except Exception:
                            pass
                    return
                if exec_started_at is not None and startup_secs > 0 and (now - exec_started_at) >= startup_secs:
                    with self._lock:
                        has_output = bool(job.get('device') or job.get('ticks'))
                        cur_proc = job['proc']
                    if not has_output:
                        stalled_reason = (
                            f'Colab {gpu} kernel produced no startup output for {startup_secs}s '
                            '(stalled kernel/websocket) — aborted early to save CU.'
                        )
                        with self._lock:
                            job['timed_out'] = True
                        self._append_log(job, f'[colab] {stalled_reason}')
                        if cur_proc is not None and cur_proc.poll() is None:
                            try:
                                cur_proc.terminate()
                            except Exception:
                                pass
                        return

        wd_thread = threading.Thread(target=_watchdog, daemon=True)
        wd_thread.start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg_path = pathlib.Path(tmp, 'sessions.json')
                script_path = pathlib.Path(tmp, 'step.py')
                script_path.write_text(src, encoding='utf-8')
                base_cmd = [colab_bin, '--config', str(cfg_path)]
                with self._lock:
                    job['colab_cfg_path'] = str(cfg_path)

                try:
                    with self._lock:
                        if job['cancel_requested']:
                            job['status'] = 'cancelled'
                            job['phase'] = 'cancelled'
                            job['finished_at'] = time.time()
                            return
                        job['phase'] = 'provisioning'

                    pre_usage = get_colab_usage(refresh=True)
                    cu_before = pre_usage.get('balance')
                    pre_res = list_colab_assignments_result()
                    pre_endpoints = {
                        str(a['endpoint'])
                        for a in (pre_res.get('assignments') or [])
                        if isinstance(a, dict) and a.get('endpoint')
                    }
                    caf_proc = _start_caffeinate()
                    self._append_log(job, f'[colab] Renting ephemeral {gpu} VM ({session_name}, {init_max_secs // 60}m cap)…')
                    vm_maybe_created = True
                    rc_new, out_new = self._run_colab_subproc(
                        job,
                        base_cmd + ['new', '-s', session_name, '--gpu', gpu],
                        env,
                        timeout=180.0,
                    )
                    with self._lock:
                        cancelled = job['cancel_requested']
                        timed_out = job['timed_out']
                        cur_cap = int(job.get('max_secs') or DEFAULT_COLAB_MAX_SECS)
                    if cancelled:
                        return
                    if timed_out:
                        raise TimeoutError(stalled_reason or f'Colab {gpu} run exceeded the {cur_cap}s safety cap and was terminated.')
                    if rc_new != 0:
                        clean_err = '\n'.join(
                            ANSI_RE.sub('', ln).strip()
                            for ln in out_new.splitlines()
                            if ln.strip() and not ln.strip().startswith('[colab] A new version')
                            and not ln.strip().startswith('[colab] Run ')
                            and not ln.strip().startswith('[colab] To silence')
                        ).strip()
                        raise RuntimeError(clean_err or f'Failed to rent Colab {gpu} VM (exit {rc_new}).')

                    vm_assigned = True
                    vm_started_at = time.time()
                    assigned_endpoint = _read_session_endpoint(cfg_path, session_name)

                    # Mount Google Drive for datacenter-speed cross-VM checkpoints (non-fatal if Drive auth unavailable)
                    drive_ckpt_path = ''
                    try:
                        self._append_log(job, '[colab] Mounting Google Drive for checkpoints…')
                        rc_drv, out_drv = self._run_colab_subproc(
                            job,
                            base_cmd + ['drivemount', '-s', session_name, '/content/drive'],
                            env,
                            timeout=60.0,
                        )
                        if rc_drv == 0:
                            drive_ckpt_path = f"/content/drive/MyDrive/code-along-ckpts/{job['video']}_{job['step']}_last.pt"
                            with self._lock:
                                job['drive_mounted'] = True
                            self._append_log(job, f'[colab] Google Drive mounted -> checkpoints at {drive_ckpt_path}')
                        else:
                            brief = ANSI_RE.sub('', out_drv).strip().splitlines()[-1] if out_drv.strip() else f'exit {rc_drv}'
                            self._append_log(job, f'[colab] Drive mount skipped ({brief[:140]}) — soft-stop & extend remain active.')
                    except Exception as de:
                        self._append_log(job, f'[colab] Drive mount skipped ({de}) — soft-stop & extend remain active.')

                    # Sample live Google-reported CU/hr burn rate while the VM is active
                    try:
                        live_u = get_colab_usage(refresh=True)
                        if live_u.get('rate') and float(live_u['rate']) > 0:
                            rate_observed = float(live_u['rate'])
                            self._append_log(job, f'[colab] Live burn rate: {rate_observed:.2f} CU/hr ({gpu})')
                    except Exception:
                        pass

                    # Stage step data files (e.g. data/input.txt) onto /content/data/
                    data_dir = ca_lib.BA / folder / 'data'
                    data_files = sorted(
                        f for f in data_dir.iterdir()
                        if f.is_file() and not f.name.startswith('.')
                    ) if data_dir.is_dir() else []

                    if data_files:
                        with self._lock:
                            job['phase'] = 'uploading'
                        rc_mk, out_mk = self._run_colab_subproc(
                            job,
                            base_cmd + ['exec', '-s', session_name, '--timeout', '30'],
                            env,
                            stdin_text="import os\nos.makedirs('/content/data', exist_ok=True)\n",
                            timeout=45.0,
                        )
                        if rc_mk != 0:
                            raise RuntimeError(f'Failed to create /content/data on Colab VM: {ANSI_RE.sub("", out_mk).strip()[-300:]}')
                        for df in data_files:
                            with self._lock:
                                if job['cancel_requested'] or job['timed_out']:
                                    break
                            mb = df.stat().st_size / (1024 * 1024)
                            self._append_log(job, f'[colab] Uploading data/{df.name} ({mb:.2f} MB)…')
                            rc_up, out_up = self._run_colab_subproc(
                                job,
                                base_cmd + ['upload', '-s', session_name, str(df), f'/content/data/{df.name}'],
                                env,
                                timeout=120.0,
                            )
                            if rc_up != 0:
                                raise RuntimeError(f'Failed to upload data/{df.name}: {ANSI_RE.sub("", out_up).strip()[-300:]}')

                    with self._lock:
                        if job['cancel_requested']:
                            return
                        cur_cap = int(job.get('max_secs') or DEFAULT_COLAB_MAX_SECS)
                        if job['timed_out']:
                            raise TimeoutError(f'Colab {gpu} run exceeded the {cur_cap}s safety cap and was terminated.')
                        job['phase'] = 'training'
                        soft_deadline_epoch = job['started_at'] + max(60, cur_cap - SOFT_STOP_GRACE_SECS)

                    self._append_log(
                        job,
                        f'[colab] Starting PyTorch training on {gpu} ({cur_cap // 60}m cap, soft-stop {SOFT_STOP_GRACE_SECS}s early, idle {idle_secs}s)…',
                    )
                    exec_cmd = base_cmd + ['exec', '-s', session_name, '-f', str(script_path), '--timeout', str(max(0, idle_secs))]
                    exec_cmd.extend([
                        '--env', 'PYTHONHASHSEED=0',
                        '--env', 'PYTHONUNBUFFERED=1',
                        '--env', 'CODEALONG_CONTROL_FILE=/content/.ca_control.json',
                        '--env', f'CODEALONG_SOFT_DEADLINE_EPOCH={soft_deadline_epoch:.2f}',
                        '--env', f"CODEALONG_FRESH_RUN={'1' if job.get('fresh_run') else '0'}",
                    ])
                    if drive_ckpt_path:
                        exec_cmd.extend(['--env', f'CODEALONG_CKPT_PATH={drive_ckpt_path}'])
                    if extra_env:
                        for k, v_env in extra_env.items():
                            exec_cmd.extend(['--env', f'{k}={v_env}'])

                    exec_started_at = time.time()
                    proc = subprocess.Popen(
                        exec_cmd,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                    with self._lock:
                        job['proc'] = proc

                    assert proc.stdout is not None
                    for raw_line in proc.stdout:
                        raw_len = self._consume_stream_line(
                            job,
                            raw_line,
                            step_lines,
                            names_lines,
                            raw_parts,
                            raw_len,
                            strip_colab_chatter=True,
                        )

                    proc.wait()
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass

                    full_out = ''.join(raw_parts)
                    finished = time.time()
                    secs = round(finished - job['started_at'], 2)

                    with self._lock:
                        cancelled = job['cancel_requested']
                        timed_out = job['timed_out']
                        cur_cap = int(job.get('max_secs') or DEFAULT_COLAB_MAX_SECS)

                    if cancelled:
                        return
                    if timed_out:
                        raise TimeoutError(stalled_reason or f'Colab {gpu} run exceeded the {cur_cap}s safety cap and was terminated.')

                    res = self._finalize_output(job, s, script_path, full_out, step_lines, names_lines, proc.returncode, secs)
                    with self._lock:
                        job['result'] = res
                finally:
                    stop_watchdog.set()
                    _stop_caffeinate(caf_proc)
                    if proc is not None and proc.poll() is None:
                        try:
                            proc.terminate()
                            proc.wait(timeout=2.0)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass
                    if proc is not None and proc.stdout is not None:
                        try:
                            proc.stdout.close()
                        except Exception:
                            pass
                    if vm_maybe_created:
                        with self._lock:
                            job['phase'] = 'stopping'
                        self._append_log(job, f'[colab] Stopping VM {session_name}…')
                        stopped_ok = False
                        for _ in range(2):
                            try:
                                st_proc = subprocess.run(
                                    base_cmd + ['stop', '-s', session_name],
                                    capture_output=True,
                                    text=True,
                                    timeout=30,
                                    env=env,
                                )
                                if st_proc.returncode == 0 or 'not found' in (st_proc.stdout + st_proc.stderr).lower():
                                    stopped_ok = True
                                    break
                            except Exception:
                                time.sleep(0.5)
                        # Direct backend orphan guard: catch VMs assigned before sessions.json was written,
                        # failed `colab stop`, OR offline DarkWake teardown where Colab API is unreachable.
                        guard_offline_err = ''
                        try:
                            post_res = list_colab_assignments_result()
                            if not post_res.get('ok'):
                                guard_offline_err = str(post_res.get('error') or 'Colab backend unreachable')
                                stopped_ok = False
                                self._append_log(job, f'[colab] Orphan guard could not reach Colab ({guard_offline_err})')
                            else:
                                post_assigns = post_res.get('assignments') or []
                                leaked = [
                                    str(a['endpoint'])
                                    for a in post_assigns
                                    if isinstance(a, dict) and a.get('endpoint') and str(a['endpoint']) not in pre_endpoints
                                ]
                                if assigned_endpoint and assigned_endpoint not in leaked:
                                    if any(isinstance(a, dict) and str(a.get('endpoint') or '') == assigned_endpoint for a in post_assigns):
                                        leaked.append(assigned_endpoint)
                                if leaked:
                                    vm_assigned = True
                                    self._append_log(
                                        job,
                                        f"[colab] Orphan guard detected {len(leaked)} leftover VM(s) ({', '.join(leaked)}) — unassigning directly…",
                                    )
                                    kill_res = unassign_colab_endpoints(leaked)
                                    killed_list = kill_res.get('killed') or []
                                    rem_leaked = [
                                        str(a['endpoint'])
                                        for a in (kill_res.get('remaining') or [])
                                        if isinstance(a, dict) and str(a.get('endpoint') or '') in leaked
                                    ]
                                    if killed_list:
                                        self._append_log(job, f"[colab] Orphan guard unassigned: {', '.join(killed_list)}")
                                    if rem_leaked or kill_res.get('errors') or not kill_res.get('ok'):
                                        stopped_ok = False
                                        guard_offline_err = str(kill_res.get('error') or kill_res.get('errors') or f'remaining={rem_leaked}')
                                        self._append_log(
                                            job,
                                            f"[colab] Orphan guard warning: remaining={rem_leaked} errors={kill_res.get('errors') or kill_res.get('error')}",
                                        )
                                    else:
                                        stopped_ok = True
                                else:
                                    stopped_ok = True
                        except Exception as guard_exc:
                            stopped_ok = False
                            guard_offline_err = str(guard_exc)
                            self._append_log(job, f'[colab] Orphan guard error: {guard_exc}')
                        if not stopped_ok:
                            self._schedule_offline_unassign(
                                job=job,
                                session_name=session_name,
                                assigned_endpoint=assigned_endpoint,
                                pre_endpoints=set(pre_endpoints),
                            )
                        usage = get_colab_usage(refresh=True)
                        cu_after = usage.get('balance')
                        if usage.get('rate') and float(usage['rate']) > 0:
                            rate_observed = float(usage['rate'])
                        vm_secs = round(max(0.0, time.time() - vm_started_at), 2) if (vm_assigned and vm_started_at is not None) else 0.0
                        rate_hr = rate_observed if (rate_observed and rate_observed > 0) else COLAB_GPU_CU_PER_HR.get(gpu, 1.96)
                        cu_delta = round(max(0.0, float(cu_before) - float(cu_after)), 4) if (cu_before is not None and cu_after is not None) else None
                        cu_est = round(max(0.0, (vm_secs / 3600.0) * rate_hr), 4) if vm_assigned else 0.0
                        cu_measured = cu_delta is not None and cu_delta > 0.0
                        cu_spent = cu_delta if cu_measured else cu_est
                        with self._lock:
                            if job['cancel_requested']:
                                run_outcome = 'cancelled'
                            elif job['timed_out']:
                                run_outcome = 'timed_out'
                            elif job['result'] is not None and not job['result'].get('error'):
                                run_outcome = 'done'
                            else:
                                run_outcome = 'error'
                        cu_rec = {
                            'ts': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                            'video': job['video'],
                            'step': job['step'],
                            'gpu': gpu,
                            'session': session_name,
                            'status': run_outcome,
                            'secs': round(time.time() - job['started_at'], 2),
                            'vm_secs': vm_secs,
                            'cu_before': cu_before,
                            'cu_after': cu_after,
                            'cu_delta': cu_delta,
                            'cu_est': cu_est,
                            'cu_spent': cu_spent,
                            'cu_measured': cu_measured,
                            'rate_hr': rate_hr,
                        }
                        append_colab_ledger(cu_rec)
                        usage['ledger'] = summarize_colab_ledger()
                        with self._lock:
                            job['colab_usage'] = usage
                            job['cu'] = cu_rec
                        bal_txt = f"{cu_after:.2f} units" if cu_after is not None else 'balance unavailable'
                        cu_txt = f'−{cu_spent:.2f} CU' if cu_measured else f'~{cu_spent:.3f} CU est'
                        act = usage.get('active')
                        act_txt = f'{act} active VMs' if act is not None else 'active VMs unknown'
                        if stopped_ok:
                            self._append_log(job, f'[colab] VM killed ({session_name}) · {cu_txt} · {bal_txt} · {act_txt}')
                        else:
                            ep_note = f' ({assigned_endpoint})' if assigned_endpoint else ''
                            self._append_log(
                                job,
                                f'[colab] WARNING: VM{ep_note} may still be active (offline/network error) — auto-retrying unassign in background, or click Sweep / Kill VMs once online.',
                            )

            # Finalize terminal job status after teardown completes
            finished = time.time()
            secs = round(finished - job['started_at'], 2)
            with self._lock:
                if job['cancel_requested']:
                    job['status'] = 'cancelled'
                    job['phase'] = 'cancelled'
                    job['finished_at'] = finished
                    job['logs'].append(f'Cancelled after {secs:.1f}s (Colab VM killed).')
                elif job['result'] is not None:
                    job['result']['secs'] = secs
                    job['status'] = 'done'
                    job['phase'] = 'done'
                    job['finished_at'] = finished
        except Exception as e:
            stop_watchdog.set()
            finished = time.time()
            with self._lock:
                if job['cancel_requested']:
                    job['status'] = 'cancelled'
                    job['phase'] = 'cancelled'
                    job['finished_at'] = finished
                else:
                    job['error'] = str(e)
                    job['result'] = {
                        'checks': [],
                        'error': str(e),
                        'out': '',
                        'names': [],
                        'pass': 0,
                        'total': 0,
                        'secs': round(finished - job['started_at'], 2),
                        'ticks': list(job['ticks']),
                        'sample': job['sample'],
                        'backend': job['backend'],
                        'gpu': job['gpu'],
                        'device': job['device'],
                    }
                    job['status'] = 'done'
                    job['phase'] = 'done'
                    job['finished_at'] = finished
        finally:
            stop_watchdog.set()
            with self._lock:
                job['proc'] = None
                if self._active_job_id == job['id']:
                    self._active_job_id = None

    def _push_control(self, job: dict[str, Any], payload: dict[str, Any]) -> None:
        with self._lock:
            backend = job['backend']
            ctrl_path = job.get('control_path')
            cfg_path = job.get('colab_cfg_path')
            session_name = job.get('session_name')
        if backend == 'local':
            if not ctrl_path:
                return
            try:
                p = pathlib.Path(ctrl_path)
                existing: dict[str, Any] = {}
                if p.is_file():
                    try:
                        existing = json.loads(p.read_text(encoding='utf-8'))
                    except Exception:
                        existing = {}
                existing.update(payload)
                tmp_p = p.with_suffix('.tmp')
                tmp_p.write_text(json.dumps(existing), encoding='utf-8')
                os.replace(tmp_p, p)
            except Exception as e:
                self._append_log(job, f'[train] Could not write local control file: {e}')
            return

        if backend == 'colab' and cfg_path and session_name:
            colab_bin = find_colab_bin()
            if not colab_bin:
                return
            env = _colab_env()

            def _upload_ctrl() -> None:
                try:
                    with tempfile.TemporaryDirectory() as td:
                        lp = pathlib.Path(td, 'ca_control.json')
                        lp.write_text(json.dumps(payload), encoding='utf-8')
                        subprocess.run(
                            [colab_bin, '--config', str(cfg_path), 'upload', '-s', str(session_name), str(lp), '/content/.ca_control.json'],
                            capture_output=True,
                            text=True,
                            timeout=20,
                            env=env,
                        )
                except Exception as e:
                    self._append_log(job, f'[colab] Control upload note: {e}')

            threading.Thread(target=_upload_ctrl, daemon=True).start()

    def extend(self, job_id: str, add_secs: int = 900) -> dict[str, Any]:
        if isinstance(add_secs, bool):
            raise ValueError('add_secs must be an integer.')
        delta = max(60, min(3600, int(add_secs)))
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ValueError(f'Unknown training job: {job_id!r}')
            if job['status'] != 'running':
                return self._snapshot(job)
            old_cap = int(job.get('max_secs') or DEFAULT_COLAB_MAX_SECS)
            new_cap = min(MAX_COLAB_MAX_SECS, old_cap + delta)
            job['max_secs'] = new_cap
            soft_dl = job['started_at'] + max(60, new_cap - SOFT_STOP_GRACE_SECS)
        self._append_log(job, f'[train] Safety cap extended {old_cap // 60}m -> {new_cap // 60}m (+{(new_cap - old_cap) // 60}m)')
        self._push_control(job, {'soft_deadline_epoch': round(soft_dl, 2)})
        with self._lock:
            return self._snapshot(job)

    def finish(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ValueError(f'Unknown training job: {job_id!r}')
            if job['status'] != 'running':
                return self._snapshot(job)
            job['finish_requested'] = True
        self._append_log(job, '[train] Finish & Grade Now requested — breaking cleanly at next checkpoint boundary…')
        self._push_control(job, {'action': 'finish_now'})
        with self._lock:
            return self._snapshot(job)

    def poll(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ValueError(f'Unknown training job: {job_id!r}')
            return self._snapshot(job)

    def cancel(self, job_id: str) -> dict[str, Any]:
        proc: subprocess.Popen[str] | None = None
        is_colab = False
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ValueError(f'Unknown training job: {job_id!r}')
            if job['status'] != 'running':
                return self._snapshot(job)
            job['cancel_requested'] = True
            proc = job['proc']
            is_colab = job['backend'] == 'colab'

        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=1.5)
                except Exception:
                    pass
            except Exception:
                pass

        # Wait for worker thread to finish cleanup (longer for Colab so `colab stop` completes)
        deadline = time.time() + (12.0 if is_colab else 2.0)
        while time.time() < deadline:
            with self._lock:
                if job['status'] != 'running':
                    return self._snapshot(job)
            time.sleep(0.08)

        with self._lock:
            return self._snapshot(job)

    def shutdown(self) -> None:
        with self._lock:
            active = self._active_job_id
        if active:
            try:
                self.cancel(active)
            except Exception:
                pass


TRAIN_JOBS = TrainJobManager()
atexit.register(TRAIN_JOBS.shutdown)


def start_train_job(
    video: str,
    step: str,
    code: str,
    extra_env: dict[str, str] | None = None,
    backend: str = 'local',
    gpu: str = 'T4',
    max_secs: int | None = None,
    fresh_run: bool = False,
) -> dict[str, Any]:
    return TRAIN_JOBS.start(
        video,
        step,
        code,
        extra_env=extra_env,
        backend=backend,
        gpu=gpu,
        max_secs=max_secs,
        fresh_run=fresh_run,
    )


def poll_train_job(job_id: str) -> dict[str, Any]:
    return TRAIN_JOBS.poll(job_id)


def extend_train_job(job_id: str, add_secs: int = 900) -> dict[str, Any]:
    return TRAIN_JOBS.extend(job_id, add_secs=add_secs)


def finish_train_job(job_id: str) -> dict[str, Any]:
    return TRAIN_JOBS.finish(job_id)


def cancel_train_job(job_id: str) -> dict[str, Any]:
    return TRAIN_JOBS.cancel(job_id)
