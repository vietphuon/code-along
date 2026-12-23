"""Live telemetry and safe action handlers for Road to GPT-2 Speedrun — Mission Control.

Pure Python stdlib so both src/mcp_server.py and src/phone_server.py can import
it without extra dependencies. All snapshot reads are strictly read-only except
for explicit user-initiated decisions (data/mission_control.json) and relay
handoffs (session_relay.py send).
"""
from __future__ import annotations

import base64
import datetime
import fcntl
import importlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any

SRC_DIR = pathlib.Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
STEPS_DIR = ROOT / 'steps'
MANIM_DIR = ROOT / 'assets' / 'manim'
DIST_DIR = ROOT / 'dist'
CDN_CONFIG_PATH = ROOT / 'cdn.json'
ML_WIKI_DIR = pathlib.Path.home() / 'code' / 'ml-wiki'
MODDED_DIR = pathlib.Path.home() / 'code' / 'modded-nanogpt'
RELAY_SCRIPT = pathlib.Path.home() / '.gemini' / 'config' / 'plugins' / 'fstack' / 'hooks' / 'session_relay.py'
RELAY_CACHE_ROOT = pathlib.Path(os.environ.get('FSTACK_RELAY_DIR', '~/.cache/fstack-relay')).expanduser()
COLAB_CLI_DIR = pathlib.Path.home() / '.config' / 'colab-cli'
QA_DIR = pathlib.Path('/tmp/qa_v4')

GPU_CU_RATES: dict[str, dict[str, Any]] = {
    'T4': {'rate': 1.32, 'source': 'live'},
    'L4': {'rate': 2.73, 'source': 'live'},
    'G4': {'rate': 8.80, 'source': 'est'},
    'A100': {'rate': 11.77, 'source': 'est'},
    'H100': {'rate': 18.50, 'source': 'est'},
    'CPU': {'rate': 0.08, 'source': 'est'},
    'NONE': {'rate': 0.08, 'source': 'est'},
}

_STEPS_CACHE: dict[str, Any] = {'sig': None, 'videos': None}
_SAFE_PNG_RE = re.compile(r'^[A-Za-z0-9_.-]+\.png$')
_RESERVED_DECISION_IDS = frozenset({'drill_pbs', 'drill_history'})


def _safe_int(val: Any, default: int | None = None) -> int | None:
    if isinstance(val, bool) or val is None:
        return default
    try:
        f = float(val)
        if not math.isfinite(f):
            return default
        return int(f)
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if isinstance(val, bool) or val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_rel_log_path(raw: str, prefix: str = '') -> str | None:
    p = raw.strip()
    if not p or p.startswith('/') or '://' in p:
        return None
    parts = pathlib.PurePosixPath(p).parts
    if not parts or any(part in ('..', '') for part in parts):
        return None
    rel = '/'.join(parts)
    if prefix:
        pref = prefix.strip('/')
        return rel if rel.startswith(pref + '/') else f'{pref}/{rel}'
    return rel


def _discover_video_nums() -> list[int]:
    nums: list[int] = []
    for p in sorted(STEPS_DIR.glob('v[0-9][0-9].py')):
        m = re.fullmatch(r'v(\d{2})', p.stem)
        if m:
            n = int(m.group(1))
            if n >= 1:
                nums.append(n)
    return sorted(nums)


def _load_step_catalog() -> list[dict[str, Any]]:
    if str(STEPS_DIR) not in sys.path:
        sys.path.insert(0, str(STEPS_DIR))
    vnums = _discover_video_nums()
    ca_lib_path = STEPS_DIR / 'ca_lib.py'
    ca_lib_mtime = ca_lib_path.stat().st_mtime_ns if ca_lib_path.is_file() else 0
    sig = (('ca_lib', ca_lib_mtime),) + tuple(
        (n, (STEPS_DIR / f'v{n:02d}.py').stat().st_mtime_ns)
        for n in vnums
    )
    if _STEPS_CACHE['sig'] == sig and _STEPS_CACHE['videos'] is not None:
        return _STEPS_CACHE['videos']

    if 'ca_lib' in sys.modules:
        importlib.reload(sys.modules['ca_lib'])

    out: list[dict[str, Any]] = []
    for n in vnums:
        mod_name = f'v{n:02d}'
        mod = importlib.reload(sys.modules[mod_name]) if mod_name in sys.modules else importlib.import_module(mod_name)
        vdata = mod.V.data()
        track = vdata.get('track') or ('speedrun' if n >= 13 else 'curriculum')
        entry: dict[str, Any] = {
            'n': n,
            'title': vdata.get('title', mod_name),
            'track': track,
            'steps': [
                {
                    'id': s.get('id', ''),
                    'title': s.get('title') or s.get('head') or '',
                    'part': s.get('part') or s.get('sec') or '',
                    'kind': s.get('kind') or ('train' if s.get('train_meta') else 'here'),
                    'optional': bool(s.get('optional')),
                }
                for s in vdata.get('steps', [])
            ],
        }
        if vdata.get('badge') is not None:
            entry['badge'] = vdata['badge']
        out.append(entry)
    _STEPS_CACHE['sig'] = sig
    _STEPS_CACHE['videos'] = out
    return out


def _run_cmd(cmd: list[str], cwd: pathlib.Path | None = None, timeout: float = 3.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, (proc.stdout + proc.stderr).strip()
    except Exception as exc:
        return -1, str(exc)


def _doc_keys(video: int) -> dict[str, str]:
    suf = '' if video == 1 else f'-{video:02d}'
    return {
        'code': f'codealong/code{suf}',
        'grade': f'codealong/grade{suf}',
        'results': f'codealong/results{suf}',
        'runs': f'codealong/runs{suf}',
    }


def _decisions_path(store) -> pathlib.Path:
    return pathlib.Path(store.root) / 'mission_control.json'


def load_decisions(store) -> dict[str, Any]:
    p = _decisions_path(store)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _parse_drill_payload(choice: str, note: str) -> dict[str, int] | None:
    payload: dict[str, Any] = {}
    if note.startswith('{'):
        try:
            parsed = json.loads(note)
            if isinstance(parsed, dict):
                payload = parsed
        except Exception:
            payload = {}
    score = _safe_int(payload.get('score'))
    elapsed = _safe_int(payload.get('elapsed'))
    par = _safe_int(payload.get('par'))
    blob = f'{choice} {note}'
    if score is None:
        m = re.search(r'(?:score\s*[=:]\s*|^)(\d)(?:\s*/\s*5)?\b', blob)
        if m:
            score = int(m.group(1))
    if elapsed is None:
        m = re.search(r'elapsed\s*[=:]\s*(\d+)', blob) or re.search(r'\((\d+)\s*s\)', choice)
        if m:
            elapsed = int(m.group(1))
    if par is None:
        m = re.search(r'par\s*[=:]\s*(\d+)', blob)
        if m:
            par = int(m.group(1))
    if score is None:
        return None
    return {
        'score': max(0, min(5, score)),
        'elapsed': max(0, elapsed or 0),
        'par': max(0, par or 0),
    }


def load_drill_state(decisions: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(decisions, dict):
        return {'pbs': {}, 'history': []}
    raw_pbs = decisions.get('drill_pbs')
    pbs: dict[str, int] = {}
    if isinstance(raw_pbs, dict):
        for k, v in raw_pbs.items():
            iv = _safe_int(v)
            if iv is not None and iv > 0:
                pbs[str(k)] = iv
    raw_hist = decisions.get('drill_history')
    history = [x for x in raw_hist if isinstance(x, dict)][-50:] if isinstance(raw_hist, list) else []
    return {'pbs': pbs, 'history': history}


def save_decision(store, decision_id: str, choice: str, note: str = '') -> dict[str, Any]:
    if (
        not isinstance(decision_id, str)
        or decision_id in _RESERVED_DECISION_IDS
        or not re.fullmatch(r'[a-z0-9_-]{2,48}', decision_id)
    ):
        raise ValueError(f'Invalid decision id: {decision_id!r}')
    if not isinstance(choice, str) or not choice.strip() or len(choice) > 120:
        raise ValueError('Decision choice must be 1..120 characters.')
    clean_note = str(note or '').strip()[:400]
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat().replace('+00:00', 'Z')
    p = _decisions_path(store)
    lock_p = pathlib.Path(store.lock_path)
    with open(lock_p, 'a+') as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            cur = load_decisions(store)
            cur[decision_id] = {
                'choice': choice.strip(),
                'note': clean_note,
                'at': now_iso,
            }
            if decision_id.startswith('drill_') and decision_id not in _RESERVED_DECISION_IDS:
                slug = decision_id[len('drill_'):]
                parsed = _parse_drill_payload(choice.strip(), clean_note)
                if slug and parsed is not None:
                    pbs = cur.get('drill_pbs') if isinstance(cur.get('drill_pbs'), dict) else {}
                    hist = cur.get('drill_history') if isinstance(cur.get('drill_history'), list) else []
                    if parsed['score'] >= 5 and parsed['elapsed'] > 0:
                        prev = _safe_int(pbs.get(slug))
                        if prev is None or prev <= 0 or parsed['elapsed'] < prev:
                            pbs[slug] = parsed['elapsed']
                    hist.append(
                        {
                            'id': slug,
                            'score': parsed['score'],
                            'elapsed': parsed['elapsed'],
                            'par': parsed['par'],
                            'at': now_iso,
                        }
                    )
                    cur['drill_pbs'] = pbs
                    cur['drill_history'] = hist[-100:]
            p.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix='mc.', suffix='.tmp', dir=str(p.parent))
            try:
                with os.fdopen(fd, 'w', encoding='utf-8') as f:
                    json.dump(cur, f, indent=2, ensure_ascii=False)
                    f.write('\n')
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, p)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            return {'ok': True, 'decisions': cur, 'drills': load_drill_state(cur)}
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


record_decision = save_decision


def _read_siblings() -> dict[str, Any]:
    sessions: list[dict[str, Any]] = []
    claims: list[dict[str, Any]] = []
    handoffs: list[dict[str, Any]] = []
    now = time.time()

    if RELAY_CACHE_ROOT.is_dir():
        for repo_dir in sorted(RELAY_CACHE_ROOT.glob('code-along-*')):
            b_path = repo_dir / 'beacons.json'
            if b_path.is_file():
                try:
                    raw_b = json.loads(b_path.read_text(encoding='utf-8'))
                    beacons = raw_b if isinstance(raw_b, dict) else {}
                except Exception:
                    beacons = {}
                for cid, b in beacons.items():
                    if not isinstance(b, dict):
                        continue
                    ts = _safe_float(b.get('ts'), 0.0) or 0.0
                    age = max(0, int(now - ts))
                    if age > 24 * 3600:
                        continue
                    files_map = b.get('files') if isinstance(b.get('files'), dict) else {}
                    files = sorted(
                        files_map.keys(),
                        key=lambda k: _safe_float(files_map.get(k), 0.0) or 0.0,
                        reverse=True,
                    )
                    short_files = [
                        f.replace(str(ROOT) + '/', '') if f.startswith(str(ROOT) + '/') else f.replace(str(pathlib.Path.home()), '~')
                        for f in files[:6]
                    ]
                    sessions.append(
                        {
                            'id': cid,
                            'shortId': cid[:8],
                            'active': bool(b.get('active')),
                            'ageSec': age,
                            'lastReason': str(b.get('last_reason') or ''),
                            'files': short_files,
                        }
                    )
            c_path = repo_dir / 'claims.json'
            if c_path.is_file():
                try:
                    raw_c = json.loads(c_path.read_text(encoding='utf-8'))
                    raw_claims = raw_c if isinstance(raw_c, dict) else {}
                except Exception:
                    raw_claims = {}
                for fpath, c in raw_claims.items():
                    if not isinstance(c, dict):
                        continue
                    exp = _safe_float(c.get('expires'), 0.0) or 0.0
                    if exp > now:
                        claims.append(
                            {
                                'file': fpath.replace(str(ROOT) + '/', ''),
                                'owner': str(c.get('owner') or '')[:8],
                                'reason': str(c.get('reason') or ''),
                                'ttlSec': int(exp - now),
                            }
                        )
            m_path = repo_dir / 'messages.jsonl'
            if m_path.is_file():
                try:
                    lines = m_path.read_text(encoding='utf-8').splitlines()[-8:]
                except Exception:
                    lines = []
                for ln in lines:
                    if not ln.strip():
                        continue
                    try:
                        m = json.loads(ln)
                    except Exception:
                        continue
                    if not isinstance(m, dict):
                        continue
                    mts = _safe_float(m.get('ts'), now)
                    handoffs.append(
                        {
                            'from': str(m.get('from') or '')[:8],
                            'to': str(m.get('to') or 'all')[:8],
                            'text': str(m.get('text') or '')[:240],
                            'ageSec': max(0, int(now - (mts if mts is not None else now))),
                        }
                    )

    sessions.sort(key=lambda s: (not s['active'], s['ageSec']))
    return {
        'activeCount': sum(1 for s in sessions if s['active']),
        'sessions': sessions[:12],
        'claims': claims,
        'handoffs': list(reversed(handoffs[-6:])),
    }


MANIM_PHASE2_QUEUE: list[dict[str, Any]] = [
    {
        'id': 'v09_final',
        'ch': 'v09',
        'title': 'Phase 2 · V09 Final Hour (6)',
        'count': 6,
        'estCost': '~$0.07',
        'estMib': '~24 MiB',
        'note': 'from_pretrained, FineWeb shards, torchrun DDP, HellaSwag, checkpoint resume.',
    },
    {
        'id': 'v10_12_nanochat_split',
        'ch': 'v10',
        'title': 'Wave 4 · V10–V12 NanoChat New Split Steps (12)',
        'count': 12,
        'estCost': '~$0.15',
        'estMib': '~48 MiB',
        'note': 'mid_train.py history, PR #582 ablation, catastrophic forgetting, Discussion #558 stop-token bug, 3-case SDPA & smear KVCache.',
    },
]


def _read_manim() -> dict[str, Any]:
    pilots: list[dict[str, Any]] = []
    by_ch_raw: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    total_dur = 0.0

    if MANIM_DIR.is_dir():
        cdn_manim_dir = DIST_DIR / 'cdn' / 'manim'
        for jp in sorted(MANIM_DIR.glob('v*_*.json')):
            try:
                d = json.loads(jp.read_text(encoding='utf-8'))
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            ch_match = re.match(r'^(v\d+)_', jp.stem)
            ch_key = ch_match.group(1) if ch_match else 'other'
            bsize = _safe_int(d.get('bytes'), 0) or 0
            if bsize <= 0:
                for cand in (MANIM_DIR / f'{jp.stem}.mp4', cdn_manim_dir / f'{jp.stem}.mp4'):
                    if cand.is_file():
                        bsize = cand.stat().st_size
                        break
            dur = round(_safe_float(d.get('duration'), 0.0) or 0.0, 2)
            total_bytes += bsize
            total_dur += dur
            bucket = by_ch_raw.setdefault(ch_key, {'count': 0, 'bytes': 0, 'durationSec': 0.0})
            bucket['count'] += 1
            bucket['bytes'] += bsize
            bucket['durationSec'] += dur
            pilots.append(
                {
                    'slug': jp.stem,
                    'chapter': ch_key,
                    'step': d.get('step', ''),
                    'title': d.get('title', jp.stem),
                    'duration': dur,
                    'width': d.get('width'),
                    'height': d.get('height'),
                    'fps': d.get('fps'),
                    'bytes': bsize,
                    'ttsEngine': d.get('ttsEngine', 'unknown'),
                    'beats': d.get('beats') or [],
                    'microbeats': d.get('microbeats') or [],
                }
            )

    by_chapter: dict[str, dict[str, Any]] = {}
    for ch_key in sorted(by_ch_raw.keys()):
        b = by_ch_raw[ch_key]
        by_chapter[ch_key] = {
            'count': b['count'],
            'bytes': b['bytes'],
            'mib': round(b['bytes'] / (1024 * 1024), 1),
            'durationSec': round(b['durationSec'], 1),
            'minutes': round(b['durationSec'] / 60.0, 1),
        }

    qa_files: list[str] = []
    if QA_DIR.is_dir():
        qa_files = sorted(p.name for p in QA_DIR.glob('*.png') if _SAFE_PNG_RE.fullmatch(p.name))

    rc, out = _run_cmd(['pgrep', '-fl', 'manim_scenes/render.py|manim render'], timeout=1.5)
    procs = [ln for ln in out.splitlines() if ln.strip() and 'pgrep' not in ln] if rc == 0 else []
    v9_cnt = by_chapter.get('v09', {}).get('count', 0)
    nanochat_cnt = sum(by_chapter.get(k, {}).get('count', 0) for k in ('v10', 'v11', 'v12'))
    remaining_p2 = [
        item for item in MANIM_PHASE2_QUEUE
        if not (
            (item.get('id') == 'v09_final' and v9_cnt >= 35)
            or (item.get('id') == 'v10_12_nanochat_split' and nanochat_cnt >= 40)
        )
    ]
    phase2_total = sum(int(item['count']) for item in remaining_p2)
    return {
        'rendering': bool(procs),
        'activeProcs': procs[:4],
        'pilots': pilots,
        'summary': {
            'total': len(pilots),
            'totalBytes': total_bytes,
            'totalMib': round(total_bytes / (1024 * 1024), 1),
            'totalDurationSec': round(total_dur, 1),
            'totalMinutes': round(total_dur / 60.0, 1),
            'byChapter': by_chapter,
            'phase2Queue': remaining_p2,
            'phase2Total': phase2_total,
        },
        'qaDir': str(QA_DIR),
        'qaFiles': qa_files,
    }


def _read_ml_wiki() -> dict[str, Any]:
    wiki_dir = ML_WIKI_DIR / 'wiki'
    counts = {'concepts': 0, 'sources': 0, 'entities': 0, 'total': 0}
    if wiki_dir.is_dir():
        for p in wiki_dir.rglob('*.md'):
            counts['total'] += 1
            rel = p.relative_to(wiki_dir)
            top = rel.parts[0] if len(rel.parts) > 1 else ''
            if top in counts:
                counts[top] += 1

    topics: list[dict[str, Any]] = []
    tdir = ML_WIKI_DIR / 'study' / 'topics'
    if tdir.is_dir():
        for tp in sorted(tdir.glob('*.md')):
            try:
                txt = tp.read_text(encoding='utf-8')
            except Exception:
                continue
            title = tp.stem
            status = 'unknown'
            overall = 0
            last_drilled = ''
            m = re.search(r'^topic:\s*"?([^"\n]+)"?', txt, re.M)
            if m:
                title = m.group(1).strip()
            m = re.search(r'^status:\s*(\S+)', txt, re.M)
            if m:
                status = m.group(1).strip()
            m = re.search(r'^overall:\s*(\d+)', txt, re.M)
            if m:
                overall = int(m.group(1))
            m = re.search(r'^last_drilled:\s*(\S+)', txt, re.M)
            if m:
                last_drilled = m.group(1).strip()
            watchout = ''
            wm = re.search(r'## Watch-outs.*?\n-\s*(.+)', txt, re.S)
            if wm:
                watchout = wm.group(1).splitlines()[0].strip()[:200]
            topics.append(
                {
                    'slug': tp.stem,
                    'title': title,
                    'status': status,
                    'overall': overall,
                    'lastDrilled': last_drilled,
                    'watchout': watchout,
                    'relPath': f'study/topics/{tp.stem}',
                }
            )
    topics.sort(key=lambda t: (t['status'] == 'mastered', t['overall'], t['lastDrilled']))

    _, gst = _run_cmd(['git', 'status', '-s'], cwd=ML_WIKI_DIR, timeout=2.0)
    dirty_lines = [ln for ln in gst.splitlines() if ln.strip()]
    return {
        'counts': counts,
        'studyTopics': topics,
        'gitDirtyCount': len(dirty_lines),
    }


_TRACK1_STEP_MAP: dict[int, str] = {
    2: 'v13:a1',
    3: 'v13:a4',
    5: 'v13:a2',
    8: 'v13:a5',
    9: 'v13:a3',
    11: 'v13:a6',
    12: 'v13:b1',
    13: 'v13:b2',
    14: 'v13:b3',
    15: 'v13:b3',
    16: 'v13:b4',
    17: 'v13:b4',
    18: 'v13:a3',
    19: 'v13:b5',
    20: 'v13:b6',
    24: 'v13:c1',
    26: 'v13:c2',
    28: 'v13:c3',
    31: 'v13:c4',
    34: 'v13:c5',
    38: 'v13:c6',
    40: 'v13:c7',
    41: 'v13:c8',
    43: 'v13:c8',
    46: 'v13:c8',
    49: 'v13:d1',
    50: 'v13:c8',
    53: 'v13:d2',
    54: 'v13:d3',
    55: 'v13:d3',
    58: 'v13:d4',
    62: 'v13:d5',
    73: 'v13:d6',
    77: 'v13:d6',
    80: 'v13:d7',
    81: 'v13:e1',
    82: 'v13:e2',
    83: 'v13:d5',
    84: 'v13:e3',
    85: 'v13:e1',
    86: 'v13:e2',
    88: 'v13:e4',
    89: 'v13:e3',
    91: 'v13:e5',
    92: 'v13:e6',
}

_TRACK1_CAT_OVERRIDE: dict[int, str] = {
    1: 'arch',
    2: 'arch',
    5: 'arch',
    8: 'arch',
    9: 'arch',
    11: 'arch',
    14: 'arch',
    15: 'arch',
    17: 'arch',
    18: 'arch',
    20: 'attn',
    21: 'opt',
    26: 'attn',
    30: 'arch',
    32: 'sys',
    34: 'arch',
    40: 'arch',
    45: 'arch',
    51: 'sys',
    53: 'arch',
    54: 'arch',
    55: 'arch',
    62: 'arch',
    63: 'arch',
    64: 'arch',
    65: 'arch',
    68: 'arch',
    70: 'arch',
    72: 'opt',
    73: 'arch',
    74: 'attn',
    77: 'arch',
    80: 'opt',
    81: 'arch',
    83: 'arch',
    85: 'arch',
    88: 'arch',
    91: 'attn',
    92: 'opt',
}


def _strip_md_links(text: str) -> str:
    cleaned = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', text)
    cleaned = cleaned.replace('\\_', '_')
    return re.sub(r'\s+', ' ', cleaned).strip()


def _parse_time_secs(text: str) -> float:
    m = re.search(r'([0-9]+(?:\.[0-9]+)?)\s*(hour|hr|min|sec)', text, re.I)
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit.startswith('h'):
        return round(val * 3600.0, 2)
    if unit.startswith('m'):
        return round(val * 60.0, 2)
    return round(val, 2)


def _classify_speedrun_record(desc: str, track: str, num: int, who: str = '') -> str:
    if track == 't3':
        return 'opt'
    dl = desc.lower()
    if track == 't1':
        if num == 21 and ('new timing' in dl or 'latest torch' in dl):
            return 'sys'
        if num in _TRACK1_CAT_OVERRIDE:
            return _TRACK1_CAT_OVERRIDE[num]
    if any(k in dl for k in ('triton', 'fp8', 'bfloat16', 'bf16', 'torch', 'all-reduce', 'all_reduce', 'reduce_scatter', 'kernel', 'overlap', 'distributed', 'cuda', 're-timing', 'new timing', 'comms', 'cpu')):
        if not any(k in dl for k in ('muon', 'adam', 'snoo', 'ema', 'anvil')):
            return 'sys'
    if any(k in dl for k in ('flexattention', 'flash attention', 'fa3', 'window', 'yarn', 'xsa', 'attention', 'attn', 'key offset', 'paired head', 'mask', 'eos')):
        if 'value embed' not in dl and 'drop first mlp' not in dl:
            return 'attn'
    if any(k in dl for k in ('muon', 'adam', 'weight decay', 'cwd', 'polar express', 'batch size', 'lr ', 'cooldown', 'snoo', 'ema', 'anvil', 'optimizer', 'scalar', 'momentum')):
        return 'opt'
    if any(k in dl for k in ('triton', 'fp8', 'bf16', 'torch', 'kernel', 'all_reduce', 'reduce_scatter', 'distributed')):
        return 'sys'
    return 'arch'


def _parse_md_table_rows(lines: list[str], start_idx: int) -> list[list[str]]:
    rows: list[list[str]] = []
    for raw in lines[start_idx:]:
        s = raw.strip()
        if not s or s.startswith('---') or s.startswith('##') or s.startswith('Notes:'):
            if rows:
                break
            continue
        if '|' not in s:
            if rows:
                break
            continue
        parts = [c.strip() for c in s.strip('|').split('|')]
        if not parts or not re.match(r'^\d+$', parts[0]):
            continue
        rows.append(parts)
    return rows


def _parse_speedrun_records() -> dict[str, list[dict[str, Any]]]:
    empty: dict[str, list[dict[str, Any]]] = {'t1': [], 't2': [], 't3': []}
    if not MODDED_DIR.is_dir():
        return empty

    t1: list[dict[str, Any]] = []
    t2: list[dict[str, Any]] = []
    t3: list[dict[str, Any]] = []

    main_readme = MODDED_DIR / 'README.md'
    if main_readme.is_file():
        try:
            lines = main_readme.read_text(encoding='utf-8').splitlines()
            table_starts = [
                idx + 2
                for idx, ln in enumerate(lines)
                if ln.strip().startswith('| # | Record time |')
            ]
            for ti, start_idx in enumerate(table_starts[:2]):
                track_key = 't1' if ti == 0 else 't2'
                target_list = t1 if ti == 0 else t2
                for cols in _parse_md_table_rows(lines, start_idx):
                    if len(cols) < 6:
                        continue
                    num = int(cols[0])
                    sec = _parse_time_secs(cols[1])
                    desc = _strip_md_links(cols[2])
                    date = cols[3].strip()
                    log_col = cols[4]
                    who_raw = cols[5]
                    pr_m = re.search(r'/pull/(\d+)', log_col + ' ' + who_raw)
                    pr_num = int(pr_m.group(1)) if pr_m else None
                    log_m = re.search(r'\[log\]\(([^)]+)\)', log_col)
                    log_path = _safe_rel_log_path(log_m.group(1)) if log_m else None
                    who = _strip_md_links(who_raw)
                    if who.startswith('not a new record, just '):
                        who = who[len('not a new record, just '):]
                    cat = _classify_speedrun_record(desc, track_key, num, who)
                    step_ref = None
                    if track_key == 't1' and not (num == 21 and ('new timing' in desc.lower() or 'latest torch' in desc.lower())):
                        step_ref = _TRACK1_STEP_MAP.get(num)
                    target_list.append(
                        {
                            'num': num,
                            'sec': sec,
                            'desc': desc,
                            'date': date,
                            'pr': pr_num,
                            'who': who,
                            'cat': cat,
                            'v13': step_ref,
                            'stepRef': step_ref,
                            'log': log_path,
                        }
                    )
        except Exception:
            pass

    t3_readme = MODDED_DIR / 'records' / 'track_3_optimization' / 'README.md'
    if t3_readme.is_file():
        try:
            lines = t3_readme.read_text(encoding='utf-8').splitlines()
            start_idx = next(
                (idx + 2 for idx, ln in enumerate(lines) if ln.strip().startswith('| # | Steps to 3.28 |')),
                None,
            )
            if start_idx is not None:
                for cols in _parse_md_table_rows(lines, start_idx):
                    if len(cols) < 7:
                        continue
                    num = int(cols[0])
                    steps_raw = cols[1]
                    st_m = re.search(r'(\d+)', steps_raw.replace(',', ''))
                    steps = int(st_m.group(1)) if st_m else 0
                    is_rec = '(!)' in steps_raw
                    evidence = cols[2].strip()
                    desc = _strip_md_links(cols[3])
                    date = cols[4].strip()
                    log_col = cols[5]
                    who_col = cols[6]
                    pr_m = re.search(r'/pull/(\d+)', log_col + ' ' + who_col)
                    pr_num = int(pr_m.group(1)) if pr_m else None
                    log_m = re.search(r'\[log\]\(([^)]+)\)', log_col)
                    log_path = _safe_rel_log_path(log_m.group(1), prefix='records/track_3_optimization') if log_m else None
                    who = re.sub(r'^PR\s+by\s+', '', _strip_md_links(who_col)).strip()
                    t3.append(
                        {
                            'num': num,
                            'steps': steps,
                            'record': is_rec,
                            'evidence': evidence,
                            'desc': desc,
                            'date': date,
                            'pr': pr_num,
                            'who': who,
                            'cat': 'opt',
                            'v13': None,
                            'stepRef': None,
                            'log': log_path,
                        }
                    )
        except Exception:
            pass

    return {'t1': t1, 't2': t2, 't3': t3}


def _read_speedrun() -> dict[str, Any]:
    _, head = _run_cmd(['git', 'log', '-1', '--oneline'], cwd=MODDED_DIR, timeout=2.0)
    _, gst = _run_cmd(['git', 'status', '-s'], cwd=MODDED_DIR, timeout=2.0)
    runners: list[dict[str, Any]] = []
    for name in ('modal_track1.py', 'verify_track3_colab.py'):
        fp = MODDED_DIR / name
        exists = fp.is_file()
        lines = len(fp.read_text(encoding='utf-8').splitlines()) if exists else 0
        runners.append({'name': name, 'absPath': str(fp), 'exists': exists, 'lines': lines})
    records = _parse_speedrun_records()
    return {
        'repoPath': str(MODDED_DIR),
        'head': head or 'unknown',
        'dirtyCount': len([ln for ln in gst.splitlines() if ln.strip()]),
        'runners': runners,
        'records': records,
        'counts': {
            't1': len(records['t1']),
            't2': len(records['t2']),
            't3': len(records['t3']),
            'total': len(records['t1']) + len(records['t2']) + len(records['t3']),
            'v13Mapped': sum(1 for r in records['t1'] if r.get('v13')),
            't1Mapped': sum(1 for r in records['t1'] if r.get('stepRef')),
        },
    }


def probe_cdn_drift() -> dict[str, Any]:
    manifest_path = DIST_DIR / 'cdn' / 'manifest.json'
    if not manifest_path.is_file():
        return {'checked': False, 'error': 'dist/cdn/manifest.json missing'}
    try:
        local_m = json.loads(manifest_path.read_text(encoding='utf-8'))
    except Exception as exc:
        return {'checked': False, 'error': f'Invalid dist/cdn/manifest.json: {exc}'}
    if not isinstance(local_m, dict):
        return {'checked': False, 'error': 'Invalid dist/cdn/manifest.json: expected object'}
    origin = str(local_m.get('cdnOrigin') or '').strip().rstrip('/')
    if not origin and CDN_CONFIG_PATH.is_file():
        try:
            cfg = json.loads(CDN_CONFIG_PATH.read_text(encoding='utf-8'))
            if isinstance(cfg, dict):
                origin = str(cfg.get('cdnOrigin') or '').strip().rstrip('/')
        except Exception:
            pass
    if not origin:
        return {'checked': False, 'error': 'No cdnOrigin configured'}

    diffs: list[dict[str, Any]] = []
    try:
        req = urllib.request.Request(f'{origin}/manifest.json', headers={'User-Agent': 'code-along-mc/1.0'})
        with urllib.request.urlopen(req, timeout=5) as resp:
            live_m = json.loads(resp.read().decode('utf-8'))
        live_by_n = {c.get('n'): c for c in live_m.get('chapters', [])}
        for loc in local_m.get('chapters', []):
            liv = live_by_n.get(loc['n'])
            if not liv or liv.get('bundle') != loc.get('bundle') or liv.get('stepCount') != loc.get('stepCount'):
                diffs.append(
                    {
                        'n': loc['n'],
                        'localSteps': loc.get('stepCount'),
                        'liveSteps': liv.get('stepCount') if liv else None,
                        'localBundle': loc.get('bundle'),
                        'liveBundle': liv.get('bundle') if liv else None,
                    }
                )
    except Exception as exc:
        return {'checked': True, 'ok': False, 'origin': origin, 'error': str(exc), 'diffs': []}

    manim_http = None
    manim_dir = DIST_DIR / 'cdn' / 'manim'
    first_mp4 = next(iter(sorted(manim_dir.glob('*.mp4'))), None) if manim_dir.is_dir() else None
    if first_mp4 is not None:
        try:
            req = urllib.request.Request(
                f'{origin}/manim/{first_mp4.name}',
                method='HEAD',
                headers={'User-Agent': 'code-along-mc/1.0'},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                manim_http = resp.status
        except urllib.error.HTTPError as he:
            manim_http = he.code
        except Exception:
            manim_http = -1

    in_sync = not diffs and (manim_http is None or manim_http == 200)
    return {
        'checked': True,
        'ok': in_sync,
        'origin': origin,
        'diffs': diffs,
        'sampleManimFile': first_mp4.name if first_mp4 else None,
        'sampleManimHttp': manim_http,
    }


def _read_ops() -> dict[str, Any]:
    _, head = _run_cmd(['git', 'log', '-1', '--oneline'], cwd=ROOT, timeout=2.0)
    _, numstat = _run_cmd(['git', 'diff', '--numstat'], cwd=ROOT, timeout=2.0)
    modified: list[dict[str, Any]] = []
    tot_ins = 0
    tot_del = 0
    for ln in numstat.splitlines():
        parts = ln.split('\t')
        if len(parts) == 3:
            ins = int(parts[0]) if parts[0].isdigit() else 0
            dels = int(parts[1]) if parts[1].isdigit() else 0
            tot_ins += ins
            tot_del += dels
            modified.append({'file': parts[2], 'ins': ins, 'del': dels})
    modified.sort(key=lambda x: x['ins'] + x['del'], reverse=True)

    _, gst = _run_cmd(['git', 'status', '-s'], cwd=ROOT, timeout=2.0)
    untracked = [ln[3:] for ln in gst.splitlines() if ln.startswith('?? ')]

    app_html = DIST_DIR / 'app.html'
    app_mib = round(app_html.stat().st_size / (1024 * 1024), 2) if app_html.is_file() else 0.0

    usage = shutil.disk_usage('/')
    disk_free_gib = round(usage.free / (1024 ** 3), 1)
    disk_used_pct = round(((usage.total - usage.free) / usage.total) * 100, 1) if usage.total else 0.0

    cdn_origin = ''
    if CDN_CONFIG_PATH.is_file():
        try:
            cdn_origin = str(json.loads(CDN_CONFIG_PATH.read_text(encoding='utf-8')).get('cdnOrigin') or '')
        except Exception:
            pass

    return {
        'head': head or 'unknown',
        'modified': modified,
        'totalIns': tot_ins,
        'totalDel': tot_del,
        'untracked': untracked,
        'appHtmlMib': app_mib,
        'appCapMib': 1.80,
        'diskFreeGib': disk_free_gib,
        'diskUsedPct': disk_used_pct,
        'cdnOrigin': cdn_origin,
    }


def _parse_colab_cli_meta() -> dict[str, Any]:
    """Read eligible GPUs/TPUs, subscription tier, endpoint tiers, and balance history from colab.log."""
    log_path = COLAB_CLI_DIR / 'colab.log'
    eligible_gpus: list[str] = []
    eligible_tpus: list[str] = []
    sub_tier: int | None = None
    endpoint_tier: dict[str, int] = {}
    raw_balances: list[dict[str, Any]] = []
    if not log_path.is_file():
        return {
            'eligibleGpus': eligible_gpus,
            'eligibleTpus': eligible_tpus,
            'subTier': sub_tier,
            'endpointTier': endpoint_tier,
            'balanceHistory': raw_balances,
        }

    ts_re = re.compile(r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})')
    last_ts = ''
    try:
        for ln in log_path.read_text(encoding='utf-8', errors='replace').splitlines():
            m = ts_re.match(ln)
            if m:
                last_ts = m.group(1)
            if '"currentBalance"' in ln:
                try:
                    d = json.loads(ln[ln.index('{') :])
                    bal = d.get('currentBalance')
                    if isinstance(bal, (int, float)):
                        if d.get('eligibleGpus'):
                            eligible_gpus = list(d['eligibleGpus'])
                        if d.get('eligibleTpus'):
                            eligible_tpus = list(d['eligibleTpus'])
                        if (
                            not raw_balances
                            or abs(float(raw_balances[-1]['balance']) - float(bal)) > 1e-4
                            or raw_balances[-1]['ts'][:10] != last_ts[:10]
                        ):
                            raw_balances.append(
                                {
                                    'ts': last_ts,
                                    'balance': round(float(bal), 4),
                                    'rate': round(float(d.get('consumptionRateHourly') or 0.0), 2),
                                    'active': int(d.get('assignmentsCount') or 0),
                                }
                            )
                except Exception:
                    pass
            elif '"subTier"' in ln and '"endpoint"' in ln:
                try:
                    d = json.loads(ln[ln.index('{') :])
                    st = d.get('subTier')
                    ep = d.get('endpoint')
                    if isinstance(st, int):
                        sub_tier = st
                        if isinstance(ep, str):
                            endpoint_tier[ep] = st
                except Exception:
                    pass
    except Exception:
        pass

    return {
        'eligibleGpus': eligible_gpus,
        'eligibleTpus': eligible_tpus,
        'subTier': sub_tier,
        'endpointTier': endpoint_tier,
        'balanceHistory': raw_balances[-24:],
    }


def _read_compute(store, all_docs: dict[str, Any], runner_mod=None, refresh_colab: bool = False) -> dict[str, Any]:
    colab: dict[str, Any] = {'available': False, 'balance': None, 'rate': None, 'active': None, 'gpus': ['T4', 'L4', 'A100']}
    active_assignments: list[dict[str, Any]] = []
    if runner_mod is not None:
        try:
            colab = runner_mod.get_colab_usage(refresh=bool(refresh_colab)) or colab
        except Exception as exc:
            colab = {'available': False, 'balance': None, 'rate': None, 'active': None, 'error': str(exc)}
        if (refresh_colab or (colab.get('active') or 0) > 0) and hasattr(runner_mod, 'list_colab_assignments'):
            try:
                active_assignments = runner_mod.list_colab_assignments() or []
            except Exception:
                active_assignments = []

    cli_meta = _parse_colab_cli_meta()
    sub_tier = cli_meta.get('subTier')
    tier_label = (
        'Tier 2 · Google AI Ultra (5x · 20 TB) + Colab Pro+' if sub_tier == 2
        else 'Tier 1 · Colab Pro / Google AI Pro' if sub_tier == 1
        else 'Tier 0 · Free' if sub_tier == 0
        else 'Unknown'
    )

    # 1. Read official Code-Along CU ledger (~/.config/code-along/colab_usage.jsonl)
    ledger_path = (
        runner_mod.colab_ledger_path()
        if (runner_mod is not None and hasattr(runner_mod, 'colab_ledger_path'))
        else (pathlib.Path.home() / '.config' / 'code-along' / 'colab_usage.jsonl')
    )
    sessions: list[dict[str, Any]] = []
    seen_colab_sessions: set[str] = set()

    if ledger_path.is_file():
        try:
            ledger_lines = ledger_path.read_text(encoding='utf-8').splitlines()
        except Exception:
            ledger_lines = []
        for ln in ledger_lines:
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if not isinstance(r, dict):
                continue
            sess = str(r.get('session') or '')
            if sess:
                seen_colab_sessions.add(sess)
            gpu = str(r.get('gpu') or 'T4').upper()
            raw_secs = r.get('vm_secs') if r.get('vm_secs') is not None else r.get('secs')
            secs = round(max(0.0, _safe_float(raw_secs, 0.0) or 0.0), 1)
            cu_spent = round(max(0.0, _safe_float(r.get('cu_spent'), 0.0) or 0.0), 4)
            measured = bool(r.get('cu_measured'))
            vid_str = str(r.get('video') or '')
            vid_num = int(vid_str[1:]) if vid_str.startswith('v') and vid_str[1:].isdigit() else None
            default_rate = GPU_CU_RATES.get(gpu, {}).get('rate', 1.96)
            rate_hr = round(_safe_float(r.get('rate_hr'), default_rate) or default_rate, 2)
            cu_before = _safe_float(r.get('cu_before'))
            cu_after = _safe_float(r.get('cu_after'))
            sessions.append(
                {
                    'id': sess or f"ledger-{len(sessions)}",
                    'ts': str(r.get('ts') or ''),
                    'scope': 'code_along_colab',
                    'source': 'ledger',
                    'label': f"{vid_str}:{r.get('step') or ''}".strip(':'),
                    'video': vid_num,
                    'step': str(r.get('step') or ''),
                    'backend': 'colab',
                    'gpu': gpu,
                    'secs': secs,
                    'cu': cu_spent,
                    'cuMeasured': measured,
                    'rateHr': rate_hr,
                    'status': str(r.get('status') or 'done'),
                    'detail': f"bal {cu_before:.2f}→{cu_after:.2f}" if (cu_before is not None and cu_after is not None) else 'ledger',
                }
            )

    # 2. Read all historical colab-cli sessions (~/.config/colab-cli/history/*.jsonl)
    hist_dir = COLAB_CLI_DIR / 'history'
    ep_tier = cli_meta.get('endpointTier') or {}
    if hist_dir.is_dir():
        for hp in sorted(hist_dir.glob('*.jsonl')):
            sess = hp.stem
            if sess in seen_colab_sessions:
                continue
            events: list[dict[str, Any]] = []
            try:
                raw_lines = hp.read_text(encoding='utf-8', errors='replace').splitlines()
            except Exception:
                continue
            for ln in raw_lines:
                if not ln.strip():
                    continue
                try:
                    ev = json.loads(ln)
                    if isinstance(ev, dict):
                        events.append(ev)
                except Exception:
                    continue
            if not events:
                continue
            created = next((e for e in events if e.get('event_type') == 'session_created'), events[0])
            ended = next((e for e in reversed(events) if e.get('event_type') == 'session_terminated'), events[-1])
            t0 = str(created.get('timestamp') or '')
            t1 = str(ended.get('timestamp') or '')
            secs = 0.0
            if t0 and t1:
                try:
                    secs = max(0.0, round((datetime.datetime.fromisoformat(t1) - datetime.datetime.fromisoformat(t0)).total_seconds(), 1))
                except Exception:
                    secs = 0.0
            raw_gpu = str(created.get('accelerator') or 'NONE').upper()
            gpu = 'CPU' if raw_gpu in ('NONE', '', 'CPU') else raw_gpu
            ep = str(created.get('endpoint') or '')
            stier = ep_tier.get(ep)
            # Free-tier Oct 29 sessions had 0 CU balance (not billed against paid CU quota)
            is_free_tier = stier == 0
            rate_hr = 0.0 if is_free_tier else float(GPU_CU_RATES.get(gpu, {'rate': 1.96})['rate'])
            cu_est = round((secs / 3600.0) * rate_hr, 4) if rate_hr > 0 else 0.0
            is_ca = sess.startswith('ca_')
            sessions.append(
                {
                    'id': sess,
                    'ts': t0[:19].replace('T', ' ') + ('Z' if t0 else ''),
                    'scope': 'code_along_colab' if is_ca else 'other_colab',
                    'source': 'colab_history',
                    'label': sess,
                    'video': 7 if is_ca else None,
                    'step': 'i6' if is_ca else '',
                    'backend': 'colab',
                    'gpu': gpu,
                    'secs': secs,
                    'cu': cu_est,
                    'cuMeasured': False,
                    'rateHr': round(rate_hr, 2),
                    'status': str(ended.get('reason') or 'ended'),
                    'detail': ('free tier (0 CU billed)' if is_free_tier else f"via {created.get('via') or 'session'} · est"),
                }
            )

    # 3. Read all local M1 runs from data/docs/codealong__runs*.json
    for n in _discover_video_nums():
        rk = _doc_keys(n)['runs']
        rdoc = all_docs.get(rk)
        if not isinstance(rdoc, dict) or not isinstance(rdoc.get('steps'), dict):
            continue
        for sid, r in rdoc['steps'].items():
            if not isinstance(r, dict):
                continue
            backend = str(r.get('backend') or 'local')
            if backend == 'colab':
                continue
            secs = round(max(0.0, _safe_float(r.get('secs'), 0.0) or 0.0), 1)
            val_loss = _safe_float(r.get('final_val'))
            tr_loss = _safe_float(r.get('final_train'))
            detail = f"val {val_loss:.4f} · train {tr_loss:.4f}" if (val_loss is not None and tr_loss is not None) else 'local M1'
            sessions.append(
                {
                    'id': f'v{n:02d}-{sid}-local',
                    'ts': str(r.get('at') or ''),
                    'scope': 'local_m1',
                    'source': 'runs_doc',
                    'label': f"v{n:02d}:{sid} ({r.get('label') or sid})",
                    'video': n,
                    'step': sid,
                    'backend': 'local',
                    'gpu': 'M1 (MPS/CPU)',
                    'secs': secs,
                    'cu': 0.0,
                    'cuMeasured': True,
                    'rateHr': 0.0,
                    'status': 'done',
                    'detail': detail,
                }
            )

    sessions.sort(key=lambda s: s.get('ts') or '', reverse=True)

    # Aggregate analytics
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    month_pfx = now_utc.strftime('%Y-%m')
    day_pfx = now_utc.strftime('%Y-%m-%d')

    ca_cu = ca_secs = oth_cu = oth_secs = m1_secs = today_cu = mtd_cu = 0.0
    ca_runs = oth_runs = m1_runs = 0
    gpu_agg: dict[str, dict[str, Any]] = {}

    for s in sessions:
        sc = s['scope']
        cu = float(s['cu'] or 0.0)
        secs = float(s['secs'] or 0.0)
        ts = str(s.get('ts') or '')
        if sc == 'code_along_colab':
            ca_cu += cu
            ca_secs += secs
            ca_runs += 1
        elif sc == 'other_colab':
            oth_cu += cu
            oth_secs += secs
            oth_runs += 1
        else:
            m1_secs += secs
            m1_runs += 1
        if sc != 'local_m1':
            if ts.startswith(month_pfx):
                mtd_cu += cu
            if ts.startswith(day_pfx):
                today_cu += cu
        g = s['gpu']
        row = gpu_agg.setdefault(g, {'gpu': g, 'sessions': 0, 'secs': 0.0, 'cu': 0.0, 'measuredCu': 0.0, 'estCu': 0.0})
        row['sessions'] += 1
        row['secs'] += secs
        row['cu'] += cu
        if s['cuMeasured']:
            row['measuredCu'] += cu
        else:
            row['estCu'] += cu

    by_gpu = sorted(
        [
            {
                'gpu': v['gpu'],
                'sessions': v['sessions'],
                'secs': round(v['secs'], 1),
                'cu': round(v['cu'], 4),
                'measuredCu': round(v['measuredCu'], 4),
                'estCu': round(v['estCu'], 4),
            }
            for v in gpu_agg.values()
        ],
        key=lambda x: (-x['cu'], -x['secs']),
    )

    bal = _safe_float(colab.get('balance'))
    bal_hist = list(cli_meta.get('balanceHistory') or [])
    if bal is not None:
        if not bal_hist or abs(float(bal_hist[-1]['balance']) - bal) > 1e-4:
            bal_hist.append(
                {
                    'ts': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'balance': round(bal, 4),
                    'rate': round(_safe_float(colab.get('rate'), 0.0) or 0.0, 2),
                    'active': _safe_int(colab.get('active'), 0) or 0,
                }
            )
    peak_bal = max((float(x['balance']) for x in bal_hist), default=bal or 0.0)

    runway = []
    if bal is not None and bal > 0:
        for gname in ('T4', 'L4', 'G4', 'A100', 'H100'):
            rinfo = GPU_CU_RATES[gname]
            runway.append(
                {
                    'gpu': gname,
                    'eligible': (gname in (cli_meta.get('eligibleGpus') or [])) if cli_meta.get('eligibleGpus') else (gname in ('T4', 'L4', 'A100')),
                    'rateHr': rinfo['rate'],
                    'rateSource': rinfo['source'],
                    'hoursLeft': round(bal / rinfo['rate'], 1),
                }
            )

    rate_val = _safe_float(colab.get('rate'))
    return {
        'account': {
            'available': bool(colab.get('available')),
            'balance': round(bal, 2) if bal is not None else None,
            'balanceExact': round(bal, 4) if bal is not None else None,
            'rate': round(rate_val, 2) if rate_val is not None else None,
            'active': colab.get('active'),
            'activeAssignments': active_assignments,
            'subTier': sub_tier,
            'tierLabel': tier_label,
            'eligibleGpus': cli_meta.get('eligibleGpus') or colab.get('gpus') or ['T4', 'L4', 'A100'],
            'eligibleTpus': cli_meta.get('eligibleTpus') or [],
            'maxSecs': colab.get('max_secs') or 1800,
            'peakBalance': round(peak_bal, 2),
            'error': colab.get('error'),
            'balanceHistory': bal_hist,
        },
        'runway': runway,
        'summary': {
            'codeAlongColabCu': round(ca_cu, 4),
            'codeAlongColabRuns': ca_runs,
            'codeAlongColabSecs': round(ca_secs, 1),
            'otherColabCu': round(oth_cu, 4),
            'otherColabRuns': oth_runs,
            'otherColabSecs': round(oth_secs, 1),
            'totalColabCu': round(ca_cu + oth_cu, 4),
            'totalColabRuns': ca_runs + oth_runs,
            'totalColabSecs': round(ca_secs + oth_secs, 1),
            'localM1Runs': m1_runs,
            'localM1Secs': round(m1_secs, 1),
            'todayCu': round(today_cu, 4),
            'mtdCu': round(mtd_cu, 4),
            'ledgerPath': str(ledger_path),
            'ledgerExists': ledger_path.is_file(),
        },
        'byGpu': by_gpu,
        'sessions': sessions,
    }


def get_video_status_map(all_docs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Compact per-video status metadata shared by MCP db_status and phone /api/status."""
    catalog = _load_step_catalog()
    videos: dict[str, dict[str, Any]] = {}
    for ch in catalog:
        n = ch['n']
        dk = _doc_keys(n)
        c_raw = all_docs.get(dk['code'])
        c = c_raw if isinstance(c_raw, dict) else {}
        g = all_docs.get(dk['grade'])
        req_ids = [s['id'] for s in ch['steps'] if not s.get('optional')]
        opt_ids = [s['id'] for s in ch['steps'] if s.get('optional')]
        req_total = len(req_ids)
        opt_total = len(opt_ids)
        grade_out = None
        if isinstance(g, dict):
            g_steps = g.get('steps') if isinstance(g.get('steps'), dict) else {}
            if g_steps:
                req_passed = sum(1 for sid in req_ids if isinstance(g_steps.get(sid), dict) and g_steps[sid].get('ok'))
                opt_passed = sum(1 for sid in opt_ids if isinstance(g_steps.get(sid), dict) and g_steps[sid].get('ok'))
            else:
                g_passed = _safe_int(g.get('passed'), 0) or 0
                g_total = _safe_int(g.get('total'), 0) or 0
                req_passed = req_total if (g_total > 0 and g_passed >= req_total and g_passed == g_total) else min(max(0, g_passed), req_total)
                opt_passed = max(0, g_passed - req_total)
            grade_out = {
                'passed': g.get('passed'),
                'total': g.get('total'),
                'reqPassed': req_passed,
                'reqTotal': req_total,
                'optPassed': opt_passed,
                'optTotal': opt_total,
                'done': bool(req_total > 0 and req_passed == req_total),
            }
        videos[str(n)] = {
            'grade': grade_out,
            'hasCode': bool((c.get('code') or {}) or (c.get('local') or {})),
        }
    return videos


def get_snapshot(store, runner_mod=None, include_cdn_probe: bool = False, refresh_colab: bool = False) -> dict[str, Any]:
    catalog = _load_step_catalog()
    all_docs = store.list_all()
    manifest_by_n: dict[int, dict[str, Any]] = {}
    mpath = DIST_DIR / 'cdn' / 'manifest.json'
    if mpath.is_file():
        try:
            for ch in json.loads(mpath.read_text(encoding='utf-8')).get('chapters', []):
                manifest_by_n[int(ch['n'])] = ch
        except Exception:
            pass

    manim_state = _read_manim()
    manim_steps = {p['step'] for p in manim_state['pilots'] if p.get('step')}

    chapters: list[dict[str, Any]] = []
    v7_steps_detail: list[dict[str, Any]] = []
    total_steps = 0
    total_passed = 0
    total_req_steps = 0
    total_req_passed = 0
    total_opt_steps = 0
    total_opt_passed = 0
    sr_steps = 0
    sr_passed = 0
    sr_req_steps = 0
    sr_req_passed = 0
    sr_opt_steps = 0
    sr_opt_passed = 0

    for ch in catalog:
        n = ch['n']
        dk = _doc_keys(n)
        grade = all_docs.get(dk['grade']) if isinstance(all_docs.get(dk['grade']), dict) else None
        results = all_docs.get(dk['results']) if isinstance(all_docs.get(dk['results']), dict) else None
        res_steps = results.get('steps') if isinstance(results, dict) and isinstance(results.get('steps'), dict) else {}
        grade_steps = grade.get('steps') if isinstance(grade, dict) and isinstance(grade.get('steps'), dict) else {}

        passed = 0
        req_passed = 0
        req_total = 0
        opt_passed = 0
        opt_total = 0
        unpassed: list[dict[str, Any]] = []
        for s in ch['steps']:
            sid = s['id']
            is_opt = bool(s.get('optional'))
            if is_opt:
                opt_total += 1
            else:
                req_total += 1
            r = res_steps.get(sid) if isinstance(res_steps, dict) else None
            g = grade_steps.get(sid) if isinstance(grade_steps, dict) else None
            r_total = _safe_int(r.get('total'), 0) if isinstance(r, dict) else 0
            r_pass = _safe_int(r.get('pass'), -1) if isinstance(r, dict) else -1
            ok_r = bool(r_total and r_total > 0 and r_pass == r_total)
            ok_g = bool(isinstance(g, dict) and g.get('ok'))
            ok = ok_r or ok_g
            if ok:
                passed += 1
                if is_opt:
                    opt_passed += 1
                else:
                    req_passed += 1
            else:
                unpassed.append({
                    'id': sid,
                    'title': s['title'],
                    'kind': s['kind'],
                    'part': s['part'],
                    'optional': is_opt,
                })
            if n == 7:
                checks_txt = (
                    f"{r.get('pass')}/{r.get('total')}"
                    if isinstance(r, dict) and r_total
                    else ('ok' if ok else 'unrun')
                )
                r_secs = _safe_float(r.get('secs')) if isinstance(r, dict) else None
                v7_steps_detail.append(
                    {
                        'id': sid,
                        'part': s['part'],
                        'kind': s['kind'],
                        'optional': is_opt,
                        'ok': ok,
                        'checks': checks_txt,
                        'secs': round(r_secs, 2) if r_secs is not None else None,
                        'title': s['title'],
                        'manim': f'7:{sid}' in manim_steps,
                    }
                )

        unpassed.sort(key=lambda u: (1 if u['optional'] else 0))
        total = len(ch['steps'])
        track = ch.get('track') or ('speedrun' if n >= 11 else 'curriculum')
        if track == 'speedrun':
            sr_steps += total
            sr_passed += passed
            sr_req_steps += req_total
            sr_req_passed += req_passed
            sr_opt_steps += opt_total
            sr_opt_passed += opt_passed
        else:
            total_steps += total
            total_passed += passed
            total_req_steps += req_total
            total_req_passed += req_passed
            total_opt_steps += opt_total
            total_opt_passed += opt_passed
        mmeta = manifest_by_n.get(n, {})
        if req_total > 0 and req_passed == req_total:
            status = 'done'
        elif passed > 0:
            status = 'active'
        else:
            status = 'queued'

        ch_obj: dict[str, Any] = {
            'n': n,
            'title': ch['title'],
            'track': track,
            'passed': passed,
            'total': total,
            'reqPassed': req_passed,
            'reqTotal': req_total,
            'optPassed': opt_passed,
            'optTotal': opt_total,
            'graded': f"{grade.get('passed')}/{grade.get('total')}" if grade else None,
            'gradeAt': str(grade.get('at') or '')[:10] if grade else ('Active' if passed > 0 else 'Not started'),
            'kb': round(float(mmeta.get('bytes') or 0) / 1024, 1),
            'panels': int(mmeta.get('panelFiles') or 0),
            'status': status,
            'unpassed': unpassed,
        }
        if ch.get('badge') is not None:
            ch_obj['badge'] = ch['badge']
        chapters.append(ch_obj)

    runs_doc = all_docs.get('codealong/runs-07') or {}
    runs_v7: list[dict[str, Any]] = []
    if isinstance(runs_doc, dict) and isinstance(runs_doc.get('steps'), dict):
        order = ['b4', 'd4', 'e2', 'f2', 'g2', 'h3', 'i5', 'i6']
        keys = [k for k in order if k in runs_doc['steps']] + [k for k in runs_doc['steps'] if k not in order]
        for k in keys:
            r = runs_doc['steps'][k]
            if not isinstance(r, dict):
                continue
            raw_ticks = r.get('ticks')
            ticks = [t for t in raw_ticks if isinstance(t, dict)] if isinstance(raw_ticks, list) else []
            max_step = max((_safe_int(t.get('max_iters'), _safe_int(t.get('step'), 0)) or 0 for t in ticks), default=5000)
            samp = r.get('sample') if isinstance(r.get('sample'), dict) else {}
            runs_v7.append(
                {
                    'id': k,
                    'label': str(r.get('label') or k),
                    'secs': round(_safe_float(r.get('secs'), 0.0) or 0.0, 2),
                    'train': round(_safe_float(r.get('final_train'), 0.0) or 0.0, 4),
                    'val': round(_safe_float(r.get('final_val'), 0.0) or 0.0, 4),
                    'at': str(r.get('at') or ''),
                    'maxStep': max_step,
                    'ticks': [
                        [
                            _safe_int(t.get('step'), 0) or 0,
                            _safe_float(t.get('train'), 0.0) or 0.0,
                            _safe_float(t.get('val'), 0.0) or 0.0,
                        ]
                        for t in ticks
                    ],
                    'before': str(samp.get('before') or '').strip()[:220],
                    'after': str(samp.get('after') or '').strip()[:260],
                }
            )

    compute = _read_compute(store, all_docs, runner_mod=runner_mod, refresh_colab=refresh_colab)
    colab = {
        'available': compute['account']['available'],
        'balance': compute['account']['balance'],
        'rate': compute['account']['rate'],
        'active': compute['account']['active'],
        'error': compute['account']['error'],
    }

    ops = _read_ops()
    if include_cdn_probe:
        ops['cdnProbe'] = probe_cdn_drift()

    decisions = load_decisions(store)
    return {
        'ts': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'totals': {
            'passed': total_passed,
            'total': total_steps,
            'reqPassed': total_req_passed,
            'reqTotal': total_req_steps,
            'optPassed': total_opt_passed,
            'optTotal': total_opt_steps,
            'pct': round((total_req_passed / total_req_steps) * 100, 1) if total_req_steps else 0.0,
        },
        'speedrunTotals': {
            'passed': sr_passed,
            'total': sr_steps,
            'reqPassed': sr_req_passed,
            'reqTotal': sr_req_steps,
            'optPassed': sr_opt_passed,
            'optTotal': sr_opt_steps,
            'pct': round((sr_req_passed / sr_req_steps) * 100, 1) if sr_req_steps else 0.0,
        },
        'chapters': chapters,
        'v7Steps': v7_steps_detail,
        'runsV7': runs_v7,
        'compute': compute,
        'manim': manim_state,
        'siblings': _read_siblings(),
        'mlWiki': _read_ml_wiki(),
        'speedrun': _read_speedrun(),
        'ops': ops,
        'colab': colab,
        'decisions': decisions,
        'drills': load_drill_state(decisions),
    }


def build_snapshot(store=None, runner_mod=None, include_cdn_probe: bool = False, refresh_colab: bool = False) -> dict[str, Any]:
    if store is None:
        if str(SRC_DIR) not in sys.path:
            sys.path.insert(0, str(SRC_DIR))
        from store import ProgressStore

        store = ProgressStore(ROOT / 'data')
    return get_snapshot(store, runner_mod=runner_mod, include_cdn_probe=include_cdn_probe, refresh_colab=refresh_colab)


def run_check(target: str) -> dict[str, Any]:
    t0 = time.monotonic()
    if target == 'code_along_tests':
        rc, out = _run_cmd([sys.executable, 'tests/test_all.py'], cwd=ROOT, timeout=30.0)
        m = re.search(r'Ran (\d+) tests? in ([0-9.]+)s', out)
        summary = f"PASS ({m.group(1)}/{m.group(1)} in {m.group(2)}s)" if (rc == 0 and m) else ('PASS' if rc == 0 else 'FAIL')
        return {'target': target, 'ok': rc == 0, 'summary': summary, 'secs': round(time.monotonic() - t0, 2), 'tail': out[-800:]}

    if target == 'ml_wiki_links':
        rc, out = _run_cmd([sys.executable, 'scripts/check_links.py'], cwd=ML_WIKI_DIR, timeout=15.0)
        return {'target': target, 'ok': rc == 0, 'summary': out.splitlines()[-1] if out else ('OK' if rc == 0 else 'FAIL'), 'secs': round(time.monotonic() - t0, 2), 'tail': out[-800:]}

    if target == 'cdn_probe':
        res = probe_cdn_drift()
        ok = bool(res.get('ok'))
        if ok:
            summary = 'CDN in sync (chapters + Manim 200)'
        elif res.get('error'):
            summary = f"Error: {res['error']}"
        else:
            parts = []
            if res.get('diffs'):
                parts.append(f"{len(res['diffs'])} chapter diff(s)")
            if res.get('sampleManimHttp') and res['sampleManimHttp'] != 200:
                parts.append(f"Manim HTTP {res['sampleManimHttp']}")
            summary = 'DRIFT: ' + ', '.join(parts)
        return {'target': target, 'ok': ok, 'summary': summary, 'secs': round(time.monotonic() - t0, 2), 'detail': res, 'tail': json.dumps(res, indent=2)}

    raise ValueError(f'Unknown check target: {target!r}')


def get_qa_image(name: str) -> dict[str, Any]:
    if not isinstance(name, str) or not _SAFE_PNG_RE.fullmatch(name):
        raise ValueError(f'Invalid QA image name: {name!r}')
    p = (QA_DIR / name).resolve()
    if p.parent != QA_DIR.resolve() or not p.is_file():
        raise FileNotFoundError(f'QA image not found: {name}')
    return {'name': name, 'mime': 'image/png', 'b64': base64.b64encode(p.read_bytes()).decode('ascii')}


def relay_send(message: str, to: str | None = None) -> dict[str, Any]:
    text = str(message or '').strip()
    if not text:
        raise ValueError('Relay message cannot be empty.')
    if len(text) > 500:
        text = text[:500]
    if not RELAY_SCRIPT.is_file():
        raise FileNotFoundError(f'Relay script missing: {RELAY_SCRIPT}')
    cmd = [sys.executable, str(RELAY_SCRIPT), 'send']
    if to and re.fullmatch(r'[a-f0-9][a-f0-9-]{3,39}', to.strip()):
        cmd.extend(['--to', to.strip()])
    cmd.append(text)
    rc, out = _run_cmd(cmd, cwd=ROOT, timeout=5.0)
    return {'ok': rc == 0, 'output': out or ('Sent' if rc == 0 else 'Failed')}


def kill_colab_vms(runner_mod: Any) -> dict[str, Any]:
    """Emergency sweep: directly unassign ALL active Google Colab GPU VMs on the backend."""
    if runner_mod is None or not hasattr(runner_mod, 'unassign_colab_endpoints'):
        return {'ok': False, 'killed': [], 'remaining': [], 'error': 'Colab unassign helper unavailable'}
    return runner_mod.unassign_colab_endpoints(None)
