#!/usr/bin/env python3
"""Export sanitized Code-Along progress from local data/ into repo-root PROGRESS.json.

Designed for public repositories: reads local gitignored progress documents via
ProgressStore and mission_control helpers, strips secrets, account CU balances,
raw logs, free-text decision notes, and local absolute paths, and writes a
compact snapshot so remote Antigravity sessions can report accurate status.

Usage:
    python3 scripts/export_progress.py
    python3 scripts/export_progress.py --check
    python3 scripts/export_progress.py --include-active-code
    python3 scripts/export_progress.py --data-dir /path/to/data --output PROGRESS.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import pathlib
import re
import sys
import tempfile
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / 'src'
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import mission_control as mc
from store import ProgressStore

SCHEMA_VERSION = 1
DEFAULT_OUTPUT = ROOT / 'PROGRESS.json'

_ABS_PATH_RE = re.compile(r'(?:/Users/[^/\s"\']+|/home/[^/\s"\']+|[A-Za-z]:\\Users\\[^\\\s"\']+)')
_SECRET_LEAK_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ('local_user_path', _ABS_PATH_RE),
    ('google_api_key', re.compile(r'\bAIza[0-9A-Za-z_-]{20,}\b')),
    ('github_token', re.compile(r'\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b')),
    ('openai_key', re.compile(r'\bsk-[A-Za-z0-9_-]{20,}\b')),
    ('private_key_block', re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----')),
)
_FORBIDDEN_KEYS = frozenset({'cu_before', 'cu_after', 'cu_spent', 'cu_measured', 'phone_token'})


def _safe_int(val: Any, default: int | None = None) -> int | None:
    if isinstance(val, bool) or val is None:
        return default
    try:
        f = float(val)
        return int(f) if math.isfinite(f) else default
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


def _clean_ts(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s:
        return None
    try:
        dt = datetime.datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.UTC)
        else:
            dt = dt.astimezone(datetime.UTC)
        return dt.isoformat().replace('+00:00', 'Z')
    except ValueError:
        return None


def _latest_ts(*candidates: Any) -> str | None:
    best_dt: datetime.datetime | None = None
    best_iso: str | None = None
    for raw in candidates:
        iso = _clean_ts(raw)
        if iso is None:
            continue
        dt = datetime.datetime.fromisoformat(iso)
        if best_dt is None or dt > best_dt:
            best_dt = dt
            best_iso = iso
    return best_iso


def _scrub_text(val: Any, max_len: int | None = None) -> str:
    s = str(val or '')
    s = _ABS_PATH_RE.sub('~', s)
    for name, rx in _SECRET_LEAK_RES:
        if name == 'local_user_path':
            continue
        s = rx.sub('[REDACTED]', s)
    if max_len is not None and len(s) > max_len:
        s = s[:max_len]
    return s


def _make_totals_bucket(req_passed: int, req_total: int, opt_passed: int, opt_total: int) -> dict[str, Any]:
    return {
        'passed': req_passed + opt_passed,
        'total': req_total + opt_total,
        'reqPassed': req_passed,
        'reqTotal': req_total,
        'optPassed': opt_passed,
        'optTotal': opt_total,
        'reqPct': round((req_passed / req_total) * 100.0, 1) if req_total else 0.0,
    }


def _export_training_runs(catalog: list[dict[str, Any]], all_docs: dict[str, Any]) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for ch in catalog:
        n = ch['n']
        vkey = f'v{n:02d}'
        dk = mc._doc_keys(n)
        rdoc = all_docs.get(dk['runs'])
        if not isinstance(rdoc, dict) or not isinstance(rdoc.get('steps'), dict):
            continue
        raw_steps = rdoc['steps']
        catalog_order = [s['id'] for s in ch['steps']]
        ordered_ids = [sid for sid in catalog_order if sid in raw_steps] + sorted(
            sid for sid in raw_steps if sid not in catalog_order
        )
        for sid in ordered_ids:
            r = raw_steps.get(sid)
            if not isinstance(r, dict):
                continue
            raw_ticks = r.get('ticks')
            ticks = [t for t in raw_ticks if isinstance(t, dict)] if isinstance(raw_ticks, list) else []

            val_candidates: list[float] = []
            for t in ticks:
                tv = _safe_float(t.get('val'))
                if tv is not None:
                    val_candidates.append(tv)
            final_val = _safe_float(r.get('final_val'))
            if final_val is not None:
                val_candidates.append(final_val)
            best_val = min(val_candidates) if val_candidates else None
            final_train = _safe_float(r.get('final_train'))

            step_candidates = [
                _safe_int(t.get('max_iters'))
                for t in ticks
                if _safe_int(t.get('max_iters')) is not None and (_safe_int(t.get('max_iters')) or 0) > 0
            ]
            if step_candidates:
                num_steps: int | None = max(s for s in step_candidates if s is not None)
            else:
                tick_steps = [_safe_int(t.get('step')) for t in ticks if _safe_int(t.get('step')) is not None]
                num_steps = (max(s for s in tick_steps if s is not None) + 1) if tick_steps else _safe_int(r.get('steps'))

            secs = _safe_float(r.get('secs'))
            backend = _scrub_text(str(r.get('backend') or 'local').strip().lower() or 'local', max_len=32)
            raw_gpu = r.get('gpu')
            gpu = _scrub_text(str(raw_gpu).strip(), max_len=32) if isinstance(raw_gpu, str) and raw_gpu.strip() else None

            runs.append(
                {
                    'video': vkey,
                    'step': sid,
                    'label': _scrub_text(str(r.get('label') or sid).strip(), max_len=64),
                    'bestValLoss': round(best_val, 4) if best_val is not None else None,
                    'finalValLoss': round(final_val, 4) if final_val is not None else None,
                    'finalTrainLoss': round(final_train, 4) if final_train is not None else None,
                    'steps': num_steps,
                    'durationSec': round(secs, 2) if secs is not None else None,
                    'backend': backend,
                    'gpu': gpu,
                    'at': _clean_ts(r.get('at')),
                }
            )
    return runs


def _export_drills(decisions: dict[str, Any]) -> dict[str, Any]:
    state = mc.load_drill_state(decisions)
    raw_pbs = state.get('pbs') if isinstance(state.get('pbs'), dict) else {}
    pbs = {
        _scrub_text(k, max_len=64): int(v)
        for k, v in sorted(raw_pbs.items())
        if _safe_int(v) is not None and int(v) > 0
    }
    raw_hist = state.get('history') if isinstance(state.get('history'), list) else []
    history: list[dict[str, Any]] = []
    for item in raw_hist[-50:]:
        if not isinstance(item, dict):
            continue
        score = _safe_int(item.get('score'))
        if score is None:
            continue
        history.append(
            {
                'id': _scrub_text(str(item.get('id') or '').strip(), max_len=64),
                'score': max(0, min(5, score)),
                'elapsed': max(0, _safe_int(item.get('elapsed'), 0) or 0),
                'par': max(0, _safe_int(item.get('par'), 0) or 0),
                'at': _clean_ts(item.get('at')),
            }
        )
    return {
        'pbs': pbs,
        'history': history,
        'totalAttempts': len(history),
        'perfectCount': sum(1 for h in history if h['score'] >= 5),
    }


def _export_decisions(decisions: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Export non-drill Mission Control decisions with choice + timestamp only (no free-text notes)."""
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(decisions.keys()):
        if key in ('drill_pbs', 'drill_history') or key.startswith('drill_'):
            continue
        val = decisions.get(key)
        if not isinstance(val, dict):
            continue
        choice = _scrub_text(str(val.get('choice') or '').strip(), max_len=120)
        if not choice:
            continue
        out[_scrub_text(key, max_len=64)] = {
            'choice': choice,
            'at': _clean_ts(val.get('at')),
        }
    return out


def _assert_no_leaks(obj: Any, serialized: str) -> None:
    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k in _FORBIDDEN_KEYS:
                    raise ValueError(f'Forbidden key leaked in PROGRESS.json at {path}.{k}')
                _walk(v, f'{path}.{k}')
        elif isinstance(node, list):
            for i, item in enumerate(node):
                _walk(item, f'{path}[{i}]')

    _walk(obj, '$')
    for label, rx in _SECRET_LEAK_RES:
        if rx.search(serialized):
            raise ValueError(f'Potential secret or local path ({label}) detected in exported PROGRESS.json')


def build_progress_snapshot(
    store: ProgressStore,
    *,
    include_active_code: bool = False,
    generated_at: str | None = None,
) -> dict[str, Any]:
    catalog = mc._load_step_catalog()
    all_docs = store.list_all()
    status_map = mc.get_video_status_map(all_docs)
    decisions = mc.load_decisions(store)

    now_iso = generated_at or datetime.datetime.now(datetime.UTC).replace(microsecond=0).isoformat().replace('+00:00', 'Z')

    videos_out: dict[str, dict[str, Any]] = {}
    global_next_step: dict[str, Any] | None = None

    curr_req_p = curr_req_t = curr_opt_p = curr_opt_t = 0
    sr_req_p = sr_req_t = sr_opt_p = sr_opt_t = 0

    for ch in catalog:
        n = ch['n']
        vkey = f'v{n:02d}'
        dk = mc._doc_keys(n)
        vstatus = status_map.get(str(n), {})
        grade_fallback = vstatus.get('grade') if isinstance(vstatus.get('grade'), dict) else None

        code_doc = all_docs.get(dk['code']) if isinstance(all_docs.get(dk['code']), dict) else {}
        grade_doc = all_docs.get(dk['grade']) if isinstance(all_docs.get(dk['grade']), dict) else {}
        res_doc = all_docs.get(dk['results']) if isinstance(all_docs.get(dk['results']), dict) else {}
        runs_doc = all_docs.get(dk['runs']) if isinstance(all_docs.get(dk['runs']), dict) else {}

        code_map = code_doc.get('code') if isinstance(code_doc.get('code'), dict) else {}
        local_map = code_doc.get('local') if isinstance(code_doc.get('local'), dict) else {}
        res_steps = res_doc.get('steps') if isinstance(res_doc.get('steps'), dict) else {}
        grade_steps = grade_doc.get('steps') if isinstance(grade_doc.get('steps'), dict) else {}
        runs_steps = runs_doc.get('steps') if isinstance(runs_doc.get('steps'), dict) else {}

        # Legacy summary-only grade docs (e.g. passed==total with empty steps:{}) fallback via get_video_status_map
        summary_only_done = bool(
            not res_steps
            and not grade_steps
            and grade_fallback is not None
            and grade_fallback.get('done')
        )

        steps_out: dict[str, dict[str, Any]] = {}
        req_passed = req_total = opt_passed = opt_total = 0
        any_has_code = False
        any_attempted = False
        first_unpassed_req: dict[str, Any] | None = None

        ts_candidates: list[Any] = [
            code_doc.get('at'),
            grade_doc.get('at'),
            res_doc.get('at'),
        ]
        for r_item in runs_steps.values():
            if isinstance(r_item, dict):
                ts_candidates.append(r_item.get('at'))

        for s in ch['steps']:
            sid = s['id']
            is_opt = bool(s.get('optional'))
            if is_opt:
                opt_total += 1
            else:
                req_total += 1

            r = res_steps.get(sid) if isinstance(res_steps.get(sid), dict) else None
            g = grade_steps.get(sid) if isinstance(grade_steps.get(sid), dict) else None
            if r is not None:
                ts_candidates.append(r.get('at'))

            r_total = _safe_int(r.get('total'), 0) if r is not None else 0
            r_pass = _safe_int(r.get('pass'), 0) if r is not None else 0
            g_total = _safe_int(g.get('total'), 0) if g is not None else 0
            g_pass = _safe_int(g.get('pass'), 0) if g is not None else 0

            ok_r = bool(r_total and r_total > 0 and r_pass == r_total)
            ok_g = bool(g is not None and g.get('ok'))
            ok = ok_r or ok_g or (summary_only_done and not is_opt)

            if ok_r:
                passed_checks, total_checks = r_pass or 0, r_total or 0
            elif ok_g and (g_total or 0) > 0:
                passed_checks, total_checks = g_pass or 0, g_total or 0
            elif (r_total or 0) > 0:
                passed_checks, total_checks = r_pass or 0, r_total or 0
            elif (g_total or 0) > 0:
                passed_checks, total_checks = g_pass or 0, g_total or 0
            else:
                passed_checks, total_checks = 0, 0

            raw_code = code_map.get(sid) if isinstance(code_map.get(sid), str) else ''
            raw_local = local_map.get(sid) if isinstance(local_map.get(sid), str) else ''
            has_code = bool(raw_code.strip() or raw_local.strip())
            if has_code:
                any_has_code = True
            if total_checks > 0 or ok:
                any_attempted = True

            if ok:
                if is_opt:
                    opt_passed += 1
                else:
                    req_passed += 1
            elif not is_opt and first_unpassed_req is None:
                first_unpassed_req = {
                    'video': vkey,
                    'step': sid,
                    'title': s['title'],
                    'part': s['part'],
                    'kind': s['kind'],
                }

            step_entry: dict[str, Any] = {
                'ok': ok,
                'passedChecks': passed_checks,
                'totalChecks': total_checks,
                'hasCode': has_code,
                'optional': is_opt,
            }
            if include_active_code and not ok and has_code:
                active_src = raw_code if raw_code.strip() else raw_local
                step_entry['code'] = _scrub_text(active_src)
            steps_out[sid] = step_entry

        if req_total > 0 and req_passed == req_total:
            status = 'done'
        elif req_passed > 0 or opt_passed > 0 or any_has_code or any_attempted:
            status = 'prog'
        else:
            status = 'new'

        track = ch.get('track') or ('speedrun' if n >= 13 else 'curriculum')
        if track == 'speedrun':
            sr_req_p += req_passed
            sr_req_t += req_total
            sr_opt_p += opt_passed
            sr_opt_t += opt_total
        else:
            curr_req_p += req_passed
            curr_req_t += req_total
            curr_opt_p += opt_passed
            curr_opt_t += opt_total

        if global_next_step is None and first_unpassed_req is not None:
            global_next_step = first_unpassed_req

        video_entry: dict[str, Any] = {
            'n': n,
            'title': ch['title'],
            'track': track,
            'status': status,
            'reqPassed': req_passed,
            'reqTotal': req_total,
            'optPassed': opt_passed,
            'optTotal': opt_total,
            'updatedAt': _latest_ts(*ts_candidates),
            'nextStep': first_unpassed_req['step'] if first_unpassed_req else None,
            'steps': steps_out,
        }
        if ch.get('badge') is not None:
            video_entry['badge'] = ch['badge']
        videos_out[vkey] = video_entry

    snapshot: dict[str, Any] = {
        'schemaVersion': SCHEMA_VERSION,
        'generatedAt': now_iso,
        'totals': {
            'all': _make_totals_bucket(
                curr_req_p + sr_req_p,
                curr_req_t + sr_req_t,
                curr_opt_p + sr_opt_p,
                curr_opt_t + sr_opt_t,
            ),
            'curriculum': _make_totals_bucket(curr_req_p, curr_req_t, curr_opt_p, curr_opt_t),
            'speedrun': _make_totals_bucket(sr_req_p, sr_req_t, sr_opt_p, sr_opt_t),
        },
        'nextStep': global_next_step,
        'videos': videos_out,
        'trainingRuns': _export_training_runs(catalog, all_docs),
        'drills': _export_drills(decisions),
        'decisions': _export_decisions(decisions),
    }

    serialized = json.dumps(snapshot, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    _assert_no_leaks(snapshot, serialized)
    return snapshot


def _write_atomic(path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _strip_volatile(snap: dict[str, Any]) -> dict[str, Any]:
    out = dict(snap)
    out.pop('generatedAt', None)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Export sanitized Code-Along progress to PROGRESS.json.')
    p.add_argument(
        '--data-dir',
        type=pathlib.Path,
        default=None,
        help='Override local data directory (defaults to ProgressStore default / CODEALONG_DATA_DIR).',
    )
    p.add_argument(
        '--output',
        type=pathlib.Path,
        default=DEFAULT_OUTPUT,
        help='Output JSON path (default: repo-root PROGRESS.json).',
    )
    p.add_argument(
        '--include-active-code',
        action='store_true',
        help='Opt-in: attach scrubbed saved code ONLY for unfinished steps that have saved code.',
    )
    p.add_argument(
        '--check',
        action='store_true',
        help='Check whether existing output file matches current progress (ignoring generatedAt). Exits 1 if stale.',
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    store = ProgressStore(args.data_dir)
    snapshot = build_progress_snapshot(store, include_active_code=args.include_active_code)
    serialized = json.dumps(snapshot, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    _assert_no_leaks(snapshot, serialized)

    out_path = args.output.resolve()
    if args.check:
        if not out_path.is_file():
            print(f'STALE: {out_path} does not exist.', file=sys.stderr)
            return 1
        try:
            existing = json.loads(out_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f'STALE: failed to read {out_path}: {exc}', file=sys.stderr)
            return 1
        if _strip_volatile(existing) != _strip_volatile(snapshot):
            print(f'STALE: {out_path} differs from current local progress. Re-run scripts/export_progress.py.', file=sys.stderr)
            return 1
        print(f'OK: {out_path} is up to date.')
        return 0

    _write_atomic(out_path, serialized)
    tot_c = snapshot['totals']['curriculum']
    tot_s = snapshot['totals']['speedrun']
    nxt = snapshot['nextStep']
    nxt_str = f"{nxt['video']}:{nxt['step']}" if nxt else 'none'
    print(
        f"Wrote {out_path.name} ({len(serialized):,} bytes): "
        f"curriculum {tot_c['reqPassed']}/{tot_c['reqTotal']} req ({tot_c['optPassed']}/{tot_c['optTotal']} opt), "
        f"speedrun {tot_s['reqPassed']}/{tot_s['reqTotal']} req, "
        f"{len(snapshot['trainingRuns'])} runs, next={nxt_str}."
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
