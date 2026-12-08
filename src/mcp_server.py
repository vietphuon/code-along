#!/usr/bin/env python3
"""Antigravity MCP App server (stdio, pure Python stdlib) for Karpathy Code-Along.

Exposes:
- Model + app tools:
  - open_code_along(video?, step?): opens Code-Along in Antigravity aux_pane or global sidebar
  - get_progress(video?, step?): lets the agent read saved code, check results, and grade
- App-only tools (hidden from the model so prompts cannot run arbitrary Python):
  - db_get(key)
  - db_update(key, patch)
  - db_set(key, value)
  - run_step(video, step, code)
  - get_meme(name)
  - open_obsidian(path)
- UI resource:
  - ui://code-along/app.html (text/html;profile=mcp-app, 100% offline, zero external CSP)
"""
from __future__ import annotations

import base64
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import urllib.parse
from typing import Any

SRC_DIR = pathlib.Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import mission_control  # noqa: E402
import runner  # noqa: E402
from store import ProgressStore  # noqa: E402

APP_URI = 'ui://code-along/app.html'
MEMES_DIR = ROOT / 'memes'
CDN_CONFIG_PATH = ROOT / 'cdn.json'
APP_HTML_PATH = pathlib.Path(os.environ.get('CODEALONG_APP_HTML', str(ROOT / 'dist/app.html'))).expanduser().resolve()
STORE = ProgressStore()


def _cdn_dir() -> pathlib.Path:
    return APP_HTML_PATH.parent / 'cdn'


def _resolve_asset_config() -> tuple[str, bool]:
    local_assets = os.environ.get('CODEALONG_LOCAL_ASSETS', '').strip().lower() in ('1', 'true', 'yes')
    env_url = os.environ.get('CODEALONG_CDN_URL', '').strip()
    if env_url:
        return env_url.rstrip('/'), local_assets
    for cfg_path in (CDN_CONFIG_PATH, _cdn_dir() / 'manifest.json'):
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
                origin = str(cfg.get('cdnOrigin') or '').strip().rstrip('/')
                if origin:
                    return origin, local_assets
            except ValueError:
                pass
    return '', local_assets


def _resource_ui_meta() -> dict[str, Any]:
    cdn_origin, local_assets = _resolve_asset_config()
    meta: dict[str, Any] = {'prefersBorder': False}
    if cdn_origin and not local_assets:
        meta['csp'] = {'resourceDomains': [cdn_origin]}
    return meta

APP_ONLY_META = {'ui': {'visibility': ['app']}}
OPEN_META = {
    'ui': {'resourceUri': APP_URI},
    'com.google.antigravity/ui': {
        'entrypoints': [
            {'type': 'aux_pane', 'title': 'Code-Along'},
            {'type': 'global', 'title': 'Code-Along'},
        ]
    },
}
MC_OPEN_META = {
    'ui': {'resourceUri': APP_URI},
    'com.google.antigravity/ui': {
        'entrypoints': [
            {'type': 'aux_pane', 'title': 'Road to GPT-2 Speedrun'},
            {'type': 'global', 'title': 'Road to GPT-2 Speedrun'},
        ]
    },
}

TOOLS: list[dict[str, Any]] = [
    {
        'name': 'open_code_along',
        'title': 'Code-Along',
        'description': 'Open the Karpathy Zero to Hero Code-Along interactive app in the side pane or sidebar, optionally jumping to a specific video (1-9) and step id.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'video': {'type': 'integer', 'minimum': 1, 'maximum': 9, 'description': 'Optional video number (1-9)'},
                'step': {'type': 'string', 'description': 'Optional step id (e.g. a1, b5)'},
            },
        },
        '_meta': OPEN_META,
    },
    {
        'name': 'open_mission_control',
        'title': 'Road to GPT-2 Speedrun',
        'description': 'Open the Road to GPT-2 Speedrun Mission Control dashboard inside Code-Along (side pane or sidebar), optionally selecting a sub-tab (overview, gpt-lab, compute, speedrun, manim, ops).',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'tab': {
                    'type': 'string',
                    'enum': ['overview', 'gpt-lab', 'compute', 'speedrun', 'manim', 'ops'],
                    'description': 'Optional Mission Control sub-tab.',
                },
            },
        },
        '_meta': MC_OPEN_META,
    },
    {
        'name': 'get_progress',
        'title': 'Read Code-Along progress',
        'description': 'Read saved user code, latest check results, and submitted grade for a Code-Along video (1-9) or specific step.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'video': {'type': 'integer', 'minimum': 1, 'maximum': 9, 'description': 'Video number (1-9). Omit to get an overview across all videos.'},
                'step': {'type': 'string', 'description': 'Optional step id within the video (e.g. b5).'},
            },
        },
        'annotations': {'readOnlyHint': True},
    },
    {
        'name': 'db_get',
        'description': 'Read one local progress document.',
        'inputSchema': {
            'type': 'object',
            'properties': {'key': {'type': 'string'}},
            'required': ['key'],
        },
        'annotations': {'readOnlyHint': True},
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'db_status',
        'description': 'Read compact status metadata for all 9 videos in one call.',
        'inputSchema': {'type': 'object', 'properties': {}},
        'annotations': {'readOnlyHint': True},
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'db_update',
        'description': 'Atomically deep-merge a partial update into one local progress document.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'key': {'type': 'string'},
                'patch': {'type': 'object'},
            },
            'required': ['key', 'patch'],
        },
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'db_set',
        'description': 'Atomically replace one local progress document.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'key': {'type': 'string'},
                'value': {'type': 'object'},
            },
            'required': ['key', 'value'],
        },
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'run_step',
        'description': 'Run one Code-Along step locally on Python/PyTorch and return check results.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'video': {'type': 'string'},
                'step': {'type': 'string'},
                'code': {'type': 'string'},
            },
            'required': ['video', 'step', 'code'],
        },
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'start_train_job',
        'description': 'Start a live streaming PyTorch training job (Local M1 or ephemeral Colab GPU) for one train bridge step.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'video': {'type': 'string'},
                'step': {'type': 'string'},
                'code': {'type': 'string'},
                'backend': {'type': 'string', 'enum': ['local', 'colab']},
                'gpu': {'type': 'string', 'enum': ['T4', 'L4', 'A100']},
                'max_secs': {'type': 'integer', 'minimum': 300, 'maximum': 7200},
                'fresh_run': {'type': 'boolean'},
            },
            'required': ['video', 'step', 'code'],
        },
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'colab_usage',
        'description': 'Return remaining Google Colab compute units and active VM assignments.',
        'inputSchema': {
            'type': 'object',
            'properties': {'refresh': {'type': 'boolean'}},
        },
        'annotations': {'readOnlyHint': True},
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'poll_train_job',
        'description': 'Poll a running or finished local training job for streaming loss ticks, samples, and checks.',
        'inputSchema': {
            'type': 'object',
            'properties': {'job_id': {'type': 'string'}},
            'required': ['job_id'],
        },
        'annotations': {'readOnlyHint': True},
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'extend_train_job',
        'description': 'Extend the live safety cap of an active training job and update its soft-stop deadline.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'job_id': {'type': 'string'},
                'add_secs': {'type': 'integer', 'minimum': 60, 'maximum': 3600},
            },
            'required': ['job_id'],
        },
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'finish_train_job',
        'description': 'Gracefully stop an active training loop at the next boundary, save checkpoint, generate sample, and grade what trained so far.',
        'inputSchema': {
            'type': 'object',
            'properties': {'job_id': {'type': 'string'}},
            'required': ['job_id'],
        },
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'cancel_train_job',
        'description': 'Cancel an active local training job and release the PyTorch lock.',
        'inputSchema': {
            'type': 'object',
            'properties': {'job_id': {'type': 'string'}},
            'required': ['job_id'],
        },
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'get_meme',
        'description': 'Load one local meme image as base64.',
        'inputSchema': {
            'type': 'object',
            'properties': {'name': {'type': 'string'}},
            'required': ['name'],
        },
        'annotations': {'readOnlyHint': True},
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'get_manim_video',
        'description': 'Load one local Manim MP4 animation as base64 when CDN is unavailable.',
        'inputSchema': {
            'type': 'object',
            'properties': {'name': {'type': 'string'}},
            'required': ['name'],
        },
        'annotations': {'readOnlyHint': True},
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'get_chapter_bundle',
        'description': 'Load one compiled per-chapter JS bundle locally (offline or local-dev fallback).',
        'inputSchema': {
            'type': 'object',
            'properties': {'video': {'type': 'integer', 'minimum': 1, 'maximum': 9}},
            'required': ['video'],
        },
        'annotations': {'readOnlyHint': True},
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'open_obsidian',
        'description': 'Open a read-only ml-wiki note (build-along/, study/, or wiki/) in Obsidian in the background.',
        'inputSchema': {
            'type': 'object',
            'properties': {'path': {'type': 'string'}},
            'required': ['path'],
        },
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'mc_snapshot',
        'description': 'Read live Road to GPT-2 Speedrun Mission Control telemetry (progress, V7 runs, Compute & CU analytics, Manim QA, sibling sessions, ml-wiki, modded-nanogpt, ops).',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'probe_cdn': {'type': 'boolean'},
                'refresh_colab': {'type': 'boolean'},
            },
        },
        'annotations': {'readOnlyHint': True},
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'mc_run_check',
        'description': 'Run one allowlisted read-only verification check (code_along_tests, ml_wiki_links, or cdn_probe).',
        'inputSchema': {
            'type': 'object',
            'properties': {'target': {'type': 'string', 'enum': ['code_along_tests', 'ml_wiki_links', 'cdn_probe']}},
            'required': ['target'],
        },
        'annotations': {'readOnlyHint': True},
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'mc_get_qa_image',
        'description': 'Load one Manim QA keyframe PNG from /tmp/qa_v4 as base64.',
        'inputSchema': {
            'type': 'object',
            'properties': {'name': {'type': 'string'}},
            'required': ['name'],
        },
        'annotations': {'readOnlyHint': True},
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'mc_relay_send',
        'description': 'Send a concise handoff message via fstack Cross-Session Relay to sibling Antigravity tabs.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'message': {'type': 'string'},
                'to': {'type': 'string'},
            },
            'required': ['message'],
        },
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'mc_save_decision',
        'description': 'Persist a Mission Control decision/pick in local data/mission_control.json.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'id': {'type': 'string'},
                'choice': {'type': 'string'},
                'note': {'type': 'string'},
            },
            'required': ['id', 'choice'],
        },
        '_meta': APP_ONLY_META,
    },
    {
        'name': 'mc_kill_colab_vms',
        'description': 'Emergency sweep: directly unassign all active Google Colab VMs (including orphans without sessions.json) and refresh live CU balance.',
        'inputSchema': {'type': 'object', 'properties': {}},
        '_meta': APP_ONLY_META,
    },
]


def _doc_keys(video: int) -> dict[str, str]:
    suffix = '' if video == 1 else f'-{video:02d}'
    return {
        'code': f'codealong/code{suffix}',
        'grade': f'codealong/grade{suffix}',
        'results': f'codealong/results{suffix}',
        'runs': f'codealong/runs{suffix}',
    }


def _handle_get_progress(args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    video = args.get('video')
    step = args.get('step')
    if video is None:
        all_docs = STORE.list_all()
        summary = {}
        for n in range(1, 10):
            dk = _doc_keys(n)
            c = all_docs.get(dk['code']) or {}
            g = all_docs.get(dk['grade']) or {}
            r = all_docs.get(dk['results']) or {}
            summary[f'v{n:02d}'] = {
                'savedSteps': len((c.get('code') or {})),
                'resultsSteps': len((r.get('steps') or {})),
                'grade': {'passed': g.get('passed'), 'total': g.get('total'), 'at': g.get('at')} if g else None,
                'updatedAt': c.get('at'),
            }
        return json.dumps(summary, indent=2), {'videos': summary}

    n = int(video)
    if not (1 <= n <= 9):
        raise ValueError('video must be between 1 and 9.')
    dk = _doc_keys(n)
    c = STORE.get(dk['code']) or {}
    g = STORE.get(dk['grade']) or {}
    r = STORE.get(dk['results']) or {}
    if step:
        payload = {
            'video': n,
            'step': step,
            'code': (c.get('code') or {}).get(step),
            'local': (c.get('local') or {}).get(step),
            'hint': (c.get('hint') or {}).get(step, 0),
            'result': (r.get('steps') or {}).get(step),
            'gradeStep': (g.get('steps') or {}).get(step),
        }
        return json.dumps(payload, indent=2), payload

    payload = {'video': n, 'code': c, 'results': r, 'grade': g}
    return json.dumps(payload, indent=2), payload


def _handle_get_meme(name: str) -> dict[str, Any]:
    if not isinstance(name, str) or '/' in name or '\\' in name or name in ('', '.', '..'):
        raise ValueError(f'Invalid meme name: {name!r}')
    p = (MEMES_DIR / name).resolve()
    if p.parent != MEMES_DIR.resolve() or not p.is_file():
        raise ValueError(f'Meme not found: {name!r}')
    mime = 'image/webp' if p.suffix.lower() == '.webp' else 'image/gif'
    return {'name': name, 'mime': mime, 'b64': base64.b64encode(p.read_bytes()).decode('ascii')}


def _handle_get_manim_video(name: str) -> dict[str, Any]:
    if not isinstance(name, str) or '/' in name or '\\' in name or name in ('', '.', '..') or not name.endswith('.mp4'):
        raise ValueError(f'Invalid Manim video name: {name!r}')
    manim_dir = (_cdn_dir() / 'manim').resolve()
    p = (manim_dir / name).resolve()
    if p.parent != manim_dir or not p.is_file():
        raise ValueError(f'Manim video not found: {name!r}')
    return {'name': name, 'mime': 'video/mp4', 'b64': base64.b64encode(p.read_bytes()).decode('ascii')}


def _handle_get_chapter_bundle(video: int) -> dict[str, Any]:
    n = int(video)
    if not (1 <= n <= 9):
        raise ValueError('video must be between 1 and 9.')
    cdn_dir = _cdn_dir().resolve()
    manifest_path = cdn_dir / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Chapter manifest not built yet: {manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    entry = next((c for c in manifest.get('chapters', []) if int(c.get('n', 0)) == n), None)
    if not entry or not isinstance(entry.get('bundle'), str):
        raise ValueError(f'Chapter bundle not found for video {n}.')
    fname = entry['bundle']
    if '/' in fname or '\\' in fname or fname in ('', '.', '..'):
        raise ValueError(f'Invalid bundle filename: {fname!r}')
    p = (cdn_dir / fname).resolve()
    if p.parent != cdn_dir or not p.is_file():
        raise FileNotFoundError(f'Chapter bundle missing: {p}')
    return {'video': n, 'bundle': fname, 'code': p.read_text(encoding='utf-8')}


def _handle_open_obsidian(rel_path: str) -> dict[str, Any]:
    allowed = ('build-along/', 'study/', 'wiki/')
    if not isinstance(rel_path, str) or not rel_path.startswith(allowed) or '..' in rel_path.split('/'):
        raise ValueError(f'Invalid ml-wiki path: {rel_path!r}')
    uri = 'obsidian://open?vault=ml-wiki&file=' + urllib.parse.quote(rel_path, safe='/')
    subprocess.Popen(['open', '-g', uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {'ok': True, 'uri': uri}


def dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == 'open_code_along':
        out: dict[str, Any] = {'view': 'exercise'}
        if args.get('video') is not None:
            out['video'] = int(args['video'])
        if args.get('step'):
            out['step'] = str(args['step'])
        msg = 'Opened Karpathy Code-Along'
        if out.get('video'):
            msg += f" at Video {out['video']}" + (f" step {out['step']}" if out.get('step') else '')
        return {'content': [{'type': 'text', 'text': msg + '.'}], 'structuredContent': out}

    if name == 'open_mission_control':
        tab = str(args.get('tab') or 'overview')
        if tab not in ('overview', 'gpt-lab', 'compute', 'speedrun', 'manim', 'ops'):
            tab = 'overview'
        out = {'view': 'mission_control', 'tab': tab}
        return {
            'content': [{'type': 'text', 'text': f'Opened Road to GPT-2 Speedrun — Mission Control ({tab}).'}],
            'structuredContent': out,
        }

    if name == 'get_progress':
        txt, data = _handle_get_progress(args)
        return {'content': [{'type': 'text', 'text': txt}], 'structuredContent': data}

    if name == 'db_get':
        doc = STORE.get(args['key'])
        data = {'exists': doc is not None, 'data': doc}
        return {'content': [{'type': 'text', 'text': json.dumps(data)}], 'structuredContent': data}

    if name == 'db_status':
        all_docs = STORE.list_all()
        videos = {}
        for n in range(1, 10):
            dk = _doc_keys(n)
            c = all_docs.get(dk['code']) or {}
            g = all_docs.get(dk['grade'])
            videos[str(n)] = {
                'grade': {'passed': g.get('passed'), 'total': g.get('total')} if isinstance(g, dict) else None,
                'hasCode': bool((c.get('code') or {}) or (c.get('local') or {})),
            }
        data = {'videos': videos}
        return {'content': [{'type': 'text', 'text': json.dumps(data)}], 'structuredContent': data}

    if name == 'db_update':
        STORE.update(args['key'], args['patch'])
        data = {'ok': True}
        return {'content': [{'type': 'text', 'text': json.dumps(data)}], 'structuredContent': data}

    if name == 'db_set':
        STORE.set(args['key'], args['value'])
        data = {'ok': True}
        return {'content': [{'type': 'text', 'text': json.dumps(data)}], 'structuredContent': data}

    if name == 'run_step':
        res = _sanitize_json(runner.run_step(args['video'], args['step'], args['code']))
        return {'content': [{'type': 'text', 'text': _json_dumps(res)}], 'structuredContent': res}

    if name == 'start_train_job':
        res = _sanitize_json(
            runner.start_train_job(
                args['video'],
                args['step'],
                args['code'],
                backend=args.get('backend', 'local'),
                gpu=args.get('gpu', 'T4'),
                max_secs=args.get('max_secs'),
                fresh_run=bool(args.get('fresh_run', False)),
            )
        )
        return {'content': [{'type': 'text', 'text': _json_dumps(res)}], 'structuredContent': res}

    if name == 'colab_usage':
        res = _sanitize_json(runner.get_colab_usage(refresh=bool(args.get('refresh', False))))
        return {'content': [{'type': 'text', 'text': _json_dumps(res)}], 'structuredContent': res}

    if name == 'poll_train_job':
        res = _sanitize_json(runner.poll_train_job(args['job_id']))
        return {'content': [{'type': 'text', 'text': _json_dumps(res)}], 'structuredContent': res}

    if name == 'extend_train_job':
        res = _sanitize_json(runner.extend_train_job(args['job_id'], add_secs=int(args.get('add_secs', 900))))
        return {'content': [{'type': 'text', 'text': _json_dumps(res)}], 'structuredContent': res}

    if name == 'finish_train_job':
        res = _sanitize_json(runner.finish_train_job(args['job_id']))
        return {'content': [{'type': 'text', 'text': _json_dumps(res)}], 'structuredContent': res}

    if name == 'cancel_train_job':
        res = _sanitize_json(runner.cancel_train_job(args['job_id']))
        return {'content': [{'type': 'text', 'text': _json_dumps(res)}], 'structuredContent': res}

    if name == 'get_meme':
        data = _handle_get_meme(args['name'])
        return {'content': [{'type': 'text', 'text': json.dumps({'name': data['name'], 'mime': data['mime']})}], 'structuredContent': data}

    if name == 'get_manim_video':
        data = _handle_get_manim_video(args['name'])
        return {'content': [{'type': 'text', 'text': json.dumps({'name': data['name'], 'mime': data['mime']})}], 'structuredContent': data}

    if name == 'get_chapter_bundle':
        data = _handle_get_chapter_bundle(args['video'])
        return {'content': [{'type': 'text', 'text': json.dumps({'video': data['video'], 'bundle': data['bundle']})}], 'structuredContent': data}

    if name == 'open_obsidian':
        data = _handle_open_obsidian(args['path'])
        return {'content': [{'type': 'text', 'text': json.dumps(data)}], 'structuredContent': data}

    if name == 'mc_snapshot':
        data = _sanitize_json(
            mission_control.get_snapshot(
                STORE,
                runner_mod=runner,
                include_cdn_probe=bool(args.get('probe_cdn', False)),
                refresh_colab=bool(args.get('refresh_colab', False)),
            )
        )
        return {'content': [{'type': 'text', 'text': _json_dumps({'ts': data.get('ts'), 'totals': data.get('totals')})}], 'structuredContent': data}

    if name == 'mc_run_check':
        data = _sanitize_json(mission_control.run_check(args['target']))
        return {'content': [{'type': 'text', 'text': _json_dumps(data)}], 'structuredContent': data}

    if name == 'mc_get_qa_image':
        data = mission_control.get_qa_image(args['name'])
        return {'content': [{'type': 'text', 'text': json.dumps({'name': data['name'], 'mime': data['mime']})}], 'structuredContent': data}

    if name == 'mc_relay_send':
        data = mission_control.relay_send(args['message'], to=args.get('to'))
        return {'content': [{'type': 'text', 'text': json.dumps(data)}], 'structuredContent': data}

    if name == 'mc_save_decision':
        data = mission_control.save_decision(STORE, args['id'], args['choice'], args.get('note', ''))
        return {'content': [{'type': 'text', 'text': json.dumps(data)}], 'structuredContent': data}

    if name == 'mc_kill_colab_vms':
        data = _sanitize_json(mission_control.kill_colab_vms(runner))
        return {'content': [{'type': 'text', 'text': _json_dumps(data)}], 'structuredContent': data}

    raise KeyError(f'Unknown tool: {name}')


def _sanitize_json(obj: Any) -> Any:
    """Replace non-finite floats (NaN/Inf/-Inf) with None for strict RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, list):
        return [_sanitize_json(x) for x in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    return obj


def _json_dumps(obj: Any, **kwargs: Any) -> str:
    return json.dumps(_sanitize_json(obj), allow_nan=False, **kwargs)


def reply(id_: Any, result: Any = None, error: dict[str, Any] | None = None) -> None:
    msg: dict[str, Any] = {'jsonrpc': '2.0', 'id': id_}
    if error is not None:
        msg['error'] = error
    else:
        msg['result'] = result
    sys.stdout.write(_json_dumps(msg) + '\n')
    sys.stdout.flush()


def handle_request(req: dict[str, Any]) -> tuple[Any, dict[str, Any] | None]:
    method = req.get('method')
    params = req.get('params') or {}

    if method == 'initialize':
        return {
            'protocolVersion': params.get('protocolVersion', '2025-06-18'),
            'capabilities': {'tools': {}, 'resources': {}},
            'serverInfo': {'name': 'code-along', 'version': '1.0.0'},
        }, None

    if method == 'ping':
        return {}, None

    if method == 'tools/list':
        return {'tools': TOOLS}, None

    if method == 'tools/call':
        name = params.get('name', '')
        args = params.get('arguments') or {}
        try:
            return dispatch_tool(name, args), None
        except KeyError as e:
            return None, {'code': -32602, 'message': str(e)}
        except Exception as e:
            return {'content': [{'type': 'text', 'text': str(e)}], 'isError': True}, None

    if method == 'resources/list':
        return {
            'resources': [
                {
                    'uri': APP_URI,
                    'name': 'Karpathy Code-Along',
                    'description': 'Zero to Hero Code-Along interactive app (186 steps, 121 SVG panels, local Python/PyTorch runner).',
                    'mimeType': 'text/html;profile=mcp-app',
                    '_meta': {'ui': _resource_ui_meta()},
                }
            ]
        }, None

    if method == 'resources/read':
        uri = params.get('uri')
        if uri != APP_URI:
            return None, {'code': -32002, 'message': f'Unknown resource URI: {uri}'}
        if not APP_HTML_PATH.is_file():
            return None, {'code': -32603, 'message': f'App HTML not built yet: {APP_HTML_PATH}'}
        html = APP_HTML_PATH.read_text(encoding='utf-8')
        cdn_origin, local_assets = _resolve_asset_config()
        cfg_json = json.dumps({'cdnOrigin': cdn_origin, 'localAssets': local_assets}, separators=(',', ':')).replace('</', '<\\/')
        html = re.sub(
            r'<script id="ca-asset-config">.*?</script>',
            lambda _: f'<script id="ca-asset-config">window.__CA_ASSET_CONFIG__={cfg_json};</script>',
            html,
            count=1,
            flags=re.S,
        )
        return {
            'contents': [
                {
                    'uri': APP_URI,
                    'mimeType': 'text/html;profile=mcp-app',
                    'text': html,
                    '_meta': {'ui': _resource_ui_meta()},
                }
            ]
        }, None

    return None, {'code': -32601, 'message': f'Method not found: {method}'}


def serve() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        id_ = req.get('id')
        if id_ is None:
            continue  # JSON-RPC notification
        res, err = handle_request(req)
        reply(id_, result=res, error=err)


if __name__ == '__main__':
    serve()
