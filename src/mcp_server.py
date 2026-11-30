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
import os
import pathlib
import subprocess
import sys
import urllib.parse
from typing import Any

SRC_DIR = pathlib.Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import runner  # noqa: E402
from store import ProgressStore  # noqa: E402

APP_URI = 'ui://code-along/app.html'
MEMES_DIR = ROOT / 'memes'
APP_HTML_PATH = pathlib.Path(os.environ.get('CODEALONG_APP_HTML', str(ROOT / 'dist/app.html'))).expanduser().resolve()
STORE = ProgressStore()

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
        'name': 'open_obsidian',
        'description': 'Open a read-only ml-wiki build-along file in Obsidian in the background (fallback for global view).',
        'inputSchema': {
            'type': 'object',
            'properties': {'path': {'type': 'string'}},
            'required': ['path'],
        },
        '_meta': APP_ONLY_META,
    },
]


def _doc_keys(video: int) -> dict[str, str]:
    suffix = '' if video == 1 else f'-{video:02d}'
    return {
        'code': f'codealong/code{suffix}',
        'grade': f'codealong/grade{suffix}',
        'results': f'codealong/results{suffix}',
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


def _handle_open_obsidian(rel_path: str) -> dict[str, Any]:
    if not isinstance(rel_path, str) or not rel_path.startswith('build-along/') or '..' in rel_path.split('/'):
        raise ValueError(f'Invalid build-along path: {rel_path!r}')
    uri = 'obsidian://open?vault=ml-wiki&file=' + urllib.parse.quote(rel_path, safe='/')
    subprocess.Popen(['open', '-g', uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {'ok': True, 'uri': uri}


def dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == 'open_code_along':
        out: dict[str, Any] = {}
        if args.get('video') is not None:
            out['video'] = int(args['video'])
        if args.get('step'):
            out['step'] = str(args['step'])
        msg = 'Opened Karpathy Code-Along'
        if out.get('video'):
            msg += f" at Video {out['video']}" + (f" step {out['step']}" if out.get('step') else '')
        return {'content': [{'type': 'text', 'text': msg + '.'}], 'structuredContent': out}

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
        res = runner.run_step(args['video'], args['step'], args['code'])
        return {'content': [{'type': 'text', 'text': json.dumps(res)}], 'structuredContent': res}

    if name == 'get_meme':
        data = _handle_get_meme(args['name'])
        return {'content': [{'type': 'text', 'text': json.dumps({'name': data['name'], 'mime': data['mime']})}], 'structuredContent': data}

    if name == 'open_obsidian':
        data = _handle_open_obsidian(args['path'])
        return {'content': [{'type': 'text', 'text': json.dumps(data)}], 'structuredContent': data}

    raise KeyError(f'Unknown tool: {name}')


def reply(id_: Any, result: Any = None, error: dict[str, Any] | None = None) -> None:
    msg: dict[str, Any] = {'jsonrpc': '2.0', 'id': id_}
    if error is not None:
        msg['error'] = error
    else:
        msg['result'] = result
    sys.stdout.write(json.dumps(msg) + '\n')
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
                    'description': 'Zero to Hero Code-Along interactive app (175 steps, 121 SVG panels, local Python/PyTorch runner).',
                    'mimeType': 'text/html;profile=mcp-app',
                    '_meta': {'ui': {'prefersBorder': False}},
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
        return {
            'contents': [
                {
                    'uri': APP_URI,
                    'mimeType': 'text/html;profile=mcp-app',
                    'text': html,
                    '_meta': {'ui': {'prefersBorder': False}},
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
