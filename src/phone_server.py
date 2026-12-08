#!/usr/bin/env python3
"""On-demand, token-gated LAN HTTP server for using Code-Along on iPhone Safari.

Shares the exact same ProgressStore, Python/PyTorch runner, and dist/app.html
as the Antigravity MCP App server. Requires a secret pairing token (stored in an
HttpOnly cookie after opening /pair?token=...) before serving the app or API.
"""
from __future__ import annotations

import argparse
import hmac
import http.cookies
import http.server
import json
import math
import os
import pathlib
import secrets
import shutil
import socket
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

MEMES_DIR = ROOT / 'memes'
APP_HTML_PATH = pathlib.Path(os.environ.get('CODEALONG_APP_HTML', str(ROOT / 'dist/app.html'))).expanduser().resolve()
COOKIE_NAME = 'ca_tok'
MAX_BODY = 2 * 1024 * 1024


def load_or_create_token(data_dir: pathlib.Path, rotate: bool = False) -> str:
    p = data_dir / '.phone_token'
    data_dir.mkdir(parents=True, exist_ok=True)
    if not rotate and p.is_file():
        tok = p.read_text(encoding='utf-8').strip()
        if len(tok) >= 32:
            return tok
    tok = secrets.token_urlsafe(32)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(tok + '\n')
    return tok


def detect_lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('1.1.1.1', 80))
        return s.getsockname()[0]
    except OSError:
        return '127.0.0.1'
    finally:
        s.close()


def make_handler(store: ProgressStore, token: str, app_html: pathlib.Path):
    class CodeAlongHTTPHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def _is_authed(self) -> bool:
            hdr = self.headers.get('X-CA-Token')
            if hdr and hmac.compare_digest(hdr, token):
                return True
            raw_cookie = self.headers.get('Cookie')
            if raw_cookie:
                jar = http.cookies.SimpleCookie()
                jar.load(raw_cookie)
                m = jar.get(COOKIE_NAME)
                if m and hmac.compare_digest(m.value, token):
                    return True
            return False

        def _send_bytes(self, status: int, body: bytes, content_type: str, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: Any) -> None:
            def _clean(obj: Any) -> Any:
                if isinstance(obj, float):
                    return obj if math.isfinite(obj) else None
                if isinstance(obj, (list, tuple)):
                    return [_clean(x) for x in obj]
                if isinstance(obj, dict):
                    return {k: _clean(v) for k, v in obj.items()}
                return obj

            body = json.dumps(_clean(payload), allow_nan=False).encode('utf-8')
            self._send_bytes(status, body, 'application/json; charset=utf-8')

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get('Content-Length') or '0')
            if n <= 0 or n > MAX_BODY:
                raise ValueError('Invalid body size.')
            raw = self.rfile.read(n)
            obj = json.loads(raw.decode('utf-8'))
            if not isinstance(obj, dict):
                raise ValueError('Expected JSON object.')
            return obj

        def _require_auth(self) -> bool:
            if self._is_authed():
                return True
            self.close_connection = True
            self._send_bytes(
                401,
                json.dumps({'error': 'Unauthorized. Open the /pair?token=... URL from your Mac terminal first.'}).encode('utf-8'),
                'application/json; charset=utf-8',
                {'Connection': 'close'},
            )
            return False

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == '/health':
                self._send_json(200, {'ok': True})
                return

            if path == '/pair':
                qs = urllib.parse.parse_qs(parsed.query)
                given = (qs.get('token') or [''])[0]
                if not given or not hmac.compare_digest(given, token):
                    self._send_json(403, {'error': 'Invalid pairing token.'})
                    return
                cookie = f'{COOKIE_NAME}={token}; Path=/; HttpOnly; SameSite=Lax; Max-Age=2592000'
                body = (
                    b'<!doctype html><html><head><meta charset="utf-8">'
                    b'<meta http-equiv="refresh" content="0;url=/">'
                    b'<title>Paired</title></head><body>'
                    b'<p>Paired. <a href="/">Open Code-Along</a></p>'
                    b'<script>location.replace("/");</script></body></html>'
                )
                self._send_bytes(200, body, 'text/html; charset=utf-8', {'Set-Cookie': cookie})
                return

            if not self._require_auth():
                return

            if path in ('/', '/index.html'):
                if not app_html.is_file():
                    self._send_json(500, {'error': f'App HTML missing: {app_html}'})
                    return
                self._send_bytes(200, app_html.read_bytes(), 'text/html; charset=utf-8')
                return

            if path.startswith('/cdn/manim/'):
                name = path[len('/cdn/manim/'):]
                if '/' in name or '\\' in name or name in ('', '.', '..') or not name.endswith('.mp4'):
                    self._send_json(400, {'error': 'Invalid Manim video path.'})
                    return
                manim_dir = (app_html.parent / 'cdn' / 'manim').resolve()
                p = (manim_dir / name).resolve()
                if p.parent != manim_dir or not p.is_file():
                    self._send_json(404, {'error': 'Manim video not found.'})
                    return
                data = p.read_bytes()
                total = len(data)
                rng = self.headers.get('Range')
                if rng and rng.startswith('bytes='):
                    spec = rng[6:].split(',', 1)[0].strip()
                    parts = spec.split('-', 1)
                    try:
                        start = int(parts[0]) if parts[0] else 0
                        end = int(parts[1]) if len(parts) > 1 and parts[1] else total - 1
                    except ValueError:
                        self._send_bytes(416, b'', 'text/plain', {'Content-Range': f'bytes */{total}'})
                        return
                    if start < 0 or end >= total or start > end:
                        self._send_bytes(416, b'', 'text/plain', {'Content-Range': f'bytes */{total}'})
                        return
                    chunk = data[start : end + 1]
                    self._send_bytes(
                        206,
                        chunk,
                        'video/mp4',
                        {
                            'Accept-Ranges': 'bytes',
                            'Content-Range': f'bytes {start}-{end}/{total}',
                            'Cache-Control': 'private, max-age=31536000, immutable',
                        },
                    )
                    return
                self._send_bytes(
                    200,
                    data,
                    'video/mp4',
                    {
                        'Accept-Ranges': 'bytes',
                        'Cache-Control': 'private, max-age=31536000, immutable',
                    },
                )
                return

            if path.startswith('/cdn/'):
                name = path[len('/cdn/'):]
                if '/' in name or '\\' in name or name in ('', '.', '..') or not name.endswith('.js'):
                    self._send_json(400, {'error': 'Invalid CDN asset path.'})
                    return
                cdn_dir = (app_html.parent / 'cdn').resolve()
                p = (cdn_dir / name).resolve()
                if p.parent != cdn_dir or not p.is_file():
                    self._send_json(404, {'error': 'CDN asset not found.'})
                    return
                self._send_bytes(
                    200,
                    p.read_bytes(),
                    'application/javascript; charset=utf-8',
                    {'Cache-Control': 'private, max-age=31536000, immutable'},
                )
                return

            if path.startswith('/memes/'):
                name = path[len('/memes/'):]
                if '/' in name or '\\' in name or name in ('', '.', '..'):
                    self._send_json(400, {'error': 'Invalid meme path.'})
                    return
                p = (MEMES_DIR / name).resolve()
                if p.parent != MEMES_DIR.resolve() or not p.is_file():
                    self._send_json(404, {'error': 'Meme not found.'})
                    return
                mime = 'image/webp' if p.suffix.lower() == '.webp' else 'image/gif'
                self._send_bytes(200, p.read_bytes(), mime, {'Cache-Control': 'private, max-age=86400'})
                return

            if path == '/api/db':
                qs = urllib.parse.parse_qs(parsed.query)
                key = (qs.get('key') or [''])[0]
                try:
                    doc = store.get(key)
                    self._send_json(200, {'exists': doc is not None, 'data': doc})
                except ValueError as e:
                    self._send_json(400, {'error': str(e)})
                return

            if path == '/api/status':
                all_docs = store.list_all()
                videos = {}
                for n in range(1, 10):
                    suf = '' if n == 1 else f'-{n:02d}'
                    c = all_docs.get(f'codealong/code{suf}') or {}
                    g = all_docs.get(f'codealong/grade{suf}')
                    videos[str(n)] = {
                        'grade': {'passed': g.get('passed'), 'total': g.get('total')} if isinstance(g, dict) else None,
                        'hasCode': bool((c.get('code') or {}) or (c.get('local') or {})),
                    }
                self._send_json(200, {'videos': videos})
                return

            if path == '/api/colab/usage':
                qs = urllib.parse.parse_qs(parsed.query)
                refresh = (qs.get('refresh') or ['0'])[0] in ('1', 'true', 'yes')
                self._send_json(200, runner.get_colab_usage(refresh=refresh))
                return

            if path == '/api/mc/snapshot':
                qs = urllib.parse.parse_qs(parsed.query)
                probe_cdn = (qs.get('probe_cdn') or ['0'])[0] in ('1', 'true', 'yes')
                refresh_colab = (qs.get('refresh_colab') or ['0'])[0] in ('1', 'true', 'yes')
                self._send_json(
                    200,
                    mission_control.get_snapshot(
                        store,
                        runner_mod=runner,
                        include_cdn_probe=probe_cdn,
                        refresh_colab=refresh_colab,
                    ),
                )
                return

            if path == '/api/mc/qa_image':
                qs = urllib.parse.parse_qs(parsed.query)
                name = (qs.get('name') or [''])[0]
                try:
                    self._send_json(200, mission_control.get_qa_image(name))
                except (ValueError, FileNotFoundError) as e:
                    self._send_json(404, {'error': str(e)})
                return

            self._send_json(404, {'error': 'Not found.'})

        def do_POST(self) -> None:
            if not self._require_auth():
                return
            path = urllib.parse.urlparse(self.path).path
            try:
                body = self._read_json()
            except Exception as e:
                self._send_json(400, {'error': str(e)})
                return

            try:
                if path == '/api/db/update':
                    store.update(body['key'], body['patch'])
                    self._send_json(200, {'ok': True})
                    return
                if path == '/api/db/set':
                    store.set(body['key'], body['value'])
                    self._send_json(200, {'ok': True})
                    return
                if path == '/api/run':
                    res = runner.run_step(body['video'], body['step'], body['code'])
                    self._send_json(200, res)
                    return
                if path == '/api/train/start':
                    res = runner.start_train_job(
                        body['video'],
                        body['step'],
                        body['code'],
                        backend=body.get('backend', 'local'),
                        gpu=body.get('gpu', 'T4'),
                        max_secs=body.get('max_secs'),
                        fresh_run=bool(body.get('fresh_run', False)),
                    )
                    self._send_json(200, res)
                    return
                if path == '/api/train/poll':
                    res = runner.poll_train_job(body['job_id'])
                    self._send_json(200, res)
                    return
                if path == '/api/train/extend':
                    res = runner.extend_train_job(body['job_id'], add_secs=int(body.get('add_secs', 900)))
                    self._send_json(200, res)
                    return
                if path == '/api/train/finish':
                    res = runner.finish_train_job(body['job_id'])
                    self._send_json(200, res)
                    return
                if path == '/api/train/cancel':
                    res = runner.cancel_train_job(body['job_id'])
                    self._send_json(200, res)
                    return
                if path == '/api/mc/check':
                    res = mission_control.run_check(body['target'])
                    self._send_json(200, res)
                    return
                if path == '/api/mc/relay_send':
                    res = mission_control.relay_send(body['message'], to=body.get('to'))
                    self._send_json(200, res)
                    return
                if path == '/api/mc/decision':
                    res = mission_control.save_decision(store, body['id'], body['choice'], body.get('note', ''))
                    self._send_json(200, res)
                    return
                if path == '/api/mc/kill_colab':
                    res = mission_control.kill_colab_vms(runner)
                    self._send_json(200, res)
                    return
            except Exception as e:
                self._send_json(400, {'error': str(e)})
                return

            self._send_json(404, {'error': 'Not found.'})

        def log_message(self, fmt: str, *args: Any) -> None:
            # Avoid logging secret query tokens
            msg = fmt % args
            if 'token=' in msg:
                msg = msg.split('token=')[0] + 'token=[REDACTED]'
            sys.stderr.write(f'[phone] {self.address_string()} {msg}\n')

    return CodeAlongHTTPHandler


def main() -> int:
    ap = argparse.ArgumentParser(description='Start token-gated LAN HTTP server for iPhone Code-Along.')
    ap.add_argument('--host', default='0.0.0.0', help='Bind address (default 0.0.0.0)')
    ap.add_argument('--port', type=int, default=8796, help='Port (default 8796)')
    ap.add_argument('--rotate-token', action='store_true', help='Generate a fresh pairing token')
    args = ap.parse_args()

    store = ProgressStore()
    token = load_or_create_token(store.root, rotate=args.rotate_token)
    lan_ip = detect_lan_ip()
    pair_url = f'http://{lan_ip}:{args.port}/pair?token={token}'

    print('\nKarpathy Code-Along iPhone LAN server (token-gated)', flush=True)
    print(f'Data dir : {store.root}', flush=True)
    print(f'Pair URL : {pair_url}', flush=True)
    print('Open the Pair URL once on your iPhone Safari to store the HttpOnly cookie, then bookmark http://%s:%d/.' % (lan_ip, args.port), flush=True)
    if shutil.which('qrencode'):
        subprocess.run(['qrencode', '-t', 'ANSIUTF8', pair_url], check=False)
    print('Press Ctrl+C to stop.\n', flush=True)

    srv = http.server.ThreadingHTTPServer((args.host, args.port), make_handler(store, token, APP_HTML_PATH))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('\nStopped phone server.', flush=True)
    finally:
        srv.server_close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
