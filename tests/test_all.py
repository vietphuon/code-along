#!/usr/bin/env python3
"""End-to-end pass/fail verification suite for ~/code/code-along/."""
from __future__ import annotations

import base64
import http.client
import http.server
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

import phone_server  # noqa: E402
import runner  # noqa: E402
from store import ProgressStore  # noqa: E402


class TestProgressStore(unittest.TestCase):
    def test_atomic_deep_merge_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st = ProgressStore(tmp)
            self.assertIsNone(st.get('codealong/code-06'))

            st.update('codealong/code-06', {'code': {'a1': 'x = 1'}, 'at': '2026-11-30T00:00:00Z'})
            st.update('codealong/code-06', {'code': {'b1': 'y = 2'}, 'hint': {'b1': 1}, 'at': '2026-11-30T00:01:00Z'})
            doc = st.get('codealong/code-06')
            assert doc is not None
            self.assertEqual(doc['code'], {'a1': 'x = 1', 'b1': 'y = 2'})
            self.assertEqual(doc['hint'], {'b1': 1})

            st.set('codealong/grade-06', {'passed': 16, 'total': 16, 'steps': {}})
            self.assertEqual(st.get('codealong/grade-06')['passed'], 16)

            for bad in ('../etc/passwd', 'codealong/code-10', 'codealong/code-01', 'other/key'):
                with self.assertRaises(ValueError):
                    st.get(bad)


class TestRunner(unittest.TestCase):
    def test_plain_python_and_spoof_guard(self) -> None:
        v1 = runner.get_video('v01')
        s_a1 = next(x for x in v1.steps if x['id'] == 'a1')

        r_ok = runner.run_step('v01', 'a1', s_a1['ref'])
        self.assertEqual(r_ok['error'], '')
        self.assertGreater(r_ok['total'], 0)
        self.assertEqual(r_ok['pass'], r_ok['total'])

        r_blank = runner.run_step('v01', 'a1', s_a1['box'])
        self.assertTrue(r_blank['error'] or r_blank['pass'] == 0)

        # Fast syntax error check
        r_syn = runner.run_step('v01', 'a1', 'def broken(:\n  pass')
        self.assertIn('SyntaxError', r_syn['error'])
        self.assertLess(r_syn['secs'], 0.5)

        # Spoofed @@STEP@@ print must not override real check failures
        spoof = s_a1['box'] + '\nprint(\'@@STEP@@[["spoofed", true, ""]]\')\n'
        r_spoof = runner.run_step('v01', 'a1', spoof)
        self.assertNotEqual(r_spoof['checks'], [['spoofed', True, '']])
        self.assertTrue(r_spoof['error'] or r_spoof['pass'] < r_spoof['total'])

    def test_pytorch_step_and_fast_syntax(self) -> None:
        v6 = runner.get_video('v06')
        s_a1 = next(x for x in v6.steps if x['id'] == 'a1')

        t0 = time.time()
        r_syn = runner.run_step('v06', 'a1', 'lossm = [')
        self.assertIn('SyntaxError', r_syn['error'])
        self.assertLess(time.time() - t0, 0.5)

        r_ok = runner.run_step('v06', 'a1', s_a1['ref'])
        self.assertEqual(r_ok['error'], '')
        self.assertGreater(r_ok['total'], 0)
        self.assertEqual(r_ok['pass'], r_ok['total'])


class TestMcpServer(unittest.TestCase):
    def test_mcp_stdio_protocol_and_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, CODEALONG_DATA_DIR=tmp, CODEALONG_APP_HTML=str(ROOT / 'dist/app.html'))
            proc = subprocess.Popen(
                [sys.executable, str(ROOT / 'src/mcp_server.py')],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            assert proc.stdin and proc.stdout

            def rpc(id_: int, method: str, params: dict | None = None) -> dict:
                req = {'jsonrpc': '2.0', 'id': id_, 'method': method}
                if params is not None:
                    req['params'] = params
                proc.stdin.write(json.dumps(req) + '\n')
                proc.stdin.flush()
                line = proc.stdout.readline()
                self.assertTrue(line, 'MCP server closed stdout unexpectedly')
                return json.loads(line)

            try:
                init = rpc(1, 'initialize', {'protocolVersion': '2025-06-18'})
                self.assertIn('tools', init['result']['capabilities'])
                self.assertIn('resources', init['result']['capabilities'])

                tl = rpc(2, 'tools/list')['result']['tools']
                by_name = {t['name']: t for t in tl}
                self.assertIn('open_code_along', by_name)
                self.assertEqual(by_name['open_code_along']['_meta']['ui']['resourceUri'], 'ui://code-along/app.html')
                for app_only in ('db_get', 'db_status', 'db_update', 'db_set', 'run_step', 'get_meme', 'open_obsidian'):
                    self.assertEqual(by_name[app_only]['_meta']['ui']['visibility'], ['app'])

                res = rpc(3, 'resources/read', {'uri': 'ui://code-along/app.html'})['result']['contents'][0]
                self.assertEqual(res['mimeType'], 'text/html;profile=mcp-app')
                self.assertLess(len(res['text'].encode('utf-8')), 10 * 1024 * 1024)
                self.assertNotIn('claude.use', res['text'])
                self.assertNotIn('cdnjs.cloudflare.com', res['text'])
                self.assertNotIn('fonts.googleapis.com', res['text'])

                # DB round-trip + model get_progress
                rpc(4, 'tools/call', {'name': 'db_update', 'arguments': {'key': 'codealong/code-06', 'patch': {'code': {'a1': 'lossm = 1'}}}})
                got = rpc(5, 'tools/call', {'name': 'db_get', 'arguments': {'key': 'codealong/code-06'}})['result']['structuredContent']
                self.assertTrue(got['exists'])
                self.assertEqual(got['data']['code']['a1'], 'lossm = 1')

                prog = rpc(6, 'tools/call', {'name': 'get_progress', 'arguments': {'video': 6, 'step': 'a1'}})['result']['structuredContent']
                self.assertEqual(prog['code'], 'lossm = 1')

                st_all = rpc(61, 'tools/call', {'name': 'db_status', 'arguments': {}})['result']['structuredContent']['videos']
                self.assertTrue(st_all['6']['hasCode'])
                self.assertFalse(st_all['8']['hasCode'])

                # App-only run_step (v01 a1)
                v1 = runner.get_video('v01')
                s_a1 = next(x for x in v1.steps if x['id'] == 'a1')
                r1 = rpc(7, 'tools/call', {'name': 'run_step', 'arguments': {'video': 'v01', 'step': 'a1', 'code': s_a1['ref']}})['result']['structuredContent']
                self.assertEqual(r1['pass'], r1['total'])
                self.assertGreater(r1['total'], 0)

                # App-only get_meme (smallest + largest 3.3MB gif) + traversal rejection
                m1 = rpc(8, 'tools/call', {'name': 'get_meme', 'arguments': {'name': 'owner.webp'}})['result']['structuredContent']
                self.assertEqual(m1['mime'], 'image/webp')
                self.assertGreater(len(base64.b64decode(m1['b64'])), 1000)

                m2 = rpc(9, 'tools/call', {'name': 'get_meme', 'arguments': {'name': 'g144.gif'}})['result']['structuredContent']
                self.assertEqual(m2['mime'], 'image/gif')
                self.assertGreater(len(base64.b64decode(m2['b64'])), 1024 * 1024)

                mbad = rpc(10, 'tools/call', {'name': 'get_meme', 'arguments': {'name': '../README.md'}})['result']
                self.assertTrue(mbad.get('isError'))
            finally:
                proc.stdin.close()
                proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()
                proc.terminate()
                proc.wait(timeout=5)


class TestPhoneServer(unittest.TestCase):
    def test_token_gate_cookie_pair_and_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st = ProgressStore(tmp)
            tok = phone_server.load_or_create_token(pathlib.Path(tmp))
            handler = phone_server.make_handler(st, tok, ROOT / 'dist/app.html')
            srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                def req(method: str, path: str, body: str | None = None, headers: dict[str, str] | None = None):
                    c = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
                    try:
                        c.request(method, path, body=body, headers=headers or {})
                        r = c.getresponse()
                        data = r.read()
                        return r.status, dict(r.getheaders()), data
                    finally:
                        c.close()

                # 1. Unauthenticated requests rejected with 401
                st1, _, _ = req('GET', '/')
                self.assertEqual(st1, 401)
                st2, _, _ = req('POST', '/api/run', body='{"video":"v01","step":"a1","code":""}', headers={'Content-Type': 'application/json'})
                self.assertEqual(st2, 401)

                # 2. Wrong token rejected with 403
                st3, _, _ = req('GET', '/pair?token=wrong')
                self.assertEqual(st3, 403)

                # 3. Valid /pair sets HttpOnly cookie and returns redirect HTML to /
                st4, hdrs4, body4 = req('GET', f'/pair?token={tok}')
                self.assertEqual(st4, 200)
                self.assertIn(b'location.replace("/")', body4)
                set_cookie = hdrs4.get('Set-Cookie', '')
                self.assertIn('HttpOnly', set_cookie)
                cookie_kv = set_cookie.split(';', 1)[0]

                # 4. Authed GET / + /memes/owner.webp + /api/db + /api/run work
                st5, _, body5 = req('GET', '/', headers={'Cookie': cookie_kv})
                self.assertEqual(st5, 200)
                self.assertIn('Zero to Hero Code-Along', body5.decode('utf-8'))

                st6, hdrs6, body6 = req('GET', '/memes/owner.webp', headers={'Cookie': cookie_kv})
                self.assertEqual(st6, 200)
                self.assertEqual(hdrs6.get('Content-Type'), 'image/webp')
                self.assertGreater(len(body6), 1000)

                payload = json.dumps({'key': 'codealong/code-05', 'patch': {'code': {'a1': 'ok = 1'}}})
                st7, _, _ = req('POST', '/api/db/update', body=payload, headers={'Cookie': cookie_kv, 'Content-Type': 'application/json'})
                self.assertEqual(st7, 200)
                self.assertEqual(st.get('codealong/code-05')['code']['a1'], 'ok = 1')

                v1 = runner.get_video('v01')
                s_a1 = next(x for x in v1.steps if x['id'] == 'a1')
                run_body = json.dumps({'video': 'v01', 'step': 'a1', 'code': s_a1['ref']})
                st8, _, body8 = req('POST', '/api/run', body=run_body, headers={'Cookie': cookie_kv, 'Content-Type': 'application/json'})
                self.assertEqual(st8, 200)
                r_json = json.loads(body8.decode('utf-8'))
                self.assertEqual(r_json['pass'], r_json['total'])
                self.assertGreater(r_json['total'], 0)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
