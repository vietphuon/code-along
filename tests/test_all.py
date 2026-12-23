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

            st.update('codealong/runs-07', {'steps': {'b4': {'final_val': 2.49}}})
            self.assertEqual(st.get('codealong/runs-07')['steps']['b4']['final_val'], 2.49)

            for bad in ('../etc/passwd', 'codealong/code-20', 'codealong/code-01', 'other/key'):
                with self.assertRaises(ValueError):
                    st.get(bad)
            # Video 10 keys are valid
            st.update('codealong/code-10', {'code': {'a1': 'ok'}})
            self.assertEqual(st.get('codealong/code-10')['code']['a1'], 'ok')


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

    def test_async_train_job_stream_and_cancel(self) -> None:
        v7 = runner.get_video('v07')
        s_b4 = next(x for x in v7.steps if x['id'] == 'b4')

        # Instant syntax failure before spawning PyTorch
        t0 = time.time()
        j_syn = runner.start_train_job('v07', 'b4', 'for x in (:\n  pass')
        self.assertIsNone(j_syn['job_id'])
        self.assertEqual(j_syn['status'], 'done')
        self.assertIn('SyntaxError', j_syn['result']['error'])
        self.assertLess(time.time() - t0, 0.5)

        # Short real streaming run (capped via CODEALONG_SELFTEST_STEPS)
        j = runner.start_train_job('v07', 'b4', s_b4['ref'], extra_env={'CODEALONG_SELFTEST_STEPS': '6'})
        jid = j['job_id']
        self.assertTrue(jid)
        deadline = time.time() + 30.0
        while j['status'] == 'running' and time.time() < deadline:
            time.sleep(0.2)
            j = runner.poll_train_job(jid)
        self.assertEqual(j['status'], 'done')
        self.assertEqual(j['result']['error'], '')
        self.assertEqual(j['result']['pass'], j['result']['total'])
        self.assertGreaterEqual(len(j['ticks']), 2)
        self.assertIsNotNone(j['sample'])

        # Cancel an active full training run cleanly
        j2 = runner.start_train_job('v07', 'b4', s_b4['ref'])
        jid2 = j2['job_id']
        self.assertTrue(jid2)
        time.sleep(0.3)
        jc = runner.cancel_train_job(jid2)
        self.assertEqual(jc['status'], 'cancelled')

    def test_readable_traceback_and_train_error_cleanup(self) -> None:
        v7 = runner.get_video('v07')
        s_b4 = next(x for x in v7.steps if x['id'] == 'b4')
        code = 'a = 1\nb = 2\nc = 3\n'
        off = (runner.ca_lib.TRAIN_HEAD + s_b4['given'] + '\n' + runner.ca_lib.MARK).count('\n')

        raw_tb = (
            '@@BOX@@\n'
            'Traceback (most recent call last):\n'
            f'  File "/tmp/x/step.py", line {off + 2}, in <module>\n'
            '    b = 2\n'
            f'  File "step.py", line {off - 1}, in helper\n'
            '    pass\n'
            f'  File "step.py", line {off + 20}, in <lambda>\n'
            '    pass\n'
            '  File "/venv/site-packages/torch/nn/modules/container.py", line 102, in __init__\n'
            '    self.add_module(str(idx), module)\n'
            '  File "/venv/site-packages/torch/nn/modules/module.py", line 640, in add_module\n'
            '    raise TypeError("bad")\n'
            f'SyntaxError: oops (step.py, line {off + 3})\n'
        )
        cleaned = runner.readable(raw_tb, s_b4, code)
        self.assertNotIn('@@BOX@@', cleaned)
        self.assertNotIn('on in the code', cleaned)
        self.assertIn('your code, on line 2, in <module>', cleaned)
        self.assertIn('your code, in the code from earlier steps, in helper', cleaned)
        self.assertIn('your code, in the check, in <lambda>', cleaned)
        self.assertIn('container.py", line 102, in __init__', cleaned)
        self.assertIn('module.py", line 640, in add_module', cleaned)
        self.assertIn('(your code, on line 3)', cleaned)

        # Real train-job runtime error: strip @@BOX@@, keep print in out, don't duplicate traceback in out
        err_code = 'print("before boom")\nraise RuntimeError("boom")\n'
        j = runner.start_train_job('v07', 'b4', err_code)
        jid = j['job_id']
        self.assertTrue(jid)
        deadline = time.time() + 30.0
        while j['status'] == 'running' and time.time() < deadline:
            time.sleep(0.2)
            j = runner.poll_train_job(jid)
        self.assertEqual(j['status'], 'done')
        res = j['result']
        self.assertNotIn('@@BOX@@', res['error'])
        self.assertNotIn('on in the code', res['error'])
        self.assertIn('your code, on line 2, in <module>', res['error'])
        self.assertIn('RuntimeError: boom', res['error'])
        self.assertEqual(res['out'], 'before boom')

    def test_colab_validation_and_v07_i6_step(self) -> None:
        bal, rate, act = runner._parse_colab_usage(
            'Current balance: 1013.22 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n'
        )
        self.assertEqual(bal, 1013.22)
        self.assertEqual(rate, 0.0)
        self.assertEqual(act, 0)

        with self.assertRaises(ValueError):
            runner.start_train_job('v07', 'i6', 'x = 1', backend='invalid')
        with self.assertRaises(ValueError):
            runner.start_train_job('v07', 'i6', 'x = 1', backend='colab', gpu='B200')

        v7 = runner.get_video('v07')
        s_i6 = next((x for x in v7.steps if x['id'] == 'i6'), None)
        self.assertIsNotNone(s_i6)
        assert s_i6 is not None
        self.assertEqual(s_i6['train_meta']['default_backend'], 'colab')
        self.assertEqual(s_i6['train_meta']['default_gpu'], 'L4')

        # Syntax error check on colab backend fails fast without allocating a VM
        t0 = time.time()
        j_syn = runner.start_train_job('v07', 'i6', 'batch_size = (', backend='colab', gpu='L4')
        self.assertIsNone(j_syn['job_id'])
        self.assertEqual(j_syn['backend'], 'colab')
        self.assertIn('SyntaxError', j_syn['result']['error'])
        self.assertLess(time.time() - t0, 0.5)

        # Colab CU ledger round-trip (isolated temp file via CODEALONG_COLAB_LEDGER)
        with tempfile.TemporaryDirectory() as td:
            ledger = pathlib.Path(td) / 'colab_usage.jsonl'
            old = os.environ.get('CODEALONG_COLAB_LEDGER')
            os.environ['CODEALONG_COLAB_LEDGER'] = str(ledger)
            try:
                now_iso = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
                runner.append_colab_ledger({
                    'ts': now_iso,
                    'video': 'v07',
                    'step': 'i6',
                    'gpu': 'L4',
                    'cu_spent': 0.125,
                    'cu_measured': True,
                    'vm_secs': 92.0,
                })
                s = runner.summarize_colab_ledger()
                self.assertEqual(s['mtd_runs'], 1)
                self.assertAlmostEqual(s['mtd_cu_spent'], 0.125, places=4)
                self.assertEqual(s['today_runs'], 1)
            finally:
                if old is None:
                    os.environ.pop('CODEALONG_COLAB_LEDGER', None)
                else:
                    os.environ['CODEALONG_COLAB_LEDGER'] = old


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

            def _reject_nonstandard(tok: str) -> None:
                raise ValueError(f'Non-standard JSON token emitted on MCP stdout: {tok!r}')

            def rpc(id_: int, method: str, params: dict | None = None) -> dict:
                req = {'jsonrpc': '2.0', 'id': id_, 'method': method}
                if params is not None:
                    req['params'] = params
                proc.stdin.write(json.dumps(req) + '\n')
                proc.stdin.flush()
                line = proc.stdout.readline()
                self.assertTrue(line, 'MCP server closed stdout unexpectedly')
                return json.loads(line, parse_constant=_reject_nonstandard)

            try:
                init = rpc(1, 'initialize', {'protocolVersion': '2025-06-18'})
                self.assertIn('tools', init['result']['capabilities'])
                self.assertIn('resources', init['result']['capabilities'])

                tl = rpc(2, 'tools/list')['result']['tools']
                by_name = {t['name']: t for t in tl}
                self.assertIn('open_code_along', by_name)
                self.assertEqual(by_name['open_code_along']['_meta']['ui']['resourceUri'], 'ui://code-along/app.html')
                for app_only in ('db_get', 'db_status', 'db_update', 'db_set', 'run_step', 'start_train_job', 'poll_train_job', 'extend_train_job', 'finish_train_job', 'cancel_train_job', 'colab_usage', 'get_meme', 'get_chapter_bundle', 'open_obsidian'):
                    self.assertEqual(by_name[app_only]['_meta']['ui']['visibility'], ['app'])

                rlist = rpc(30, 'resources/list')['result']['resources'][0]
                cdn_cfg = json.loads((ROOT / 'cdn.json').read_text(encoding='utf-8')) if (ROOT / 'cdn.json').is_file() else {}
                cdn_origin = cdn_cfg.get('cdnOrigin', '')
                if cdn_origin:
                    self.assertEqual(rlist['_meta']['ui']['csp']['resourceDomains'], [cdn_origin])

                res = rpc(3, 'resources/read', {'uri': 'ui://code-along/app.html'})['result']['contents'][0]
                self.assertEqual(res['mimeType'], 'text/html;profile=mcp-app')
                self.assertLess(len(res['text'].encode('utf-8')), int(1.80 * 1024 * 1024))
                if cdn_origin:
                    self.assertEqual(res['_meta']['ui']['csp']['resourceDomains'], [cdn_origin])
                self.assertNotIn('claude.use', res['text'])
                self.assertNotIn('cdnjs.cloudflare.com', res['text'])
                self.assertNotIn('fonts.googleapis.com', res['text'])

                # App-only get_chapter_bundle fallback
                ch7 = rpc(31, 'tools/call', {'name': 'get_chapter_bundle', 'arguments': {'video': 7}})['result']['structuredContent']
                self.assertEqual(ch7['video'], 7)
                self.assertTrue(ch7['bundle'].startswith('v07.'))
                self.assertIn('__CA_REGISTER_CHAPTER__', ch7['code'])
                ch_bad = rpc(32, 'tools/call', {'name': 'get_chapter_bundle', 'arguments': {'video': 99}})['result']
                self.assertTrue(ch_bad.get('isError'))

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

                # Regression: tensors with -inf/inf/nan (e.g. v07 c3 masked_fill) must emit strict RFC 8259 JSON
                inf_code = (
                    'tril = torch.tril(torch.ones(T, T))\n'
                    'wei = torch.zeros(T, T).masked_fill(tril == 0, float("-inf"))\n'
                )
                r_inf = rpc(71, 'tools/call', {'name': 'run_step', 'arguments': {'video': 'v07', 'step': 'c3', 'code': inf_code}})['result']['structuredContent']
                wei_entry = next((x for x in r_inf['names'] if x[0] == 'wei'), None)
                self.assertIsNotNone(wei_entry)
                self.assertEqual(len(wei_entry), 2)  # non-finite tensor omits numeric preview array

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

                # 4. Authed GET / + /cdn/<bundle> + /memes/owner.webp + /api/db + /api/run work
                st5, _, body5 = req('GET', '/', headers={'Cookie': cookie_kv})
                self.assertEqual(st5, 200)
                self.assertIn('GPT-2 Speedrun', body5.decode('utf-8'))
                self.assertIn('Zero to Hero · Lessons 1–12', body5.decode('utf-8'))

                manifest = json.loads((ROOT / 'dist/cdn/manifest.json').read_text(encoding='utf-8'))
                v1_bundle = manifest['chapters'][0]['bundle']
                st_cdn_unauth, _, _ = req('GET', f'/cdn/{v1_bundle}')
                self.assertEqual(st_cdn_unauth, 401)
                st_cdn, hdrs_cdn, body_cdn = req('GET', f'/cdn/{v1_bundle}', headers={'Cookie': cookie_kv})
                self.assertEqual(st_cdn, 200)
                self.assertIn('javascript', hdrs_cdn.get('Content-Type', ''))
                self.assertIn(b'__CA_REGISTER_CHAPTER__', body_cdn)
                st_cdn_bad, _, _ = req('GET', '/cdn/manifest.json', headers={'Cookie': cookie_kv})
                self.assertEqual(st_cdn_bad, 400)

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

                # Train endpoints exist and reject syntax errors cleanly
                tr_body = json.dumps({'video': 'v07', 'step': 'b4', 'code': 'def bad(:\n  pass'})
                st9, _, body9 = req('POST', '/api/train/start', body=tr_body, headers={'Cookie': cookie_kv, 'Content-Type': 'application/json'})
                self.assertEqual(st9, 200)
                tr_json = json.loads(body9.decode('utf-8'))
                self.assertEqual(tr_json['status'], 'done')
                self.assertIn('SyntaxError', tr_json['result']['error'])

                st10, _, body10 = req('GET', '/api/colab/usage', headers={'Cookie': cookie_kv})
                self.assertEqual(st10, 200)
                cu_json = json.loads(body10.decode('utf-8'))
                self.assertIn('available', cu_json)
                self.assertEqual(cu_json['gpus'], ['T4', 'L4', 'A100'])

                st11, _, body11 = req('GET', '/api/mc/snapshot', headers={'Cookie': cookie_kv})
                self.assertEqual(st11, 200)
                mc_json = json.loads(body11.decode('utf-8'))
                self.assertGreaterEqual(len(mc_json['chapters']), 11)
                curr_ns = [c['n'] for c in mc_json['chapters'] if c.get('track') != 'speedrun']
                self.assertEqual(curr_ns, list(range(1, 13)))
                self.assertIn('siblings', mc_json)
            finally:
                srv.shutdown()
                srv.server_close()


class TestMissionControl(unittest.TestCase):
    def test_snapshot_decisions_and_guards(self) -> None:
        import mission_control
        import mcp_server

        with tempfile.TemporaryDirectory() as tmp:
            st = ProgressStore(tmp)

            # Manim manifests grow while Phase 2 renders land (untracked v09_*/v10_* JSONs),
            # so align with what is on disk (bracketing the snapshot) instead of a hardcoded count.
            def _manifest_count() -> int:
                n = 0
                for jp in mission_control.MANIM_DIR.glob('v*_*.json'):
                    try:
                        json.loads(jp.read_text(encoding='utf-8'))
                        n += 1
                    except Exception:
                        pass
                return n

            count_before = _manifest_count()
            snap = mission_control.get_snapshot(st, runner_mod=runner, include_cdn_probe=False)
            count_after = _manifest_count()
            self.assertGreaterEqual(len(snap['chapters']), 14)
            curr_ch = [c for c in snap['chapters'] if c.get('track') != 'speedrun']
            self.assertEqual(len(curr_ch), 12)
            self.assertGreaterEqual(snap['totals']['total'], 210)
            self.assertIn('speedrunTotals', snap)
            self.assertIn('manim', snap)
            msum = snap['manim']['summary']
            self.assertGreaterEqual(msum['total'], 88)
            self.assertGreaterEqual(msum['total'], count_before)
            self.assertLessEqual(msum['total'], count_after)
            self.assertEqual(sum(b['count'] for b in msum['byChapter'].values()), msum['total'])
            self.assertEqual(msum['phase2Total'], sum(int(q['count']) for q in msum['phase2Queue']))
            self.assertIn('speedrun', snap)
            self.assertIn('records', snap['speedrun'])
            self.assertGreaterEqual(len(snap['speedrun']['records']['t1']), 90)
            self.assertIn('drills', snap)
            self.assertIn('compute', snap)
            self.assertIn('sessions', snap['compute'])
            self.assertIn('account', snap['compute'])

            res = mission_control.save_decision(st, 'cdn_deploy', 'Deploy After Gemini', 'qa v4 first')
            self.assertTrue(res['ok'])
            self.assertEqual(mission_control.load_decisions(st)['cdn_deploy']['choice'], 'Deploy After Gemini')

            with self.assertRaises(ValueError):
                mission_control.get_qa_image('../etc/passwd')
            with self.assertRaises(ValueError):
                mission_control.save_decision(st, '../bad', 'x')

            nav = mcp_server.dispatch_tool('open_mission_control', {'tab': 'ops'})
            self.assertEqual(nav['structuredContent'], {'view': 'mission_control', 'tab': 'ops'})

    def test_optional_supplements_do_not_block_completion(self) -> None:
        import mission_control

        expected_opt = {
            1: set(),
            2: set(),
            3: {'g1', 'g2'},
            4: {'h1', 'h2'},
            5: set(),
            6: {'g1'},
            7: {'c4b', 'd3b'},
            8: {'g2b', 'i1', 'i2', 'i3'},
            9: {'a6b', 'd4b', 'e1b', 'f5b'},
            10: set(),
            11: set(),
            12: set(),
            13: set(),
            14: set(),
        }
        catalog = mission_control._load_step_catalog()
        for ch in catalog:
            actual_opt = {s['id'] for s in ch['steps'] if s.get('optional')}
            self.assertEqual(actual_opt, expected_opt.get(ch['n'], set()), f"V{ch['n']:02d} optional mismatch")

        with tempfile.TemporaryDirectory() as tmp:
            st = ProgressStore(tmp)
            # Mark all required steps passing on V03, V04, V06, V07 (leaving optional unrun)
            for n in (3, 4, 6, 7):
                ch = next(c for c in catalog if c['n'] == n)
                req_ids = [s['id'] for s in ch['steps'] if not s.get('optional')]
                st.set(
                    f'codealong/grade-{n:02d}',
                    {
                        'passed': len(req_ids),
                        'total': len(req_ids),
                        'steps': {sid: {'ok': True, 'pass': 1, 'total': 1} for sid in req_ids},
                    },
                )
            # On V08, pass 20/22 required (leaving h1, h2 + 4 optional unpassed) -> NOT done yet
            ch8 = next(c for c in catalog if c['n'] == 8)
            req8 = [s['id'] for s in ch8['steps'] if not s.get('optional')]
            st.set(
                'codealong/grade-08',
                {
                    'passed': len(req8) - 2,
                    'total': len(ch8['steps']),
                    'steps': {sid: {'ok': sid not in ('h1', 'h2'), 'pass': 1, 'total': 1} for sid in req8},
                },
            )

            smap = mission_control.get_video_status_map(st.list_all())
            for n in (3, 4, 6, 7):
                self.assertTrue(smap[str(n)]['grade']['done'], f'V0{n} should be done with optional skipped')
                self.assertEqual(smap[str(n)]['grade']['reqPassed'], smap[str(n)]['grade']['reqTotal'])
            self.assertFalse(smap['8']['grade']['done'], 'V08 should remain in progress while h1/h2 fail')
            self.assertEqual(smap['8']['grade']['reqPassed'], 20)
            self.assertEqual(smap['8']['grade']['reqTotal'], 22)
            self.assertEqual(smap['8']['grade']['optTotal'], 4)

            snap = mission_control.get_snapshot(st, runner_mod=runner, include_cdn_probe=False)
            by_n = {c['n']: c for c in snap['chapters']}
            for n in (3, 4, 6, 7):
                self.assertEqual(by_n[n]['status'], 'done')
                self.assertTrue(all(u['optional'] for u in by_n[n]['unpassed']))
            self.assertEqual(by_n[8]['status'], 'active')
            self.assertEqual([u['id'] for u in by_n[8]['unpassed'] if not u['optional']], ['h1', 'h2'])

    def test_colab_orphan_guard_and_kill_tool(self) -> None:
        from unittest import mock
        import mission_control
        import mcp_server

        # 1. Verify mc_kill_colab_vms forwards cleanly to runner.unassign_colab_endpoints(None)
        fake_res = {
            'ok': True,
            'killed': ['gpu-l4-s-orphan-123'],
            'errors': [],
            'remaining': [],
            'balance': 1013.18,
            'rate': 0.0,
            'active': 0,
        }
        with mock.patch.object(runner, 'unassign_colab_endpoints', return_value=fake_res) as m_unassign:
            out = mcp_server.dispatch_tool('mc_kill_colab_vms', {})
            m_unassign.assert_called_once_with(None)
            self.assertEqual(out['structuredContent']['killed'], ['gpu-l4-s-orphan-123'])
            self.assertEqual(mission_control.kill_colab_vms(runner)['active'], 0)

        # 2. Verify _run_colab_worker orphan guard unassigns a leaked endpoint when `colab new` fails
        #    and `colab stop` reports "Session not found"
        with tempfile.TemporaryDirectory() as tmp:
            ledger_p = pathlib.Path(tmp) / 'usage.jsonl'
            mgr = runner.TrainJobManager()
            v7 = runner.get_video('v07')
            s_b4 = next(x for x in v7.steps if x['id'] == 'b4')
            job = {
                'id': 'tr_testorphan12',
                'video': 'v07',
                'step': 'b4',
                'backend': 'colab',
                'gpu': 'L4',
                'status': 'running',
                'phase': 'starting',
                'started_at': time.time(),
                'finished_at': None,
                'cancel_requested': False,
                'timed_out': False,
                'proc': None,
                'ticks': [],
                'logs': [],
                'sample': None,
                'device': None,
                'result': None,
                'colab_usage': None,
                'cu': None,
            }
            fake_stop = mock.Mock(returncode=0, stdout='Session not found', stderr='')
            with (
                mock.patch.dict(os.environ, {'CODEALONG_COLAB_LEDGER': str(ledger_p)}),
                mock.patch.object(runner, 'find_colab_bin', return_value='/usr/bin/true'),
                mock.patch.object(runner, 'get_colab_usage', return_value={'available': True, 'balance': 1013.18, 'rate': 0.0, 'active': 0}),
                mock.patch.object(
                    runner,
                    'list_colab_assignments_result',
                    side_effect=[
                        {'ok': True, 'assignments': [], 'error': ''},  # pre_endpoints before `colab new`
                        {'ok': True, 'assignments': [{'endpoint': 'gpu-l4-s-leaked-999', 'accelerator': 'L4', 'variant': 'GPU', 'machine_shape': ''}], 'error': ''},
                    ],
                ),
                mock.patch.object(
                    runner,
                    'unassign_colab_endpoints',
                    return_value={'ok': True, 'killed': ['gpu-l4-s-leaked-999'], 'errors': [], 'remaining': [], 'balance': 1013.18, 'rate': 0.0, 'active': 0},
                ) as m_kill,
                mock.patch.object(runner, '_start_caffeinate', return_value=None),
                mock.patch.object(mgr, '_run_colab_subproc', side_effect=TimeoutError('Colab command timed out after 180s')),
                mock.patch.object(runner.subprocess, 'run', return_value=fake_stop),
            ):
                mgr._run_colab_worker(job, s_b4, v7.folder, 'print("hi")\n', None)
                m_kill.assert_called_once_with(['gpu-l4-s-leaked-999'])
                joined_logs = '\n'.join(job['logs'])
                self.assertIn('Orphan guard detected 1 leftover VM(s)', joined_logs)
                self.assertIn('Orphan guard unassigned: gpu-l4-s-leaked-999', joined_logs)
                self.assertEqual(job['status'], 'done')
                self.assertIn('timed out', job['result']['error'].lower())

        # 3. Verify failed provisioning with NO leaked VM logs 0.0 CU (no phantom cu_est)
        with tempfile.TemporaryDirectory() as tmp:
            ledger_p = pathlib.Path(tmp) / 'usage2.jsonl'
            mgr = runner.TrainJobManager()
            v7 = runner.get_video('v07')
            s_b4 = next(x for x in v7.steps if x['id'] == 'b4')
            job = {
                'id': 'tr_testnoassign',
                'video': 'v07',
                'step': 'b4',
                'backend': 'colab',
                'gpu': 'L4',
                'status': 'running',
                'phase': 'starting',
                'started_at': time.time(),
                'finished_at': None,
                'cancel_requested': False,
                'timed_out': False,
                'proc': None,
                'ticks': [],
                'logs': [],
                'sample': None,
                'device': None,
                'result': None,
                'colab_usage': None,
                'cu': None,
            }
            fake_stop = mock.Mock(returncode=0, stdout='Session not found', stderr='')
            with (
                mock.patch.dict(os.environ, {'CODEALONG_COLAB_LEDGER': str(ledger_p)}),
                mock.patch.object(runner, 'find_colab_bin', return_value='/usr/bin/true'),
                mock.patch.object(runner, 'get_colab_usage', return_value={'available': True, 'balance': 1013.18, 'rate': 0.0, 'active': 0}),
                mock.patch.object(
                    runner,
                    'list_colab_assignments_result',
                    side_effect=[{'ok': True, 'assignments': [], 'error': ''}, {'ok': True, 'assignments': [], 'error': ''}],
                ),
                mock.patch.object(runner, 'unassign_colab_endpoints') as m_kill_none,
                mock.patch.object(runner, '_start_caffeinate', return_value=None),
                mock.patch.object(mgr, '_run_colab_subproc', side_effect=TimeoutError('Colab command timed out after 180s')),
                mock.patch.object(runner.subprocess, 'run', return_value=fake_stop),
            ):
                mgr._run_colab_worker(job, s_b4, v7.folder, 'print("hi")\n', None)
                m_kill_none.assert_not_called()
                self.assertEqual(job['cu']['vm_secs'], 0.0)
                self.assertEqual(job['cu']['cu_est'], 0.0)
                self.assertEqual(job['cu']['cu_spent'], 0.0)

        # 4. Verify offline teardown schedules wake-retry and unassigns once network returns
        with tempfile.TemporaryDirectory() as tmp:
            sess_file = pathlib.Path(tmp) / 'sessions.json'
            sess_file.write_text(json.dumps({'ca_offline1': {'endpoint': 'gpu-l4-s-wake-777'}}), encoding='utf-8')
            self.assertEqual(runner._read_session_endpoint(sess_file, 'ca_offline1'), 'gpu-l4-s-wake-777')

            mgr = runner.TrainJobManager()
            job = {'logs': []}
            with (
                mock.patch.dict(os.environ, {'CODEALONG_COLAB_RETRY_SECS': '0.01', 'CODEALONG_COLAB_RETRY_MAX': '5'}),
                mock.patch.object(
                    runner,
                    'unassign_colab_endpoints',
                    side_effect=[
                        {'ok': False, 'error': 'ConnectionError: offline'},
                        {'ok': True, 'killed': ['gpu-l4-s-wake-777'], 'errors': [], 'remaining': [], 'active': 0},
                    ],
                ) as m_retry_kill,
            ):
                th = mgr._schedule_offline_unassign(
                    job=job,
                    session_name='ca_offline1',
                    assigned_endpoint='gpu-l4-s-wake-777',
                    pre_endpoints=set(),
                )
                th.join(timeout=2.0)
                self.assertEqual(m_retry_kill.call_count, 2)
                self.assertTrue(any('Wake-retry unassigned gpu-l4-s-wake-777' in ln for ln in job['logs']))

    def test_soft_stop_extend_finish_and_checkpoint_resume(self) -> None:
        # 1. Verify live ETA projection, over_cap warning, and live extend_train_job
        mgr = runner.TrainJobManager()
        now = time.time()
        fake_job = {
            'id': 'tr_eta1',
            'video': 'v07',
            'step': 'i6',
            'code': '',
            'backend': 'colab',
            'gpu': 'L4',
            'device': 'cuda (NVIDIA L4)',
            'phase': 'training',
            'status': 'running',
            'started_at': now - 250.0,
            'finished_at': None,
            'max_secs': 900,
            'fresh_run': False,
            'finish_requested': False,
            'drive_mounted': True,
            'control_path': None,
            'session_name': None,
            'colab_cfg_path': None,
            'ticks': [
                {'step': 0, 'max_iters': 5000, 'train': 4.2, 'val': 4.2, 'elapsed': 35.0},
                {'step': 500, 'max_iters': 5000, 'train': 1.8, 'val': 1.9, 'elapsed': 135.0},
            ],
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
        mgr._jobs['tr_eta1'] = fake_job
        snap1 = mgr.poll('tr_eta1')
        self.assertTrue(snap1['over_cap'])
        self.assertGreater(snap1['projected_total_secs'], 900)

        snap2 = mgr.extend('tr_eta1', add_secs=900)
        self.assertEqual(snap2['max_secs'], 1800)
        self.assertFalse(snap2['over_cap'])

        snap3 = mgr.finish('tr_eta1')
        self.assertTrue(snap3['finish_requested'])

        # 2. Real PyTorch soft-stop + atomic checkpoint save + resume + arch-mismatch guard
        v7 = runner.get_video('v07')
        s_d4 = next(x for x in v7.steps if x['id'] == 'd4')
        fast_code = (
            s_d4['ref']
            .replace('max_iters = 5000', 'max_iters = 25')
            .replace('eval_interval = 500', 'eval_interval = 10')
            .replace('eval_iters = 200', 'eval_iters = 2')
        )
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_p = pathlib.Path(tmp) / 'v07_d4_last.pt'
            mgr_real = runner.TrainJobManager()

            def _wait_done(job_id: str, timeout: float = 30.0) -> dict:
                end = time.time() + timeout
                while time.time() < end:
                    st = mgr_real.poll(job_id)
                    if st['status'] != 'running':
                        return st
                    time.sleep(0.1)
                raise AssertionError('Local training job did not finish in time')

            # Run 1: soft-stop triggers at step 10 -> saves checkpoint & exits cleanly with sample
            j1 = mgr_real.start(
                'v07',
                'd4',
                fast_code,
                extra_env={
                    'CODEALONG_CKPT_PATH': str(ckpt_p),
                    'CODEALONG_SOFT_DEADLINE_EPOCH': str(time.time() - 1.0),
                },
                backend='local',
            )
            st1 = _wait_done(j1['job_id'])
            self.assertEqual(st1['status'], 'done')
            self.assertEqual(st1['result']['error'], '')
            self.assertIsNotNone(st1['sample'])
            self.assertTrue(ckpt_p.is_file())
            self.assertTrue(any('Graceful stop (soft safety deadline)' in ln for ln in st1['logs']))

            # Run 2: auto-resumes from step 10 and finishes to step 24
            j2 = mgr_real.start(
                'v07',
                'd4',
                fast_code,
                extra_env={'CODEALONG_CKPT_PATH': str(ckpt_p)},
                backend='local',
            )
            st2 = _wait_done(j2['job_id'])
            self.assertEqual(st2['status'], 'done')
            self.assertEqual(st2['result']['error'], '')
            self.assertTrue(any('[ckpt] Resumed from step 10' in ln for ln in st2['logs']))

            # Run 3: changed architecture (n_embd = 16) safely ignores mismatched checkpoint
            changed_code = fast_code.replace('n_embd = 32', 'n_embd = 16')
            # First write a non-finished checkpoint at step 10 so resume is attempted
            j3a = mgr_real.start(
                'v07',
                'd4',
                fast_code,
                extra_env={
                    'CODEALONG_CKPT_PATH': str(ckpt_p),
                    'CODEALONG_SOFT_DEADLINE_EPOCH': str(time.time() - 1.0),
                },
                backend='local',
                fresh_run=True,
            )
            _wait_done(j3a['job_id'])
            j3b = mgr_real.start(
                'v07',
                'd4',
                changed_code,
                extra_env={'CODEALONG_CKPT_PATH': str(ckpt_p)},
                backend='local',
            )
            st3b = _wait_done(j3b['job_id'])
            self.assertEqual(st3b['status'], 'done')
            self.assertEqual(st3b['result']['error'], '')
            self.assertTrue(any('Architecture changed' in ln for ln in st3b['logs']))


class TestSignatureHints(unittest.TestCase):
    def test_sigs_cover_bytes_encode_decode_and_args(self) -> None:
        sigs = json.loads((ROOT / 'steps/sigs.json').read_text(encoding='utf-8'))

        # .decode covers bytes.decode and tiktoken.Encoding.decode with parameter contracts
        dec = {where: (sig, desc, args) for where, sig, desc, args in sigs['.decode']}
        self.assertIn('bytes', dec)
        self.assertIn('Encoding', dec)
        self.assertEqual(dec['bytes'][0], "decode(encoding='utf-8', errors='strict')")
        self.assertTrue(any(a.startswith('errors:') and "'replace'" in a for a in dec['bytes'][2]))

        # .encode covers str.encode and tiktoken.Encoding.encode with parameter contracts
        enc = {where: (sig, desc, args) for where, sig, desc, args in sigs['.encode']}
        self.assertIn('str', enc)
        self.assertIn('Encoding', enc)
        self.assertEqual(enc['str'][0], "encode(encoding='utf-8', errors='strict')")
        self.assertTrue(any(a.startswith('encoding:') for a in enc['str'][2]))
        self.assertTrue(any(a.startswith('allowed_special') for a in enc['Encoding'][2]))

        # .join covers both str.join and bytes.join with examples
        join = {where: (sig, desc, args) for where, sig, desc, args in sigs['.join']}
        self.assertIn('str', join)
        self.assertIn('bytes', join)
        self.assertTrue(any('Example:' in a for a in join['bytes'][2]))

        # Supplemented tiktoken & bytes entries have descriptions and arg contracts
        for key in ('tiktoken.get_encoding', 'tiktoken.Encoding', 'bytes', 're.findall', 're.split'):
            self.assertIn(key, sigs)
            where, sig, desc, args = sigs[key][0]
            self.assertTrue(desc, f'{key} missing description')
            self.assertTrue(args, f'{key} missing arg contracts')

        # Common builtins and Tensor methods seeded even when not in reference answers
        for key in ('chr', 'ord', 'sorted', '.replace', '.split', '.masked_fill_'):
            self.assertIn(key, sigs)
        for key in ('.masked_fill', '.masked_fill_', 'dist.all_reduce'):
            self.assertIn(key, sigs)
            where, sig, desc, args = sigs[key][0]
            self.assertTrue(desc, f'{key} missing description')
            self.assertTrue(args, f'{key} missing arg contracts')

        # No broken leading '/' artifacts left after removing self
        for key, entries in sigs.items():
            for _, sig, _, _ in entries:
                self.assertNotIn('(/', sig, f'{key} has dangling positional-only slash: {sig}')

        # Built dist/app.html embeds updated SIGS table and SIG_MODS
        html = (ROOT / 'dist/app.html').read_text(encoding='utf-8')
        self.assertIn('iterable_of_bytes', html)
        self.assertIn("decode(encoding='utf-8', errors='strict')", html)
        self.assertIn('"dist.all_reduce"', html)
        self.assertIn('"dist"', html.split('const SIG_MODS=', 1)[1].split(';', 1)[0])


class TestAblationUI(unittest.TestCase):
    def test_ablation_parsing_rendering_and_build(self) -> None:
        html_path = ROOT / 'dist/app.html'
        self.assertTrue(html_path.is_file(), 'dist/app.html must exist (run npm run build)')
        html = html_path.read_text(encoding='utf-8')
        self.assertLess(len(html.encode('utf-8')), int(1.80 * 1024 * 1024))
        for needle in ('@@ABLATION@@', 'showAblationAndDebug', 'abl-card', 'abl-curves', 'abl-heatmap', 'viewBox="0 0 '):
            self.assertIn(needle, html)

        # Extract and execute the ablation functions from src/ui/app.js in Node with a minimal DOM shim
        app_src = (ROOT / 'src/ui/app.js').read_text(encoding='utf-8')
        start = app_src.index('function parseAblations(out)')
        end = app_src.index('function showMac(card, n, s)')
        snippet = app_src[start:end]

        node_script = r'''
const vm = require('vm');
function makeEl(tag, cls, html) {
  return {
    tag, className: cls || '', innerHTML: html != null ? String(html) : '', children: [],
    appendChild(c) { this.children.push(c); return c; },
  };
}
function esc(s) { return String(s).replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'})[c]); }
const ctx = {
  el: makeEl, esc, window: {},
  Math, Number, String, Array, Object, JSON, isFinite,
};
vm.runInNewContext(process.env.SNIPPET, ctx);

// 1. Full ablation (metrics + curves + heatmap + note) + malformed line + normal stdout + XSS escape
const payload = {
  title: 'Residual scaling <check> & test',
  subtitle: '12-layer block variance',
  metrics: [
    {label: 'Step latency', broken: 7.35, fixed: 2.61, unit: 'ms', better: 'low', broken_label: 'Naive', fixed_label: 'Fused', delta: '2.82x faster'},
    {label: 'Throughput', broken: 120, fixed: 360, unit: 'tok/s', better: 'high'},
    {label: 'Param delta', broken: 1.0, fixed: 1.02, unit: 'M', better: 'note'},
  ],
  curves: {
    x_label: 'Layer', y_label: 'std(x)', x: [0, 4, 8, 12],
    series: [
      {name: 'Unscaled', role: 'broken', y: [1.0, 2.9, 4.1, 5.0]},
      {name: 'Scaled', role: 'fixed', y: [1.0, 1.06, 1.12, 1.17]},
    ],
  },
  heatmap: {
    title: 'Cross-attention weights',
    rows: ['F', 'i', 'r'],
    cols: ['F', 'r', 's', 't'],
    values: [[0.6, 0.2, 0.1, 0.1], [0.1, 0.5, 0.3, 0.1], [0.05, 0.15, 0.2, 0.6]],
  },
  note: 'Scaling by 1/sqrt(2N) keeps std near 1.0.',
};
const rawOut = [
  'normal line 1',
  '@@ABLATION@@' + JSON.stringify(payload),
  '@@ABLATION@@{malformed json',
  'normal line 2',
].join('\n');

const box = makeEl('div', 'fb');
ctx.showAblationAndDebug(box, rawOut, [['x', 'tensor(3, 4)']]);

// Card wrap must appear before Output label and <pre class="printed">
if (box.children[0].className !== 'abl-wrap') throw new Error('Expected abl-wrap first');
const cardHtml = box.children[0].children[0].innerHTML;
if (!cardHtml.includes('Residual scaling &lt;check&gt; &amp; test')) throw new Error('Title not escaped');
if (!cardHtml.includes('2.82x faster')) throw new Error('Explicit delta missing');
if (!cardHtml.includes('3.00x higher')) throw new Error('Auto delta missing');
if (!cardHtml.includes('viewBox="0 0 360 150"')) throw new Error('Curves viewBox missing');
if (!cardHtml.includes('stroke-dasharray="5 3"')) throw new Error('Broken dashed curve missing');
if (!cardHtml.includes('Cross-attention weights')) throw new Error('Heatmap title missing');
if ((cardHtml.match(/<rect /g) || []).length !== 24) throw new Error('Expected 12*2 rects for 3x4 heatmap');

const printedEl = box.children.find(c => c.className === 'printed');
if (!printedEl) throw new Error('Expected printed element');
if (printedEl.innerHTML.includes('@@ABLATION@@')) throw new Error('Raw @@ABLATION@@ leaked into printed');
if (printedEl.innerHTML !== 'normal line 1\nnormal line 2') throw new Error('Unexpected printed: ' + printedEl.innerHTML);

// 2. Only @@ABLATION@@ with empty optional arrays must not throw and must not emit empty <pre class="printed">
const box2 = makeEl('div', 'fb');
const emptyPayload = {title: 'Minimal', metrics: [], curves: {series: []}, heatmap: {values: []}};
ctx.showAblationAndDebug(box2, '@@ABLATION@@' + JSON.stringify(emptyPayload), []);
if (box2.children.some(c => c.className === 'printed')) throw new Error('Empty printed should be omitted');
console.log('ABLATION_NODE_OK');
'''
        proc = subprocess.run(
            ['node', '-e', node_script],
            env={**os.environ, 'SNIPPET': snippet},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f'Node ablation check failed:\n{proc.stderr}\n{proc.stdout}')
        self.assertIn('ABLATION_NODE_OK', proc.stdout)


class TestInteractivePanelsV8ToV10(unittest.TestCase):
    def test_panels_syntax_and_minified_v8_v10_bundles(self) -> None:
        panel_files = sorted((ROOT / 'panels').glob('*.js'))
        self.assertGreaterEqual(len(panel_files), 22)
        for pf in panel_files:
            proc = subprocess.run(
                ['node', '--check', str(pf)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f'node --check failed for {pf.name}:\n{proc.stderr}')

        node_script = r'''
const fs = require('fs');
const vm = require('vm');
const path = require('path');

const root = process.env.CA_ROOT;
const manifest = JSON.parse(fs.readFileSync(path.join(root, 'dist/cdn/manifest.json'), 'utf8'));

function makeNode(tag) {
  return {
    tagName: tag.toUpperCase(), className: '', textContent: '', innerHTML: '',
    attrs: {}, dataset: {}, style: {}, children: [], listeners: {}, parentNode: null,
    get firstChild() { return this.children[0] || null; },
    setAttribute(k, v) {
      const sv = String(v);
      if (sv.includes('NaN') || sv.includes('undefined')) throw new Error(`Invalid SVG attr ${tag}.${k}=${sv}`);
      this.attrs[k] = sv;
    },
    getAttribute(k) { return this.attrs[k]; },
    appendChild(c) { c.parentNode = this; this.children.push(c); return c; },
    append(...xs) { xs.forEach(x => this.appendChild(x)); },
    insertBefore(c, ref) {
      c.parentNode = this;
      const i = this.children.indexOf(ref);
      if (i >= 0) this.children.splice(i, 0, c); else this.children.push(c);
      return c;
    },
    removeChild(c) { const i = this.children.indexOf(c); if (i >= 0) this.children.splice(i, 1); return c; },
    addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); },
    click() { (this.listeners.click || []).forEach(fn => fn({target: this})); },
    querySelectorAll(sel) {
      const out = [];
      const walk = node => {
        for (const ch of node.children) {
          if (sel === 'button[data-k]' && ch.tagName === 'BUTTON' && ch.dataset.k != null) out.push(ch);
          else if (sel === 'button' && ch.tagName === 'BUTTON') out.push(ch);
          else if (sel === 'span:not(.ar):not(.note)' && ch.tagName === 'SPAN' && ch.className !== 'ar' && ch.className !== 'note') out.push(ch);
          walk(ch);
        }
      };
      walk(this);
      return out;
    },
  };
}

const registered = {};
const ctx = {
  window: {},
  document: { createElement: makeNode, createElementNS: (_, tag) => makeNode(tag) },
  matchMedia: () => ({matches: true}),
  performance: {now: () => 0},
  setTimeout: fn => { fn(); return 1; },
  clearTimeout: () => {},
  TextEncoder, TextDecoder,
  Math, Number, String, Array, Object, Map, Set, JSON, RegExp, Uint8Array, isFinite,
  el(tag, cls, html) { const e = makeNode(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = String(html); return e; },
  esc(s) { return String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'})[c]); },
  PANELDATA: {},
  __CA_REGISTER_CHAPTER__(n, v) { registered[n] = v; },
  console,
};
ctx.window = ctx;
const vmCtx = vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(root, 'src/ui/visuals_kit.js'), 'utf8'), vmCtx);

const expected = {8: ['v8_bpe', 'v8_regex'], 9: ['v9_flash', 'v9_scaling'], 10: ['v10_arch_pipeline', 'v10_sft_mask'], 11: ['v11_grpo_rl'], 12: ['v12_kv_tool_loop'], 13: ['v13_rope_window', 'v13_unet_ve', 'v13_muon_polar', 'v13_anvil2'], 14: ['v14_track3_arena', 'v14_soap_pareto']};
const fullManimChapters = new Set([8, 9, 13, 14]);
for (const n of [8, 9, 10, 11, 12, 13, 14]) {
  const ch = manifest.chapters.find(c => c.n === n);
  const code = fs.readFileSync(path.join(root, 'dist/cdn', ch.bundle), 'utf8');
  vm.runInContext(code, vmCtx);
  const v = registered[n];
  if (!v) throw new Error('Chapter ' + n + ' failed to register');
  const LIVE = vm.runInContext('LIVE', vmCtx);
  const STEPVIS = vm.runInContext('STEPVIS', vmCtx);
  const wired = Object.values(v.parts).map(p => p[4] && p[4].live).filter(Boolean);
  for (const key of expected[n]) {
    if (!wired.includes(key)) throw new Error(`V${n} missing wired part visual ${key}`);
    if (typeof LIVE[key] !== 'function') throw new Error(`V${n} missing LIVE.${key}`);
    const box = LIVE[key](n);
    const btns = box.panel.bar.querySelectorAll('button');
    if (btns.length < 3) throw new Error(`${key} expected >=3 buttons`);
    for (const b of btns) b.click();
  }
  const manimCount = v.steps.filter(s => typeof STEPVIS[n + ':' + s.id] === 'function').length;
  if (fullManimChapters.has(n) && manimCount !== v.steps.length) throw new Error(`V${n} lost Manim panels: ${manimCount}/${v.steps.length}`);
  if (!fullManimChapters.has(n) && manimCount < 7) throw new Error(`V${n} lost remapped Manim panels: ${manimCount}/${v.steps.length}`);
}
console.log('PANELS_V8_V10_OK');
'''
        proc = subprocess.run(
            ['node', '-e', node_script],
            env={**os.environ, 'CA_ROOT': str(ROOT)},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f'V8-V10 panel verification failed:\n{proc.stderr}\n{proc.stdout}')
        self.assertIn('PANELS_V8_V10_OK', proc.stdout)


if __name__ == '__main__':
    unittest.main(verbosity=2)
