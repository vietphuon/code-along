#!/usr/bin/env python3
"""Offline unit tests for src/mcp_server.py and src/runner.py edge cases.

Zero network calls, zero Colab/GPU launches, zero mutations to real data/docs/.
"""
from __future__ import annotations

import datetime
import json
import pathlib
import re
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import mcp_server  # noqa: E402
import runner  # noqa: E402
from store import ProgressStore  # noqa: E402


class TestMcpServerSchemasAndHandlers(unittest.TestCase):
    def test_tool_schemas_and_mission_control_tab_enum_parity(self) -> None:
        names = [t['name'] for t in mcp_server.TOOLS]
        self.assertEqual(len(names), len(set(names)), 'Duplicate MCP tool name')
        for t in mcp_server.TOOLS:
            self.assertTrue(t.get('description'))
            self.assertEqual(t['inputSchema']['type'], 'object')

        # Parse MC_TABS from src/ui/mission_control.js and verify exact parity with mcp_server.MC_TABS
        mc_js = (ROOT / 'src' / 'ui' / 'mission_control.js').read_text(encoding='utf-8')
        m = re.search(r'const MC_TABS = \[(.*?)\];', mc_js, re.S)
        self.assertIsNotNone(m)
        js_tabs = tuple(re.findall(r"\['([a-z-]+)',", m.group(1)))
        self.assertEqual(mcp_server.MC_TABS, js_tabs)

        mc_tool = next(t for t in mcp_server.TOOLS if t['name'] == 'open_mission_control')
        self.assertEqual(tuple(mc_tool['inputSchema']['properties']['tab']['enum']), js_tabs)
        self.assertIn('drills', mc_tool['description'])
        self.assertNotIn('com.google.antigravity/ui', mc_tool.get('_meta', {}), 'open_mission_control must not create a duplicate Plugins menu entrypoint')

        # Exactly one tool declares Plugins UI entrypoints, unified under "GPT-2 Speedrun"
        ep_tools = [t for t in mcp_server.TOOLS if 'com.google.antigravity/ui' in t.get('_meta', {})]
        self.assertEqual([t['name'] for t in ep_tools], ['open_code_along'])
        eps = ep_tools[0]['_meta']['com.google.antigravity/ui']['entrypoints']
        self.assertEqual([e['title'] for e in eps], ['GPT-2 Speedrun', 'GPT-2 Speedrun'])

        # Opening with no args preserves last view instead of forcing exercises
        self.assertEqual(mcp_server.dispatch_tool('open_code_along', {})['structuredContent'], {'view': 'last'})

        for tab in js_tabs:
            out = mcp_server.dispatch_tool('open_mission_control', {'tab': tab})
            self.assertEqual(out['structuredContent'], {'view': 'mission_control', 'tab': tab})

        # Unknown tab falls back cleanly to overview
        fallback = mcp_server.dispatch_tool('open_mission_control', {'tab': 'nonexistent'})
        self.assertEqual(fallback['structuredContent'], {'view': 'mission_control', 'tab': 'overview'})

    def test_open_code_along_and_progress_validation(self) -> None:
        for ok_video in (10, 11, 12, 13, 14):
            out = mcp_server.dispatch_tool('open_code_along', {'video': ok_video, 'step': 'a1'})
            self.assertEqual(out['structuredContent'], {'view': 'exercise', 'video': ok_video, 'step': 'a1'})

        for bad_video in (0, 15, -1, True, False):
            with self.assertRaises(ValueError):
                mcp_server.dispatch_tool('open_code_along', {'video': bad_video})
            with self.assertRaises(ValueError):
                mcp_server.dispatch_tool('get_progress', {'video': bad_video})

        with tempfile.TemporaryDirectory() as tmp:
            st = ProgressStore(tmp)
            st.set('codealong/code-07', {'code': {'a1': 'x = 1'}, 'hint': {'a1': 2}, 'at': '2026-12-20'})
            st.set('codealong/results-07', {'steps': {'a1': {'pass': 2, 'total': 2}}})
            # Inject a corrupted non-dict document directly on disk
            (pathlib.Path(tmp) / 'docs' / 'codealong__code.json').write_text('["bad"]', encoding='utf-8')
            with mock.patch.object(mcp_server, 'STORE', st):
                overview = mcp_server.dispatch_tool('get_progress', {})['structuredContent']
                self.assertEqual(overview['videos']['v01']['savedSteps'], 0)
                self.assertEqual(overview['videos']['v07']['savedSteps'], 1)

                step_res = mcp_server.dispatch_tool('get_progress', {'video': 7, 'step': 'a1'})['structuredContent']
                self.assertEqual(step_res['code'], 'x = 1')
                self.assertEqual(step_res['hint'], 2)
                self.assertEqual(step_res['result'], {'pass': 2, 'total': 2})

    def test_path_guards_for_memes_manim_bundles_and_obsidian(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            memes = tmp_p / 'memes'
            memes.mkdir()
            outside = tmp_p / 'secret.webp'
            outside.write_bytes(b'SECRET')
            (memes / 'escape.webp').symlink_to(outside)
            (memes / 'ok.webp').write_bytes(b'WEBP')

            with mock.patch.object(mcp_server, 'MEMES_DIR', memes):
                for bad in ('../secret.webp', 'a/b.webp', 'a\\b.webp', '', '.', '..', 'escape.webp'):
                    with self.assertRaises(ValueError):
                        mcp_server._handle_get_meme(bad)
                good = mcp_server._handle_get_meme('ok.webp')
                self.assertEqual(good['mime'], 'image/webp')

            cdn = tmp_p / 'dist' / 'cdn'
            manim = cdn / 'manim'
            manim.mkdir(parents=True)
            (manim / 'v07_a1.mp4').write_bytes(b'MP4')
            (cdn / 'v01.abc.js').write_text('// bundle', encoding='utf-8')
            (cdn / 'manifest.json').write_text(
                json.dumps({'chapters': [{'n': 1, 'bundle': 'v01.abc.js'}, {'n': 2, 'bundle': '../evil.js'}]}),
                encoding='utf-8',
            )
            with mock.patch.object(mcp_server, 'APP_HTML_PATH', tmp_p / 'dist' / 'app.html'):
                for bad in ('../x.mp4', 'not_mp4.txt', 'missing.mp4'):
                    with self.assertRaises(ValueError):
                        mcp_server._handle_get_manim_video(bad)
                mv = mcp_server._handle_get_manim_video('v07_a1.mp4')
                self.assertEqual(mv['mime'], 'video/mp4')

                cb = mcp_server._handle_get_chapter_bundle(1)
                self.assertEqual(cb['code'], '// bundle')
                with self.assertRaises(ValueError):
                    mcp_server._handle_get_chapter_bundle(2)
                with self.assertRaises(ValueError):
                    mcp_server._handle_get_chapter_bundle(True)

        # Obsidian path validation
        with mock.patch.object(mcp_server.subprocess, 'Popen') as m_popen:
            for bad in (
                'etc/passwd',
                'wiki/../secret',
                'wiki/%2e%2e/secret',
                'wiki\\secret',
                'wiki/bad\nline',
                'wiki/',
                '',
            ):
                with self.assertRaises(ValueError):
                    mcp_server._handle_open_obsidian(bad)
            m_popen.assert_not_called()

            res = mcp_server._handle_open_obsidian('study/topics/muon')
            self.assertTrue(res['ok'])
            self.assertEqual(res['uri'], 'obsidian://open?vault=ml-wiki&file=study/topics/muon')
            m_popen.assert_called_once()

    def test_jsonrpc_error_handling_sanitize_and_null_args(self) -> None:
        # Malformed JSON-RPC shapes must return structured errors, never raise
        _, err = mcp_server.handle_request(['not-a-dict'])  # type: ignore[arg-type]
        self.assertEqual(err['code'], -32600)

        _, err = mcp_server.handle_request({'method': 'tools/call', 'params': ['bad']})
        self.assertEqual(err['code'], -32602)

        _, err = mcp_server.handle_request({'method': 'tools/call', 'params': {'name': 'ping', 'arguments': 'bad'}})
        self.assertEqual(err['code'], -32602)

        _, err = mcp_server.handle_request({'method': 'tools/call', 'params': {'name': 'no_such_tool', 'arguments': {}}})
        self.assertEqual(err['code'], -32602)

        _, err = mcp_server.handle_request({'method': 'unknown/method'})
        self.assertEqual(err['code'], -32601)

        _, err = mcp_server.handle_request({'method': 'resources/read', 'params': {'uri': 'ui://wrong'}})
        self.assertEqual(err['code'], -32002)

        # _sanitize_json strips NaN/Inf/-Inf across nested containers
        sanitized = mcp_server._sanitize_json({'a': float('nan'), 'b': [1.5, float('inf')], 'c': (float('-inf'),)})
        self.assertEqual(sanitized, {'a': None, 'b': [1.5, None], 'c': [None]})
        json.dumps(sanitized, allow_nan=False)

        # extend_train_job handles explicit add_secs=None cleanly
        with mock.patch.object(runner, 'extend_train_job', return_value={'job_id': 'tr_1', 'max_secs': 2700}) as m_ext:
            mcp_server.dispatch_tool('extend_train_job', {'job_id': 'tr_1', 'add_secs': None})
            m_ext.assert_called_once_with('tr_1', add_secs=900)


class TestRunnerEdgeCases(unittest.TestCase):
    def test_colab_ledger_usage_parser_and_missing_bin_consistency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = pathlib.Path(tmp) / 'colab_usage.jsonl'
            now = datetime.datetime(2026, 12, 20, 12, 0, tzinfo=datetime.timezone.utc)
            ledger.write_text(
                '\n'.join([
                    json.dumps({'ts': '2026-12-20T01:00:00Z', 'cu_spent': 1.25}),
                    '{corrupted line',
                    '["not-a-dict"]',
                    json.dumps({'ts': '2026-12-20T02:00:00Z', 'cu_spent': 'bad'}),
                    json.dumps({'ts': '2026-12-20T03:00:00Z', 'cu_spent': float('nan')}),
                    json.dumps({'ts': '2026-12-10T01:00:00Z', 'cu_spent': 2.5}),
                    json.dumps({'ts': '2026-11-01T01:00:00Z', 'cu_spent': 5.0}),
                ]) + '\n',
                encoding='utf-8',
            )
            with mock.patch.dict('os.environ', {'CODEALONG_COLAB_LEDGER': str(ledger), 'CODEALONG_COLAB_MAX_SECS': 'not_an_int'}):
                summary = runner.summarize_colab_ledger(now_utc=now)
                self.assertAlmostEqual(summary['today_cu_spent'], 1.25, places=4)
                self.assertEqual(summary['today_runs'], 3)
                self.assertAlmostEqual(summary['mtd_cu_spent'], 3.75, places=4)
                self.assertAlmostEqual(summary['total_cu_spent'], 8.75, places=4)

                # Missing colab bin returns ledger on first call AND on cache hit, and handles bad max_secs env
                with (
                    mock.patch.object(runner, 'find_colab_bin', return_value=None),
                    mock.patch.object(runner, '_COLAB_USAGE_CACHE', None),
                ):
                    u1 = runner.get_colab_usage(refresh=True)
                    u2 = runner.get_colab_usage(refresh=False)
                    self.assertFalse(u1['available'])
                    self.assertIn('ledger', u1)
                    self.assertIn('ledger', u2)
                    self.assertEqual(u1['max_secs'], runner.DEFAULT_COLAB_MAX_SECS)

        # ANSI usage text parsing
        bal, rate, act = runner._parse_colab_usage(
            '\x1b[32mCurrent balance: 1013.42 compute units\x1b[0m\nUsage rate: 2.73/hr\nActive assignments: 1\n'
        )
        self.assertEqual((bal, rate, act), (1013.42, 2.73, 1))
        self.assertEqual(runner._parse_colab_usage('no metrics here'), (None, None, None))

    def test_readable_traceback_fast_syntax_and_input_validation(self) -> None:
        step = {'given': 'a = 1\nb = 2', 'kind': 'here'}
        # Syntax error on line 2 of user box
        err = runner._fast_syntax_error(step, 'x = 1\ny = (\n')
        self.assertIsNotNone(err)
        self.assertIn('on line 2', err)
        self.assertIsNone(runner._fast_syntax_error(step, 'x = a + b\n'))

        # Line mapping across earlier code, user box, and check section
        tb = (
            '\x1b[31m@@BOX@@\n'
            'File "/tmp/x/step.py", line 1\n'
            'File "/tmp/x/step.py", line 4\n'
            'File "/tmp/x/step.py", line 99\x1b[0m'
        )
        mapped = runner.readable(tb, step, 'x = 1\ny = 2\n')
        self.assertIn('in the code from earlier steps', mapped)
        self.assertIn('on line 1', mapped)
        self.assertIn('in the check', mapped)
        self.assertNotIn('@@BOX@@', mapped)
        self.assertNotIn('\x1b[', mapped)

        for bad_v in ('v00', 'v20', '../v01', ''):
            with self.assertRaises(ValueError):
                runner.get_video(bad_v)
        with self.assertRaises(ValueError):
            runner.run_step('v01', 'a1', 123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            runner.run_step('v01', 'no_such_step', 'x = 1')

    def test_train_job_manager_stream_finalize_snapshot_and_validation(self) -> None:
        mgr = runner.TrainJobManager()
        # Start validation errors
        with self.assertRaises(ValueError):
            mgr.start('v07', 'b4', 'x = 1', backend='tpu')
        with self.assertRaises(ValueError):
            mgr.start('v07', 'b4', 'x = 1', backend='colab', gpu='H200')
        with self.assertRaises(ValueError):
            mgr.start('v07', 'b4', 'x = 1', max_secs=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            mgr.start('v01', 'a1', 'x = 1')  # not a train step

        # Syntax error fast-path returns completed snapshot with job_id=None
        syn = mgr.start('v07', 'b4', 'def broken(:\n')
        self.assertIsNone(syn['job_id'])
        self.assertEqual(syn['status'], 'done')
        self.assertIn('SyntaxError', syn['result']['error'])

        # Unknown job guards & bool add_secs guard
        for fn in (mgr.poll, mgr.finish, mgr.cancel):
            with self.assertRaises(ValueError):
                fn('tr_unknown')
        with self.assertRaises(ValueError):
            mgr.extend('tr_unknown', add_secs=300)
        with self.assertRaises(ValueError):
            mgr.extend('tr_unknown', add_secs=True)  # type: ignore[arg-type]

        # _consume_stream_line + _finalize_output corrupted marker resilience
        job: dict = {
            'id': 'tr_unit1',
            'video': 'v07',
            'step': 'b4',
            'code': 'x = 1\n',
            'backend': 'colab',
            'gpu': 'L4',
            'device': '',
            'phase': 'starting',
            'status': 'running',
            'started_at': time.time() - 50.0,
            'finished_at': None,
            'max_secs': 900,
            'ticks': [],
            'sample': None,
            'logs': [],
            'result': None,
            'error': '',
            'colab_usage': None,
            'cu': None,
        }
        step_lines: list[str] = []
        names_lines: list[str] = []
        raw_parts: list[str] = []
        raw_len = 0
        for ln in (
            '@@DEVICE@@ cuda (L4)\n',
            '@@LOG@@ hello\n',
            '@@TICK@@ {"step": 0, "max_iters": 100, "train": 4.0, "val": 4.1, "elapsed": 5.0}\n',
            '@@TICK@@ {malformed json\n',
            '@@SAMPLE@@ {"before": "a", "after": "b"}\n',
            '@@SAMPLE@@ {bad\n',
            '[colab] noisy chatter\n',
            '@@NAMES@@ ["x"]\n',
            '@@NAMES@@ {truncated\n',
            '@@STEP@@ [["ok check", true, ""]]\n',
            '@@STEP@@ {truncated\n',
        ):
            raw_len = mgr._consume_stream_line(
                job, ln, step_lines, names_lines, raw_parts, raw_len, strip_colab_chatter=True
            )
        self.assertEqual(job['device'], 'cuda (L4)')
        self.assertEqual(len(job['ticks']), 1)
        self.assertEqual(job['sample'], {'before': 'a', 'after': 'b'})
        self.assertNotIn('[colab] noisy chatter', ''.join(raw_parts))

        # Malformed tick fields in _snapshot must not crash ETA calculation
        job['ticks'].append({'step': 'bad', 'elapsed': None, 'max_iters': None})
        snap = mgr._snapshot(job)
        self.assertIsNone(snap['eta_remaining_secs'])
        self.assertFalse(snap['over_cap'])

        # _finalize_output falls back to last valid JSON list when latest marker is truncated
        res = mgr._finalize_output(
            job, {'given': '', 'kind': 'train'}, pathlib.Path('/tmp/step.py'),
            ''.join(raw_parts), step_lines, names_lines, 0, 12.3,
        )
        self.assertEqual(res['error'], '')
        self.assertEqual(res['pass'], 1)
        self.assertEqual(res['total'], 1)
        self.assertEqual(res['names'], ['x'])

        # If ALL @@STEP@@ lines are invalid JSON, _finalize_output returns clean error dict (no JSONDecodeError)
        res_bad = mgr._finalize_output(
            job, {'given': '', 'kind': 'train'}, pathlib.Path('/tmp/step.py'),
            '@@BOX@@\nsome output\n', ['@@STEP@@ {broken'], ['@@NAMES@@ {broken'], 1, 2.0,
        )
        self.assertEqual(res_bad['total'], 0)
        self.assertTrue(res_bad['error'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
