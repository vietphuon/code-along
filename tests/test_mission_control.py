#!/usr/bin/env python3
"""Comprehensive unit test suite for Mission Control (Python backend + JS UI smoke).

Covers:
- Snapshot generation, progress math, and video status map
- Speedrun Museum 158-record integrity (T1=94, T2=18, T3=46) and parser edge cases
- Timed Socratic Drills payload parsing, PB tracking, history bounds, and reserved-key guards
- Compute/CU ledger, runway math, orphan/kill/QA-path/relay/CDN-probe guards
- Corrupted/missing local data file resilience (strictly in temp dirs; never mutates data/docs/)
- Node syntax check on all src/ui/*.js + deterministic Node VM smoke & XSS/NaN verification
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / 'src'
STEPS = ROOT / 'steps'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(STEPS) not in sys.path:
    sys.path.insert(0, str(STEPS))

import mission_control as mc  # noqa: E402
from store import ProgressStore  # noqa: E402


class TestMissionControlSnapshot(unittest.TestCase):
    def test_snapshot_schema_and_strict_json_serializable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st = ProgressStore(tmp)
            fake_runner = mock.Mock()
            fake_runner.get_colab_usage.return_value = {
                'available': True,
                'balance': 420.5,
                'rate': 0.0,
                'active': 0,
                'gpus': ['T4', 'L4', 'A100'],
                'max_secs': 1800,
            }
            fake_runner.colab_ledger_path.return_value = pathlib.Path(tmp) / 'missing_ledger.jsonl'

            snap = mc.get_snapshot(st, runner_mod=fake_runner, include_cdn_probe=False, refresh_colab=False)
            # Must serialize strictly without NaN or Infinity
            serialized = json.dumps(snap, allow_nan=False)
            self.assertGreater(len(serialized), 2000)

            for key in (
                'ts', 'totals', 'chapters', 'v7Steps', 'runsV7', 'compute',
                'manim', 'siblings', 'mlWiki', 'speedrun', 'ops', 'colab',
                'decisions', 'drills',
            ):
                self.assertIn(key, snap, f'Missing snapshot key: {key}')

            self.assertGreaterEqual(len(snap['chapters']), 14)
            self.assertEqual(len([c for c in snap['chapters'] if c.get('track') != 'speedrun']), 12)
            self.assertEqual(snap['totals']['passed'], 0)
            self.assertEqual(snap['totals']['pct'], 0.0)
            self.assertEqual(snap['totals']['reqTotal'] + snap['totals']['optTotal'], snap['totals']['total'])
            self.assertEqual(snap['colab']['balance'], 420.5)
            self.assertEqual(len(snap['compute']['runway']), 5)

    def test_snapshot_progress_math_and_runs_v7_ordering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st = ProgressStore(tmp)
            catalog = mc._load_step_catalog()
            ch1 = next(c for c in catalog if c['n'] == 1)
            st.set(
                'codealong/results',
                {
                    'steps': {
                        s['id']: {'pass': 3, 'total': 3, 'secs': 0.12}
                        for s in ch1['steps']
                    }
                },
            )
            st.set(
                'codealong/runs-07',
                {
                    'steps': {
                        'z_custom': {'label': 'Extra', 'secs': 5.5, 'final_train': 2.0, 'final_val': 2.1, 'ticks': []},
                        'i6': {
                            'label': '10.7M GPT',
                            'secs': 180.25,
                            'final_train': 1.1234,
                            'final_val': 1.4812,
                            'ticks': [
                                {'step': 0, 'max_iters': 5000, 'train': 4.1, 'val': 4.1},
                                {'step': 5000, 'max_iters': 5000, 'train': 1.12, 'val': 1.48},
                            ],
                            'sample': {'before': 'x' * 300, 'after': 'y' * 300},
                        },
                        'b4': {'label': 'Bigram', 'secs': 12.1, 'final_train': 2.45, 'final_val': 2.49, 'ticks': []},
                    }
                },
            )

            snap = mc.get_snapshot(st, runner_mod=None, include_cdn_probe=False)
            by_n = {c['n']: c for c in snap['chapters']}
            self.assertEqual(by_n[1]['status'], 'done')
            self.assertEqual(by_n[1]['reqPassed'], by_n[1]['reqTotal'])
            self.assertGreater(snap['totals']['pct'], 0.0)
            self.assertLessEqual(snap['totals']['pct'], 100.0)

            run_ids = [r['id'] for r in snap['runsV7']]
            self.assertEqual(run_ids, ['b4', 'i6', 'z_custom'])
            r_i6 = snap['runsV7'][1]
            self.assertEqual(r_i6['maxStep'], 5000)
            self.assertEqual(len(r_i6['before']), 220)
            self.assertEqual(len(r_i6['after']), 260)

    def test_video_status_map_fallback_and_corrupted_docs(self) -> None:
        all_docs = {
            'codealong/code': ['corrupted-list-instead-of-dict'],
            'codealong/grade': {'passed': 'not-a-number', 'total': 'bad'},
            'codealong/code-02': {'code': {'a1': 'x = 1'}},
            'codealong/grade-02': {'passed': 100, 'total': 100},
        }
        vmap = mc.get_video_status_map(all_docs)
        self.assertFalse(vmap['1']['hasCode'])
        self.assertFalse(vmap['1']['grade']['done'])
        self.assertEqual(vmap['1']['grade']['reqPassed'], 0)
        self.assertTrue(vmap['2']['hasCode'])
        self.assertTrue(vmap['2']['grade']['done'])


class TestSpeedrunMuseum158(unittest.TestCase):
    def test_live_158_records_integrity(self) -> None:
        if not mc.MODDED_DIR.is_dir():
            self.skipTest(f'{mc.MODDED_DIR} not present on this machine')

        import v13  # noqa: E402
        v13_step_ids = {s['id'] for s in v13.V.data()['steps']}

        recs = mc._parse_speedrun_records()
        t1, t2, t3 = recs['t1'], recs['t2'], recs['t3']
        self.assertEqual(len(t1), 94)
        self.assertEqual(len(t2), 18)
        self.assertEqual(len(t3), 46)
        self.assertEqual(len(t1) + len(t2) + len(t3), 158)

        valid_cats = {'arch', 'attn', 'opt', 'sys'}

        for track_name, rows in (('t1', t1), ('t2', t2), ('t3', t3)):
            seen_nums: dict[int, int] = {}
            for r in rows:
                self.assertIsInstance(r['num'], int)
                self.assertGreater(r['num'], 0)
                seen_nums[r['num']] = seen_nums.get(r['num'], 0) + 1
                self.assertTrue(r['desc'], f'{track_name} #{r["num"]} empty desc')
                self.assertNotIn('](', r['desc'], f'{track_name} #{r["num"]} unstripped md link in desc')
                self.assertNotIn('](', r['who'], f'{track_name} #{r["num"]} unstripped md link in who')
                self.assertTrue(r['date'], f'{track_name} #{r["num"]} empty date')
                self.assertIn(r['cat'], valid_cats)
                if r['pr'] is not None:
                    self.assertIsInstance(r['pr'], int)
                    self.assertGreater(r['pr'], 0)
                if r['log'] is not None:
                    self.assertFalse(r['log'].startswith('/'))
                    self.assertNotIn('://', r['log'])
                    self.assertNotIn('..', pathlib.PurePosixPath(r['log']).parts)
                if r['v13'] is not None:
                    self.assertTrue(r['v13'].startswith('v13:'))
                    step_id = r['v13'].split(':', 1)[1]
                    self.assertIn(step_id, v13_step_ids, f'Stale v13 mapping: {r["v13"]}')

                if track_name in ('t1', 't2'):
                    self.assertIsInstance(r['sec'], float)
                    self.assertTrue(math.isfinite(r['sec']) and r['sec'] > 0)
                else:
                    self.assertIsInstance(r['steps'], int)
                    self.assertGreater(r['steps'], 0)
                    self.assertIsInstance(r['record'], bool)

            dups = {num: cnt for num, cnt in seen_nums.items() if cnt > 1}
            if track_name == 't1':
                # Upstream Track 1 intentionally has 3 rows labeled #21 (record + 2 rule/torch re-timings)
                self.assertEqual(dups, {21: 3})
                r21 = [r for r in rows if r['num'] == 21]
                self.assertEqual([r['cat'] for r in r21], ['opt', 'sys', 'sys'])
            else:
                self.assertEqual(dups, {}, f'Unexpected duplicate record numbers in {track_name}: {dups}')

        # Verify strict JSON serialization of speedrun block
        sr = mc._read_speedrun()
        self.assertEqual(sr['counts']['total'], 158)
        self.assertGreaterEqual(sr['counts']['v13Mapped'], 40)
        json.dumps(sr, allow_nan=False)

    def test_speedrun_helpers_and_missing_repo(self) -> None:
        self.assertEqual(mc._parse_time_secs('45 minutes'), 2700.0)
        self.assertEqual(mc._parse_time_secs('5.8 hours'), 20880.0)
        self.assertEqual(mc._parse_time_secs('0.665 min'), 39.9)
        self.assertEqual(mc._parse_time_secs('39.9 sec'), 39.9)
        self.assertEqual(mc._parse_time_secs('unknown'), 0.0)

        self.assertEqual(mc._strip_md_links('[Muon\\_v2](https://example.com) + `CWD`'), 'Muon_v2 + `CWD`')

        self.assertEqual(mc._safe_rel_log_path('records/track_1_short/a.txt'), 'records/track_1_short/a.txt')
        self.assertEqual(
            mc._safe_rel_log_path('results/run.txt', prefix='records/track_3_optimization'),
            'records/track_3_optimization/results/run.txt',
        )
        self.assertIsNone(mc._safe_rel_log_path('/etc/passwd'))
        self.assertIsNone(mc._safe_rel_log_path('../../secret.txt'))
        self.assertIsNone(mc._safe_rel_log_path('https://evil.example/log.txt'))
        self.assertIsNone(mc._safe_rel_log_path('records/../escape.txt'))

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(mc, 'MODDED_DIR', pathlib.Path(tmp) / 'does_not_exist'):
                self.assertEqual(mc._parse_speedrun_records(), {'t1': [], 't2': [], 't3': []})


class TestTimedDrillsAndDecisions(unittest.TestCase):
    def test_parse_drill_payload_edge_cases(self) -> None:
        self.assertEqual(
            mc._parse_drill_payload('5/5 (42s)', '{"score": 5, "elapsed": 42, "par": 120}'),
            {'score': 5, 'elapsed': 42, 'par': 120},
        )
        # Choice-only with parenthesized seconds
        self.assertEqual(
            mc._parse_drill_payload('5/5 (42s)', ''),
            {'score': 5, 'elapsed': 42, 'par': 0},
        )
        # Key=value fallback + score clamping
        self.assertEqual(
            mc._parse_drill_payload('done', 'score=9 elapsed=30 par=60'),
            {'score': 5, 'elapsed': 30, 'par': 60},
        )
        # Malformed JSON values must never raise ValueError/TypeError
        self.assertEqual(
            mc._parse_drill_payload('4/5', '{"score": "bad", "elapsed": "nan", "par": true}'),
            {'score': 4, 'elapsed': 0, 'par': 0},
        )
        self.assertIsNone(mc._parse_drill_payload('skipped', '{"score": true, "elapsed": null}'))
        self.assertIsNone(mc._parse_drill_payload('no score here', 'plain note'))

    def test_drill_pb_persistence_and_reserved_key_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st = ProgressStore(tmp)

            # Reserved internal keys cannot be overwritten via save_decision
            for bad_id in ('drill_pbs', 'drill_history', '../escape', 'A_UPPER', 'x'):
                with self.assertRaises(ValueError):
                    mc.save_decision(st, bad_id, 'anything')

            with self.assertRaises(ValueError):
                mc.save_decision(st, 'valid_id', '   ')
            with self.assertRaises(ValueError):
                mc.save_decision(st, 'valid_id', 'x' * 121)

            # Score < 5 logs history but does NOT create a PB
            r1 = mc.save_decision(st, 'drill_muon', '4/5 (80s)', json.dumps({'score': 4, 'elapsed': 80, 'par': 120}))
            self.assertEqual(r1['drills']['pbs'], {})
            self.assertEqual(len(r1['drills']['history']), 1)

            # Score == 5 with elapsed == 0 (untimed) does NOT create a PB
            r2 = mc.save_decision(st, 'drill_muon', '5/5 (untimed)', json.dumps({'score': 5, 'elapsed': 0, 'par': 120}))
            self.assertEqual(r2['drills']['pbs'], {})

            # Score == 5 with elapsed == 95 sets PB = 95
            r3 = mc.save_decision(st, 'drill_muon', '5/5 (95s)', json.dumps({'score': 5, 'elapsed': 95, 'par': 120}))
            self.assertEqual(r3['drills']['pbs'], {'muon': 95})

            # Slower 5/5 (110s) must NOT overwrite PB = 95
            r4 = mc.save_decision(st, 'drill_muon', '5/5 (110s)', json.dumps({'score': 5, 'elapsed': 110, 'par': 120}))
            self.assertEqual(r4['drills']['pbs'], {'muon': 95})

            # Faster 5/5 (72s) MUST update PB to 72
            r5 = mc.save_decision(st, 'drill_muon', '5/5 (72s)', json.dumps({'score': 5, 'elapsed': 72, 'par': 120}))
            self.assertEqual(r5['drills']['pbs'], {'muon': 72})

            # Corrupted PB value on disk (non-int or <= 0) must not crash or block valid PB
            mc_path = pathlib.Path(tmp) / 'mission_control.json'
            raw = json.loads(mc_path.read_text(encoding='utf-8'))
            raw['drill_pbs']['rope'] = 'corrupt'
            raw['drill_pbs']['cwd'] = -5
            mc_path.write_text(json.dumps(raw), encoding='utf-8')

            r6 = mc.save_decision(st, 'drill_rope', '5/5 (50s)', json.dumps({'score': 5, 'elapsed': 50, 'par': 90}))
            r7 = mc.save_decision(st, 'drill_cwd', '5/5 (40s)', json.dumps({'score': 5, 'elapsed': 40, 'par': 60}))
            self.assertEqual(r6['drills']['pbs']['rope'], 50)
            self.assertEqual(r7['drills']['pbs']['cwd'], 40)


class TestComputeBudgetAndGuards(unittest.TestCase):
    def test_compute_ledger_history_runway_and_nan_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            st = ProgressStore(tmp_p / 'store')

            # Ledger with valid line, corrupted JSON line, and non-dict line
            ledger = tmp_p / 'colab_usage.jsonl'
            ledger.write_text(
                '\n'.join([
                    json.dumps({
                        'session': 'ca_sess_1', 'ts': '2026-12-20T01:00:00Z',
                        'video': 'v07', 'step': 'i6', 'gpu': 'L4',
                        'vm_secs': 360.0, 'cu_spent': 0.273, 'cu_measured': True,
                        'cu_before': 500.0, 'cu_after': 499.727, 'status': 'done',
                    }),
                    '{corrupted json line',
                    '["not-a-dict"]',
                    json.dumps({
                        'session': 'ca_sess_2', 'ts': '2026-12-20T02:00:00Z',
                        'video': 'v09', 'step': 'f2', 'gpu': 'A100',
                        'vm_secs': 'bad', 'cu_spent': 'bad', 'cu_before': 'bad', 'cu_after': None,
                    }),
                ]) + '\n',
                encoding='utf-8',
            )

            # Colab CLI dir with log + history (one duplicate of ledger, one paid, one free tier)
            cli_dir = tmp_p / 'colab-cli'
            hist_dir = cli_dir / 'history'
            hist_dir.mkdir(parents=True)
            (cli_dir / 'colab.log').write_text(
                '2026-12-19 10:00:00 {"subTier": 0, "endpoint": "ep-free"}\n'
                '2026-12-20 01:00:00 {"subTier": 2, "endpoint": "ep-paid"}\n'
                '2026-12-20 01:05:00 {"currentBalance": 1000.0, "eligibleGpus": ["T4", "L4", "A100"], "consumptionRateHourly": 0.0, "assignmentsCount": 0}\n',
                encoding='utf-8',
            )
            # Duplicate of ledger session -> should be deduplicated
            (hist_dir / 'ca_sess_1.jsonl').write_text(
                json.dumps({'event_type': 'session_created', 'timestamp': '2026-12-20T01:00:00+00:00', 'accelerator': 'L4'}) + '\n',
                encoding='utf-8',
            )
            # Free-tier session (0 CU) + corrupted line
            (hist_dir / 'free_sess.jsonl').write_text(
                json.dumps({'event_type': 'session_created', 'timestamp': '2026-12-19T10:00:00+00:00', 'accelerator': 'T4', 'endpoint': 'ep-free'}) + '\n'
                '{bad line\n'
                + json.dumps({'event_type': 'session_terminated', 'timestamp': '2026-12-19T10:30:00+00:00', 'reason': 'stopped'}) + '\n',
                encoding='utf-8',
            )
            # Paid other session (1 hour on T4 -> 1.32 CU est)
            (hist_dir / 'paid_other.jsonl').write_text(
                json.dumps({'event_type': 'session_created', 'timestamp': '2026-12-20T00:00:00+00:00', 'accelerator': 'T4', 'endpoint': 'ep-paid'}) + '\n'
                + json.dumps({'event_type': 'session_terminated', 'timestamp': '2026-12-20T01:00:00+00:00', 'reason': 'idle'}) + '\n',
                encoding='utf-8',
            )

            all_docs = {
                'codealong/runs-07': {
                    'steps': {
                        'b4': {'backend': 'local', 'secs': 15.0, 'final_val': 2.49, 'final_train': 2.45, 'at': '2026-12-20T00:10:00Z'},
                        'bad_m1': {'backend': 'local', 'secs': 'nan', 'final_val': 'corrupt', 'final_train': 'corrupt'},
                        'skip_colab': {'backend': 'colab', 'secs': 99.0},
                    }
                }
            }

            fake_runner = mock.Mock()
            fake_runner.colab_ledger_path.return_value = ledger
            fake_runner.get_colab_usage.return_value = {'available': True, 'balance': 100.0, 'rate': 2.73, 'active': 1}
            fake_runner.list_colab_assignments.return_value = [{'endpoint': 'ep-paid', 'accelerator': 'L4'}]

            with mock.patch.object(mc, 'COLAB_CLI_DIR', cli_dir):
                comp = mc._read_compute(st, all_docs, runner_mod=fake_runner, refresh_colab=True)

            json.dumps(comp, allow_nan=False)
            self.assertEqual(comp['summary']['codeAlongColabRuns'], 2)
            self.assertAlmostEqual(comp['summary']['codeAlongColabCu'], 0.273, places=3)
            self.assertEqual(comp['summary']['otherColabRuns'], 2)
            self.assertAlmostEqual(comp['summary']['otherColabCu'], 1.32, places=2)
            self.assertEqual(comp['summary']['localM1Runs'], 2)
            self.assertEqual(comp['account']['peakBalance'], 1000.0)
            rw_by_gpu = {r['gpu']: r for r in comp['runway']}
            self.assertAlmostEqual(rw_by_gpu['L4']['hoursLeft'], round(100.0 / 2.73, 1))

            # NaN balance from runner must not emit NaN into JSON or crash runway
            fake_runner.get_colab_usage.return_value = {'available': True, 'balance': float('nan'), 'rate': float('inf'), 'active': 0}
            with mock.patch.object(mc, 'COLAB_CLI_DIR', cli_dir):
                comp_nan = mc._read_compute(st, all_docs, runner_mod=fake_runner, refresh_colab=False)
            json.dumps(comp_nan, allow_nan=False)
            self.assertIsNone(comp_nan['account']['balance'])
            self.assertIsNone(comp_nan['account']['rate'])
            self.assertEqual(comp_nan['runway'], [])

    def test_qa_image_relay_kill_and_cdn_probe_guards(self) -> None:
        # kill_colab_vms with None runner
        self.assertFalse(mc.kill_colab_vms(None)['ok'])

        # get_qa_image path traversal, non-png, symlink escape, and valid png
        with tempfile.TemporaryDirectory() as tmp:
            qa_dir = pathlib.Path(tmp) / 'qa'
            qa_dir.mkdir()
            outside = pathlib.Path(tmp) / 'secret.png'
            outside.write_bytes(b'\x89PNG\r\n\x1a\nSECRET')
            (qa_dir / 'escape.png').symlink_to(outside)
            good = qa_dir / 'check_ok.png'
            good.write_bytes(b'\x89PNG\r\n\x1a\nOK')

            with mock.patch.object(mc, 'QA_DIR', qa_dir):
                for bad in ('../secret.png', 'a/b.png', 'notes.txt', ''):
                    with self.assertRaises(ValueError):
                        mc.get_qa_image(bad)
                with self.assertRaises(FileNotFoundError):
                    mc.get_qa_image('escape.png')
                with self.assertRaises(FileNotFoundError):
                    mc.get_qa_image('missing.png')
                res = mc.get_qa_image('check_ok.png')
                self.assertEqual(res['mime'], 'image/png')
                self.assertTrue(res['b64'])

        # relay_send guards (empty message, leading-dash flag injection)
        with self.assertRaises(ValueError):
            mc.relay_send('   ')
        with tempfile.TemporaryDirectory() as tmp:
            fake_script = pathlib.Path(tmp) / 'session_relay.py'
            fake_script.write_text('# stub\n', encoding='utf-8')
            with (
                mock.patch.object(mc, 'RELAY_SCRIPT', fake_script),
                mock.patch.object(mc, '_run_cmd', return_value=(0, 'ok')) as m_cmd,
            ):
                mc.relay_send('hello', to='--dead')
                called_cmd = m_cmd.call_args[0][0]
                self.assertNotIn('--to', called_cmd)

                mc.relay_send('hello', to='deadbeef')
                called_cmd2 = m_cmd.call_args[0][0]
                self.assertIn('--to', called_cmd2)
                self.assertIn('deadbeef', called_cmd2)

        # probe_cdn_drift on missing & corrupted manifests
        with tempfile.TemporaryDirectory() as tmp:
            dist_dir = pathlib.Path(tmp) / 'dist'
            with mock.patch.object(mc, 'DIST_DIR', dist_dir):
                self.assertFalse(mc.probe_cdn_drift()['checked'])
                mpath = dist_dir / 'cdn' / 'manifest.json'
                mpath.parent.mkdir(parents=True)
                mpath.write_text('{corrupt json', encoding='utf-8')
                res_corrupt = mc.probe_cdn_drift()
                self.assertFalse(res_corrupt['checked'])
                self.assertIn('Invalid', res_corrupt['error'])


class TestCorruptedDataResilience(unittest.TestCase):
    def test_corrupted_local_files_never_crash_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            st = ProgressStore(tmp_p / 'store')

            # Corrupted mission_control.json (truncated JSON)
            (tmp_p / 'store' / 'mission_control.json').write_text('{"broken": ', encoding='utf-8')
            self.assertEqual(mc.load_decisions(st), {})
            # Non-dict JSON root
            (tmp_p / 'store' / 'mission_control.json').write_text('["list-root"]', encoding='utf-8')
            self.assertEqual(mc.load_decisions(st), {})

            # Corrupted progress docs in store
            st.set('codealong/results-07', {'steps': {'b4': {'pass': 'bad', 'total': None, 'secs': 'nan'}}})
            st.set('codealong/grade-07', {'passed': 'bad', 'total': 'bad', 'steps': {'b4': 'not-a-dict'}})
            st.set('codealong/runs-07', {'steps': {'b4': {'secs': 'bad', 'final_val': 'bad', 'ticks': ['bad', {'step': 'x', 'train': None}]}}})

            # Corrupted sibling relay cache
            relay_dir = tmp_p / 'relay' / 'code-along-test'
            relay_dir.mkdir(parents=True)
            (relay_dir / 'beacons.json').write_text('["not-a-dict"]', encoding='utf-8')
            (relay_dir / 'claims.json').write_text('{"f.py": {"expires": "not-a-float"}}', encoding='utf-8')
            (relay_dir / 'messages.jsonl').write_text(
                '{bad json\n'
                '["list-line"]\n'
                + json.dumps({'from': '12345678', 'to': 'all', 'text': 'good msg', 'ts': 'bad'}) + '\n',
                encoding='utf-8',
            )

            # Corrupted Manim manifest
            manim_dir = tmp_p / 'manim'
            manim_dir.mkdir()
            (manim_dir / 'v07_bad1.json').write_text('{broken', encoding='utf-8')
            (manim_dir / 'v07_bad2.json').write_text('["not-a-dict"]', encoding='utf-8')
            (manim_dir / 'v07_bad3.json').write_text(
                json.dumps({'step': '7:a1', 'bytes': 'nan', 'duration': 'bad'}),
                encoding='utf-8',
            )

            with (
                mock.patch.object(mc, 'RELAY_CACHE_ROOT', tmp_p / 'relay'),
                mock.patch.object(mc, 'MANIM_DIR', manim_dir),
                mock.patch.object(mc, 'MODDED_DIR', tmp_p / 'no_modded'),
                mock.patch.object(mc, 'ML_WIKI_DIR', tmp_p / 'no_wiki'),
                mock.patch.object(mc, 'COLAB_CLI_DIR', tmp_p / 'no_colab'),
            ):
                snap = mc.get_snapshot(st, runner_mod=None, include_cdn_probe=False)

            json.dumps(snap, allow_nan=False)
            self.assertEqual(len(snap['siblings']['handoffs']), 1)
            self.assertEqual(snap['siblings']['handoffs'][0]['text'], 'good msg')
            self.assertEqual(snap['manim']['summary']['total'], 1)
            self.assertEqual(snap['manim']['pilots'][0]['duration'], 0.0)


class TestMissionControlJsSmoke(unittest.TestCase):
    def test_all_ui_js_files_pass_node_check(self) -> None:
        ui_dir = ROOT / 'src' / 'ui'
        js_files = sorted(ui_dir.glob('*.js'))
        self.assertGreaterEqual(len(js_files), 3)
        for jf in js_files:
            proc = subprocess.run(['node', '--check', str(jf)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f'node --check failed for {jf.name}: {proc.stderr}')

    def test_mission_control_js_vm_render_xss_nan_and_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st = ProgressStore(tmp)
            real_snap = mc.get_snapshot(st, runner_mod=None, include_cdn_probe=False)

        xss = '<img src=x onerror=alert(1)>'
        edge_snap = {
            'ts': f'2026-12-20 {xss}',
            'totals': {'passed': 0, 'total': 0, 'reqPassed': 0, 'reqTotal': 0, 'optPassed': 0, 'optTotal': 0, 'pct': 0},
            'chapters': [
                {'n': 7, 'title': f'GPT {xss}', 'passed': 0, 'total': 0, 'reqPassed': 0, 'reqTotal': 0, 'optPassed': 0, 'optTotal': 0, 'graded': None, 'gradeAt': xss, 'kb': 0, 'panels': 0, 'status': 'queued', 'unpassed': []},
            ],
            'v7Steps': [],
            'runsV7': [{'id': 'b4', 'label': xss, 'secs': 0, 'train': 0, 'val': 0, 'maxStep': 0, 'ticks': [], 'before': xss, 'after': xss}],
            'compute': {
                'account': {'available': False, 'balance': -5, 'rate': 0, 'active': 0, 'eligibleGpus': [xss], 'balanceHistory': []},
                'summary': {'codeAlongColabCu': 0, 'codeAlongColabRuns': 0, 'codeAlongColabSecs': 0, 'otherColabCu': 0, 'otherColabRuns': 0, 'otherColabSecs': 0, 'localM1Runs': 0, 'localM1Secs': 0, 'todayCu': 0, 'mtdCu': 0},
                'runway': [{'gpu': 'A100', 'eligible': True, 'rateHr': 11.77, 'rateSource': 'est', 'hoursLeft': 0}],
                'byGpu': [],
                'sessions': [],
            },
            'manim': {
                'rendering': False,
                'pilots': [{'slug': f'v07_{xss}', 'chapter': 'v07', 'step': '7:a1', 'title': xss, 'duration': 0, 'width': 1280, 'height': 720, 'fps': 60, 'bytes': 0, 'ttsEngine': xss, 'beats': [{'index': 1, 'title': xss, 'caption': xss, 'start': None, 'end': None}], 'microbeats': []}],
                'summary': {'total': 0, 'totalMib': 0, 'totalMinutes': 0, 'byChapter': {}, 'phase2Queue': [], 'phase2Total': 0},
                'qaDir': '/tmp/qa_v4',
                'qaFiles': [],
            },
            'speedrun': {
                'head': xss,
                'repoPath': '/tmp/repo',
                'dirtyCount': 0,
                'runners': [],
                'records': {
                    't1': [{'num': 1, 'sec': 0, 'desc': xss, 'date': xss, 'pr': None, 'who': xss, 'cat': 'opt', 'v11': None, 'stepRef': None, 'log': None}],
                    't2': [{'num': 1, 'sec': None, 'desc': xss, 'date': '-', 'pr': None, 'who': xss, 'cat': 'arch', 'v11': None, 'stepRef': None, 'log': None}],
                    't3': [{'num': 1, 'steps': 0, 'record': True, 'evidence': xss, 'desc': xss, 'date': xss, 'pr': None, 'who': xss, 'cat': 'opt', 'v11': None, 'stepRef': None, 'log': None}],
                },
                'counts': {'t1': 1, 't2': 1, 't3': 1, 'total': 3, 'v11Mapped': 0, 't1Mapped': 0},
            },
            'ops': {'head': xss, 'modified': [], 'untracked': [], 'totalIns': 0, 'totalDel': 0, 'appHtmlMib': 0.5, 'appCapMib': 0, 'diskFreeGib': 10, 'diskUsedPct': 50},
            'decisions': {},
            'drills': {'pbs': {'muon': 60}, 'history': [{'id': xss, 'score': xss, 'elapsed': 0, 'par': 120, 'at': xss}]},
        }

        mc_js = (ROOT / 'src' / 'ui' / 'mission_control.js').read_text(encoding='utf-8')
        harness = r"""
const vm = require('vm');
const fs = require('fs');

const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const TABS = ['overview', 'gpt-lab', 'compute', 'speedrun', 'drills', 'manim', 'ops'];

function makeNode(id) {
  return {
    id: id || '',
    hidden: false,
    innerHTML: '',
    textContent: '',
    value: '',
    style: {},
    dataset: {},
    className: '',
    classList: { _s: new Set(), add(c){this._s.add(c);}, remove(c){this._s.delete(c);} },
    _listeners: {},
    addEventListener(ev, fn) { (this._listeners[ev] = this._listeners[ev] || []).push(fn); },
    querySelector(sel) { return this._bySel && this._bySel[sel] || null; },
    querySelectorAll(sel) { return (this._allSel && this._allSel[sel]) || []; },
    focus() {},
    scrollIntoView() {},
  };
}

function runWithSnap(snap, label) {
  const root = makeNode('mc-root');
  const mainEl = makeNode('main');
  const toastEl = makeNode('mc-toast');
  let saveCalls = 0;

  const ctx = {
    console,
    Math, Number, String, Boolean, Array, Object, Set, Map, JSON, RegExp, Date, Error, Promise,
    setTimeout: () => 1,
    clearTimeout: () => {},
    setInterval: () => 1,
    clearInterval: () => {},
    navigator: { clipboard: { writeText: async () => {} } },
    document: {
      visibilityState: 'visible',
      activeElement: null,
      getElementById(id) {
        if (id === 'mc-root') return root;
        if (id === 'mc-toast') return toastEl;
        return null;
      },
      querySelector(sel) { return sel === 'main' ? mainEl : null; },
    },
    window: {},
  };
  ctx.window = ctx;
  ctx.window.__CA_BRIDGE__ = {
    mcSnapshot: async () => snap,
    mcSaveDecision: async (id, choice, note) => {
      saveCalls++;
      return { ok: true, decisions: snap.decisions || {}, drills: snap.drills || { pbs: {}, history: [] } };
    },
  };

  vm.createContext(ctx);
  vm.runInContext(payload.code, ctx, { filename: 'mission_control.js' });

  const results = {};
  const runAsync = async () => {
    for (const tab of TABS) {
      ctx.window.__CA_MC__.open(tab);
      await new Promise(r => setImmediate(r));
      const html = root.innerHTML;
      if (!html || html.length < 100) throw new Error(`${label}/${tab}: empty HTML`);
      if (/\bNaN\b|\bInfinity\b/.test(html)) {
        const m = html.match(/.{0,40}(\bNaN\b|\bInfinity\b).{0,40}/);
        throw new Error(`${label}/${tab}: NaN/Infinity in HTML: ${m && m[0]}`);
      }
      if (label === 'edge' && html.includes('<img src=x onerror=alert(1)>')) {
        throw new Error(`${label}/${tab}: Unescaped XSS payload in HTML!`);
      }
      results[tab] = html.length;
    }
    ctx.window.__CA_MC__.close();
    return results;
  };
  return runAsync();
}

(async () => {
  const realRes = await runWithSnap(payload.realSnap, 'real');
  const edgeRes = await runWithSnap(payload.edgeSnap, 'edge');
  console.log(JSON.stringify({ ok: true, real: realRes, edge: edgeRes }));
})().catch(err => {
  console.error(err && err.stack || String(err));
  process.exit(1);
});
"""
        proc = subprocess.run(
            ['node', '-e', harness],
            input=json.dumps({'code': mc_js, 'realSnap': real_snap, 'edgeSnap': edge_snap}),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f'Node VM smoke failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}')
        out = json.loads(proc.stdout.strip())
        self.assertTrue(out['ok'])
        self.assertEqual(len(out['real']), 7)
        self.assertEqual(len(out['edge']), 7)

    def test_mission_control_js_pb_merge_and_track_switching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st = ProgressStore(tmp)
            real_snap = mc.get_snapshot(st, runner_mod=None, include_cdn_probe=False)
        mc_js = (ROOT / 'src' / 'ui' / 'mission_control.js').read_text(encoding='utf-8')
        harness = r"""
const vm = require('vm');
const fs = require('fs');
const payload = JSON.parse(fs.readFileSync(0, 'utf8'));

function makeNode(id) {
  return {
    id: id || '',
    hidden: false,
    innerHTML: '',
    textContent: '',
    value: '',
    style: {},
    dataset: {},
    className: '',
    classList: { _s: new Set(), add(c){this._s.add(c);}, remove(c){this._s.delete(c);} },
    _listeners: {},
    addEventListener(ev, fn) { (this._listeners[ev] = this._listeners[ev] || []).push(fn); },
    querySelector(sel) { return (this._bySel && this._bySel[sel]) || null; },
    querySelectorAll(sel) { return (this._allSel && this._allSel[sel]) || []; },
    focus() {},
    scrollIntoView() {},
  };
}

const root = makeNode('mc-root');
const mainEl = makeNode('main');
const toastEl = makeNode('mc-toast');

// Track button mocks for speedrun tab switching
const t2Btn = makeNode('t2'); t2Btn.dataset.museumTrack = 't2';
const t3Btn = makeNode('t3'); t3Btn.dataset.museumTrack = 't3';
const drillStartBtn = makeNode('mc-drill-start');
const drillScoreBtn = makeNode('score5'); drillScoreBtn.dataset.drillScore = '5';
const gpuStartBtn = makeNode('mc-gpu-start');
const gpuModeSel = makeNode('mc-gpu-mode'); gpuModeSel.value = 'modal';

root._allSel = {
  '[data-museum-track]': [t2Btn, t3Btn],
  '[data-drill-score]': [drillScoreBtn],
};
root._bySel = {
  '#mc-drill-start': drillStartBtn,
  '#mc-gpu-start': gpuStartBtn,
  '#mc-gpu-mode': gpuModeSel,
};

const snap1 = JSON.parse(JSON.stringify(payload.realSnap));
snap1.drills = { pbs: { muon: 95 }, history: [] };
const snap2 = JSON.parse(JSON.stringify(payload.realSnap));
snap2.drills = { pbs: { muon: 60 }, history: [] };

let snapSeq = 0;
let intervalCb = null;
const ctx = {
  console,
  Math, Number, String, Boolean, Array, Object, Set, Map, JSON, RegExp, Date, Error, Promise,
  setTimeout: () => 1,
  clearTimeout: () => {},
  setInterval: (fn, ms) => { if (ms === 500 || ms === 1000) intervalCb = fn; return 1; },
  clearInterval: () => { intervalCb = null; },
  navigator: { clipboard: { writeText: async () => {} } },
  document: {
    visibilityState: 'visible',
    activeElement: null,
    getElementById(id) {
      if (id === 'mc-root') return root;
      if (id === 'mc-toast') return toastEl;
      return null;
    },
    querySelector(sel) { return sel === 'main' ? mainEl : null; },
  },
  window: {},
};
ctx.window = ctx;
ctx.window.__CA_BRIDGE__ = {
  mcSnapshot: async () => (snapSeq++ === 0 ? snap1 : snap2),
  mcSaveDecision: async () => ({ ok: true, decisions: {}, drills: { pbs: { muon: 60 }, history: [] } }),
};

vm.createContext(ctx);
vm.runInContext(payload.code, ctx, { filename: 'mission_control.js' });

(async () => {
  // 1. Open drills with snap1 (PB 95s -> 01:35), then refresh with snap2 (PB 60s -> 01:00)
  ctx.window.__CA_MC__.open('drills');
  await new Promise(r => setImmediate(r));
  if (!root.innerHTML.includes('01:35')) throw new Error('Expected initial PB 01:35');

  // Start drill timer, then switch to compute tab and refresh -> must still render snap2!
  const startFns = drillStartBtn._listeners.click || [];
  startFns[startFns.length - 1]();
  ctx.window.__CA_MC__.open('compute');
  await new Promise(r => setImmediate(r));
  if (!root.innerHTML.includes('Subscription Plan')) throw new Error('Compute tab failed to render while drill timer active');

  // Return to drills -> better server PB 60s (01:00) must win over 95s (01:35)
  ctx.window.__CA_MC__.open('drills');
  await new Promise(r => setImmediate(r));
  if (!root.innerHTML.includes('01:00')) throw new Error('Expected better server PB 01:00 to beat local 01:35');

  // 2. Speedrun track switching t1 -> t2 -> t3 with zero NaN/Infinity
  ctx.window.__CA_MC__.open('speedrun');
  await new Promise(r => setImmediate(r));
  if (!root.innerHTML.includes('Track 1 (94)')) throw new Error('Missing Track 1 (94)');
  t2Btn._listeners.click[t2Btn._listeners.click.length - 1]();
  if (/\bNaN\b|\bInfinity\b/.test(root.innerHTML)) throw new Error('NaN in t2 view');
  t3Btn._listeners.click[t3Btn._listeners.click.length - 1]();
  if (/\bNaN\b|\bInfinity\b/.test(root.innerHTML)) throw new Error('NaN in t3 view');

  // 3. GPU sim pause chip persists on re-render + mode switch keeps step <= cfg.total
  ctx.window.__CA_MC__.open('gpt-lab');
  await new Promise(r => setImmediate(r));
  const gpuStartFns = gpuStartBtn._listeners.click || [];
  gpuStartFns[gpuStartFns.length - 1](); // start
  for (let i = 0; i < 5; i++) { if (intervalCb) intervalCb(); }
  gpuStartFns[gpuStartFns.length - 1](); // pause
  ctx.window.__CA_MC__.open('gpt-lab'); // re-render while paused
  await new Promise(r => setImmediate(r));
  if (!root.innerHTML.includes('SIM PAUSED')) {
    throw new Error('Expected SIM PAUSED chip to persist across re-render');
  }
  const changeFns = gpuModeSel._listeners.change || [];
  changeFns[changeFns.length - 1](); // switch to modal (total 510)
  const stepMatch = root.innerHTML.match(/id="mc-gpu-step"[^>]*>(\d+)</);
  if (!stepMatch || Number(stepMatch[1]) > 510) {
    throw new Error('GPU step exceeded modal total 510: ' + (stepMatch && stepMatch[1]));
  }
  ctx.window.__CA_MC__.close();
  console.log(JSON.stringify({ ok: true, clampedStep: Number(stepMatch[1]) }));
})().catch(err => {
  console.error(err && err.stack || String(err));
  process.exit(1);
});
"""
        proc = subprocess.run(
            ['node', '-e', harness],
            input=json.dumps({'code': mc_js, 'realSnap': real_snap}),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f'Node VM interactive check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}')
        self.assertTrue(json.loads(proc.stdout.strip())['ok'])

    def test_step_catalog_reloads_stale_ca_lib_module(self) -> None:
        # Regression: a long-lived MCP server with an old ca_lib.Video.__init__ must reload ca_lib
        # before reloading steps/v10..v12.py instead of raising TypeError on unexpected kwarg 'track'.
        import sys
        steps_dir = str(ROOT / 'steps')
        if steps_dir not in sys.path:
            sys.path.insert(0, steps_dir)
        import ca_lib
        orig_video = ca_lib.Video
        try:
            class StaleVideo:
                def __init__(self, n, vid, title, folder):
                    raise TypeError("Video.__init__() got an unexpected keyword argument 'track'")
            ca_lib.Video = StaleVideo
            mc._STEPS_CACHE['sig'] = None
            mc._STEPS_CACHE['videos'] = None
            catalog = mc._load_step_catalog()
            self.assertEqual(len(catalog), 14)
            self.assertEqual([c['n'] for c in catalog], list(range(1, 15)))
            self.assertEqual(catalog[9]['track'], 'curriculum')
            self.assertEqual(catalog[10]['track'], 'curriculum')
            self.assertEqual(catalog[11]['track'], 'curriculum')
            self.assertEqual(catalog[12]['track'], 'speedrun')
            self.assertEqual(catalog[13]['track'], 'speedrun')
        finally:
            if getattr(ca_lib, 'Video', None) is not orig_video:
                import importlib
                importlib.reload(ca_lib)


if __name__ == '__main__':
    unittest.main(verbosity=2)
