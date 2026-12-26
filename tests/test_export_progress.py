#!/usr/bin/env python3
"""Unit tests for scripts/export_progress.py (sanitized public PROGRESS.json exporter)."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / 'src'
SCRIPTS = ROOT / 'scripts'
for p in (str(SRC), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import export_progress as ep

import mission_control as mc
from store import ProgressStore


class TestExportProgress(unittest.TestCase):
    def test_empty_store_discovers_all_chapters_and_splits_tracks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st = ProgressStore(tmp)
            snap = ep.build_progress_snapshot(st, generated_at='2026-12-26T00:00:00Z')
            raw = json.dumps(snap, allow_nan=False)
            self.assertGreater(len(raw), 500)
            self.assertEqual(snap['schemaVersion'], 1)
            self.assertEqual(snap['generatedAt'], '2026-12-26T00:00:00Z')
            self.assertEqual(len(snap['videos']), 14)

            cur = [v for v in snap['videos'].values() if v['track'] == 'curriculum']
            sr = [v for v in snap['videos'].values() if v['track'] == 'speedrun']
            self.assertEqual(len(cur), 12)
            self.assertEqual(len(sr), 2)
            self.assertEqual(snap['videos']['v13'].get('badge'), 'T1')
            self.assertEqual(snap['videos']['v14'].get('badge'), 'T3')

            t_all = snap['totals']['all']
            t_cur = snap['totals']['curriculum']
            t_sr = snap['totals']['speedrun']
            self.assertEqual(t_all['total'], t_cur['total'] + t_sr['total'])
            self.assertEqual(t_all['reqTotal'], t_cur['reqTotal'] + t_sr['reqTotal'])
            self.assertEqual(t_all['optTotal'], t_cur['optTotal'] + t_sr['optTotal'])
            self.assertEqual(t_all['passed'], 0)
            self.assertEqual(snap['nextStep']['video'], 'v01')
            self.assertEqual(snap['nextStep']['step'], 'a1')
            self.assertTrue(all(v['status'] == 'new' for v in snap['videos'].values()))

    def test_merges_results_and_grade_and_supports_summary_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st = ProgressStore(tmp)
            catalog = {c['n']: c for c in mc._load_step_catalog()}

            # v01: summary-only legacy grade doc (empty steps dict)
            v1_req = [s for s in catalog[1]['steps'] if not s.get('optional')]
            st.set(
                'codealong/grade',
                {
                    'at': '2026-11-30T17:56:40Z',
                    'passed': len(v1_req),
                    'total': len(v1_req),
                    'steps': {},
                },
            )

            # v03: all required steps pass in grade, optional steps unpassed -> status == 'done'
            v3_req = [s['id'] for s in catalog[3]['steps'] if not s.get('optional')]
            st.set(
                'codealong/grade-03',
                {
                    'at': '2026-12-01T00:00:00Z',
                    'passed': len(v3_req),
                    'total': len(v3_req),
                    'steps': {sid: {'pass': 3, 'total': 3, 'ok': True} for sid in v3_req},
                },
            )

            # v09: grade says a1 ok, f5b not ok; results has newer passing f5b (4/4) & h1 (4/4)
            st.set(
                'codealong/grade-09',
                {
                    'at': '2026-12-18T06:21:23Z',
                    'passed': 1,
                    'total': 2,
                    'steps': {
                        'a1': {'pass': 4, 'total': 4, 'ok': True},
                        'f5b': {'pass': 0, 'total': 0, 'ok': False},
                    },
                },
            )
            st.set(
                'codealong/results-09',
                {
                    'steps': {
                        'f5b': {'pass': 4, 'total': 4, 'at': '2026-12-21T13:25:00Z'},
                        'h1': {'pass': 4, 'total': 4, 'at': '2026-12-21T13:25:48Z'},
                        'h2': {'pass': 1, 'total': 3, 'at': '2026-12-21T13:30:00Z'},
                    }
                },
            )
            st.set(
                'codealong/code-09',
                {
                    'at': '2026-12-21T13:30:00Z',
                    'code': {'a1': 'x = 1', 'h2': 'path = "/Users/secretuser/file.txt"\n'},
                    'local': {'h1': 'y = 2'},
                },
            )

            snap = ep.build_progress_snapshot(st)
            self.assertEqual(snap['videos']['v01']['status'], 'done')
            self.assertEqual(snap['videos']['v01']['reqPassed'], len(v1_req))
            self.assertIsNone(snap['videos']['v01']['nextStep'])

            self.assertEqual(snap['videos']['v03']['status'], 'done')
            self.assertEqual(snap['videos']['v03']['optPassed'], 0)
            self.assertGreater(snap['videos']['v03']['optTotal'], 0)

            v9 = snap['videos']['v09']
            self.assertEqual(v9['status'], 'prog')
            self.assertTrue(v9['steps']['a1']['ok'])
            self.assertTrue(v9['steps']['f5b']['ok'])
            self.assertEqual(v9['steps']['f5b']['passedChecks'], 4)
            self.assertEqual(v9['steps']['f5b']['totalChecks'], 4)
            self.assertTrue(v9['steps']['h1']['ok'])
            self.assertFalse(v9['steps']['h2']['ok'])
            self.assertEqual(v9['steps']['h2']['passedChecks'], 1)
            self.assertEqual(v9['steps']['h2']['totalChecks'], 3)
            self.assertTrue(v9['steps']['h2']['hasCode'])
            self.assertNotIn('code', v9['steps']['h2'])
            self.assertNotIn('code', v9['steps']['a1'])
            self.assertEqual(v9['updatedAt'], '2026-12-21T13:30:00Z')
            self.assertEqual(v9['nextStep'], 'a2')

            # Opt-in --include-active-code attaches scrubbed code ONLY to unfinished steps
            snap_code = ep.build_progress_snapshot(st, include_active_code=True)
            v9_c = snap_code['videos']['v09']
            self.assertNotIn('code', v9_c['steps']['a1'])
            self.assertNotIn('code', v9_c['steps']['h1'])
            self.assertIn('code', v9_c['steps']['h2'])
            self.assertNotIn('/Users/secretuser', v9_c['steps']['h2']['code'])
            self.assertIn('~/file.txt', v9_c['steps']['h2']['code'])

    def test_sanitizes_runs_decisions_drills_and_ignores_phone_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            st = ProgressStore(tmp_path)
            # Sensitive file that must never be read or leaked
            (tmp_path / '.phone_token').write_text('super-secret-phone-token-xyz\n', encoding='utf-8')

            st.set(
                'codealong/runs-07',
                {
                    'steps': {
                        'i6': {
                            'at': '2026-12-08T14:28:59.344Z',
                            'secs': 1128.4,
                            'backend': 'colab',
                            'gpu': 'L4',
                            'cu_spent': 0.83,
                            'cu_measured': True,
                            'cu_before': 1011.89,
                            'cu_after': 1011.06,
                            'label': 'Full GPT (GPU)',
                            'ticks': [
                                {'step': 0, 'max_iters': 5000, 'train': 4.22, 'val': 4.23},
                                {'step': 3000, 'max_iters': 5000, 'train': 1.06, 'val': 1.4796},
                                {'step': 4999, 'max_iters': 5000, 'train': 0.85, 'val': 1.5672},
                            ],
                            'sample': {'before': 'raw before', 'after': 'raw after'},
                            'final_train': 0.8531,
                            'final_val': 1.5672,
                        },
                        'b4': {
                            'at': '2026-12-08T11:00:30.358Z',
                            'secs': 16.02,
                            'backend': 'local',
                            'gpu': None,
                            'label': 'Bigram',
                            'ticks': [
                                {'step': 0, 'max_iters': 3000, 'train': 4.73, 'val': 4.72},
                                {'step': 2999, 'max_iters': 3000, 'train': 2.46, 'val': 2.4903},
                            ],
                            'final_train': 2.4611,
                            'final_val': 2.4903,
                        },
                    }
                },
            )

            mc.save_decision(
                st,
                'speedrun_entry',
                'Smoke Test Track 3',
                note='PRIVATE NOTE /Users/fang/secret AIzaSyD1234567890123456789012345',
            )
            mc.save_decision(
                st,
                'drill_v07_attn',
                '5/5 (42s)',
                note=json.dumps({'score': 5, 'elapsed': 42, 'par': 60}),
            )

            snap = ep.build_progress_snapshot(st)
            serialized = json.dumps(snap, indent=2, allow_nan=False)

            # Catalog ordering: b4 before i6
            self.assertEqual([r['step'] for r in snap['trainingRuns']], ['b4', 'i6'])
            r_i6 = snap['trainingRuns'][1]
            self.assertEqual(r_i6['bestValLoss'], 1.4796)
            self.assertEqual(r_i6['finalValLoss'], 1.5672)
            self.assertEqual(r_i6['steps'], 5000)
            self.assertEqual(r_i6['backend'], 'colab')
            self.assertEqual(r_i6['gpu'], 'L4')
            for forbidden in ('cu_before', 'cu_after', 'cu_spent', 'cu_measured', 'ticks', 'sample'):
                self.assertNotIn(forbidden, r_i6)

            # Decisions keep choice + at only; free-text note is stripped completely
            self.assertEqual(list(snap['decisions'].keys()), ['speedrun_entry'])
            self.assertEqual(snap['decisions']['speedrun_entry']['choice'], 'Smoke Test Track 3')
            self.assertNotIn('note', snap['decisions']['speedrun_entry'])

            # Drills exported cleanly
            self.assertEqual(snap['drills']['pbs'], {'v07_attn': 42})
            self.assertEqual(snap['drills']['totalAttempts'], 1)
            self.assertEqual(snap['drills']['perfectCount'], 1)

            # Zero secret or path leakage anywhere in JSON
            for needle in ('PRIVATE NOTE', '/Users/', 'AIzaSy', 'super-secret-phone-token', 'cu_before', 'raw after'):
                self.assertNotIn(needle, serialized)

    def test_cli_write_and_check_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            data_dir = tmp_path / 'data'
            out_path = tmp_path / 'PROGRESS.json'
            st = ProgressStore(data_dir)
            st.set('codealong/code-10', {'code': {'a1': 'pass\n'}, 'at': '2026-12-26T00:00:00Z'})

            # --check fails before file exists
            self.assertEqual(ep.main(['--data-dir', str(data_dir), '--output', str(out_path), '--check']), 1)

            # Export succeeds
            self.assertEqual(ep.main(['--data-dir', str(data_dir), '--output', str(out_path)]), 0)
            self.assertTrue(out_path.is_file())

            # --check succeeds immediately (even if generatedAt differs)
            data = json.loads(out_path.read_text(encoding='utf-8'))
            data['generatedAt'] = '2020-01-01T00:00:00Z'
            out_path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
            self.assertEqual(ep.main(['--data-dir', str(data_dir), '--output', str(out_path), '--check']), 0)

            # Mutating progress makes --check detect staleness
            st.set('codealong/results-10', {'steps': {'a1': {'pass': 2, 'total': 2}}})
            self.assertEqual(ep.main(['--data-dir', str(data_dir), '--output', str(out_path), '--check']), 1)


if __name__ == '__main__':
    unittest.main()
