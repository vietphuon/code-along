"""Import saved Code-Along progress into ~/code/code-along/data/.

Supports:
1. Full Claude Artifact DB export JSON ({docs: {"codealong/code": ..., ...}})
2. Legacy local backups in ~/code/_notes/codealong/backup-*.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from store import KEY_RE, ProgressStore


def _newer_or_missing(existing: dict | None, incoming: dict) -> bool:
    if not existing:
        return True
    old_at = str(existing.get('at') or '')
    new_at = str(incoming.get('at') or '')
    return new_at >= old_at


def import_export_file(store: ProgressStore, path: pathlib.Path, force: bool = False) -> list[str]:
    raw = json.loads(path.read_text(encoding='utf-8'))
    docs = raw.get('docs') if isinstance(raw, dict) and isinstance(raw.get('docs'), dict) else raw
    if not isinstance(docs, dict):
        raise ValueError(f'Expected JSON object of docs in {path}')
    imported: list[str] = []
    for key, val in sorted(docs.items()):
        if not KEY_RE.fullmatch(key) or not isinstance(val, dict):
            continue
        cur = store.get(key)
        if force or _newer_or_missing(cur, val):
            store.update(key, val) if key.startswith('codealong/code') or key.startswith('codealong/results') else store.set(key, val)
            imported.append(key)
    return imported


def import_legacy_backups(store: ProgressStore, backup_dir: pathlib.Path, force: bool = False) -> list[str]:
    mapping = [
        ('backup-code-05-2026-11-25.json', 'codealong/code-05'),
        ('backup-results-05-2026-11-25.json', 'codealong/results-05'),
        ('backup-code-06-v103-phone-2026-11-26.json', 'codealong/code-06'),
    ]
    imported: list[str] = []
    for fname, key in mapping:
        p = backup_dir / fname
        if not p.is_file():
            continue
        val = json.loads(p.read_text(encoding='utf-8'))
        cur = store.get(key)
        if force or _newer_or_missing(cur, val):
            store.update(key, val)
            imported.append(f'{key} <- {fname}')
    return imported


def main() -> int:
    ap = argparse.ArgumentParser(description='Import Code-Along progress JSON into local ProgressStore.')
    ap.add_argument('export_json', nargs='?', help='Path to codealong-claude-export.json')
    ap.add_argument('--legacy-backups', action='store_true', help='Also import Video 5 & 6 backups from ~/code/_notes/codealong/')
    ap.add_argument('--force', action='store_true', help='Merge even if incoming timestamp is older')
    args = ap.parse_args()

    store = ProgressStore()
    if args.legacy_backups:
        done = import_legacy_backups(store, pathlib.Path.home() / 'code/_notes/codealong', force=args.force)
        print('Legacy backups:', ', '.join(done) if done else 'none imported (already up to date)')
    if args.export_json:
        p = pathlib.Path(args.export_json).expanduser().resolve()
        done = import_export_file(store, p, force=args.force)
        print(f'Export {p.name}:', ', '.join(done) if done else 'no newer docs')
    if not args.legacy_backups and not args.export_json:
        ap.print_help()
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
