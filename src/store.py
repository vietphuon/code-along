"""Atomic, file-locked local JSON document store for Code-Along progress.

Shared between the Antigravity MCP App server and the on-demand iPhone LAN server.
Documents use the same keys as the legacy Claude Artifact DB:
  - codealong/code, codealong/grade, codealong/results (Video 1)
  - codealong/code-02 .. codealong/code-12 (02-10 lessons, 11-12 speedrun tracks)
  - codealong/grade-02 .. codealong/grade-12
  - codealong/results-02 .. codealong/results-12
  - codealong/runs, codealong/runs-02 .. codealong/runs-12 (personal training curves)
"""
from __future__ import annotations

import fcntl
import json
import os
import pathlib
import re
import tempfile
from typing import Any

KEY_RE = re.compile(r'^codealong/(code|grade|results|runs)(?:-(?:0[2-9]|1[0-9]))?$')


def default_data_dir() -> pathlib.Path:
    env = os.environ.get('CODEALONG_DATA_DIR')
    if env:
        return pathlib.Path(env).expanduser().resolve()
    return pathlib.Path(__file__).resolve().parent.parent / 'data'


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class ProgressStore:
    def __init__(self, data_dir: pathlib.Path | str | None = None):
        self.root = pathlib.Path(data_dir) if data_dir is not None else default_data_dir()
        self.docs_dir = self.root / 'docs'
        self.lock_path = self.root / '.store.lock'
        self.docs_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> pathlib.Path:
        if not isinstance(key, str) or not KEY_RE.fullmatch(key):
            raise ValueError(f'Invalid document key: {key!r}')
        safe_name = key.replace('/', '__') + '.json'
        return self.docs_dir / safe_name

    def _read_unlocked(self, p: pathlib.Path) -> dict[str, Any] | None:
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding='utf-8'))

    def _write_atomic_unlocked(self, p: pathlib.Path, data: dict[str, Any]) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=p.name + '.', suffix='.tmp', dir=str(p.parent))
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                f.write('\n')
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, p)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def get(self, key: str) -> dict[str, Any] | None:
        p = self._path(key)
        with open(self.lock_path, 'a+') as lf:
            fcntl.flock(lf, fcntl.LOCK_SH)
            try:
                return self._read_unlocked(p)
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)

    def set(self, key: str, value: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError('Document value must be an object.')
        p = self._path(key)
        with open(self.lock_path, 'a+') as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                self._write_atomic_unlocked(p, value)
                return value
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)

    def update(self, key: str, patch: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(patch, dict):
            raise ValueError('Patch must be an object.')
        p = self._path(key)
        with open(self.lock_path, 'a+') as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                cur = self._read_unlocked(p) or {}
                merged = _deep_merge(cur, patch)
                self._write_atomic_unlocked(p, merged)
                return merged
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)

    def list_all(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        with open(self.lock_path, 'a+') as lf:
            fcntl.flock(lf, fcntl.LOCK_SH)
            try:
                for p in sorted(self.docs_dir.glob('codealong__*.json')):
                    key = p.stem.replace('__', '/')
                    if KEY_RE.fullmatch(key):
                        out[key] = json.loads(p.read_text(encoding='utf-8'))
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)
        return out
