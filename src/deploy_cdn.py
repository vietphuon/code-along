#!/usr/bin/env python3
"""Stage dist/cdn/ into Cloudflare Build Output Specification v0 and deploy via `cf deploy --prebuilt`."""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CDN_DIR = ROOT / 'dist/cdn'
CF_OUT = ROOT / '.cloudflare/output/v0'
CDN_CONFIG_PATH = ROOT / 'cdn.json'
DEFAULT_WORKER_NAME = 'code-along-assets'
COMPAT_DATE = '2026-12-01'


def stage_output(worker_name: str) -> pathlib.Path:
    if not CDN_DIR.is_dir() or not (CDN_DIR / 'manifest.json').is_file():
        raise FileNotFoundError(f'Missing {CDN_DIR} (run `npm run build` first).')

    if CF_OUT.exists():
        shutil.rmtree(CF_OUT)

    worker_dir = CF_OUT / 'workers/default'
    assets_dir = worker_dir / 'assets'
    worker_dir.mkdir(parents=True, exist_ok=True)

    (CF_OUT / 'config.json').write_text(
        json.dumps({'buildContext': {'isPreview': False}}, indent=2) + '\n',
        encoding='utf-8',
    )
    (worker_dir / 'worker.config.json').write_text(
        json.dumps(
            {
                'name': worker_name,
                'compatibilityDate': COMPAT_DATE,
                'workersDev': True,
                'env': {},
            },
            indent=2,
        )
        + '\n',
        encoding='utf-8',
    )
    shutil.copytree(CDN_DIR, assets_dir)
    return CF_OUT


def main() -> int:
    ap = argparse.ArgumentParser(description='Deploy Code-Along static CDN assets via `cf deploy --prebuilt`.')
    ap.add_argument('--name', default=DEFAULT_WORKER_NAME, help=f'Cloudflare Worker name (default: {DEFAULT_WORKER_NAME})')
    ap.add_argument('--dry-run', action='store_true', help='Validate build output without uploading')
    args = ap.parse_args()

    stage_output(args.name)
    cmd = ['cf', 'deploy', '--prebuilt']
    if args.dry_run:
        cmd.append('--dry-run')

    proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    sys.stdout.write(proc.stdout)
    if proc.returncode != 0:
        return proc.returncode

    if args.dry_run:
        return 0

    urls = re.findall(r'https://[a-zA-Z0-9.-]+\.workers\.dev', proc.stdout)
    if urls:
        origin = urls[-1].rstrip('/')
        CDN_CONFIG_PATH.write_text(
            json.dumps({'workerName': args.name, 'cdnOrigin': origin}, indent=2) + '\n',
            encoding='utf-8',
        )
        print(f'Saved CDN origin to {CDN_CONFIG_PATH}: {origin}')
        subprocess.run([sys.executable, str(ROOT / 'src/build.py'), '--cdn-url', origin], cwd=ROOT, check=True)
    else:
        print('Warning: could not parse *.workers.dev URL from cf deploy output; update cdn.json manually.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
