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


MANIM_RANGE_WORKER_JS = """export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (!url.pathname.startsWith('/manim/')) {
      return env.ASSETS.fetch(request);
    }
    if (request.method === 'OPTIONS') {
      return new Response(null, {
        status: 204,
        headers: {
          'Access-Control-Allow-Origin': '*',
          'Access-Control-Allow-Methods': 'GET, HEAD, OPTIONS',
          'Access-Control-Allow-Headers': 'Range',
          'Access-Control-Max-Age': '86400',
        },
      });
    }
    if (request.method !== 'GET' && request.method !== 'HEAD') {
      return new Response('Method Not Allowed', { status: 405 });
    }

    const assetReq = new Request(url.toString(), { method: 'GET' });
    const assetRes = await env.ASSETS.fetch(assetReq);
    if (!assetRes.ok) {
      return assetRes;
    }

    if (request.method === 'HEAD') {
      const cl = assetRes.headers.get('Content-Length');
      const h = {
        'Content-Type': assetRes.headers.get('Content-Type') || 'video/mp4',
        'Cache-Control': 'public, max-age=31536000, immutable',
        'Access-Control-Allow-Origin': '*',
        'Access-Control-Expose-Headers': 'Content-Range, Content-Length, Accept-Ranges',
        'Accept-Ranges': 'bytes',
      };
      const et = assetRes.headers.get('ETag');
      if (et) h['ETag'] = et;
      if (cl) {
        if (assetRes.body) await assetRes.body.cancel();
        return new Response(null, { status: 200, headers: { ...h, 'Content-Length': cl } });
      }
      const hb = await assetRes.arrayBuffer();
      return new Response(null, { status: 200, headers: { ...h, 'Content-Length': String(hb.byteLength) } });
    }

    const buf = await assetRes.arrayBuffer();
    const total = buf.byteLength;
    const baseHeaders = {
      'Content-Type': assetRes.headers.get('Content-Type') || 'video/mp4',
      'Cache-Control': 'public, max-age=31536000, immutable',
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Expose-Headers': 'Content-Range, Content-Length, Accept-Ranges',
      'Accept-Ranges': 'bytes',
    };
    const etag = assetRes.headers.get('ETag');
    if (etag) baseHeaders['ETag'] = etag;

    const rangeHeader = request.headers.get('Range');
    if (rangeHeader && rangeHeader.startsWith('bytes=')) {
      const spec = rangeHeader.slice(6).split(',')[0].trim();
      const dash = spec.indexOf('-');
      if (dash !== -1) {
        const sStr = spec.slice(0, dash).trim();
        const eStr = spec.slice(dash + 1).trim();
        let start = 0;
        let end = total - 1;
        if (sStr === '') {
          const suffix = Number.parseInt(eStr, 10);
          if (!Number.isFinite(suffix) || suffix <= 0) {
            return new Response(null, { status: 416, headers: { ...baseHeaders, 'Content-Range': `bytes */${total}` } });
          }
          start = Math.max(0, total - suffix);
        } else {
          start = Number.parseInt(sStr, 10);
          end = eStr === '' ? total - 1 : Number.parseInt(eStr, 10);
        }
        if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || start >= total || end < start) {
          return new Response(null, { status: 416, headers: { ...baseHeaders, 'Content-Range': `bytes */${total}` } });
        }
        end = Math.min(end, total - 1);
        const slice = buf.slice(start, end + 1);
        return new Response(slice, {
          status: 206,
          headers: {
            ...baseHeaders,
            'Content-Range': `bytes ${start}-${end}/${total}`,
            'Content-Length': String(slice.byteLength),
          },
        });
      }
    }

    return new Response(buf, {
      status: 200,
      headers: { ...baseHeaders, 'Content-Length': String(total) },
    });
  },
};
"""


def stage_output(worker_name: str) -> pathlib.Path:
    if not CDN_DIR.is_dir() or not (CDN_DIR / 'manifest.json').is_file():
        raise FileNotFoundError(f'Missing {CDN_DIR} (run `npm run build` first).')

    if CF_OUT.exists():
        shutil.rmtree(CF_OUT)

    worker_dir = CF_OUT / 'workers/default'
    bundle_dir = worker_dir / 'bundle'
    assets_dir = worker_dir / 'assets'
    bundle_dir.mkdir(parents=True, exist_ok=True)

    (bundle_dir / 'index.js').write_text(MANIM_RANGE_WORKER_JS, encoding='utf-8')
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
                'manifest': {
                    'type': 'complete',
                    'mainModule': 'index.js',
                    'modules': {'index.js': {'type': 'esm'}},
                },
                'assets': {
                    'runWorkerFirst': ['/manim/*'],
                },
                'env': {
                    'ASSETS': {'type': 'assets'},
                },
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
