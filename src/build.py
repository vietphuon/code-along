#!/usr/bin/env python3
"""Single-source builder for Karpathy Zero to Hero Code-Along.

Produces:
- dist/app.html          -> slim MCP App / LAN shell (~0.48 MiB, strictly < 1.80 MiB)
- dist/cdn/v01.<hash>.js -> minified, content-hashed per-chapter bundles (steps + PANELDATA + 3b1b panels)
- dist/cdn/memes/*       -> static meme assets
- dist/cdn/_headers      -> Cloudflare Workers Static Assets immutable cache + CORS headers
- dist/cdn/manifest.json -> chapter bundle manifest (used by mcp_server.py fallback & tests)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
STEPS_DIR = ROOT / 'steps'
PANELS_DIR = ROOT / 'panels'
MEMES_DIR = ROOT / 'memes'
MANIM_DIR = ROOT / 'assets/manim'
UI_DIR = ROOT / 'src/ui'
DIST_DIR = ROOT / 'dist'
CDN_DIR = DIST_DIR / 'cdn'
CDN_CONFIG_PATH = ROOT / 'cdn.json'
MAX_APP_MIB = 1.80

if str(STEPS_DIR) not in sys.path:
    sys.path.insert(0, str(STEPS_DIR))

import ca_lib  # noqa: E402


def _safe_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')


def _safe_js(code: str) -> str:
    return re.sub(r'(?i)</(script)', r'<\/\1', code)


def _esbuild_bin() -> str:
    local = ROOT / 'node_modules/.bin/esbuild'
    if local.is_file():
        return str(local)
    found = shutil.which('esbuild')
    if found:
        return found
    raise FileNotFoundError('esbuild not found. Run npm install first.')


def _minify(code: str, loader: str) -> str:
    cmd = [_esbuild_bin(), f'--loader={loader}', '--minify']
    if loader == 'js':
        cmd.append('--target=es2022')
    proc = subprocess.run(
        cmd,
        input=code.encode('utf-8'),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f'esbuild minify ({loader}) failed:\n{proc.stderr.decode("utf-8", errors="replace")}')
    return proc.stdout.decode('utf-8').strip()


def load_cdn_origin(cli_override: str | None = None) -> str:
    if cli_override is not None:
        return cli_override.strip().rstrip('/')
    env_url = os.environ.get('CODEALONG_CDN_URL', '').strip()
    if env_url:
        return env_url.rstrip('/')
    if CDN_CONFIG_PATH.is_file():
        try:
            cfg = json.loads(CDN_CONFIG_PATH.read_text(encoding='utf-8'))
        except (json.JSONDecodeError, OSError) as exc:
            raise ValueError(f'Invalid CDN config {CDN_CONFIG_PATH}: {exc}') from exc
        if not isinstance(cfg, dict):
            raise ValueError(f'Invalid CDN config {CDN_CONFIG_PATH}: expected JSON object')
        origin = str(cfg.get('cdnOrigin') or '').strip()
        return origin.rstrip('/')
    return ''


def _load_ref_curve(rel_csv: str, max_points: int = 40) -> list[list]:
    """Read a build-along *_loss.csv file (read-only) into compact [[step, train, val], ...] rows."""
    ba_root = ca_lib.BA.resolve()
    p = (ba_root / rel_csv).resolve()
    if not p.is_relative_to(ba_root) or not p.is_file():
        return []
    rows: list[list] = []
    with p.open('r', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                step_f = float(row['step'])
                tr_f = float(row['train_loss'])
                if not (math.isfinite(step_f) and math.isfinite(tr_f)):
                    continue
                step = int(step_f)
                tr = round(tr_f, 4)
                vl_raw = row.get('val_loss')
                if vl_raw not in (None, ''):
                    vl_f = float(vl_raw)
                    vl = round(vl_f, 4) if math.isfinite(vl_f) else None
                else:
                    vl = None
                rows.append([step, tr, vl])
            except (KeyError, ValueError, TypeError):
                continue
    if max_points <= 0:
        return []
    if max_points == 1 and rows:
        return [rows[0]]
    if len(rows) > max_points:
        idxs = {0, len(rows) - 1}
        span = len(rows) - 1
        for i in range(1, max_points - 1):
            idxs.add(round(i * span / (max_points - 1)))
        rows = [rows[i] for i in sorted(idxs)]
    return rows


def load_videos() -> list[dict]:
    videos = []
    for n in ca_lib.discover_video_numbers(STEPS_DIR):
        mod_name = f'v{n:02d}'
        mod = importlib.reload(sys.modules[mod_name]) if mod_name in sys.modules else importlib.import_module(mod_name)
        vdata = mod.V.data()
        for s in vdata['steps']:
            tm = s.get('train_meta')
            if isinstance(tm, dict) and tm.get('ref_csv'):
                tm['ref_curve'] = _load_ref_curve(str(tm['ref_csv']))
        videos.append(vdata)
    return videos


EXTRA_SIG_NAMES = (
    'all', 'any', 'bytearray', 'bytes', 'chr', 'dict', 'enumerate', 'filter',
    'float', 'getattr', 'hasattr', 'int', 'isinstance', 'len', 'list', 'map',
    'max', 'min', 'open', 'ord', 'print', 'range', 'reversed', 'set', 'sorted',
    'str', 'sum', 'tuple', 'zip',
    '.append', '.count', '.decode', '.encode', '.endswith', '.extend', '.find',
    '.get', '.items', '.join', '.keys', '.lower', '.masked_fill_', '.pop', '.replace', '.sort',
    '.split', '.splitlines', '.startswith', '.strip', '.update', '.upper',
    '.values',
)


def load_sigs(videos: list[dict], refresh: bool = False) -> dict:
    sigs_path = STEPS_DIR / 'sigs.json'
    if refresh or not sigs_path.is_file():
        texts = []
        for v in videos:
            for s in v['steps']:
                texts.extend([
                    s.get('given', ''),
                    s.get('box', ''),
                    s.get('answer', ''),
                    s.get('hint', ''),
                    s.get('holes', ''),
                ])
        names = sorted(set(ca_lib.sig_names(texts)) | set(EXTRA_SIG_NAMES))
        sigs = ca_lib.sig_table(names)
        sigs_path.write_text(json.dumps(sigs, sort_keys=True, ensure_ascii=False) + '\n', encoding='utf-8')
        return sigs
    try:
        sigs = json.loads(sigs_path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f'Invalid signatures file {sigs_path}: {exc}') from exc
    if not isinstance(sigs, dict):
        raise ValueError(f'Invalid signatures file {sigs_path}: expected JSON object')
    return sigs


def _normalize_manim_beats(raw_beats) -> list[dict]:
    if not isinstance(raw_beats, list):
        return []
    clean: list[dict] = []
    for b in raw_beats:
        if not isinstance(b, dict):
            continue
        try:
            start = float(b.get('start', 0))
            end = float(b.get('end', start))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(start) and math.isfinite(end)):
            continue
        start = max(0.0, start)
        end = max(start, end)
        clean.append({
            'title': str(b.get('title') or ''),
            'caption': str(b.get('caption') or ''),
            'start': start,
            'end': end,
        })
    clean.sort(key=lambda b: b['start'])
    return clean


def build_cdn_assets(videos: list[dict], cdn_origin: str) -> list[dict]:
    CDN_DIR.mkdir(parents=True, exist_ok=True)
    # Remove stale chapter bundles before emitting fresh hashed filenames
    for old in CDN_DIR.glob('v[0-9][0-9].*.js'):
        old.unlink()

    # Stage rendered Manim 720p60 MP4s into dist/cdn/manim/ with content-hashed filenames
    cdn_manim = CDN_DIR / 'manim'
    cdn_manim.mkdir(parents=True, exist_ok=True)
    manim_by_video: dict[int, list[dict]] = {}
    current_manim: set[str] = set()
    if MANIM_DIR.is_dir():
        manim_root = MANIM_DIR.resolve()
        for jf in sorted(MANIM_DIR.glob('v[0-9][0-9]_*.json')):
            try:
                meta = json.loads(jf.read_text(encoding='utf-8'))
            except (json.JSONDecodeError, OSError) as exc:
                print(f'Warning: skipping unreadable Manim manifest {jf.name}: {exc}', file=sys.stderr)
                continue
            if not isinstance(meta, dict):
                continue
            video_rel = str(meta.get('video') or '').strip()
            if not video_rel:
                continue
            mp4_src = (manim_root / video_rel).resolve()
            step_key = str(meta.get('step') or '')
            if not mp4_src.is_relative_to(manim_root) or not mp4_src.is_file() or ':' not in step_key:
                continue
            try:
                vid_n = int(step_key.split(':', 1)[0])
            except ValueError:
                continue
            mp4_bytes = mp4_src.read_bytes()
            h8 = hashlib.sha256(mp4_bytes).hexdigest()[:8]
            hashed_name = f'{mp4_src.stem}.{h8}{mp4_src.suffix}'
            current_manim.add(hashed_name)
            dest = cdn_manim / hashed_name
            if not dest.is_file() or dest.stat().st_size != len(mp4_bytes):
                dest.write_bytes(mp4_bytes)
            clean_beats = _normalize_manim_beats(meta.get('beats'))
            try:
                dur = float(meta.get('duration', 0))
            except (TypeError, ValueError):
                dur = 0.0
            if not math.isfinite(dur) or dur < 0:
                dur = 0.0
            if dur == 0.0 and clean_beats:
                dur = clean_beats[-1]['end']
            manim_by_video.setdefault(vid_n, []).append({
                'step': step_key,
                'title': str(meta.get('title') or ''),
                'file': hashed_name,
                'duration': dur,
                'audio': bool(meta.get('audio', False)),
                'beats': clean_beats,
            })
    for stale in cdn_manim.iterdir():
        if stale.is_file() and stale.name not in current_manim:
            stale.unlink()

    manifest_chapters: list[dict] = []
    for v in videos:
        n = int(v['n'])
        panel_data: dict = {}
        for jf in sorted(PANELS_DIR.glob(f'v{n}-*.json')):
            key = jf.stem.split('-', 1)[1]
            try:
                panel_data[key] = json.loads(jf.read_text(encoding='utf-8'))
            except (json.JSONDecodeError, OSError) as exc:
                raise ValueError(f'Invalid panel JSON {jf}: {exc}') from exc

        panel_js_parts = [
            pf.read_text(encoding='utf-8').strip()
            for pf in sorted(PANELS_DIR.glob(f'v{n}-*.js'))
        ]
        for mspec in manim_by_video.get(n, []):
            skey = mspec['step']
            panel_js_parts.append(f'STEPVIS[{_safe_json(skey)}]=()=>manimPanel({_safe_json(mspec)});')

        raw_bundle = '\n'.join([
            '(() => {',
            '  const loaded = window.__CA_CHAPTER_LOADED__ || (window.__CA_CHAPTER_LOADED__ = {});',
            f'  if (loaded[{n}]) return;',
            f'  Object.assign(PANELDATA, {_safe_json(panel_data)});',
            '\n;\n'.join(panel_js_parts),
            f'  window.__CA_REGISTER_CHAPTER__({n}, {_safe_json(v)});',
            '})();',
        ])
        min_bundle = _minify(raw_bundle, 'js') + '\n'
        digest = hashlib.sha256(min_bundle.encode('utf-8')).hexdigest()[:10]
        fname = f'v{n:02d}.{digest}.js'
        out_file = CDN_DIR / fname
        out_file.write_text(min_bundle, encoding='utf-8')

        req_ids = [s['id'] for s in v['steps'] if not s.get('optional')]
        opt_count = len(v['steps']) - len(req_ids)
        entry = {
            'n': n,
            'title': v['title'],
            'track': v.get('track') or ('speedrun' if n >= 13 else 'curriculum'),
            'stepCount': len(v['steps']),
            'requiredCount': len(req_ids),
            'optionalCount': opt_count,
            'requiredIds': req_ids,
            'bundle': fname,
            'bytes': out_file.stat().st_size,
            'panelFiles': len(panel_js_parts),
        }
        if v.get('badge') is not None:
            entry['badge'] = v['badge']
        manifest_chapters.append(entry)

    # Copy static memes into dist/cdn/memes/
    cdn_memes = CDN_DIR / 'memes'
    cdn_memes.mkdir(parents=True, exist_ok=True)
    current_memes = set()
    if MEMES_DIR.is_dir():
        for mf in sorted(MEMES_DIR.iterdir()):
            if mf.is_file() and not mf.name.startswith('.'):
                current_memes.add(mf.name)
                dest = cdn_memes / mf.name
                if not dest.is_file() or dest.stat().st_size != mf.stat().st_size:
                    shutil.copy2(mf, dest)
    for stale in cdn_memes.iterdir():
        if stale.is_file() and stale.name not in current_memes:
            stale.unlink()

    headers_txt = (
        '/v*.js\n'
        '  Cache-Control: public, max-age=31536000, immutable\n'
        '  Access-Control-Allow-Origin: *\n'
        '  Content-Type: application/javascript; charset=utf-8\n'
        '\n'
        '/memes/*\n'
        '  Cache-Control: public, max-age=31536000, immutable\n'
        '  Access-Control-Allow-Origin: *\n'
        '\n'
        '/manim/*\n'
        '  Cache-Control: public, max-age=31536000, immutable\n'
        '  Access-Control-Allow-Origin: *\n'
        '  Content-Type: video/mp4\n'
    )
    (CDN_DIR / '_headers').write_text(headers_txt, encoding='utf-8')

    manifest = {'cdnOrigin': cdn_origin, 'chapters': manifest_chapters}
    (CDN_DIR / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest_chapters


def _read_required(path: pathlib.Path, hint: str = '') -> str:
    if not path.is_file():
        suffix = f' ({hint})' if hint else ''
        raise FileNotFoundError(f'Missing required build asset {path}{suffix}')
    return path.read_text(encoding='utf-8')


def validate_app_html(html: str, max_app_mib: float = MAX_APP_MIB) -> float:
    for forbidden in ('claude.use', 'cdnjs.cloudflare.com', 'fonts.googleapis.com'):
        if forbidden in html:
            raise ValueError(f'Unexpected forbidden reference in app.html: {forbidden}')
    size_mib = len(html.encode('utf-8')) / (1024 * 1024)
    if size_mib >= max_app_mib:
        raise RuntimeError(
            f'dist/app.html exceeds {max_app_mib:.2f} MiB remote-control ceiling ({size_mib:.2f} MiB)'
        )
    return size_mib


def build(refresh_sigs: bool = False, cdn_url: str | None = None) -> pathlib.Path:
    bridge_path = DIST_DIR / 'bridge.js'
    bridge_raw = _read_required(bridge_path, 'run npm run build:bridge first')
    styles_raw = _read_required(UI_DIR / 'styles.css')
    visuals_raw = _read_required(UI_DIR / 'visuals_kit.js')
    app_raw = _read_required(UI_DIR / 'app.js')
    mc_raw = _read_required(UI_DIR / 'mission_control.js')

    videos = load_videos()
    sigs = load_sigs(videos, refresh=refresh_sigs)
    cdn_origin = load_cdn_origin(cdn_url)
    chapters = build_cdn_assets(videos, cdn_origin)

    bridge_js = _safe_js(bridge_raw.strip())
    styles_css = _minify(styles_raw, 'css')
    visuals_kit = _safe_js(_minify(visuals_raw, 'js'))
    app_js = _safe_js(_minify(app_raw, 'js'))
    mc_js = _safe_js(_minify(mc_raw, 'js'))

    mac_run_js = (
        'async function macRun(args) {\n'
        '  const B = window.__CA_BRIDGE__;\n'
        "  if (!B) return {off: 'Local runner bridge is not available.'};\n"
        '  return await B.runStep({video: args.video, step: args.step, code: args.code});\n'
        '}\n'
    )
    helpers_js = _safe_js(_minify('\n'.join([
        ca_lib.DEBUG_JS.strip(),
        mac_run_js.strip(),
        ca_lib.SIG_JS.strip(),
    ]), 'js'))

    client_chapters = [
        {
            'n': c['n'],
            'title': c['title'],
            'track': c.get('track', 'curriculum'),
            **({'badge': c['badge']} if c.get('badge') is not None else {}),
            'stepCount': c['stepCount'],
            'requiredCount': c['requiredCount'],
            'optionalCount': c['optionalCount'],
            'requiredIds': c['requiredIds'],
            'bundle': c['bundle'],
        }
        for c in chapters
    ]
    asset_cfg = {'cdnOrigin': cdn_origin, 'localAssets': False}

    data_script = '\n'.join([
        f'const CHECK_HEAD={_safe_json(ca_lib.CHECK_HEAD)};',
        f'const MARK={_safe_json(ca_lib.MARK)};',
        f'const NAMES={_safe_json(ca_lib.NAMES)};',
        f'const SIG_MODS={_safe_json(ca_lib.SIG_MODS)};',
        f'const CHAPTERS={_safe_json(client_chapters)};',
        'const VIDEOS=[];',
        'const PANELDATA={};',
        helpers_js,
        f'const SIGS={_safe_json(sigs)};',
        visuals_kit,
    ])

    total_steps = sum(c['stepCount'] for c in chapters)
    curr_count = sum(1 for c in chapters if c.get('track') != 'speedrun')
    sr_count = sum(1 for c in chapters if c.get('track') == 'speedrun')
    hdr_label = f'Zero to Hero · Lessons 1–{curr_count}' + (f' + {sr_count} Speedrun Track{"s" if sr_count != 1 else ""}' if sr_count else '')
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>GPT-2 Speedrun</title>
<script id="ca-asset-config">window.__CA_ASSET_CONFIG__={_safe_json(asset_cfg)};</script>
<script>{bridge_js}</script>
<style>{styles_css}</style>
</head>
<body>
<main>
  <header style="display:grid;gap:10px">
    <span class="label">{hdr_label}</span>
    <h1>GPT-2 Speedrun</h1>
    <p>You build the code of each video along with the video, one small step at a time. Each step says what to write, and links to the moment in the video where Karpathy writes it. Watch that part, then type the code in the box.</p>
    <p>If you do not remember, tap Hint. Hint 1 gives a clue. Hint 2 gives the lines with gaps. Hint 3 gives the full answer. The answer never goes into the box for you: you type it.</p>
    <p>All {total_steps} steps run locally on your Mac with real Python and PyTorch (both inside Antigravity and over your token-gated iPhone LAN link). No browser Python download is needed.</p>
    <p class="muted">Each step starts from working code, so a miss in one step does not break the next. "Code from earlier steps" shows what runs before your box. Progress saves automatically to local JSON files on your Mac.</p>
    <p class="muted">To debug, add <span class="mono">print()</span> lines to your code. Under the result, you see what your code printed and the names it set, with each value or tensor shape.</p>
    <p class="muted">Enter keeps the indent of the line, and adds 4 spaces after a colon. On a phone, Tab and Untab keys show above the box while you type. Curly quotes from the iPhone keyboard change back to straight quotes.</p>
  </header>
  <nav id="videos" class="row" aria-label="Videos"></nav>
  <p id="vlegend" class="muted" hidden>✓ done (all required steps passed) · ◐ in progress · ○ not started</p>
  <section id="mc-root" hidden></section>
  <div id="vhead" style="display:grid;gap:6px"></div>
  <div id="steps" style="display:grid;gap:14px"></div>
  <section class="result" aria-live="polite">
    <h2>Your progress</h2>
    <p id="sum"></p>
    <p class="muted" id="status">Your saved code loads here after the page opens.</p>
    <p id="howto"></p>
    <div class="row"><button type="button" id="grade">Submit and grade</button></div>
    <div id="gradeout" class="out"></div>
    <p class="muted">Saved locally on your Mac (<span class="mono" id="phrase"></span>). Ask Antigravity in chat any time to review a step.</p>
  </section>
</main>
<script>{data_script}</script>
<script>{app_js}</script>
<script>{mc_js}</script>
</body>
</html>
"""

    size_mib = validate_app_html(html, MAX_APP_MIB)

    out_path = DIST_DIR / 'app.html'
    out_path.write_text(html, encoding='utf-8')
    total_cdn_kib = sum(c['bytes'] for c in chapters) / 1024
    print(
        f'Built {out_path} ({size_mib:.2f} MiB, {total_steps} steps) + '
        f'{len(chapters)} CDN bundles ({total_cdn_kib:.1f} KiB total, origin={cdn_origin or "local-fallback"})'
    )
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description='Build Code-Along dist/app.html and dist/cdn/ chapter bundles.')
    ap.add_argument('--refresh-sigs', action='store_true', help='Regenerate steps/sigs.json from build-along venv')
    ap.add_argument('--cdn-url', default=None, help='Override Cloudflare CDN origin URL')
    args = ap.parse_args()
    build(refresh_sigs=args.refresh_sigs, cdn_url=args.cdn_url)
    return 0


if __name__ == '__main__':
    sys.exit(main())
