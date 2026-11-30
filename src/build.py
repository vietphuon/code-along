#!/usr/bin/env python3
"""Clean single-source builder for Karpathy Zero to Hero Code-Along (dist/app.html).

Assembles dist/app.html directly from modular source files (zero HTML patching):
- steps/v01.py .. v09.py  -> VIDEOS data (all 9 videos, 175 steps)
- steps/ca_lib.py         -> CHECK_HEAD, MARK, NAMES, DEBUG_JS, SIG_MODS, SIG_JS
- steps/sigs.json         -> SIGS docstring hint table (pass --refresh-sigs to regenerate via sigs.py)
- panels/v*-*.js & .json  -> 121 interactive SVG visual panels + PANELDATA
- src/ui/styles.css       -> complete styling
- src/ui/visuals_kit.js   -> 3b1b SVG kit, DG data, MEMES, memeWire, unlockWire, WHY
- src/ui/app.js           -> main application logic (all 175 steps via local Python/PyTorch)
- dist/bridge.js          -> bundled @modelcontextprotocol/ext-apps + LAN HTTP bridge
"""
from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
STEPS_DIR = ROOT / 'steps'
PANELS_DIR = ROOT / 'panels'
UI_DIR = ROOT / 'src/ui'
DIST_DIR = ROOT / 'dist'

if str(STEPS_DIR) not in sys.path:
    sys.path.insert(0, str(STEPS_DIR))

import ca_lib  # noqa: E402


def _safe_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False).replace('</', '<\\/')


def _safe_js(code: str) -> str:
    return code.replace('</script>', '<\\/script>')


def load_videos() -> list[dict]:
    videos = []
    for n in range(1, 10):
        mod_name = f'v{n:02d}'
        mod = importlib.reload(sys.modules[mod_name]) if mod_name in sys.modules else importlib.import_module(mod_name)
        videos.append(mod.V.data())
    return videos


def load_sigs(videos: list[dict], refresh: bool = False) -> dict:
    sigs_path = STEPS_DIR / 'sigs.json'
    if refresh or not sigs_path.is_file():
        texts = []
        for v in videos:
            for s in v['steps']:
                texts.extend([s.get('given', ''), s.get('box', ''), s.get('answer', '')])
        sigs = ca_lib.sig_table(ca_lib.sig_names(texts))
        sigs_path.write_text(json.dumps(sigs, sort_keys=True, ensure_ascii=False) + '\n', encoding='utf-8')
        return sigs
    return json.loads(sigs_path.read_text(encoding='utf-8'))


def build(refresh_sigs: bool = False) -> pathlib.Path:
    bridge_path = DIST_DIR / 'bridge.js'
    assert bridge_path.is_file(), f'Missing {bridge_path} (run npm run build:bridge first)'

    videos = load_videos()
    sigs = load_sigs(videos, refresh=refresh_sigs)

    bridge_js = _safe_js(bridge_path.read_text(encoding='utf-8'))
    styles_css = (UI_DIR / 'styles.css').read_text(encoding='utf-8')
    visuals_kit = _safe_js((UI_DIR / 'visuals_kit.js').read_text(encoding='utf-8'))
    app_js = _safe_js((UI_DIR / 'app.js').read_text(encoding='utf-8'))

    panel_json_lines = ['const PANELDATA = {};']
    for jf in sorted(PANELS_DIR.glob('v*-*.json')):
        key = jf.stem.split('-', 1)[1]
        data = json.loads(jf.read_text(encoding='utf-8'))
        panel_json_lines.append(f"PANELDATA['{key}'] = {_safe_json(data)};")

    panel_scripts = []
    for pf in sorted(PANELS_DIR.glob('v*-*.js')):
        panel_scripts.append(f'<script>\n{_safe_js(pf.read_text(encoding="utf-8").strip())}\n</script>')

    mac_run_js = (
        'async function macRun(args) {\n'
        '  const B = window.__CA_BRIDGE__;\n'
        "  if (!B) return {off: 'Local runner bridge is not available.'};\n"
        '  return await B.runStep({video: args.video, step: args.step, code: args.code});\n'
        '}\n'
    )

    data_script = '\n'.join([
        f'const CHECK_HEAD = {_safe_json(ca_lib.CHECK_HEAD)};',
        f'const MARK = {_safe_json(ca_lib.MARK)};',
        f'const NAMES = {_safe_json(ca_lib.NAMES)};',
        f'const SIG_MODS = {_safe_json(ca_lib.SIG_MODS)};',
        '// Code-along steps, one entry per video, from steps/v01.py..v09.py',
        f'const VIDEOS = {_safe_json(videos)};',
        ca_lib.DEBUG_JS.strip(),
        mac_run_js.strip(),
        ca_lib.SIG_JS.strip(),
        f'const SIGS = {_safe_json(sigs)};',
        visuals_kit.strip(),
        '\n'.join(panel_json_lines),
    ])

    total_steps = sum(len(v['steps']) for v in videos)
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Zero to Hero Code-Along</title>
<script>{bridge_js}</script>
<style>
{styles_css.strip()}
</style>
</head>
<body>
<main>
  <header style="display:grid;gap:10px">
    <span class="label">Zero to Hero · videos 1 to 9</span>
    <h1>Zero to Hero Code-Along</h1>
    <p>You build the code of each video along with the video, one small step at a time. Each step says what to write, and links to the moment in the video where Karpathy writes it. Watch that part, then type the code in the box.</p>
    <p>If you do not remember, tap Hint. Hint 1 gives a clue. Hint 2 gives the lines with gaps. Hint 3 gives the full answer. The answer never goes into the box for you: you type it.</p>
    <p>All {total_steps} steps run locally on your Mac with real Python and PyTorch (both inside Antigravity and over your token-gated iPhone LAN link). No browser Python download is needed.</p>
    <p class="muted">Each step starts from working code, so a miss in one step does not break the next. "Code from earlier steps" shows what runs before your box. Progress saves automatically to local JSON files on your Mac.</p>
    <p class="muted">To debug, add <span class="mono">print()</span> lines to your code. Under the result, you see what your code printed and the names it set, with each value or tensor shape.</p>
    <p class="muted">Enter keeps the indent of the line, and adds 4 spaces after a colon. On a phone, Tab and Untab keys show above the box while you type. Curly quotes from the iPhone keyboard change back to straight quotes.</p>
  </header>
  <nav id="videos" class="row" aria-label="Videos"></nav>
  <p id="vlegend" class="muted" hidden>✓ done (all steps passed) · ◐ in progress · ○ not started</p>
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
<script>
{data_script}
</script>
{chr(10).join(panel_scripts)}
<script>
{app_js.strip()}
</script>
</body>
</html>
"""

    assert 'claude.use' not in html, 'Unexpected claude.use reference!'
    assert 'cdnjs.cloudflare.com' not in html, 'Unexpected cdnjs reference!'
    assert 'fonts.googleapis.com' not in html, 'Unexpected Google Fonts reference!'

    out_path = DIST_DIR / 'app.html'
    out_path.write_text(html, encoding='utf-8')
    size_mib = out_path.stat().st_size / (1024 * 1024)
    assert size_mib < 10.0, f'dist/app.html exceeds 10 MiB MCP App limit ({size_mib:.2f} MiB)'
    print(f'Built {out_path} from clean source ({size_mib:.2f} MiB, {sum(len(v["steps"]) for v in videos)} steps, {len(panel_scripts)} panel modules)')
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description='Build Code-Along dist/app.html from single-source files.')
    ap.add_argument('--refresh-sigs', action='store_true', help='Regenerate steps/sigs.json from build-along venv')
    args = ap.parse_args()
    build(refresh_sigs=args.refresh_sigs)
    return 0


if __name__ == '__main__':
    sys.exit(main())
