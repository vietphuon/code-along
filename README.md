# Karpathy Zero to Hero Code-Along (Antigravity Edition)

Local Antigravity MCP App plugin and on-demand token-gated LAN iPhone server for Andrej Karpathy's Zero to Hero curriculum plus dedicated Road to GPT-2 Speedrun Tracks: **14 chapters, 301 steps** (**12 core lessons** `V01–V12`, including the 3-part NanoChat post-training stack `V10–V12` anchored to `7xTGNNLPyMI` & `karpathy/nanochat`, plus **2 separate Speedrun Tracks** `T1` Track 1 Short & `T3` Track 3 Optimizer Arena / Track 2 350M), Mission Control, **181 rendered Manim 3b1b 720p60 Gemini TTS explainers** (`V07–V12` complete including all 40/40 NanoChat clips + `T1`/`T3`, `0` queued), **14 live interactive SVG labs**, and 19 memes.

| Track | Code | Title | Steps (optional) | Manim |
|---|---|---|---|---|
| Curriculum | V01 | micrograd | 19 | — |
| Curriculum | V02 | makemore 1: bigrams | 19 | — |
| Curriculum | V03 | makemore 2: MLP | 19 (2) | — |
| Curriculum | V04 | makemore 3: activations and BatchNorm | 23 (2) | — |
| Curriculum | V05 | makemore 4: backprop ninja | 22 | — |
| Curriculum | V06 | makemore 5: WaveNet | 17 (1) | — |
| Curriculum | V07 | Let's build GPT | 33 (2) | 33/33 |
| Curriculum | V08 | GPT tokenizer | 26 (4) | 26/26 |
| Curriculum | V09 | Let's reproduce GPT-2 (124M) — Parts A–G + Final Hour H/I | 36 (4) | 35/36 |
| Curriculum | V10 | NanoChat 1: Base, Mid-Training & SFT (`7xTGNNLPyMI`) | 15 | 15/15 |
| Curriculum | V11 | NanoChat 2: Psychology, Tools & Verifiable RL (`7xTGNNLPyMI`) | 13 | 13/13 |
| Curriculum | V12 | NanoChat 3: Inference Engine, KV Cache & Capstone (`7xTGNNLPyMI`) | 12 | 12/12 |
| Speedrun | T1 (`v13`) | Track 1 · NanoGPT Short (45m → 39.9s) — Parts A–F | 35 | 35/35 |
| Speedrun | T3 (`v14`) | Track 3 · Optimizer Arena & Track 2 (350M) — Parts A–D | 12 | 12/12 |

## Architecture
- **Antigravity MCP App (`src/mcp_server.py`)**: Pure Python stdlib stdio MCP server packaged at `~/.gemini/config/plugins/code-along/`. Serves `ui://code-along/app.html` (`aux_pane` + `global` sidebar entrypoints), exposes `open_code_along`, `open_mission_control`, and `get_progress` to the model (`1–12` core lessons, `13–14` speedrun tracks), and restricts `run_step`, `db_*`, `get_meme`, and `open_obsidian` to `visibility: ["app"]`.
- **Shared Local Progress Store (`src/store.py`)**: File-locked, atomic JSON documents under `data/docs/` (`codealong/*` through `-14`) with deep-merge updates so Mac and iPhone never overwrite each other's steps.
- **Local Python/PyTorch Runner (`src/runner.py`)**: Runs all 301 steps locally (plain Python + `~/code/ml-wiki/build-along/.venv/bin/python` for PyTorch with `resolve_run_cwd()` fallback) with fast pre-compile syntax checking and no Brython CDN.
- **On-Demand iPhone LAN Server (`./phone.sh`, `src/phone_server.py`)**: Token-gated HTTP server sharing the same `data/` store and `runner.py`. Open `/pair?token=...` once on iPhone Safari to store the `HttpOnly` cookie, then bookmark `http://<mac-ip>:8796/`.

## Common Commands
- Build `dist/bridge.js`, `dist/app.html`, and 14 minified CDN bundles + staged Manim MP4s: `npm run build` (or `python3 src/build.py --refresh-sigs`)
- Run full automated tests: `python3 -m unittest discover -s tests -v`
- Self-test one chapter's reference answers vs. blank boxes: `python3 steps/ca_lib.py v10` (or `v11`, `v12`, `v13`, `v14`)
- Start on-demand iPhone server: `./phone.sh`
- Import exported Claude Artifact DB JSON: `python3 src/import_claude_db.py ~/Downloads/codealong-claude-export.json`
