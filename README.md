# Karpathy Zero to Hero Code-Along (Antigravity Edition)

Local Antigravity MCP App plugin and on-demand token-gated LAN iPhone server for Andrej Karpathy's Zero to Hero Code-Along (`v51`: 9 videos, 175 steps, 121 SVG visual panels, 19 memes).

## Architecture
- **Antigravity MCP App (`src/mcp_server.py`)**: Pure Python stdlib stdio MCP server packaged at `~/.gemini/config/plugins/code-along/`. Serves `ui://code-along/app.html` (`aux_pane` + `global` sidebar entrypoints), exposes `open_code_along` and `get_progress` to the model, and restricts `run_step`, `db_*`, `get_meme`, and `open_obsidian` to `visibility: ["app"]`.
- **Shared Local Progress Store (`src/store.py`)**: File-locked, atomic JSON documents under `data/docs/` with deep-merge updates so Mac and iPhone never overwrite each other's steps.
- **Local Python/PyTorch Runner (`src/runner.py`)**: Runs all 175 steps locally (plain Python + `~/code/ml-wiki/build-along/.venv/bin/python` for PyTorch) with fast pre-compile syntax checking and no Brython CDN.
- **On-Demand iPhone LAN Server (`./phone.sh`, `src/phone_server.py`)**: Token-gated HTTP server sharing the same `data/` store and `runner.py`. Open `/pair?token=...` once on iPhone Safari to store the `HttpOnly` cookie, then bookmark `http://<mac-ip>:8796/`.

## Common Commands
- Build `dist/bridge.js` and `dist/app.html`: `npm run build`
- Run full automated tests: `python3 tests/test_all.py`
- Start on-demand iPhone server: `./phone.sh`
- Import exported Claude Artifact DB JSON: `python3 src/import_claude_db.py ~/Downloads/codealong-claude-export.json`
