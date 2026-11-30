# Code-Along Migration & Audit Handoff (2026-12-01)

## 1. Current State (`~/code/code-along/`)
- **App & Plugin:** Migrated Karpathy Zero to Hero Code-Along (`v51`, 9 videos, 175 steps, 121 SVG panels, 19 memes) into a clean single-source repo at `~/code/code-along/` and registered the Antigravity MCP App plugin at `~/.gemini/config/plugins/code-along/`.
- **Build & Tests:** `npm run build` compiles `src/bridge.ts` + `src/build.py` into offline `dist/app.html` (`2.95 MiB`, zero Brython/CDN, max-3 MCP tool concurrency queue, single-call `db_status`). `python3 tests/test_all.py` passes `5/5` suites.
- **Phone Mode:** `./phone.sh` launches the on-demand, token-gated LAN HTTP server (`HttpOnly` cookie pairing via `/pair?token=...`) sharing `data/docs/` and `src/runner.py`.
- **Saved Progress (`data/docs/`):**
  - Videos 1–6: `✓ done` (Video 3 `17/17`, Video 5 `22/22` + results, Video 6 `16/16` + real local PyTorch pass recovered from local Claude session transcripts; Videos 1, 2, 4 marked `✓ done`).
  - Video 7 (`◐`): `a1`–`b2` passing (`results-07`), paused at **`v07:b3`** (`0/2`).
  - Videos 8–9 (`○`): not started yet.
- **Hard Guardrail:** Keep `~/code/ml-wiki/` strictly **read-only** from this repo.

## 2. What Pass 1 Checked (and Missed)
Full Pass 1 report: `/Users/fang/.gemini/antigravity/brain/61375ebd-47d0-4b34-90e2-6a1c3e208822/audit_report.md`

- **Checked:** All 9 `steps/v01.py`–`v09.py`, `steps/ca_lib.py`, `src/ui/visuals_kit.js`, all 17 `panels/*.js`, all 9 `~/code/ml-wiki/wiki/sources/src-*.md` (52–81 lines each), and all 72 `~/code/ml-wiki/build-along/*.py` files. No check-weakening sabotage or wrong math was found *relative to `build-along/` and `wiki/sources/`*.
- **Two Blind Spots to Close in Pass 2:**
  1. **Circular check on `build-along/`:** `~/code/ml-wiki/build-along/` was written in the Claude era (Oct 28) and was never audited in `~/code/ml-wiki/wiki/log.md`. Pass 1 did **not** check `steps/v01.py`–`v09.py` or `build-along/` against Karpathy's **raw YouTube transcripts** (`~/code/_notes/karpathy-kb/transcripts/`) or official Karpathy GitHub repos (`micrograd`, `makemore`, `ng-video-lecture`, `minbpe`, `build-nanogpt`).
  2. **Linked `wiki/concepts/*.md` skipped:** Pass 1 did **not** follow `[[wikilinks]]` from `wiki/sources/src-*.md` into `~/code/ml-wiki/wiki/concepts/*.md` (where the freshly Gemini-audited math formulas and cross-lab notes live).

## 3. Pass 2 Mission (Start Here in Fresh Thread)
Run in **read-only** parallel `flash` subagents (respecting 8 GB M1 Air limits), prioritizing **Videos 7, 8, and 9 first** so Fang's upcoming typing is verified upfront:
1. **Ground-Truth Check (Videos 7–9, then 1–6):** Compare `steps/v07.py`–`v09.py` (and `v01.py`–`v06.py`) + `~/code/ml-wiki/build-along/` directly against:
   - Karpathy's raw transcripts under `~/code/_notes/karpathy-kb/transcripts/` (`01`..`10` JSONs) and `~/code/ml-wiki/raw/`
   - All linked `~/code/ml-wiki/wiki/concepts/*.md` pages from the 9 Karpathy `wiki/sources/src-*.md` files
   - Official Karpathy repos where needed (`ng-video-lecture`, `minbpe`, `build-nanogpt`, `micrograd`, `makemore`).
2. **Surface Only Real Findings:** Flag any subtle Claude-era conceptual distortion, wrong formula, missing caveat, or omitted core step that Pass 1 missed.

## 4. Pending Fixes Already Queued (Awaiting Fang's Approval After Pass 2)
- **5 weak checks to harden upfront before Fang types `v07`–`v09`:**
  - `v07:b3` (`steps/v07.py:351-358`): enforce prefix preservation, `B > 1`, and seeded multinomial sampling on `logits[:, -1, :]` (currently `argmax` and `logits[:, 0, :]` pass).
  - `v07:d2` (`steps/v07.py:530-534`): assert `torch.equal(h.tril, torch.tril(torch.ones(8, 8)))`.
  - `v07:g1` (`steps/v07.py:625-636`): assert `ffwd` branch runs even when `sa` weights are zeroed.
  - `v08:d3` (`steps/v08.py:300-310`): add overlapping-pair merge order test `encode('that') == [116, 104, 256]` (currently `max`/leftmost merge passes).
  - `v09:f5` (`steps/v09.py:744-749`): assert `not getattr(loss_accum, 'requires_grad', False)` (currently missing `.detach()` passes).
- **Optional Speedrun Supplements:**
  - `v07`: context cropping (`idx[:, -block_size:]`) + dropout.
  - `v09` Part G: `vocab_size=50304`, TF32 (`set_float32_matmul_precision("high")`) + `bfloat16` autocast, `NANOGPT_SCALE_INIT` tagging, and DDP `require_backward_grad_sync` / `all_reduce`.
- **Optional v01–v06 Mini-Supplements / Concept Probe:** `v04` `retain_grad()` saturation/grad diagnostic + `BatchNorm` `bias.grad == 0`, `v06:d3` `B=1` `squeeze(1)` check, `v03` train-vs-dev + LR decay.
- **After any edit to `steps/v0*.py`:** Run `npm run build`, `python3 tests/test_all.py`, and `python3 steps/ca_lib.py v0N <edited_ids>` to verify answer-passes and blank-fails.
