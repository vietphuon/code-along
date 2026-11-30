# Code-Along Migration & Audit Handoff (2026-12-01)

## 1. Current State (`~/code/code-along/`)
- **App & Plugin:** Karpathy Zero to Hero Code-Along (`9` videos, `186` steps, `121` SVG panels, `19` memes) built from single-source modules into offline `dist/app.html` (`3.01 MiB`, zero Brython/CDN, max-3 MCP tool concurrency queue, single-call `db_status`), registered at `~/.gemini/config/plugins/code-along/`.
- **Build & Tests:** `npm run build` (and `python3 src/build.py --refresh-sigs`) builds `dist/app.html` cleanly. `python3 tests/test_all.py` passes `5/5` suites.
- **Phone Mode:** `./phone.sh` launches the on-demand, token-gated LAN HTTP server (`HttpOnly` cookie pairing via `/pair?token=...`) sharing `data/docs/` and `src/runner.py`.
- **Saved Progress (`data/docs/`):**
  - Videos 1, 2, 5: `✓ done`.
  - Videos 3, 4, 6: existing steps passed, now `◐` due to 5 new optional mini-supplement steps (`v03:g1`–`g2`, `v04:h1`–`h2`, `v06:g1`).
  - Video 7 (`◐`): `a1`–`b2` passing (`results-07`), paused at **`v07:b3`** (`0/3`), with new `i3`–`i4` supplements appended.
  - Videos 8–9 (`○`): not started yet (`v09` now includes Part G speedrun essentials `g1`–`g4`).
- **Hard Guardrail:** `~/code/ml-wiki/` remained strictly **read-only**.

## 2. Pass 1 + Pass 2 Audits Complete
- Pass 1 report: `/Users/fang/.gemini/antigravity/brain/61375ebd-47d0-4b34-90e2-6a1c3e208822/audit_report.md`
- Pass 2 ground-truth report: `/Users/fang/.gemini/antigravity/brain/c508d37f-d34f-44ac-913c-49d490df9662/pass2_audit_report.md`
- **Verdict:** Zero core math or PyTorch distortions across `steps/v01.py`–`v09.py` relative to Karpathy's raw transcripts, official local repos (`micrograd`, `nn-zero-to-hero`, `ng-video-lecture`, `minbpe`, `build-nanogpt`), and all linked `~/code/ml-wiki/wiki/concepts/*.md` pages.

## 3. Applied Changes (Options A, B, and C)
- **Option A (`v07`–`v09` check hardening):**
  - `steps/v07.py`: hardened `a2`, `b3` (prefix + `B > 1` + seeded multinomial on `logits[:, -1, :]`), `c2`, `d2`, `e1`, `g1` (sequential ref + zeroed-`sa` check + `proj`/`4 * n_embd` note), `h1` (now accepts both `unbiased=True` and `unbiased=False`), `h2` (perturbed `ln1`/`ln2`). Synced `panels/v7-t1.js` `UNLOCK` check mappings for `7:a2` and `7:b3`.
  - `steps/v08.py`: hardened `b1`, `b4` (`[1, 1, 1]`), `d2` (`kind='here'`), `d3` (`encode('at the ') == [260, 259]` + empty/1-byte checks), `e1` (`"a\nfor"`), `g1` label, `g2` (`"'the"` boundary test).
  - `steps/v09.py`: hardened `c2` (`targets=None`), `d3` (`mean` near 0), `f2` (`get_lr(10)` strict `<`), `f5` (`.detach()`).
- **Option B (`v07` & `v09` supplements):**
  - `steps/v07.py`: added `i3` (context cropping `idx[:, -block_size:]` in `generate`) and `i4` (dropout in `Head`, `MultiHeadAttention`, `FeedFoward`).
  - `steps/v09.py`: added Part G (`g1` vocab padding `50304`, `g2` TF32 + `bfloat16` autocast, `g3` `NANOGPT_SCALE_INIT` tagging, `g4` DDP `require_backward_grad_sync` + `dist.all_reduce`).
- **Option C (`v03`, `v04`, `v06` fixes & mini-supplements):**
  - `steps/v03.py`: hardened `b5` (`prob == F.softmax(logits, dim=1)`) and added Part G (`g1` train vs. dev under `torch.no_grad()`, `g2` 2-stage LR decay `0.1 -> 0.01`).
  - `steps/v04.py`: fixed `e2`/`f3` `unbiased=False` rejection, hardened `f4` `eps`-inside-`sqrt` check (synced `panels/v4-q3.js`), and added Part H (`h1` `retain_grad()` saturation/grad std, `h2` `bias=False` cancellation proof).
  - `steps/v06.py`: hardened `d3` with `B=1` `squeeze(1)` check (synced `panels/v6-s2.js`) and added Part G (`g1` `(1, 4, 68)` BatchNorm bug + `nn.BatchNorm1d` `(N, C, L)` layout).
- **Builder & UI Kit:** `src/build.py` now inserts the dynamic step count (`186`) in the HTML header, `steps/sigs.json` was refreshed, and the missing `const SAMPLING` data (dropped during the Stage 2 migration) was restored to `src/ui/visuals_kit.js` so all Video 2 SVG panels load with zero console errors.

## 4. Verification Passed
- `python3 steps/ca_lib.py` passed (`answer pass | blank fails`) on all 186/186 steps across all 9 videos (`v01`–`v09`).
- Adversarial verification confirmed 12 broken implementations fail, `unbiased=False` passes `v07:h1` and `v04:f3`, and Fang's saved code (`v03:b5`, `v06:d3`, `v07:a2`) still passes.
- `npm run build:bridge && python3 src/build.py --refresh-sigs` built `dist/app.html` (`3.01 MiB`, `186` steps), and `python3 tests/test_all.py` passed `5/5` suites.
- Live browser verification on an isolated preview server confirmed zero console errors, all 186 steps + new parts rendering cleanly (`v03` Part G, `v04` Part H, `v06` Part G, `v07` `i3`–`i4`, `v09` Part G), all 19 Video 2 SVG panels working, exact nav status marks (`✓` 1/2/5, `◐` 3/4/6/7, `○` 8/9), and live `v07:a2` passing `3/3`.
