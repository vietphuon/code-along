# Code-Along Handoff

## Current State & Live Progress (Source of Truth: `PROGRESS.json`)
- **Live Progress Snapshot:** Remote sessions should read **[`PROGRESS.json`](PROGRESS.json)** at the repo root as the source of truth for step completion, next step, training-run summaries, Timed Drills, and Mission Control decision states (`data/` stays gitignored and local-only).
- **Refresh Command:** After local study sessions, regenerate and verify the sanitized snapshot with:
  - `python3 scripts/export_progress.py` (or `npm run export:progress`) — metadata-only by default (strips tokens, CU balances, free-text decision notes, raw logs, and local paths)
  - `python3 scripts/export_progress.py --check` — verify `PROGRESS.json` matches local `data/` (ignoring `generatedAt`)
  - `python3 scripts/export_progress.py --include-active-code` — opt-in flag to attach scrubbed saved code only for unfinished steps when remote debugging is needed
- **Curriculum Scope (`14` chapters, `301` steps):**
  - **Core Curriculum (`v01`–`v12`, `254` steps = `239` req + `15` opt):** Zero to Hero `v01`–`v09` plus the 3-way NanoChat post-training stack (`v10`–`v12`).
  - **Speedrun Tracks (`v13` `T1` + `v14` `T3`, `47` req steps):** Track 1 NanoGPT Short (`35` steps) + Track 3 Optimizer Arena & Track 2 350M (`12` steps).
  - **Media & QA:** 181/181 rendered Manim 3b1b 720p60 Gemini TTS explainers (`0` queued), 14 CDN bundles, `dist/app.html` (`0.69 MiB < 1.80 MiB`).
- **Snapshot Summary (2026-12-26; see `PROGRESS.json` for exact per-step state):**
  - **Core Curriculum:** `194/239` required (`81.2%`), `3/15` optional (`197/254` total). `v01`–`v08` `done` (all required steps passing); `v09` `prog` (`27/32` req, `3/4` opt); `v10`–`v12` `new`.
  - **Speedrun Tracks:** `0/47` (`v13` `T1` & `v14` `T3` `new`).
  - **Next Required Step:** **`v09:h2`** (*Sharded FineWeb-Edu DataLoaderLite with multi-rank stride*, remaining required in `v09`: `h2`, `h3`, `h4`, `h5`, `i1`; optional: `e1b`).
  - **Training Runs:** 8 `v07` runs (`b4` → `i6`, best val loss `2.4846` → `1.4796`).

---

## 0B. Update 2026-12-23: 3-Way NanoChat Split (`V10`–`V12`), `T1`/`T3` → `v13`/`v14`, & Karpathy-Only Timestamps
- **3-Way NanoChat Core Curriculum Split (`track='curriculum'`, `vid='7xTGNNLPyMI'`, 40 steps total):**
  - **Lesson 10 (`steps/v10.py`, 15 steps):** *NanoChat 1: Base, Mid-Training & SFT* — keeps Parts A–B (`a1`–`a5`, `b1`–`b5`, `v10-arch-pipeline.js`, `v10-sft-mask.js`), moves `TaskMixture`/LR reset into `c4`, and adds 4 new labs: `c1` (`mid_train.py` `deque` stream vs BOS best-fit), `c2` (PR `#582` `83dccc2` loss-masking ablation), `c3` (Signal vs Hype 10-step SFT catastrophic forgetting), and `c5` (`origin/experiment_refactor` uint16 `.bin` shards with `65535 = ignore`).
  - **Lesson 11 (`steps/v11.py`, 13 steps):** *NanoChat 2: Psychology, Tools & Verifiable RL* — migrates Parts C–D into `a1`–`a5` + `b1`–`b5` (`v11-grpo-rl.js`), and adds 3 new labs: `c1` (Discussion `#558` stripped `<|assistant_end|>` stop-token gradient bug), `c2` (`chat_rl.py` right-padded batch collation + prompt/tool `mask=0`), and `c3` (test-time scaling `pass@1` → `maj@k` → `pass@k` verifier gap).
  - **Lesson 12 (`steps/v12.py`, 12 steps):** *NanoChat 3: Inference Engine, KV Cache & Capstone* — migrates Parts E–F (`v12-kv-tool-loop.js`) and adds 5 new labs: `a3` (3-case SDPA causal mask `Tq==Tk` / `Tq==1` / `1<Tq<Tk`), `a4` (`KVCache` `prev_embedding` smear state + `advance(T)` clock), `a5` (SSSL sliding-window KV memory math & 1024-step growth), `b3` (runtime `use_calculator` vs HumanEval `execution.py` router & macOS `darwin` `rlimit` caveat), and `c3` (multi-turn KV prefix reuse vs re-prefill + overflow eviction).
- **Speedrun Tracks Migrated (`v11`→`v13` `T1`, `v12`→`v14` `T3`):** All 35 `T1` + 12 `T3` steps, 4 SVG panels, 47 Manim MP4s/JSONs, `manim_scenes/`, Speedrun Museum `v13:*` mappings, `mcp_server.py` (`1–14`), and `mission_control.{py,js}` updated with zero data loss and zero re-renders.
- **Wave 4 Manim 3b1b Complete (181/181 MP4s, 40/40 NanoChat, 0 queued):** Authored and rendered all 12 new split-step explainers (`manim_scenes/v10_c.py` 4, `v11_c.py` 3, `v12_new.py` 5; 48 cues synthesized via 50%-off Gemini Batch TTS for `$0.0698`, 0 failures, visually inspected all 48 QA keyframes, polished `Step12A4` with `--reuse-audio` at `$0` TTS). Combined with all 28 remapped NanoChat clips + `V07`–`V09` + `T1`/`T3` = **181 rendered 720p60 MP4s** (`0` queued in Mission Control).
- **Karpathy-Only Verified Timestamps (`ca_lib.py` + `app.js`):** Extended `ca_lib.py` and `app.js` so `at=''` cleanly hides the `Watch` link on `nanochat`-only implementation steps while keeping verified `7xTGNNLPyMI` timestamps where Karpathy covers the concept (screenshots live inside `ml-wiki`, linked via 74/74 verified `obsidian://` links).
- **Verification & Live Deploy Passed:** `ca_lib` self-test green on **87/87** updated chapters (`v10` 15, `v11` 13, `v12` 12, `v13` 35, `v14` 12); **28/28 adversarial broken answers blocked (0 bypasses)** across all 12 new steps; **17/17 `@@ABLATION@@` payloads strictly finite**; `dist/app.html` (`0.69 MiB < 1.80 MiB`, **301 steps**, 14 CDN bundles, `2361.6 KiB` total); **52/52 unit tests green** (`python3 -m unittest discover -s tests -v`); live browser verification across `V10`–`V12`, `T1`/`T3`, Wave 4 HTTP 206 `<video>` streaming, and Mission Control passed with **0 console/page errors**; deployed all 218 CDN assets via `src/deploy_cdn.py`.

---

## 0A. Update 2026-12-22: Lesson 10 NanoChat, Speedrun Track Split (`T1`/`T3`), & 169/169 Manim Complete
- **Curriculum reorganization (Core Lessons 1–10 vs Speedrun Tracks):** Separated **Core Zero-to-Hero Lessons (`V01–V10`, `track='curriculum'`)** from dedicated **Speedrun Tracks (`T1`=n:11 Track 1 Short, `T3`=n:12 Track 3 Optimizer Arena & Track 2 350M, `track='speedrun'`)** across `steps/ca_lib.py`, `src/build.py`, `src/runner.py`, `src/mcp_server.py`, `src/mission_control.py`, `src/ui/app.js`, `src/ui/mission_control.js`, and `src/ui/styles.css`.
  - Existing NanoGPT Speedrun (35 steps, 3 live panel JS files / 4 `LIVE` labs, 5 Manim scripts, 35 rendered 720p60 MP4s+JSONs) migrated cleanly `v10 -> v11` (`badge='T1'`) with zero data loss and zero re-renders.
  - Top nav visually separates Lessons `1–10` from a dashed `Speedrun Tracks:` pill group (`T1`, `T3`); Mission Control keeps Curriculum `V1–V10` totals separate from `speedrunTotals` and points Speedrun Museum links to `v11:*` (`T1`).
- **New Lesson 10 — Deep Dive into LLMs & NanoChat (`steps/v10.py`, `vid='7xTGNNLPyMI'`, 28 steps):** `8 here`, `20 mac` across Parts A–F grounded in `karpathy/nanochat` (`92d63d4`) and Karpathy's Deep Dive (`7xTGNNLPyMI`), with **10 `@@ABLATION@@` JSON blocks**, **44 verified Obsidian `ml-wiki` links**, and **4 new interactive SVG panels** (`panels/v10-arch-pipeline.js`, `v10-sft-mask.js`, `v10-grpo-rl.js`, `v10-kv-tool-loop.js`).
- **New Speedrun Track 3 & Track 2 Bridge (`steps/v12.py`, `n=12`, `badge='T3'`, 12 steps):** Parts A–D covering Track 3 stat-sig gate, Aux-β2, Polar Express + RowFloor, POST-pin CWD, Tail-EMA, SOAP Kronecker eigenbasis trade-offs, Track 2 350M scaling, μP, and barnacle-removal harness; **9 `@@ABLATION@@` JSON blocks**, **5 verified Obsidian links**, and **2 interactive SVG labs** (`panels/v12-track3-arena.js`).
- **169/169 Manim 3b1b 720p60 Gemini 3.8 Flash TTS Explainers:** Rendered and visually contact-sheet QA'd all 40 new clips (`v10` A–C: 15, `v10` D–F: 13, `v12`: 12) via 50%-off Batch TTS alongside existing `V07` (33), `V08` (26), `V09` (35), and `T1/V11` (35). Total: **169/169 MP4s** (`0` queued).
- **Phase 1 Adversarial QA & Totals:** **288 total steps** (`241` core curriculum + `47` speedrun tracks). `ca_lib` self-test 75/75 green across `v10`/`v11`/`v12`; **95/95 adversarial broken answers blocked (0 bypasses)**; **49/49** new Obsidian links valid; **19/19** new `@@ABLATION@@` blocks strictly finite; **50/50** unit tests green. *(Note: run `src/deploy_cdn.py` manually when ready to upload rebuilt `dist/cdn/` bundles and the 40 new Manim MP4s.)*

---

## 0. Update 2026-12-20: Complete Overnight Audit, V8–V10 Interactive Labs & Full-Stack QA
- **Current state:** 10 chapters, **248 steps** (V01 19, V02 19, V03 19, V04 23, V05 22, V06 17, V07 33, V08 26, V09 35, V10 35). Commit `f33c967` added V9 Final Hour (`h1`–`h5`, `i1`) and Lesson 10 NanoGPT Speedrun (35 steps, Parts A–F: Eras 1–5 + Arena rules), Speedrun Museum, Unified Lab, Timed Drills, and Manim Studio. 88 Manim manifests are committed; Phase 2 renders (`assets/manim/v09_*`, `v10_*`, `manim_scenes/v09_final.py`, `v10_*.py`) are Fang's untracked work in progress—leave them alone.
- **All-10-chapter adversarial checker hardening (`v01`–`v10`, 248 steps):** Across all 10 chapters, **600 adversarial broken answers** were tested against `steps/v01.py`–`v10.py`, driving real checker bypasses from **185 → 0** while keeping all 248 reference answers passing and blank starters failing.
  - Earlier Pass-2 audit of V9 Final Hour (6 steps) + V10 (35 steps) also verified reference answers, constants, and record claims against `~/code/build-nanogpt/` and `~/code/modded-nanogpt/` (121 broken answers; V9 `h4` shift probe; V10 `say`/comment fact fixes for `c7`, `d5`, `b2`, `b4`, `b5`, `e3`, `d4`; 17 V10 steps hardened).
- **5 new V8–V10 interactive SVG panel files (`8` wired `LIVE` labs):** Added `panels/v8-bpe.js` (`v8_bpe`, `v8_regex`), `panels/v9-gpt2.js` (`v9_flash`, `v9_scaling`), `panels/v10-rope-window.js` (`v10_rope_window`), `panels/v10-unet-ve.js` (`v10_unet_ve`), and `panels/v10-muon-polar.js` (`v10_muon_polar`, `v10_anvil2`), expanding the suite to **22 panel files** without breaking any Manim `STEPVIS` panels.
- **All-22 panel Node VM QA (`tests/test_all_panels.py`):** Exercised all **129 registered panels** (`LIVE` + `STEPVIS`) with **1,710 simulated clicks**, slider/select/pointer/drag events, and reduced-motion/animated `LIVE_UPD` checks—fixing legacy `v1`–`v7` panel edge cases (`v1-m1.js`, `v1-m2.js`, `v2-cd.js`, `v6-s2.js`, `v7-t1.js`) with zero exceptions, zero `NaN`/`undefined`/`Infinity`, and zero negative SVG dimensions.
- **Mission Control, MCP server, runner, `app.js`, and `build.py` hardening:**
  - Hardened `src/mission_control.py` + `src/ui/mission_control.js` (158-record Speedrun Museum integrity, Timed Socratic Drills PB merge/reserved-key guards, compute/CU ledger & runway `NaN` guards, dynamic on-disk Manim manifest counting `>= 88`, corrupted local data resilience; `tests/test_mission_control.py`, 13 tests).
  - Hardened `src/mcp_server.py` + `src/runner.py` (JSON-RPC error/null-arg handling, tab enum parity, path traversal guards for memes/Manim/bundles/Obsidian, Colab ledger/usage parser, async train job stream/soft-stop/extend/finish/cancel; `tests/test_mcp_and_runner.py`, 7 tests).
  - Audited & hardened `src/ui/app.js` + `src/build.py` (attribute-quote escaping in `esc()`, escaped `m.off` error & step/part metadata HTML, strict finite `ablNum()` parsing across ablation metrics/curves/heatmaps and `renderLossSvg` so `null`/`""`/`NaN`/`Infinity` never coerce to `0` or leak `NaN`/`Infinity`, `Object.create(null)` chapter map + `resolveChapter()` bounds + mid-flight `submitAll()`/`refresh()` guards, `dedent` pos-0 & modified/IME `keydown` guards, `localStorage` job-ID validation, case-insensitive `_safe_js` `</script` escaping, `_load_ref_curve` traversal/`NaN` guards, Manim manifest/beat normalization, and `-O`-safe `validate_app_html` size/forbidden-URL checks; `tests/test_app_ui.py`, 12 tests).
- **Build & Verification:** `node --check src/ui/*.js` clean. `npm run build` produced `dist/app.html` (`706,140` bytes / `0.67 MiB`, strictly `< 1.80 MiB`) + 10 minified CDN chapter bundles (`2049.7 KiB` total). Full `python3 -m unittest discover -s tests -v` passes **50/50 tests** (`test_all.py`: 15, `test_mission_control.py`: 13, `test_app_ui.py`: 12, `test_mcp_and_runner.py`: 7, `test_all_panels.py`: 3). (Run `deploy_cdn.py` manually when ready to push the rebuilt `dist/cdn/` bundles.)

---

# Code-Along Migration & Audit Handoff (2026-12-01 — Historical)

> **Historical / Superseded:** The Saved Progress and Current State counts below reflect the initial Dec 1, 2026 migration (`9` videos / `186` steps, paused at `v07:b3`). For current curriculum totals (`14` chapters / `301` steps) and live progress, see the top **Current State & Live Progress** section and **`PROGRESS.json`**.

## 1. Historical State (2026-12-01 — Superseded by `PROGRESS.json`)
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
