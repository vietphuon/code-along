#!/usr/bin/env python3
"""Pre-populate tts.py's Gemini segment cache via the 50%-off Gemini Batch API.

Bypasses the 100 interactive RPD limit on `gemini-3.8-flash-tts` by submitting
chunks of up to 20 uncached narration cues to `models/<model>:batchGenerateContent`,
polling until done, validating the returned 24 kHz mono WAVs, writing them to
`~/.cache/local-video-explainer/gemini_tts/<sha256>.wav` (exact same cache key
as `tts.py`), and recording 50%-off batch cost in `~/.config/local-video-explainer/gemini_usage.jsonl`.

After this completes, `python3 manim_scenes/render.py <mod> <Scene> --engine gemini`
runs with 100% cache hits and 0 interactive RPD calls.

Usage:
  python3 manim_scenes/batch_tts.py run v09_a1 v09_a2 v09_bc
  python3 manim_scenes/batch_tts.py run v09_a1:Step9A1 v09_a1:Step9A2
  python3 manim_scenes/batch_tts.py run v09_a1 --dry-run
  python3 manim_scenes/batch_tts.py collect .manim_cache/batch_jobs.json
"""
from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCENES_DIR = ROOT / "manim_scenes"
MANIM_VENV_BIN = pathlib.Path.home() / ".claude/tools/video-explainer/.venv/bin"
MANIM_PY = MANIM_VENV_BIN / "python"

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_VOICE_CACHE = pathlib.Path.home() / ".config/local-video-explainer/gemini_voice.json"
GEMINI_SEG_CACHE = pathlib.Path.home() / ".cache/local-video-explainer/gemini_tts"
GEMINI_USAGE_LOG = pathlib.Path.home() / ".config/local-video-explainer/gemini_usage.jsonl"
DEFAULT_GEMINI_STYLE = "calm, warm, curious, unhurried explainer"
DEFAULT_MODEL = "gemini-3.8-flash-tts"
EXPECTED_SR = 24000
USD_TO_VND = float(os.environ.get("GEMINI_USD_VND", "26000"))

# Batch API is 50% off Standard Paid Tier rates (USD per 1M tokens):
# (in_promo_2026, out_promo_2026, in_list_2027, out_list_2027)
BATCH_TTS_RATES: dict[str, tuple[float, float, float, float]] = {
    "gemini-3.8-flash-tts": (0.25, 4.50, 0.50, 9.00),
    "gemini-3.8-flash-lite-tts": (0.25, 3.00, 0.50, 6.00),
}


def _estimate_batch_cost(
    model: str, in_tokens: int, out_tokens: int, now_utc: datetime.datetime | None = None
) -> tuple[float, float]:
    now = now_utc or datetime.datetime.now(datetime.timezone.utc)
    in_2026, out_2026, in_2027, out_2027 = BATCH_TTS_RATES.get(model, (0.25, 4.50, 0.50, 9.00))
    gross = (in_tokens * in_2027 + out_tokens * out_2027) / 1_000_000.0
    eff = (in_tokens * in_2026 + out_tokens * out_2026) / 1_000_000.0 if now.year <= 2026 else gross
    return eff, gross


def _cache_key(model: str, voice_id: str, style: str, text: str) -> str:
    key_raw = json.dumps({"model": model, "voice_id": voice_id, "style": style, "text": text}, sort_keys=True)
    return hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]


def _resolve_voice_id() -> str:
    env_v = os.environ.get("EXPLAINER_GEMINI_VOICE", "").strip()
    if env_v:
        return env_v
    if GEMINI_VOICE_CACHE.is_file():
        vid = json.loads(GEMINI_VOICE_CACHE.read_text(encoding="utf-8")).get("voice_id")
        if vid:
            return vid
    raise RuntimeError(f"No cached Gemini voice_id found in {GEMINI_VOICE_CACHE}")


def _extract_scenes(specs: list[str]) -> list[tuple[str, str, str, list[dict]]]:
    """Return [(module_name, class_name, step_id, narration_list), ...] for module or module:Class specs."""
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{SCENES_DIR}:{env.get('PYTHONPATH', '')}".rstrip(":")
    code = r"""
import inspect, json, sys
sys.path.insert(0, sys.argv[1])
specs = json.loads(sys.argv[2])
out = []
for sp in specs:
    if ":" in sp:
        mod_name, cls_filter = sp.split(":", 1)
    else:
        mod_name, cls_filter = sp, None
    mod = __import__(mod_name)
    for name, obj in inspect.getmembers(mod, inspect.isclass):
        if obj.__module__ != mod.__name__:
            continue
        nar = getattr(obj, "NARRATION", None)
        sid = getattr(obj, "step_id", "")
        if not nar or not sid:
            continue
        if cls_filter and name != cls_filter:
            continue
        out.append([mod_name, name, sid, nar])
print(json.dumps(out))
"""
    raw = subprocess.check_output(
        [str(MANIM_PY), "-c", code, str(SCENES_DIR), json.dumps(specs)],
        text=True,
        env=env,
    )
    return [(m, c, s, n) for m, c, s, n in json.loads(raw.strip())]


def _api_request(method: str, path: str, api_key: str, payload: dict | None = None, timeout: int = 60) -> dict:
    url = f"{GEMINI_API_BASE}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"x-goog-api-key": api_key}
    if data is not None:
        headers["Content-Type"] = "application/json"
    backoffs = [5.0, 12.0, 25.0, 45.0]
    for attempt in range(len(backoffs) + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:500]
            if e.code in (429, 500, 502, 503, 504) and attempt < len(backoffs):
                wait_s = backoffs[attempt]
                print(f"[batch_tts] HTTP {e.code} on {method} {path}; retrying in {wait_s:.0f}s ...", file=sys.stderr)
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"HTTP {e.code} on {method} {path}: {body}") from e
    raise RuntimeError(f"Exhausted retries on {method} {path}")


def _validate_and_save_wav(raw_bytes: bytes, dest: pathlib.Path) -> float:
    with wave.open(io.BytesIO(raw_bytes), "rb") as w:
        ch, sw, sr, nf = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
    if ch != 1 or sr != EXPECTED_SR or sw != 2 or nf <= 0:
        raise RuntimeError(f"Unexpected WAV format: ch={ch}, sw={sw}, sr={sr}, nf={nf}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".wav.tmp")
    tmp.write_bytes(raw_bytes)
    tmp.replace(dest)
    return round(nf / sr, 3)


def _append_usage(rec: dict) -> None:
    GEMINI_USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with GEMINI_USAGE_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, separators=(",", ":")) + "\n")


def _submit_chunk(
    chunk: list[dict],
    model: str,
    voice_id: str,
    api_key: str,
    display_name: str,
) -> dict:
    inlined = []
    for item in chunk:
        part: dict = {"text": item["text"]}
        if item["style"]:
            part["speechMetadata"] = {"style": item["style"]}
        inlined.append({
            "request": {
                "contents": [{"role": "user", "parts": [part]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {"voiceConfig": {"voice": voice_id}},
                },
            },
            "metadata": {"key": item["cache_key"]},
        })
    payload = {
        "batch": {
            "display_name": display_name,
            "input_config": {"requests": {"requests": inlined}},
        }
    }
    op = _api_request("POST", f"/models/{model}:batchGenerateContent", api_key, payload=payload, timeout=90)
    return {
        "name": op["name"],
        "display_name": display_name,
        "model": model,
        "voice_id": voice_id,
        "items": {item["cache_key"]: item for item in chunk},
    }


def _collect_jobs(jobs: list[dict], api_key: str, poll_secs: float = 10.0) -> tuple[int, int, float]:
    pending = list(jobs)
    saved = 0
    failed = 0
    total_usd = 0.0
    t0 = time.time()

    while pending:
        still_pending = []
        for job in pending:
            st = _api_request("GET", f"/{job['name']}", api_key, timeout=90)
            state = (st.get("metadata") or {}).get("state") or ("DONE" if st.get("done") else "UNKNOWN")
            if not st.get("done"):
                still_pending.append(job)
                continue
            if st.get("error"):
                print(f"[batch_tts] ERROR {job['name']} ({job['display_name']}): {st['error']}", file=sys.stderr)
                failed += len(job["items"])
                continue
            inlined = ((st.get("response") or {}).get("inlinedResponses") or {}).get("inlinedResponses") or []
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            ok_here = 0
            for entry in inlined:
                ck = (entry.get("metadata") or {}).get("key", "")
                meta_item = job["items"].get(ck)
                if entry.get("error"):
                    print(f"[batch_tts] Cue error {ck}: {entry['error']}", file=sys.stderr)
                    failed += 1
                    continue
                resp_obj = entry.get("response") or {}
                b64 = None
                for cand in resp_obj.get("candidates") or []:
                    for p in (cand.get("content") or {}).get("parts") or []:
                        idata = p.get("inlineData") or {}
                        if idata.get("data"):
                            b64 = idata["data"]
                            break
                    if b64:
                        break
                if not b64:
                    print(f"[batch_tts] Missing audio for {ck}", file=sys.stderr)
                    failed += 1
                    continue
                raw_bytes = base64.b64decode(b64)
                dest = GEMINI_SEG_CACHE / f"{ck}.wav"
                dur_s = _validate_and_save_wav(raw_bytes, dest)
                usage = resp_obj.get("usageMetadata") or {}
                in_t = int(usage.get("promptTokenCount") or max(1, round(len((meta_item or {}).get("text", "")) / 4)))
                out_t = int(usage.get("candidatesTokenCount") or round(dur_s * 25))
                eff_usd, list_usd = _estimate_batch_cost(job["model"], in_t, out_t, now_utc)
                total_usd += eff_usd
                _append_usage({
                    "ts": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "model": job["model"],
                    "tier": "batch",
                    "voice_id": job["voice_id"],
                    "seg_id": (meta_item or {}).get("seg_id", ck),
                    "script": (meta_item or {}).get("scene", "batch"),
                    "input_tokens": in_t,
                    "output_tokens": out_t,
                    "output_audio_tokens": out_t,
                    "raw_audio_sec": dur_s,
                    "trimmed_audio_sec": dur_s,
                    "exact_usage": bool(usage),
                    "est_usd": round(eff_usd, 6),
                    "est_usd_list": round(list_usd, 6),
                    "raw_usage": usage,
                })
                saved += 1
                ok_here += 1
            print(
                f"[batch_tts] DONE {job['display_name']} ({job['name']}) -> {ok_here}/{len(job['items'])} cached "
                f"(elapsed {time.time() - t0:.0f}s)"
            )
        pending = still_pending
        if pending:
            states = []
            for j in pending[:4]:
                states.append(j["display_name"])
            print(f"[batch_tts] Waiting on {len(pending)} batch job(s) ({', '.join(states)}...) [{time.time()-t0:.0f}s]", flush=True)
            time.sleep(poll_secs)

    return saved, failed, total_usd


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-populate Gemini TTS cache via 50%-off Batch API.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Submit uncached scene cues to Gemini Batch API and wait/collect.")
    p_run.add_argument("specs", nargs="+", help="Module names (e.g. v09_a1) or module:SceneClass specs")
    p_run.add_argument("--model", default=DEFAULT_MODEL)
    p_run.add_argument("--chunk-size", type=int, default=20, help="Max cues per inline batch job (default 20)")
    p_run.add_argument("--poll", type=float, default=10.0, help="Poll interval seconds")
    p_run.add_argument("--dry-run", action="store_true", help="Inspect uncached cues without submitting")
    p_run.add_argument("--no-wait", action="store_true", help="Submit jobs and save manifest without polling")
    p_run.add_argument("--manifest", type=pathlib.Path, default=ROOT / ".manim_cache/batch_jobs.json")

    p_col = sub.add_parser("collect", help="Poll and collect previously submitted batch jobs manifest.")
    p_col.add_argument("manifest", type=pathlib.Path, default=ROOT / ".manim_cache/batch_jobs.json")
    p_col.add_argument("--poll", type=float, default=10.0)

    args = ap.parse_args()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key and not getattr(args, "dry_run", False):
        raise RuntimeError("GEMINI_API_KEY is unset")

    if args.cmd == "collect":
        jobs = json.loads(args.manifest.read_text(encoding="utf-8"))
        saved, failed, usd = _collect_jobs(jobs, api_key, poll_secs=args.poll)
        print(f"[batch_tts] Collected: saved={saved}, failed={failed}, est=${usd:.4f} (~₫{usd * USD_TO_VND:.0f})")
        return 0 if failed == 0 else 1

    voice_id = _resolve_voice_id()
    scenes = _extract_scenes(args.specs)
    if not scenes:
        raise RuntimeError(f"No scenes with NARRATION + step_id found for {args.specs}")

    total_cues = 0
    already_cached = 0
    todo: dict[str, dict] = {}
    for mod_name, cls_name, step_id, nar in scenes:
        for seg in nar:
            total_cues += 1
            text = seg.get("gemini_text") or seg["narration"]
            style = seg.get("style", DEFAULT_GEMINI_STYLE)
            ck = _cache_key(args.model, voice_id, style, text)
            if (GEMINI_SEG_CACHE / f"{ck}.wav").is_file():
                already_cached += 1
                continue
            if ck not in todo:
                todo[ck] = {
                    "cache_key": ck,
                    "scene": f"{mod_name}.{cls_name}",
                    "step_id": step_id,
                    "seg_id": seg["id"],
                    "text": text,
                    "style": style,
                }

    items = list(todo.values())
    print(
        f"[batch_tts] Scenes={len(scenes)} | total_cues={total_cues} | cached={already_cached} | "
        f"uncached={len(items)} | voice={voice_id} | model={args.model}"
    )
    if args.dry_run or not items:
        return 0

    jobs = []
    chunk_size = max(1, min(25, args.chunk_size))
    ts_tag = datetime.datetime.now().strftime("%m%d-%H%M")
    for idx in range(0, len(items), chunk_size):
        chunk = items[idx : idx + chunk_size]
        part_num = idx // chunk_size + 1
        dname = f"tts-{ts_tag}-p{part_num:02d}"
        job = _submit_chunk(chunk, args.model, voice_id, api_key, dname)
        jobs.append(job)
        print(f"[batch_tts] Submitted {dname} ({len(chunk)} cues) -> {job['name']}", flush=True)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")
    print(f"[batch_tts] Saved {len(jobs)} job(s) to {args.manifest}")

    if args.no_wait:
        return 0

    saved, failed, usd = _collect_jobs(jobs, api_key, poll_secs=args.poll)
    print(f"[batch_tts] Complete: saved={saved}, failed={failed}, est=${usd:.4f} (~₫{usd * USD_TO_VND:.0f})")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
