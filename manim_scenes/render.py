#!/usr/bin/env python3
"""Render narrated Manim CE 0.22.1 Code-Along scenes to 720p60 faststart MP4 + beat JSON.

Pipeline per scene:
  1. Extract SceneClass.NARRATION -> run local-video-explainer/scripts/tts.py
     (Kokoro SLERP warm blend for drafts; Gemini 3.8 Flash TTS 'Curious Math Educator'
      when --engine gemini or auto+GEMINI_API_KEY, falling back cleanly to Kokoro).
  2. Run Manim CE 0.22.1 with EXPLAINER_DURATIONS so every `with self.beat(...):`
     block pads to match its exact narration segment length.
  3. Verify video duration >= audio duration (never clip narration), mux H.264
     yuv420p + AAC 128k +faststart into assets/manim/<slug>.mp4 + <slug>.json.

Usage:
  python3 manim_scenes/render.py v07 Step7C4 Step7D1 --draft --keyframes /tmp/qa
  python3 manim_scenes/render.py v07 Step7C4 Step7D1 --engine auto --clean-cache
  GEMINI_API_KEY=... python3 manim_scenes/render.py v07 Step7C4 Step7D1 --engine gemini
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCENES_DIR = ROOT / "manim_scenes"
OUT_DIR = ROOT / "assets" / "manim"
MANIM_VENV_BIN = pathlib.Path.home() / ".claude/tools/video-explainer/.venv/bin"
MANIM_PY = MANIM_VENV_BIN / "python"
TINYTEX_BIN = pathlib.Path.home() / "Library/TinyTeX/bin/universal-darwin"
TTS_SCRIPT = pathlib.Path.home() / ".gemini/config/plugins/fstack/skills/local-video-explainer/scripts/tts.py"


def _tool_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    path_parts = [str(MANIM_VENV_BIN), str(TINYTEX_BIN), env.get("PATH", "")]
    env["PATH"] = ":".join(p for p in path_parts if p)
    env["PYTHONPATH"] = f"{SCENES_DIR}:{env.get('PYTHONPATH', '')}".rstrip(":")
    if extra:
        env.update(extra)
    return env


def _ffprobe_duration(path: pathlib.Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def _step_slug(step_id: str) -> str:
    vid, sid = step_id.split(":", 1)
    return f"v{int(vid):02d}_{sid}"


def _load_scene_info(module_name: str, scene_class: str) -> tuple[list[dict], str]:
    if str(SCENES_DIR) not in sys.path:
        sys.path.insert(0, str(SCENES_DIR))
    # Import inside venv python to avoid missing manim in system python3
    code = (
        f"import json, sys; sys.path.insert(0, {str(SCENES_DIR)!r}); "
        f"m = __import__({module_name!r}); cls = getattr(m, {scene_class!r}); "
        f"print(json.dumps({{'narration': getattr(cls, 'NARRATION', []), 'step_id': getattr(cls, 'step_id', '')}}))"
    )
    out = subprocess.check_output([str(MANIM_PY), "-c", code], text=True, env=_tool_env())
    d = json.loads(out.strip())
    return d["narration"], d["step_id"]


def render_scene(
    module_name: str,
    scene_class: str,
    draft: bool = False,
    engine: str = "",
    speed: float = 0.94,
    keyframes_dir: pathlib.Path | None = None,
    reuse_audio: bool = False,
) -> tuple[pathlib.Path, pathlib.Path]:
    scene_file = SCENES_DIR / f"{module_name}.py"
    if not scene_file.is_file():
        raise FileNotFoundError(f"Scene module not found: {scene_file}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    media_dir = ROOT / ".manim_cache"
    work_audio = media_dir / "audio" / scene_class
    beats_tmp = media_dir / f"{scene_class}.beats.json"
    if beats_tmp.exists():
        beats_tmp.unlink()

    narration, step_id = _load_scene_info(module_name, scene_class)
    extra_env: dict[str, str] = {"MANIM_BEATS_OUT": str(beats_tmp)}
    narration_wav: pathlib.Path | None = None
    used_engine = "silent"

    if narration:
        if work_audio.exists():
            shutil.rmtree(work_audio)
        work_audio.mkdir(parents=True, exist_ok=True)
        reused = False
        if reuse_audio and step_id:
            existing_slug = _step_slug(step_id)
            existing_mp4 = OUT_DIR / f"{existing_slug}.mp4"
            existing_json = OUT_DIR / f"{existing_slug}.json"
            if existing_mp4.is_file() and existing_json.is_file():
                ex_meta = json.loads(existing_json.read_text(encoding="utf-8"))
                ex_cues = ex_meta.get("microbeats") or ex_meta.get("beats") or []
                nar_ids = [n["id"] for n in narration]
                if ex_meta.get("audio") and [c.get("id") for c in ex_cues] == nar_ids:
                    narration_wav = work_audio / "narration.wav"
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-i", str(existing_mp4),
                            "-vn", "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1",
                            str(narration_wav),
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    a_dur = _ffprobe_duration(narration_wav)
                    durs = {}
                    for i, c in enumerate(ex_cues):
                        st = float(c["start"])
                        en = a_dur if i == len(ex_cues) - 1 else float(c["end"])
                        durs[c["id"]] = round(max(0.25, en - st), 3)
                    dur_json = work_audio / "durations.json"
                    dur_json.write_text(json.dumps(durs, indent=2) + "\n", encoding="utf-8")
                    extra_env["EXPLAINER_DURATIONS"] = str(dur_json)
                    used_engine = str(ex_meta.get("ttsEngine") or "gemini")
                    print(
                        f"[render] Reusing existing {used_engine} audio ({a_dur:.2f}s, {len(durs)} cues, $0 TTS) "
                        f"from {existing_mp4.name} for {scene_class}"
                    )
                    reused = True

        if not reused:
            if not TTS_SCRIPT.is_file():
                raise FileNotFoundError(f"TTS script not found: {TTS_SCRIPT}")
            script_json = work_audio / "script.json"
            script_json.write_text(json.dumps(narration, indent=2) + "\n", encoding="utf-8")

            # Drafts always use fast free Kokoro; finals use gemini if GEMINI_API_KEY is present, else kokoro
            if engine:
                chosen = engine
            elif draft:
                chosen = "kokoro"
            else:
                chosen = "gemini" if os.environ.get("GEMINI_API_KEY", "").strip() else "kokoro"

            used_engine = chosen
            print(f"[render] Synthesizing narration ({chosen}, {len(narration)} beats) for {scene_class} ...")
            tts_cmd = [
                str(MANIM_PY),
                str(TTS_SCRIPT),
                str(script_json),
                str(work_audio),
                "--engine",
                chosen,
                "--speed",
                str(speed),
            ]
            subprocess.run(tts_cmd, cwd=ROOT, env=_tool_env(), check=True)
            narration_wav = work_audio / "narration.wav"
            dur_json = work_audio / "durations.json"
            extra_env["EXPLAINER_DURATIONS"] = str(dur_json)

    if draft:
        res = "854,480"
        fps = "15"
        quality_folder = "480p15"
    else:
        res = "1280,720"
        fps = "60"
        quality_folder = "720p60"

    manim_bin = MANIM_VENV_BIN / "manim"
    cmd = [
        str(manim_bin),
        "render",
        "--disable_caching",
        "--media_dir",
        str(media_dir),
        "-r",
        res,
        "--fps",
        fps,
        "--format",
        "mp4",
        str(scene_file),
        scene_class,
    ]
    print(f"[render] Running Manim ({quality_folder}) for {module_name}.{scene_class} ...")
    subprocess.run(cmd, cwd=ROOT, env=_tool_env(extra_env), check=True)

    raw_mp4 = media_dir / "videos" / module_name / quality_folder / f"{scene_class}.mp4"
    if not raw_mp4.is_file():
        raise FileNotFoundError(f"Expected Manim output not found: {raw_mp4}")
    if not beats_tmp.is_file():
        raise FileNotFoundError(f"Expected beats metadata not written: {beats_tmp}")

    meta = json.loads(beats_tmp.read_text(encoding="utf-8"))
    slug = _step_slug(meta["step"])
    final_mp4 = OUT_DIR / f"{slug}.mp4"
    final_json = OUT_DIR / f"{slug}.json"

    v_dur = _ffprobe_duration(raw_mp4)
    if narration_wav and narration_wav.is_file():
        a_dur = _ffprobe_duration(narration_wav)
        if v_dur + 0.05 < a_dur:
            raise RuntimeError(
                f"Video ({v_dur:.2f}s) is shorter than narration audio ({a_dur:.2f}s) for {scene_class}!"
            )
        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_mp4),
            "-i",
            str(narration_wav),
            "-c:v",
            "libx264",
            "-preset",
            "medium" if not draft else "veryfast",
            "-crf",
            "20" if not draft else "24",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            "44100",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ]
    else:
        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_mp4),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium" if not draft else "veryfast",
            "-crf",
            "20" if not draft else "24",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ]

    subprocess.run(ffmpeg_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    actual_dur = round(_ffprobe_duration(final_mp4), 4)
    if meta["beats"]:
        meta["beats"][-1]["end"] = actual_dur
    if meta.get("microbeats"):
        meta["microbeats"][-1]["end"] = actual_dur
    meta["duration"] = actual_dur
    meta["video"] = final_mp4.name
    meta["bytes"] = final_mp4.stat().st_size
    meta["audio"] = bool(narration_wav and narration_wav.is_file())
    meta["ttsEngine"] = used_engine
    final_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    mb_info = f", {len(meta['microbeats'])} microbeats" if meta.get("microbeats") else ""
    print(
        f"[render] OK {meta['step']} -> {final_mp4.relative_to(ROOT)} "
        f"({final_mp4.stat().st_size / 1024:.1f} KiB, {actual_dur:.2f}s, {len(meta['beats'])} chapters{mb_info}, tts={used_engine})"
    )

    if keyframes_dir is not None:
        keyframes_dir.mkdir(parents=True, exist_ok=True)
        kf_items = meta.get("microbeats") or meta["beats"]
        for b in kf_items:
            start = float(b["start"])
            end = float(b["end"])
            ts = min(max(0.05, start + 0.62 * (end - start)), max(0.05, actual_dur - 0.1))
            tag = b.get("id", f"b{b['index']:02d}")
            frame_png = keyframes_dir / f"{slug}_{b['index']:02d}_{tag}.png"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{ts:.3f}",
                    "-i",
                    str(final_mp4),
                    "-frames:v",
                    "1",
                    str(frame_png),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        print(f"[render] Extracted {len(kf_items)} keyframes to {keyframes_dir}")

    return final_mp4, final_json


def main() -> int:
    ap = argparse.ArgumentParser(description="Render narrated Code-Along Manim scenes.")
    ap.add_argument("module", help="Module name inside manim_scenes/ (e.g. v07)")
    ap.add_argument("scenes", nargs="+", help="Scene class names (e.g. Step7C4 Step7D1)")
    ap.add_argument("--draft", action="store_true", help="Fast 480p15 draft render (uses local Kokoro)")
    ap.add_argument("--engine", default="", help="Override TTS engine: gemini|kokoro|ming3|say")
    ap.add_argument("--speed", type=float, default=0.94, help="TTS speaking speed (default 0.94)")
    ap.add_argument("--keyframes", type=pathlib.Path, default=None, help="Dump 1 QA frame per beat")
    ap.add_argument("--reuse-audio", action="store_true", help="Reuse existing MP4 audio + cue timings ($0 TTS for visual-only edits)")
    ap.add_argument("--clean-cache", action="store_true", help="Delete .manim_cache after rendering")
    args = ap.parse_args()

    for sc in args.scenes:
        render_scene(
            args.module,
            sc,
            draft=args.draft,
            engine=args.engine,
            speed=args.speed,
            keyframes_dir=args.keyframes,
            reuse_audio=args.reuse_audio,
        )

    if args.clean_cache:
        cache = ROOT / ".manim_cache"
        if cache.exists():
            shutil.rmtree(cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())
