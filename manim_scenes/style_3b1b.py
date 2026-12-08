"""Shared 3Blue1Brown visual toolkit for Karpathy Code-Along Manim CE 0.22.1 scenes.

Full Grant Sanderson 3b1b craft:
- Pure #000000 canvas + authentic color semantics (BLUE, TEAL, YELLOW, GOLD, PURPLE, GREEN, RED).
- TimedScene-compatible `with self.chapter(title, caption):` + 1-sentence `with self.microbeat(slug):`
  synced to exact TTS durations (`EXPLAINER_DURATIONS`), with `cue_time()` budgeting smooth
  active motion across each spoken sentence so there are zero dead holds and zero audio drift.
- Supports `BeatScene`, `BeatMovingCameraScene` (camera zoom-in/out & pan), and `Beat3DScene`
  (real 3D coordinate space, live ambient camera orbit, & HUD equations fixed in frame).
- Clean 3b1b math typography: unified Computer Modern (`MathTex`) numerals across vectors,
  matrices, equations, and annotations; borderless subtle tinted vector cells inside crisp
  brackets; sharp-corner `Rectangle` bars and grids (zero SaaS pill-card chrome).
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
import pathlib
from typing import Sequence

import numpy as np
from manim import (
    BLACK,
    DOWN,
    LEFT,
    RIGHT,
    UP,
    FadeIn,
    FadeOut,
    Line,
    MathTex,
    MovingCameraScene,
    Rectangle,
    Scene,
    Text,
    ThreeDScene,
    TransformMatchingTex,
    VGroup,
    VMobject,
    config,
    smooth,
)

# ---------------------------------------------------------------------------
# Authentic 3Blue1Brown Color Palette
# ---------------------------------------------------------------------------
C_BG = "#000000"
C_BLUE = "#58C4DD"
C_BLUE_D = "#236B8E"
C_TEAL = "#5CD0B3"
C_TEAL_D = "#1E6B5C"
C_YELLOW = "#FFFF00"
C_GOLD = "#F0AC5F"
C_GOLD_D = "#8C5A24"
C_PURPLE = "#9A72AC"
C_PURPLE_D = "#4F3460"
C_GREEN = "#83C167"
C_GREEN_D = "#247348"
C_RED = "#FC6255"
C_RED_D = "#6B1F1B"
C_WHITE = "#F4F6F8"
C_SILVER = "#CBD2D9"
C_GREY = "#88929E"
C_DIM = "#28303D"
C_CELL_BG = "#0E131A"

FONT_SANS = "Helvetica Neue"
FONT_MONO = "Menlo"


def lerp_hex(c1: str, c2: str, t: float) -> str:
    t = float(max(0.0, min(1.0, t)))
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    r = round(r1 + (r2 - r1) * t)
    g = round(g1 + (g2 - g1) * t)
    b = round(b1 + (b2 - b1) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def heatmap_color(
    val: float,
    vmin: float = -1.5,
    vmax: float = 2.5,
    low: str = "#162133",
    high: str = C_BLUE,
) -> str:
    if vmax <= vmin:
        return low
    t = (val - vmin) / (vmax - vmin)
    return lerp_hex(low, high, t)


def largest_remainder_round(values: Sequence[float], decimals: int = 2, target_sum: float = 1.0) -> list[float]:
    """Round probabilities with Hamilton's method so displayed decimals sum identically to target_sum."""
    scale = 10**decimals
    target_units = round(target_sum * scale)
    scaled = [float(v) * scale for v in values]
    floors = [math.floor(x) for x in scaled]
    rem = target_units - sum(floors)
    order = sorted(range(len(values)), key=lambda i: (scaled[i] - floors[i], scaled[i]), reverse=True)
    for idx in order[: max(0, rem)]:
        floors[idx] += 1
    if rem < 0:
        order_low = sorted(range(len(values)), key=lambda i: (scaled[i] - floors[i], scaled[i]))
        for idx in order_low[: -rem]:
            floors[idx] -= 1
    return [u / scale for u in floors]


def load_durations() -> dict[str, float]:
    p = os.environ.get("EXPLAINER_DURATIONS", "").strip()
    if p and pathlib.Path(p).is_file():
        return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
    return {}


# ---------------------------------------------------------------------------
# Beat-Aware + Narration-Timed Scene Base Classes
# ---------------------------------------------------------------------------
class BeatMixin:
    """Tracks chapters & 1-sentence microbeats and budgets smooth animation time to TTS audio."""

    step_id: str = ""
    step_title: str = ""
    NARRATION: list[dict] = []

    def setup_beats(self) -> None:
        self.camera.background_color = BLACK
        self._beats: list[dict] = []
        self._microbeats: list[dict] = []
        self._header_mob: VMobject | None = None
        self._shape_mob: VMobject | None = None
        self._durations: dict[str, float] = load_durations()
        self._audio_end: float = 0.0

    def beat_remaining(self) -> float:
        """Seconds remaining until the active microbeat's audio segment finishes."""
        if not self._microbeats:
            return 0.0
        slug = self._microbeats[-1]["id"]
        if self._durations.get(slug) is None:
            return 0.0
        now = float(getattr(self.renderer, "time", 0.0))
        return max(0.0, self._audio_end - now)

    def cue_time(
        self,
        frac: float = 0.80,
        lo: float = 0.45,
        hi: float = 3.50,
        leave: float = 0.30,
    ) -> float:
        """Compute a smooth run_time sized to the active microbeat's remaining speech window.

        Ensures active visual motion fills the spoken sentence (~70-85%) with generous easing
        and a brief resting breath, while guaranteeing we never overrun the TTS audio budget.
        """
        rem = self.beat_remaining()
        if rem <= 0.0:
            return float(min(hi, max(lo, 1.40 * frac)))
        avail = max(0.25, rem - leave)
        desired = min(hi, max(lo, avail * frac))
        return float(min(avail, desired))

    @contextmanager
    def chapter(self, title: str, caption: str, slug: str | None = None):
        """Player-facing chapter pill that groups 1+ TTS-synced micro-beats."""
        start_t = float(getattr(self.renderer, "time", 0.0))
        idx = len(self._beats) + 1
        entry = {
            "index": idx,
            "id": slug or f"ch{idx}",
            "title": title,
            "caption": caption,
            "start": round(start_t, 4),
            "end": None,
        }
        self._beats.append(entry)
        yield entry
        entry["end"] = round(float(getattr(self.renderer, "time", 0.0)), 4)

    @contextmanager
    def microbeat(self, slug: str):
        """Single 1-sentence TTS-synced narration cue inside a chapter."""
        start_t = float(getattr(self.renderer, "time", 0.0))
        idx = len(self._microbeats) + 1
        self.next_section(slug)
        target_dur = self._durations.get(slug)
        entry = {
            "index": idx,
            "id": slug,
            "start": round(start_t, 4),
            "end": None,
            "target": float(target_dur) if target_dur is not None else None,
        }
        self._microbeats.append(entry)

        if target_dur is not None:
            self._audio_end += float(target_dur)

        yield entry

        if target_dur is not None:
            now = float(getattr(self.renderer, "time", 0.0))
            pad = self._audio_end - now
            if pad >= 1.0 / max(1, int(config.frame_rate)):
                self.wait(pad)
            elif pad < -0.15:
                print(
                    f"[microbeat WARNING] {self.step_id}/{slug} overran audio by {-pad:.2f}s "
                    f"(target={target_dur:.2f}s)"
                )

        entry["end"] = round(float(getattr(self.renderer, "time", 0.0)), 4)

    @contextmanager
    def beat(self, title: str, caption: str, slug: str):
        """Backwards-compatible single-beat chapter synced to one TTS segment."""
        with self.chapter(title, caption, slug=slug):
            with self.microbeat(slug):
                yield

    def finish(self, tail: float = 0.5) -> None:
        """Hold tail frame so muxed video is guaranteed >= audio duration."""
        if tail > 0:
            self.wait(tail)
        end_t = round(float(getattr(self.renderer, "time", 0.0)), 4)
        if self._beats:
            self._beats[-1]["end"] = end_t
        if self._microbeats:
            self._microbeats[-1]["end"] = end_t

    def set_header(
        self,
        tex_obj: VMobject,
        y: float = 3.38,
        run_time: float = 0.45,
        fixed_3d: bool = False,
        morph: bool = False,
    ) -> VMobject:
        """Place or smoothly transition the top focal equation/title bar."""
        tex_obj.move_to([0.0, y, 0.0])
        if self._header_mob is None:
            if fixed_3d and hasattr(self, "add_fixed_in_frame_mobjects"):
                self.add_fixed_in_frame_mobjects(tex_obj)
            self.play(FadeIn(tex_obj, shift=DOWN * 0.10), run_time=run_time, rate_func=smooth)
        elif morph and isinstance(self._header_mob, MathTex) and isinstance(tex_obj, MathTex):
            old = self._header_mob
            if fixed_3d and hasattr(self, "remove_fixed_in_frame_mobjects"):
                self.remove_fixed_in_frame_mobjects(old)
            self.play(
                TransformMatchingTex(old, tex_obj),
                run_time=run_time,
                rate_func=smooth,
            )
            if fixed_3d and hasattr(self, "add_fixed_in_frame_mobjects"):
                self.add_fixed_in_frame_mobjects(tex_obj)
        else:
            old = self._header_mob
            if fixed_3d and hasattr(self, "add_fixed_in_frame_mobjects"):
                self.add_fixed_in_frame_mobjects(tex_obj)
            self.play(
                FadeOut(old, shift=UP * 0.10),
                FadeIn(tex_obj, shift=DOWN * 0.10),
                run_time=run_time,
                rate_func=smooth,
            )
            if fixed_3d and hasattr(self, "remove_fixed_in_frame_mobjects"):
                self.remove_fixed_in_frame_mobjects(old)
        self._header_mob = tex_obj
        return tex_obj

    def set_shape_badge(
        self,
        tex: str,
        color: str = C_GREY,
        run_time: float = 0.28,
        fixed_3d: bool = False,
        is_tex: bool = True,
    ) -> VMobject:
        """Place or cleanly cross-fade a minimal bottom-right math/shape annotation.

        Never uses Transform() across mismatched glyph counts (eliminating glyph scrambling).
        """
        badge = make_shape_badge(tex, color=color, is_tex=is_tex)
        badge.to_corner(DOWN + RIGHT, buff=0.28)
        if fixed_3d and hasattr(self, "add_fixed_in_frame_mobjects"):
            self.add_fixed_in_frame_mobjects(badge)
        if self._shape_mob is None:
            self.play(FadeIn(badge), run_time=run_time, rate_func=smooth)
            self._shape_mob = badge
            return badge
        old = self._shape_mob
        self.play(FadeOut(old), FadeIn(badge), run_time=run_time, rate_func=smooth)
        if fixed_3d and hasattr(self, "remove_fixed_in_frame_mobjects"):
            self.remove_fixed_in_frame_mobjects(old)
        self._shape_mob = badge
        return badge

    def clear_shape_badge(self, run_time: float = 0.22, fixed_3d: bool = False) -> None:
        """Cleanly fade out the corner shape annotation without leaving residual mobjects."""
        if self._shape_mob is None:
            return
        old = self._shape_mob
        self._shape_mob = None
        self.play(FadeOut(old), run_time=run_time, rate_func=smooth)
        if fixed_3d and hasattr(self, "remove_fixed_in_frame_mobjects"):
            self.remove_fixed_in_frame_mobjects(old)

    def finish_beats(self) -> None:
        end_t = float(getattr(self.renderer, "time", 0.0))
        if self._beats and self._beats[-1]["end"] is None:
            self._beats[-1]["end"] = round(end_t, 4)
        if self._microbeats and self._microbeats[-1]["end"] is None:
            self._microbeats[-1]["end"] = round(end_t, 4)
        out_path = os.environ.get("MANIM_BEATS_OUT", "").strip()
        if out_path:
            p = pathlib.Path(out_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "step": self.step_id,
                "title": self.step_title,
                "duration": round(end_t, 4),
                "width": int(config.pixel_width),
                "height": int(config.pixel_height),
                "fps": int(config.frame_rate),
                "beats": self._beats,
            }
            if self._microbeats:
                payload["microbeats"] = self._microbeats
            p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


class BeatScene(BeatMixin, Scene):
    def setup(self) -> None:
        super().setup()
        self.setup_beats()

    def tear_down(self) -> None:
        self.finish_beats()
        super().tear_down()


class BeatMovingCameraScene(BeatMixin, MovingCameraScene):
    def setup(self) -> None:
        super().setup()
        self.setup_beats()

    def tear_down(self) -> None:
        self.finish_beats()
        super().tear_down()


class Beat3DScene(BeatMixin, ThreeDScene):
    def setup(self) -> None:
        super().setup()
        self.setup_beats()

    def tear_down(self) -> None:
        self.finish_beats()
        super().tear_down()


# ---------------------------------------------------------------------------
# Reusable 3Blue1Brown Visual Primitives (Zero SaaS Chrome, Unified MathTex)
# ---------------------------------------------------------------------------
def make_shape_badge(text: str, color: str = C_GREY, is_tex: bool = True) -> VGroup:
    """Minimal borderless bottom-right annotation in Computer Modern math typography."""
    if is_tex:
        lbl: VMobject = MathTex(text, font_size=21, color=color)
    else:
        lbl = Text(text, font=FONT_SANS, font_size=15, color=color)
    bg = Rectangle(
        width=lbl.width + 0.24,
        height=lbl.height + 0.14,
        fill_color="#000000",
        fill_opacity=0.68,
        stroke_width=0,
    )
    lbl.move_to(bg.get_center())
    return VGroup(bg, lbl)


def make_token_chip(
    token_str: str,
    idx_tex: str,
    color: str = C_BLUE,
    width: float = 0.84,
    height: float = 0.46,
) -> VGroup:
    box = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, 0.14),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.5,
    )
    tok = MathTex(rf"\text{{{token_str}}}", font_size=26, color=C_WHITE)
    tok.move_to(box.get_center())
    idx = MathTex(idx_tex, font_size=22, color=C_SILVER)
    idx.next_to(box, UP, buff=0.08)
    g = VGroup(box, tok, idx)
    g.box = box
    g.tok = tok
    g.idx = idx
    return g


def make_brackets(
    target: VMobject,
    color: str = C_SILVER,
    buff: float = 0.08,
    tick: float = 0.10,
    stroke_width: float = 2.0,
) -> VGroup:
    h = target.height + 0.14
    x_l = target.get_left()[0] - buff
    x_r = target.get_right()[0] + buff
    yc = target.get_center()[1]
    y_top, y_bot = yc + h / 2, yc - h / 2

    left_b = VGroup(
        Line([x_l + tick, y_top, 0], [x_l, y_top, 0], color=color, stroke_width=stroke_width),
        Line([x_l, y_top, 0], [x_l, y_bot, 0], color=color, stroke_width=stroke_width),
        Line([x_l, y_bot, 0], [x_l + tick, y_bot, 0], color=color, stroke_width=stroke_width),
    )
    right_b = VGroup(
        Line([x_r - tick, y_top, 0], [x_r, y_top, 0], color=color, stroke_width=stroke_width),
        Line([x_r, y_top, 0], [x_r, y_bot, 0], color=color, stroke_width=stroke_width),
        Line([x_r, y_bot, 0], [x_r - tick, y_bot, 0], color=color, stroke_width=stroke_width),
    )
    return VGroup(left_b, right_b)


def make_numeric_vector(
    values: Sequence[float],
    color: str = C_BLUE,
    cell_w: float = 0.66,
    cell_h: float = 0.34,
    gap: float = 0.04,
    font_size: int = 21,
    label_tex: str | None = None,
    label_dir=DOWN,
    label_color: str | None = None,
    horizontal: bool = False,
    ellipsis: bool = False,
    fmt: str = "+.2f",
) -> VGroup:
    """Authentic 3b1b vector: Computer Modern MathTex numerals inside bare tinted fills & thin brackets."""
    cells = VGroup()
    nums = VGroup()
    vmax = max((abs(v) for v in values), default=1.0) or 1.0
    for v in values:
        mag = min(1.0, abs(v) / vmax)
        # Subtle borderless tinted fill (no inner rounded-box borders)
        fill_t = (0.12 + 0.24 * mag) if v >= 0 else (0.06 + 0.14 * mag)
        rect = Rectangle(
            width=cell_w,
            height=cell_h,
            fill_color=lerp_hex("#04070B", color, fill_t),
            fill_opacity=0.92,
            stroke_width=0,
        )
        txt = MathTex(format(v, fmt), font_size=font_size, color=C_WHITE)
        if txt.width > cell_w - 0.05:
            txt.scale_to_fit_width(cell_w - 0.05)
        txt.move_to(rect.get_center())
        cells.add(VGroup(rect, txt))
        nums.add(txt)

    if ellipsis:
        dots = MathTex(r"\cdots" if horizontal else r"\vdots", font_size=font_size + 2, color=C_GREY)
        cells.add(dots)

    cells.arrange(RIGHT if horizontal else DOWN, buff=gap)
    brackets = make_brackets(cells, color=lerp_hex(C_GREY, color, 0.58), buff=0.06, tick=0.08, stroke_width=1.8)
    parts: list[VMobject] = [cells, brackets]

    lbl = None
    if label_tex:
        lbl = MathTex(label_tex, font_size=24, color=label_color or color)
        lbl.next_to(VGroup(cells, brackets), label_dir, buff=0.14)
        parts.append(lbl)

    grp = VGroup(*parts)
    grp.cells = cells
    grp.nums = nums
    grp.brackets = brackets
    grp.label = lbl
    return grp


def make_vector_column(
    values: Sequence[float],
    color: str = C_BLUE,
    cell_w: float = 0.34,
    cell_h: float = 0.22,
    gap: float = 0.04,
    label_tex: str | None = None,
    label_dir=DOWN,
    label_color: str | None = None,
    show_brackets: bool = True,
    horizontal: bool = False,
) -> VGroup:
    """Compact magnitude-tinted sharp-corner vector cells inside crisp thin brackets."""
    cells = VGroup()
    vmax = max((abs(v) for v in values), default=1.0) or 1.0
    for v in values:
        mag = min(1.0, abs(v) / vmax)
        fill = lerp_hex("#0B1017", color if v >= 0 else C_RED, 0.18 + 0.72 * mag)
        rect = Rectangle(
            width=cell_w,
            height=cell_h,
            fill_color=fill,
            fill_opacity=1.0,
            stroke_color=lerp_hex(C_DIM, color if v >= 0 else C_RED, 0.35 + 0.35 * mag),
            stroke_width=0.7,
        )
        cells.add(rect)
    cells.arrange(RIGHT if horizontal else DOWN, buff=gap)

    parts: list[VMobject] = [cells]
    brackets = None
    if show_brackets:
        brackets = make_brackets(cells, color=lerp_hex(C_GREY, color, 0.45), buff=0.055, tick=0.07, stroke_width=1.7)
        parts.append(brackets)

    lbl = None
    if label_tex:
        lbl = MathTex(label_tex, font_size=24, color=label_color or color)
        lbl.next_to(VGroup(*parts), label_dir, buff=0.14)
        parts.append(lbl)

    grp = VGroup(*parts)
    grp.cells = cells
    grp.brackets = brackets
    grp.label = lbl
    return grp


def make_gate_box(
    label_tex: str,
    sub_tex: str = "",
    color: str = C_BLUE,
    width: float = 1.35,
    height: float = 0.78,
) -> VGroup:
    """Sharp-cornered 3b1b linear operator box with unified Computer Modern math labels."""
    box = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, 0.14),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.8,
    )
    main = MathTex(label_tex, font_size=28, color=color)
    if sub_tex:
        sub = MathTex(sub_tex, font_size=19, color=C_SILVER)
        inner = VGroup(main, sub).arrange(DOWN, buff=0.07)
        inner.move_to(box.get_center())
        g = VGroup(box, main, sub)
        g.sub = sub
    else:
        main.move_to(box.get_center())
        g = VGroup(box, main)
        g.sub = None
    g.box = box
    g.main = main
    return g


class AttentionGrid(VGroup):
    """3b1b T x T sharp-corner matrix grid with individually addressable cells & MathTex labels."""

    def __init__(
        self,
        n: int,
        cell_w: float = 1.04,
        cell_h: float = 0.60,
        gap: float = 0.05,
        stroke_color: str = C_DIM,
    ) -> None:
        super().__init__()
        self.n = n
        self.cell_w = cell_w
        self.cell_h = cell_h
        self.rects: list[list[Rectangle]] = []
        self.texts: list[list[VMobject | None]] = []

        grid_group = VGroup()
        for r in range(n):
            row_rects = []
            row_texts: list[VMobject | None] = []
            for c in range(n):
                rect = Rectangle(
                    width=cell_w,
                    height=cell_h,
                    fill_color=C_CELL_BG,
                    fill_opacity=1.0,
                    stroke_color=stroke_color,
                    stroke_width=1.0,
                )
                rect.move_to(
                    [
                        (c - (n - 1) / 2.0) * (cell_w + gap),
                        ((n - 1) / 2.0 - r) * (cell_h + gap),
                        0.0,
                    ]
                )
                row_rects.append(rect)
                row_texts.append(None)
                grid_group.add(rect)
            self.rects.append(row_rects)
            self.texts.append(row_texts)

        self.grid_group = grid_group
        self.brackets = make_brackets(grid_group, color=C_SILVER, buff=0.10, tick=0.12, stroke_width=2.0)
        self.add(grid_group, self.brackets)

    def cell_center(self, r: int, c: int) -> np.ndarray:
        return self.rects[r][c].get_center()

    def make_cell_label(self, r: int, c: int, tex: str, color: str = C_WHITE, font_size: int = 23) -> MathTex:
        m = MathTex(tex, font_size=font_size, color=color)
        m.move_to(self.cell_center(r, c))
        return m
