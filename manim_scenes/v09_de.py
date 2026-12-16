"""Video 9 Parts D & E — Grant Sanderson x Karpathy 3b1b Manim CE 0.22.1 scenes.

Five scenes covering GPT-2 (124M) data loading, weight tying, initialization,
residual projection scaling, and FlashAttention:
  - Step9D1 (9:d1): DataLoaderLite.next_batch
  - Step9D2 (9:d2): Weight tying: wte and lm_head share one tensor
  - Step9D3 (9:d3): Init: normal with std 0.02, zero biases
  - Step9D4 (9:d4): Scale down the residual projections
  - Step9E1 (9:e1): Flash attention in one call
"""
from __future__ import annotations

import math
import numpy as np
from manim import (
    BLACK,
    DOWN,
    LEFT,
    RIGHT,
    UL,
    UP,
    UR,
    Arrow,
    Axes,
    Circle,
    Create,
    CurvedArrow,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    GrowArrow,
    GrowFromEdge,
    LaggedStart,
    Line,
    MathTex,
    Rectangle,
    ShowPassingFlash,
    SurroundingRectangle,
    VGroup,
    Write,
    smooth,
)

from style_3b1b import (
    AttentionGrid,
    BeatMovingCameraScene,
    C_BLUE,
    C_BLUE_D,
    C_CELL_BG,
    C_DIM,
    C_GOLD,
    C_GOLD_D,
    C_GREEN,
    C_GREEN_D,
    C_GREY,
    C_PURPLE,
    C_RED,
    C_RED_D,
    C_SILVER,
    C_TEAL,
    C_TEAL_D,
    C_WHITE,
    C_YELLOW,
    lerp_hex,
    make_gate_box,
    make_numeric_vector,
)


def _bar_row(
    label_tex: str,
    val_tex: str,
    bar_w: float,
    color: str,
    bar_h: float = 0.44,
    label_w: float = 3.0,
) -> VGroup:
    """Sharp-corner horizontal comparison bar with unified MathTex label and value."""
    lbl = MathTex(label_tex, font_size=24, color=C_SILVER)
    bar = Rectangle(
        width=max(0.18, bar_w),
        height=bar_h,
        fill_color=lerp_hex("#000000", color, 0.70),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    bar.move_to([bar_w / 2.0, 0.0, 0.0])
    lbl.move_to([-label_w / 2.0 - 0.25, 0.0, 0.0])
    lbl.align_to([-0.25, 0.0, 0.0], RIGHT)
    val = MathTex(val_tex, font_size=24, color=color)
    val.next_to(bar, RIGHT, buff=0.22)
    g = VGroup(lbl, bar, val)
    g.lbl = lbl
    g.bar = bar
    g.val = val
    return g


def _make_tape(
    n_cells: int,
    labels: list[str],
    cell_w: float = 0.86,
    cell_h: float = 0.54,
    gap: float = 0.05,
    color: str = C_BLUE,
    font_size: int = 21,
) -> VGroup:
    """Contiguous sharp-corner 1D token tape with index ticks above each cell."""
    cells = VGroup()
    rects = []
    idx_lbls = VGroup()
    for i in range(n_cells):
        r = Rectangle(
            width=cell_w,
            height=cell_h,
            fill_color=C_CELL_BG,
            fill_opacity=1.0,
            stroke_color=C_DIM,
            stroke_width=1.2,
        )
        t = MathTex(labels[i], font_size=font_size, color=C_WHITE).move_to(r)
        cell = VGroup(r, t)
        cells.add(cell)
        rects.append(r)
    cells.arrange(RIGHT, buff=gap)
    for i, cell in enumerate(cells):
        idx_t = MathTex(str(i), font_size=16, color=C_GREY).next_to(cell, UP, buff=0.14)
        idx_lbls.add(idx_t)
    g = VGroup(cells, idx_lbls)
    g.cells = cells
    g.rects = rects
    g.idx_lbls = idx_lbls
    return g


# ===========================================================================
# 9:d1 — DataLoaderLite.next_batch
# ===========================================================================
class Step9D1(BeatMovingCameraScene):
    step_id = "9:d1"
    step_title = "DataLoaderLite.next_batch"

    NARRATION = [
        # Chapter 1: The Token Tape
        {
            "id": "d1_1a_tape",
            "narration": "DataLoaderLite loads the entire encoded dataset into memory as one flat one dimensional tensor of token IDs.",
            "pause": 0.25,
        },
        {
            "id": "d1_1b_cursor",
            "narration": "A single integer cursor called current_position tracks where the next training batch begins on this tape.",
            "pause": 0.25,
        },
        {
            "id": "d1_1c_slice",
            "narration": "To build a batch of B rows by T columns, we slice B times T plus one consecutive tokens starting at that cursor.",
            "pause": 0.35,
        },
        # Chapter 2: Inputs x and Shifted Targets y
        {
            "id": "d1_2a_buf",
            "narration": "That extra plus one token is essential so the very last input in the batch still has a valid next token target.",
            "pause": 0.25,
        },
        {
            "id": "d1_2b_xy",
            "narration": "Dropping the last element gives the inputs x, while dropping the first element shifts every target y one step ahead.",
            "pause": 0.25,
        },
        {
            "id": "d1_2c_view",
            "narration": "Calling view with B and T folds both flat slices into neat two dimensional grids ready for the transformer.",
            "pause": 0.35,
        },
        # Chapter 3: Advancing the Cursor
        {
            "id": "d1_3a_advance",
            "narration": "After returning a batch, we advance current_position forward by exactly B times T tokens, not B times T plus one.",
            "pause": 0.25,
        },
        {
            "id": "d1_3b_batch2",
            "narration": "The next call starts right where the previous inputs ended, using that old final target as the new first input.",
            "pause": 0.25,
        },
        {
            "id": "d1_3c_no_overlap",
            "narration": "Every token in the corpus is visited in order once per epoch with zero gaps and zero duplicated input windows.",
            "pause": 0.35,
        },
        # Chapter 4: Wrapping Around at Epoch End
        {
            "id": "d1_4a_end",
            "narration": "As training continues, current_position marches all the way toward the tail of the token tensor.",
            "pause": 0.25,
        },
        {
            "id": "d1_4b_check",
            "narration": "Before finishing next_batch, we check whether the upcoming B times T plus one slice would run past len of tokens.",
            "pause": 0.25,
        },
        {
            "id": "d1_4c_wrap",
            "narration": "Whenever the next batch would overflow the end, we reset current_position back to zero to stream the next epoch cleanly.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        tok_ids = ["5962", "22307", "25", "198", "8421", "356", "5120", "597", "2252", "11", "3285", "502"]

        # -------------------------------------------------------------------
        # CHAPTER 1: The Token Tape
        # -------------------------------------------------------------------
        with self.chapter(
            "The Token Tape",
            "self.tokens is a flat 1D tape; next_batch slices B*T+1 tokens from current_position.",
            slug="ch1_tape",
        ):
            with self.microbeat("d1_1a_tape"):
                hdr = MathTex(r"\text{DataLoaderLite: Continuous Token Tape}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.50))
                self.set_shape_badge(
                    r"B=2,\; T=4,\; B\cdot T + 1 = 9",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.18, hi=0.32),
                )

                tape_lbl = MathTex(r"\text{self.tokens}", font_size=26, color=C_SILVER)
                tape = _make_tape(12, tok_ids, cell_w=0.88, cell_h=0.58, gap=0.05, font_size=19)
                tape.move_to([0.0, 0.55, 0.0])
                tape_lbl.next_to(tape, UP, buff=0.42)
                dots_r = MathTex(r"\cdots", font_size=28, color=C_GREY).next_to(tape.cells, RIGHT, buff=0.14)

                self.play(
                    FadeIn(tape_lbl, shift=DOWN * 0.10),
                    LaggedStart(*[FadeIn(c, shift=UP * 0.08) for c in tape.cells], lag_ratio=0.05),
                    FadeIn(tape.idx_lbls),
                    FadeIn(dots_r),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d1_1b_cursor"):
                p0 = tape.cells[0].get_bottom() + DOWN * 0.10
                cursor_arr = Arrow(p0 + DOWN * 0.85, p0, buff=0.04, color=C_YELLOW, stroke_width=2.6)
                cursor_lbl = MathTex(r"\text{current\_position} = 0", font_size=25, color=C_YELLOW)
                cursor_lbl.next_to(cursor_arr, DOWN, buff=0.12)
                cursor_lbl.shift(RIGHT * 1.15)
                self.play(
                    GrowArrow(cursor_arr),
                    Write(cursor_lbl),
                    tape.rects[0].animate.set_stroke(C_YELLOW, width=2.2),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("d1_1c_slice"):
                win_cells = VGroup(*[tape.cells[i] for i in range(9)])
                win_rect = SurroundingRectangle(win_cells, color=C_BLUE, buff=0.07, stroke_width=2.2)
                buf_eq = MathTex(
                    r"\text{buf} = \text{tokens}[\,\text{pos} : \text{pos} + B\cdot T + 1\,]",
                    font_size=27,
                    color=C_BLUE,
                ).move_to([0.35, -1.85, 0.0])
                self.play(
                    Create(win_rect),
                    *[
                        tape.rects[i].animate.set_fill(lerp_hex(C_CELL_BG, C_BLUE, 0.25), opacity=1.0)
                        for i in range(8)
                    ],
                    tape.rects[8].animate.set_fill(lerp_hex(C_CELL_BG, C_GOLD, 0.34), opacity=1.0)
                    .set_stroke(C_GOLD, width=2.0),
                    Write(buf_eq),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )
                ch1_group = VGroup(tape_lbl, tape, dots_r, cursor_arr, cursor_lbl, win_rect, buf_eq)

        # -------------------------------------------------------------------
        # CHAPTER 2: Inputs x and Shifted Targets y
        # -------------------------------------------------------------------
        with self.chapter(
            "Inputs x and Shifted Targets y",
            "x = buf[:-1].view(B, T) and y = buf[1:].view(B, T) shift targets by 1 token.",
            slug="ch2_xy",
        ):
            with self.microbeat("d1_2a_buf"):
                hdr2 = MathTex(r"\text{Slice } \text{buf} \text{ into } x \text{ and } y", font_size=34, color=C_TEAL)
                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                buf_tape = _make_tape(9, tok_ids[:9], cell_w=0.92, cell_h=0.56, gap=0.06, font_size=20)
                buf_tape.move_to([0.0, 1.75, 0.0])
                buf_tag = MathTex(r"\text{buf}\;(9)", font_size=24, color=C_SILVER).next_to(buf_tape.cells, LEFT, buff=0.25)
                extra_lbl = MathTex(r"+1 \text{ lookahead}", font_size=20, color=C_GOLD)
                extra_lbl.next_to(buf_tape.cells[8], DOWN, buff=0.14)

                self.play(
                    FadeIn(buf_tag),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.08) for c in buf_tape.cells], lag_ratio=0.05),
                    FadeIn(buf_tape.idx_lbls),
                    buf_tape.rects[8].animate.set_fill(lerp_hex(C_CELL_BG, C_GOLD, 0.35), opacity=1.0)
                    .set_stroke(C_GOLD, width=2.0),
                    FadeIn(extra_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d1_2b_xy"):
                x_strip = VGroup()
                y_strip = VGroup()
                for i in range(8):
                    rx = Rectangle(
                        width=0.92, height=0.48,
                        fill_color=lerp_hex(C_CELL_BG, C_BLUE, 0.28), fill_opacity=1.0,
                        stroke_color=C_BLUE, stroke_width=1.4,
                    )
                    tx = MathTex(tok_ids[i], font_size=19, color=C_WHITE).move_to(rx)
                    x_strip.add(VGroup(rx, tx))

                    ry = Rectangle(
                        width=0.92, height=0.48,
                        fill_color=lerp_hex(C_CELL_BG, C_TEAL, 0.28), fill_opacity=1.0,
                        stroke_color=C_TEAL, stroke_width=1.4,
                    )
                    ty = MathTex(tok_ids[i + 1], font_size=19, color=C_WHITE).move_to(ry)
                    y_strip.add(VGroup(ry, ty))

                x_strip.arrange(RIGHT, buff=0.06)
                y_strip.arrange(RIGHT, buff=0.06)
                # Align x_strip to buf[0..7] and y_strip to buf[1..8]
                x_strip.move_to([buf_tape.cells[0].get_center()[0] + (x_strip.width - 0.92) / 2.0, 0.42, 0.0])
                y_strip.move_to([buf_tape.cells[1].get_center()[0] + (y_strip.width - 0.92) / 2.0, -0.42, 0.0])

                x_lbl = MathTex(r"\text{buf}[:-1]", font_size=22, color=C_BLUE).next_to(x_strip, LEFT, buff=0.22)
                y_lbl = MathTex(r"\text{buf}[1:]", font_size=22, color=C_TEAL).next_to(y_strip, LEFT, buff=0.22)

                self.play(
                    FadeOut(extra_lbl),
                    FadeIn(x_lbl),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.14) for c in x_strip], lag_ratio=0.04),
                    FadeIn(y_lbl),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.14) for c in y_strip], lag_ratio=0.04),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d1_2c_view"):
                gx = AttentionGrid(n=2, n_cols=4, cell_w=0.98, cell_h=0.50, gap=0.05, stroke_color=C_BLUE)
                gy = AttentionGrid(n=2, n_cols=4, cell_w=0.98, cell_h=0.50, gap=0.05, stroke_color=C_TEAL)
                gx.move_to([-2.95, -2.05, 0.0])
                gy.move_to([2.95, -2.05, 0.0])

                gx_lbls = VGroup()
                gy_lbls = VGroup()
                for r in range(2):
                    for c in range(4):
                        idx = r * 4 + c
                        gx.rects[r][c].set_fill(lerp_hex(C_CELL_BG, C_BLUE, 0.24), opacity=1.0)
                        gy.rects[r][c].set_fill(lerp_hex(C_CELL_BG, C_TEAL, 0.24), opacity=1.0)
                        gx_lbls.add(gx.make_cell_label(r, c, tok_ids[idx], color=C_WHITE, font_size=18))
                        gy_lbls.add(gy.make_cell_label(r, c, tok_ids[idx + 1], color=C_WHITE, font_size=18))

                gx_title = MathTex(r"x\; (B, T) = (2, 4)", font_size=23, color=C_BLUE).next_to(gx, UP, buff=0.14)
                gy_title = MathTex(r"y\; (B, T) = (2, 4)", font_size=23, color=C_TEAL).next_to(gy, UP, buff=0.14)
                shift_arr = Arrow(gx.get_right() + RIGHT * 0.12, gy.get_left() + LEFT * 0.12, buff=0.08, color=C_YELLOW, stroke_width=2.0)
                shift_txt = MathTex(r"+1", font_size=22, color=C_YELLOW).next_to(shift_arr, UP, buff=0.06)

                self.play(
                    FadeIn(gx), FadeIn(gx_lbls), FadeIn(gx_title),
                    FadeIn(gy), FadeIn(gy_lbls), FadeIn(gy_title),
                    GrowArrow(shift_arr), FadeIn(shift_txt),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )
                ch2_group = VGroup(
                    buf_tape, buf_tag, x_strip, y_strip, x_lbl, y_lbl,
                    gx, gx_lbls, gx_title, gy, gy_lbls, gy_title, shift_arr, shift_txt,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Advancing the Cursor
        # -------------------------------------------------------------------
        with self.chapter(
            "Advancing the Cursor",
            "self.current_position += B * T steps cleanly to the next non-overlapping window.",
            slug="ch3_advance",
        ):
            with self.microbeat("d1_3a_advance"):
                hdr3 = MathTex(r"\text{self.current\_position} \;+=\; B \cdot T", font_size=34, color=C_YELLOW)
                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                # 18-cell compact tape showing Batch 0 [0..7] (+8) and Batch 1 [8..15] (+16)
                compact_lbls = [str(i) for i in range(18)]
                tape2 = _make_tape(18, compact_lbls, cell_w=0.60, cell_h=0.52, gap=0.04, font_size=17)
                tape2.idx_lbls.set_opacity(0.0)
                tape2.move_to([0.0, 0.85, 0.0])
                t2_title = MathTex(r"\text{Token indices } 0 \dots 17 \quad (B\cdot T = 8)", font_size=23, color=C_SILVER)
                t2_title.next_to(tape2.cells, UP, buff=0.24)

                b0_box = SurroundingRectangle(VGroup(*[tape2.cells[i] for i in range(8)]), color=C_BLUE, buff=0.05, stroke_width=2.0)
                b0_lbl = MathTex(r"\text{Batch 0: } x \in [0..7]", font_size=22, color=C_BLUE).next_to(b0_box, UP, buff=0.10)

                c_dot = Dot(tape2.cells[0].get_bottom() + DOWN * 0.28, color=C_YELLOW, radius=0.09)
                c_arr = Arrow(c_dot.get_center() + DOWN * 0.65, c_dot.get_center() + UP * 0.16, buff=0.02, color=C_YELLOW, stroke_width=2.4)
                c_txt = MathTex(r"\text{pos} = 0", font_size=22, color=C_YELLOW).next_to(c_arr, DOWN, buff=0.08)

                self.play(
                    FadeIn(t2_title),
                    FadeIn(tape2.cells),
                    *[tape2.rects[i].animate.set_fill(lerp_hex(C_CELL_BG, C_BLUE, 0.24), opacity=1.0) for i in range(8)],
                    Create(b0_box),
                    FadeIn(c_arr), FadeIn(c_txt),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d1_3b_batch2"):
                # Slide cursor from 0 to 8
                dx = tape2.cells[8].get_center()[0] - tape2.cells[0].get_center()[0]
                step_arc = CurvedArrow(
                    tape2.cells[0].get_bottom() + DOWN * 0.30,
                    tape2.cells[8].get_bottom() + DOWN * 0.30,
                    angle=0.45,
                    color=C_YELLOW,
                    stroke_width=2.0,
                )
                step_lbl = MathTex(r"+ B\cdot T = +8", font_size=22, color=C_YELLOW).next_to(step_arc, DOWN, buff=0.06)
                c_txt2 = MathTex(r"\text{pos} = 8", font_size=22, color=C_YELLOW).move_to(c_txt.get_center() + RIGHT * dx)

                b1_box = SurroundingRectangle(VGroup(*[tape2.cells[i] for i in range(8, 16)]), color=C_TEAL, buff=0.05, stroke_width=2.0)

                self.play(
                    Create(step_arc),
                    FadeIn(step_lbl),
                    c_arr.animate.shift(RIGHT * dx),
                    FadeOut(c_txt), FadeIn(c_txt2),
                    Create(b1_box),
                    *[tape2.rects[i].animate.set_fill(lerp_hex(C_CELL_BG, C_TEAL, 0.24), opacity=1.0) for i in range(8, 16)],
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("d1_3c_no_overlap"):
                seam_box = SurroundingRectangle(tape2.cells[8], color=C_GOLD, buff=0.04, stroke_width=2.4)
                note_box = Rectangle(
                    width=9.2, height=0.82,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.14), fill_opacity=1.0,
                    stroke_color=C_GREEN, stroke_width=1.6,
                ).move_to([0.0, -2.10, 0.0])
                note_txt = MathTex(
                    r"\text{Token } 8:\; \text{last target of Batch 0} \;\longrightarrow\; \text{first input of Batch 1}",
                    font_size=24,
                    color=C_GREEN,
                ).move_to(note_box)
                self.play(
                    Create(seam_box),
                    FadeIn(note_box, shift=UP * 0.10),
                    Write(note_txt),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
                ch3_group = VGroup(
                    t2_title, tape2.cells, b0_box, b1_box, c_arr, c_txt2,
                    step_arc, step_lbl, seam_box, note_box, note_txt,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Wrapping Around at Epoch End
        # -------------------------------------------------------------------
        with self.chapter(
            "Wrapping Around at Epoch End",
            "When pos + (B*T + 1) > len(tokens), reset current_position = 0 for the next epoch.",
            slug="ch4_wrap",
        ):
            with self.microbeat("d1_4a_end"):
                hdr4 = MathTex(r"\text{Epoch Wrap-Around Guard}", font_size=34, color=C_GOLD)
                self.play(FadeOut(ch3_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                # Long corpus bar from 0 to N = len(tokens)
                bar_full = Rectangle(
                    width=9.8, height=0.68,
                    fill_color=lerp_hex(C_CELL_BG, C_BLUE, 0.14), fill_opacity=1.0,
                    stroke_color=C_BLUE, stroke_width=1.6,
                ).move_to([-0.55, 0.90, 0.0])
                lbl_0 = MathTex(r"0", font_size=22, color=C_SILVER).move_to(bar_full.get_corner(UL) + UP * 0.28)
                lbl_N = MathTex(r"\text{len(tokens)}", font_size=21, color=C_SILVER).move_to(bar_full.get_corner(UR) + UP * 0.28)
                end_tick = DashedLine(
                    bar_full.get_corner(UR) + UP * 0.10,
                    bar_full.get_corner(UR) + DOWN * 0.85,
                    color=C_SILVER, stroke_width=1.6,
                )

                # Visited portion up to near the end
                visited = Rectangle(
                    width=8.6, height=0.68,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.34), fill_opacity=1.0,
                    stroke_width=0.0,
                ).align_to(bar_full, LEFT).move_to([bar_full.get_left()[0] + 4.3, 0.90, 0.0])

                pos_x = bar_full.get_left()[0] + 8.6
                pos_arr = Arrow([pos_x, -0.05, 0.0], [pos_x, 0.52, 0.0], buff=0.02, color=C_YELLOW, stroke_width=2.4)
                pos_lbl = MathTex(r"\text{pos}", font_size=23, color=C_YELLOW).next_to(pos_arr, DOWN, buff=0.08)

                self.play(
                    FadeIn(bar_full), FadeIn(lbl_0), FadeIn(lbl_N), Create(end_tick),
                    GrowFromEdge(visited, LEFT),
                    GrowArrow(pos_arr), FadeIn(pos_lbl),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d1_4b_check"):
                # Next window extending past right edge of bar_full
                ov_box = Rectangle(
                    width=2.15, height=0.68,
                    fill_color=lerp_hex("#000000", C_RED, 0.35), fill_opacity=1.0,
                    stroke_color=C_RED, stroke_width=2.0,
                ).move_to([pos_x + 2.15 / 2.0, 0.90, 0.0])
                ov_lbl = MathTex(r"B\cdot T + 1 \text{ overflows!}", font_size=21, color=C_RED)
                ov_lbl.move_to([ov_box.get_center()[0] + 0.15, 2.05, 0.0])
                guard_eq = MathTex(
                    r"\text{if } \text{pos} + (B\cdot T + 1) > \text{len(tokens)}:",
                    font_size=27,
                    color=C_RED,
                ).move_to([0.0, -1.35, 0.0])
                self.play(
                    FadeIn(ov_box, shift=RIGHT * 0.10),
                    FadeIn(ov_lbl),
                    Write(guard_eq),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d1_4c_wrap"):
                wrap_arc = CurvedArrow(
                    [pos_x, 0.48, 0.0],
                    [bar_full.get_left()[0] + 0.08, 0.48, 0.0],
                    angle=-0.42,
                    color=C_YELLOW,
                    stroke_width=2.6,
                )
                reset_box = Rectangle(
                    width=5.4, height=0.68,
                    fill_color=C_YELLOW, fill_opacity=1.0,
                    stroke_color=C_YELLOW, stroke_width=1.4,
                ).move_to([0.0, -2.35, 0.0])
                reset_txt = MathTex(r"\text{self.current\_position} = 0", font_size=26, color=BLACK).move_to(reset_box)
                self.play(
                    Create(wrap_arc),
                    FadeIn(reset_box, shift=UP * 0.10),
                    FadeIn(reset_txt),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 9:d2 — Weight tying: wte and lm_head share one tensor
# ===========================================================================
class Step9D2(BeatMovingCameraScene):
    step_id = "9:d2"
    step_title = "Weight tying: wte and lm_head share one tensor"

    NARRATION = [
        # Chapter 1: Two Giant Matrices
        {
            "id": "d2_1a_ends",
            "narration": "A GPT two model meets the vocabulary twice, once at the bottom token embedding wte and again at the top classifier lm_head.",
            "pause": 0.25,
        },
        {
            "id": "d2_1b_shapes",
            "narration": "Both layers store a massive matrix of fifty thousand two hundred fifty seven vocabulary rows by seven hundred sixty eight channels.",
            "pause": 0.25,
        },
        {
            "id": "d2_1c_cost",
            "narration": "Each table alone holds thirty eight point six million parameters, so keeping two separate copies wastes over thirty percent of the model.",
            "pause": 0.35,
        },
        # Chapter 2: One Physical Tensor in Memory
        {
            "id": "d2_2a_tie",
            "narration": "Following the Attention Is All You Need and GPT two papers, one line of PyTorch ties both weights to the exact same tensor.",
            "pause": 0.25,
        },
        {
            "id": "d2_2b_ptr",
            "narration": "Assigning wte dot weight equal to lm_head dot weight discards the duplicate table so both modules share one memory pointer.",
            "pause": 0.25,
        },
        {
            "id": "d2_2c_savings",
            "narration": "Parameter count drops immediately from one hundred sixty three million down to GPT two's iconic one hundred twenty four million.",
            "pause": 0.35,
        },
        # Chapter 3: Shared Token Geometry
        {
            "id": "d2_3a_space",
            "narration": "Weight tying is not just a memory trick, because it also enforces a clean geometric symmetry across the vocabulary.",
            "pause": 0.25,
        },
        {
            "id": "d2_3b_input",
            "narration": "At the input layer, semantically related tokens sit close together as rows in the shared embedding matrix.",
            "pause": 0.25,
        },
        {
            "id": "d2_3c_output",
            "narration": "At the output classifier, taking dot products with those exact same rows gives similar tokens similar next token probabilities.",
            "pause": 0.35,
        },
        # Chapter 4: Dual Gradient Flow
        {
            "id": "d2_4a_loss",
            "narration": "During backpropagation, the cross entropy loss sends gradients into this single shared weight matrix along two distinct paths.",
            "pause": 0.25,
        },
        {
            "id": "d2_4b_sum",
            "narration": "PyTorch autograd automatically sums the gradient arriving from lm_head with the gradient flowing back to wte.",
            "pause": 0.25,
        },
        {
            "id": "d2_4c_summary",
            "narration": "Every update refines one unified token geometry from both ends at once, saving thirty eight point six million parameters for better generalization.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Two Giant Matrices
        # -------------------------------------------------------------------
        with self.chapter(
            "Two Giant Matrices",
            "wte and lm_head both have shape (50257, 768) = 38.6M parameters each.",
            slug="ch1_two_mats",
        ):
            with self.microbeat("d2_1a_ends"):
                hdr = MathTex(r"\text{GPT-2 Vocabulary Layers: } \text{wte} \text{ \& } \text{lm\_head}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.50))
                self.set_shape_badge(
                    r"V=50257,\; C=768",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.18, hi=0.32),
                )

                # Horizontal pipeline left-to-right
                idx_b = make_gate_box(r"\text{idx}", r"(B, T)", color=C_SILVER, width=1.25, height=0.78)
                wte_b = make_gate_box(r"\text{wte}", r"50257 \times 768", color=C_BLUE, width=2.15, height=1.05)
                blk_b = make_gate_box(r"12 \times \text{Block}", r"85.8\text{M}", color=C_GREY, width=2.25, height=1.05)
                lmh_b = make_gate_box(r"\text{lm\_head}", r"50257 \times 768", color=C_TEAL, width=2.15, height=1.05)
                log_b = make_gate_box(r"\text{logits}", r"(B, T, V)", color=C_SILVER, width=1.45, height=0.78)

                pipe = VGroup(idx_b, wte_b, blk_b, lmh_b, log_b).arrange(RIGHT, buff=0.42).move_to([0.0, 0.75, 0.0])
                arrs = VGroup(
                    *[
                        Arrow(pipe[i].get_right(), pipe[i + 1].get_left(), buff=0.06, color=C_SILVER, stroke_width=1.8)
                        for i in range(4)
                    ]
                )

                self.play(
                    LaggedStart(*[FadeIn(b, shift=RIGHT * 0.12) for b in pipe], lag_ratio=0.10),
                    LaggedStart(*[GrowArrow(a) for a in arrs], lag_ratio=0.10),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d2_1b_shapes"):
                r_wte = SurroundingRectangle(wte_b, color=C_YELLOW, buff=0.08, stroke_width=2.0)
                r_lmh = SurroundingRectangle(lmh_b, color=C_YELLOW, buff=0.08, stroke_width=2.0)
                sh_eq = MathTex(
                    r"\text{wte.weight.shape} = \text{lm\_head.weight.shape} = (50257,\; 768)",
                    font_size=26,
                    color=C_YELLOW,
                ).move_to([0.0, -0.78, 0.0])
                self.play(
                    Create(r_wte), Create(r_lmh), Write(sh_eq),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d2_1c_cost"):
                cost_box = Rectangle(
                    width=8.6, height=0.84,
                    fill_color=lerp_hex("#000000", C_RED, 0.16), fill_opacity=1.0,
                    stroke_color=C_RED, stroke_width=1.6,
                ).move_to([0.0, -2.02, 0.0])
                cost_txt = MathTex(
                    r"50257 \times 768 = 38.6\text{M} \quad \Longrightarrow \quad 2 \times 38.6\text{M} = 77.2\text{M params!}",
                    font_size=25,
                    color=C_RED,
                ).move_to(cost_box)
                self.play(
                    FadeIn(cost_box, shift=UP * 0.10),
                    Write(cost_txt),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
                ch1_group = VGroup(pipe, arrs, r_wte, r_lmh, sh_eq, cost_box, cost_txt)

        # -------------------------------------------------------------------
        # CHAPTER 2: One Physical Tensor in Memory
        # -------------------------------------------------------------------
        with self.chapter(
            "One Physical Tensor in Memory",
            "self.transformer.wte.weight = self.lm_head.weight saves 38.6M parameters (~31%).",
            slug="ch2_tie",
        ):
            with self.microbeat("d2_2a_tie"):
                hdr2 = MathTex(r"\text{wte.weight} \;=\; \text{lm\_head.weight}", font_size=34, color=C_YELLOW)
                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                wte_mod = make_gate_box(r"\text{wte}", r"\text{input lookup}", color=C_BLUE, width=2.40, height=0.92)
                lmh_mod = make_gate_box(r"\text{lm\_head}", r"\text{output proj}", color=C_TEAL, width=2.40, height=0.92)
                wte_mod.move_to([-3.65, 1.55, 0.0])
                lmh_mod.move_to([3.65, 1.55, 0.0])

                old_mem = make_gate_box(r"W_{\text{old}}", r"38.6\text{M}", color=C_RED, width=2.10, height=0.88)
                old_mem.move_to([-3.65, -0.15, 0.0])
                shared_mem = make_gate_box(r"W \in \mathbb{R}^{50257 \times 768}", r"\text{1 shared tensor (38.6M)}", color=C_YELLOW, width=4.20, height=1.06)
                shared_mem.move_to([0.0, -0.15, 0.0])

                arr_old = Arrow(wte_mod.get_bottom(), old_mem.get_top(), buff=0.08, color=C_RED, stroke_width=1.8)
                arr_lm = Arrow(lmh_mod.get_bottom(), shared_mem.get_top() + RIGHT * 1.1, buff=0.08, color=C_TEAL, stroke_width=2.0)

                self.play(
                    FadeIn(wte_mod), FadeIn(lmh_mod),
                    FadeIn(old_mem), GrowArrow(arr_old),
                    FadeIn(shared_mem), GrowArrow(arr_lm),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d2_2b_ptr"):
                arr_tie = Arrow(wte_mod.get_bottom(), shared_mem.get_top() + LEFT * 1.1, buff=0.08, color=C_YELLOW, stroke_width=2.4)
                ptr_lbl = MathTex(
                    r"\text{wte.weight.data\_ptr()} \;==\; \text{lm\_head.weight.data\_ptr()}",
                    font_size=23,
                    color=C_YELLOW,
                ).next_to(shared_mem, DOWN, buff=0.22)
                self.play(
                    FadeOut(old_mem, shift=DOWN * 0.25),
                    FadeOut(arr_old),
                    GrowArrow(arr_tie),
                    Write(ptr_lbl),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d2_2c_savings"):
                row_untied = _bar_row(r"\text{Untied GPT-2}", r"163.0\text{M}", bar_w=5.40, color=C_RED, bar_h=0.38, label_w=2.5)
                row_tied = _bar_row(r"\text{Weight Tied}", r"124.4\text{M}", bar_w=5.40 * (124.4 / 163.0), color=C_GREEN, bar_h=0.38, label_w=2.5)
                row_untied.move_to([-0.35, -1.78, 0.0])
                row_tied.move_to([-0.35, -2.38, 0.0])
                row_tied.bar.align_to(row_untied.bar, LEFT)
                row_tied.lbl.align_to(row_untied.lbl, RIGHT)
                row_tied.val.next_to(row_tied.bar, RIGHT, buff=0.20)

                save_box = Rectangle(
                    width=2.55, height=0.50,
                    fill_color=C_YELLOW, fill_opacity=1.0,
                    stroke_color=C_YELLOW, stroke_width=1.2,
                ).move_to([4.55, -2.38, 0.0])
                save_txt = MathTex(r"-38.6\text{M}\;(-31\%)", font_size=20, color=BLACK).move_to(save_box)

                self.play(
                    FadeIn(row_untied.lbl), GrowFromEdge(row_untied.bar, LEFT), FadeIn(row_untied.val),
                    FadeIn(row_tied.lbl), GrowFromEdge(row_tied.bar, LEFT), FadeIn(row_tied.val),
                    FadeIn(save_box, shift=LEFT * 0.12), FadeIn(save_txt),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )
                ch2_group = VGroup(
                    wte_mod, lmh_mod, shared_mem, arr_lm, arr_tie, ptr_lbl,
                    row_untied, row_tied, save_box, save_txt,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Shared Token Geometry
        # -------------------------------------------------------------------
        with self.chapter(
            "Shared Token Geometry",
            "Similar tokens share nearby rows in W for both input embeddings and output logits.",
            slug="ch3_geom",
        ):
            with self.microbeat("d2_3a_space"):
                hdr3 = MathTex(r"\text{Shared Semantic Geometry in } \mathbb{R}^{768}", font_size=33, color=C_TEAL)
                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                ax = Axes(
                    x_range=[-3, 3, 1], y_range=[-2.2, 2.2, 1],
                    x_length=5.6, y_length=4.2,
                    axis_config={"color": C_DIM, "stroke_width": 1.4, "include_ticks": False},
                ).move_to([-2.45, -0.10, 0.0])
                origin = ax.c2p(0, 0)

                vec_specs = [
                    ("king", (2.15, 1.15), C_BLUE, DOWN + RIGHT),
                    ("queen", (1.65, 1.80), C_TEAL, UP + LEFT),
                    ("apple", (-2.0, -1.1), C_GOLD, LEFT),
                    ("pear", (-1.75, -1.55), C_PURPLE, LEFT),
                ]
                vec_mobs = VGroup()
                for name, (vx, vy), col, ldir in vec_specs:
                    tip = ax.c2p(vx, vy)
                    a = Arrow(origin, tip, buff=0.0, color=col, stroke_width=2.4)
                    t = MathTex(rf"\text{{{name}}}", font_size=21, color=col)
                    t.next_to(tip, ldir, buff=0.08)
                    vec_mobs.add(VGroup(a, t))

                self.play(
                    Create(ax),
                    LaggedStart(*[FadeIn(v) for v in vec_mobs], lag_ratio=0.14),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d2_3b_input"):
                in_card = Rectangle(
                    width=4.75, height=1.65,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.12), fill_opacity=1.0,
                    stroke_color=C_BLUE, stroke_width=1.5,
                ).move_to([3.35, 1.05, 0.0])
                in_t1 = MathTex(r"\text{Bottom (wte):}", font_size=24, color=C_BLUE)
                in_t2 = MathTex(r"e_i = W[i,:]", font_size=25, color=C_WHITE)
                in_t3 = MathTex(r"W[\text{king}] \approx W[\text{queen}]", font_size=22, color=C_SILVER)
                VGroup(in_t1, in_t2, in_t3).arrange(DOWN, buff=0.16).move_to(in_card)

                royalty_arc = Circle(radius=0.68, color=C_BLUE, stroke_width=1.4).move_to(ax.c2p(1.95, 1.58))
                self.play(
                    Create(royalty_arc),
                    FadeIn(in_card, shift=LEFT * 0.12),
                    Write(in_t1), FadeIn(in_t2), FadeIn(in_t3),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d2_3c_output"):
                h_tip = ax.c2p(2.25, 1.55)
                h_arr = Arrow(origin, h_tip, buff=0.0, color=C_YELLOW, stroke_width=3.0)
                h_lbl = MathTex(r"h_t", font_size=24, color=C_YELLOW).next_to(h_tip, RIGHT, buff=0.12)

                out_card = Rectangle(
                    width=4.75, height=1.65,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.12), fill_opacity=1.0,
                    stroke_color=C_TEAL, stroke_width=1.5,
                ).move_to([3.35, -1.10, 0.0])
                out_t1 = MathTex(r"\text{Top (lm\_head):}", font_size=24, color=C_TEAL)
                out_t2 = MathTex(r"\text{logit}_i = h_t \cdot W[i,:]", font_size=25, color=C_WHITE)
                out_t3 = MathTex(r"\text{logit}_{\text{king}} \approx \text{logit}_{\text{queen}}", font_size=22, color=C_YELLOW)
                VGroup(out_t1, out_t2, out_t3).arrange(DOWN, buff=0.16).move_to(out_card)

                self.play(
                    GrowArrow(h_arr), FadeIn(h_lbl),
                    FadeIn(out_card, shift=LEFT * 0.12),
                    Write(out_t1), FadeIn(out_t2), FadeIn(out_t3),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )
                ch3_group = VGroup(
                    ax, vec_mobs, royalty_arc, h_arr, h_lbl,
                    in_card, in_t1, in_t2, in_t3, out_card, out_t1, out_t2, out_t3,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Dual Gradient Flow
        # -------------------------------------------------------------------
        with self.chapter(
            "Dual Gradient Flow",
            "Autograd sums gradients from both wte and lm_head into the single shared weight tensor.",
            slug="ch4_grads",
        ):
            with self.microbeat("d2_4a_loss"):
                hdr4 = MathTex(r"\text{Backprop: Summed Gradients into } W", font_size=34, color=C_GREEN)
                self.play(FadeOut(ch3_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                w_box = make_gate_box(r"W", r"(50257, 768)", color=C_YELLOW, width=2.25, height=1.02)
                w_box.move_to([-4.35, 0.35, 0.0])

                b_wte = make_gate_box(r"\text{wte}", r"\text{bottom}", color=C_BLUE, width=1.85, height=0.76)
                b_lmh = make_gate_box(r"\text{lm\_head}", r"\text{top}", color=C_TEAL, width=1.85, height=0.76)
                b_wte.move_to([-0.25, 0.92, 0.0])
                b_lmh.move_to([-0.25, -0.22, 0.0])

                loss_box = make_gate_box(r"\mathcal{L}", r"\text{cross entropy}", color=C_RED, width=2.25, height=1.02)
                loss_box.move_to([3.85, 0.35, 0.0])

                f1 = Arrow(w_box.get_right(), b_wte.get_left(), buff=0.08, color=C_DIM, stroke_width=1.8)
                f2 = Arrow(w_box.get_right(), b_lmh.get_left(), buff=0.08, color=C_DIM, stroke_width=1.8)
                f3 = Arrow(b_wte.get_right(), loss_box.get_left(), buff=0.08, color=C_DIM, stroke_width=1.8)
                f4 = Arrow(b_lmh.get_right(), loss_box.get_left(), buff=0.08, color=C_DIM, stroke_width=1.8)

                self.play(
                    FadeIn(w_box), FadeIn(b_wte), FadeIn(b_lmh), FadeIn(loss_box),
                    Create(f1), Create(f2), Create(f3), Create(f4),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d2_4b_sum"):
                g_top = CurvedArrow(loss_box.get_top() + UP * 0.05, w_box.get_top() + UP * 0.05, angle=0.58, color=C_BLUE, stroke_width=2.6)
                g_bot = CurvedArrow(loss_box.get_bottom() + DOWN * 0.05, w_box.get_bottom() + DOWN * 0.05, angle=-0.58, color=C_TEAL, stroke_width=2.6)
                g_top_lbl = MathTex(r"\nabla_{\text{wte}} \mathcal{L}", font_size=24, color=C_BLUE).next_to(g_top, UP, buff=0.08)
                g_bot_lbl = MathTex(r"\nabla_{\text{lm\_head}} \mathcal{L}", font_size=24, color=C_TEAL).next_to(g_bot, DOWN, buff=0.08)

                self.play(
                    Create(g_top), FadeIn(g_top_lbl),
                    Create(g_bot), FadeIn(g_bot_lbl),
                    ShowPassingFlash(g_top.copy().set_color(C_YELLOW), time_width=0.35),
                    ShowPassingFlash(g_bot.copy().set_color(C_YELLOW), time_width=0.35),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("d2_4c_summary"):
                sum_box = Rectangle(
                    width=9.6, height=0.84,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.14), fill_opacity=1.0,
                    stroke_color=C_GREEN, stroke_width=1.6,
                ).move_to([0.0, -2.52, 0.0])
                sum_txt = MathTex(
                    r"\nabla W = \nabla_{\text{wte}}\mathcal{L} + \nabla_{\text{lm\_head}}\mathcal{L} \quad (\text{1 tensor, } -38.6\text{M params})",
                    font_size=25,
                    color=C_GREEN,
                ).move_to(sum_box)
                self.play(
                    FadeIn(sum_box, shift=UP * 0.10),
                    Write(sum_txt),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 9:d3 — Init: normal with std 0.02, zero biases
# ===========================================================================
class Step9D3(BeatMovingCameraScene):
    step_id = "9:d3"
    step_title = "Init: normal with std 0.02, zero biases"

    NARRATION = [
        # Chapter 1: Walking the Module Tree
        {
            "id": "d3_1a_apply",
            "narration": "At the end of GPT init, self dot apply walks every submodule in the network and passes each one to _init_weights.",
            "pause": 0.25,
        },
        {
            "id": "d3_1b_tree",
            "narration": "That traversal visits every linear projection, both embedding tables, and every LayerNorm automatically in one pass.",
            "pause": 0.25,
        },
        {
            "id": "d3_1c_dispatch",
            "narration": "Inside _init_weights, isinstance checks route linear layers and embeddings to custom Gaussian draws while leaving LayerNorm alone.",
            "pause": 0.35,
        },
        # Chapter 2: Normal Distribution with std = 0.02
        {
            "id": "d3_2a_bell",
            "narration": "Every Linear and Embedding weight matrix is drawn from a zero mean normal distribution with standard deviation zero point zero two.",
            "pause": 0.25,
        },
        {
            "id": "d3_2b_xavier",
            "narration": "Why zero point zero two? Classical Xavier initialization scales as one over the square root of the model width.",
            "pause": 0.25,
        },
        {
            "id": "d3_2c_range",
            "narration": "Across GPT two widths from seven hundred sixty eight to sixteen hundred, one over root d falls right near zero point zero two to zero point zero three six.",
            "pause": 0.35,
        },
        # Chapter 3: Zeroing Linear Biases
        {
            "id": "d3_3a_default",
            "narration": "By default, PyTorch initializes linear biases with small uniform random noise instead of exact zeros.",
            "pause": 0.25,
        },
        {
            "id": "d3_3b_zero",
            "narration": "GPT two overrides that default by calling torch dot nn dot init dot zeros_ on every linear bias vector.",
            "pause": 0.25,
        },
        {
            "id": "d3_3c_none",
            "narration": "We first check if module dot bias is not None, because layers like lm_head are created with bias equals False.",
            "pause": 0.35,
        },
        # Chapter 4: Preserving LayerNorm Defaults
        {
            "id": "d3_4a_ln",
            "narration": "Notice there is no branch for nn dot LayerNorm in _init_weights, which is completely intentional.",
            "pause": 0.25,
        },
        {
            "id": "d3_4b_identity",
            "narration": "PyTorch already initializes LayerNorm scale weights to one and shift biases to zero, making it a clean identity at step zero.",
            "pause": 0.25,
        },
        {
            "id": "d3_4c_summary",
            "narration": "With Gaussian zero point zero two weights, zero linear biases, and unit LayerNorms, GPT two matches OpenAI's exact starting point.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Walking the Module Tree
        # -------------------------------------------------------------------
        with self.chapter(
            "Walking the Module Tree",
            "self.apply(self._init_weights) visits every Linear, Embedding, and LayerNorm.",
            slug="ch1_apply",
        ):
            with self.microbeat("d3_1a_apply"):
                hdr = MathTex(r"\text{self.apply}(\text{self.\_init\_weights})", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.50))
                self.set_shape_badge(
                    r"\text{GPT-2 } \mathcal{N}(0,\; 0.02^2)",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.18, hi=0.32),
                )

                root = make_gate_box(r"\text{GPT}", r"\text{nn.Module}", color=C_WHITE, width=2.20, height=0.82)
                root.move_to([0.0, 2.05, 0.0])

                col_lin = VGroup(
                    make_gate_box(r"\text{c\_attn}", r"\text{Linear}", color=C_BLUE, width=1.95, height=0.72),
                    make_gate_box(r"\text{c\_proj}", r"\text{Linear}", color=C_BLUE, width=1.95, height=0.72),
                    make_gate_box(r"\text{c\_fc}", r"\text{Linear}", color=C_BLUE, width=1.95, height=0.72),
                    make_gate_box(r"\text{lm\_head}", r"\text{Linear (no b)}", color=C_BLUE, width=1.95, height=0.72),
                ).arrange(DOWN, buff=0.16).move_to([-3.85, -0.45, 0.0])

                col_emb = VGroup(
                    make_gate_box(r"\text{wte}", r"\text{Embedding}", color=C_TEAL, width=2.10, height=0.82),
                    make_gate_box(r"\text{wpe}", r"\text{Embedding}", color=C_TEAL, width=2.10, height=0.82),
                ).arrange(DOWN, buff=0.26).move_to([0.0, -0.15, 0.0])

                col_ln = VGroup(
                    make_gate_box(r"\text{ln\_1}", r"\text{LayerNorm}", color=C_GOLD, width=2.10, height=0.76),
                    make_gate_box(r"\text{ln\_2}", r"\text{LayerNorm}", color=C_GOLD, width=2.10, height=0.76),
                    make_gate_box(r"\text{ln\_f}", r"\text{LayerNorm}", color=C_GOLD, width=2.10, height=0.76),
                ).arrange(DOWN, buff=0.20).move_to([3.85, -0.35, 0.0])

                self.play(
                    FadeIn(root, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.70, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("d3_1b_tree"):
                lines = VGroup(
                    Line(root.get_bottom(), col_lin.get_top() + UP * 0.06, color=C_BLUE, stroke_width=1.6),
                    Line(root.get_bottom(), col_emb.get_top() + UP * 0.06, color=C_TEAL, stroke_width=1.6),
                    Line(root.get_bottom(), col_ln.get_top() + UP * 0.06, color=C_GOLD, stroke_width=1.6),
                )
                self.play(
                    Create(lines),
                    LaggedStart(*[FadeIn(m, shift=UP * 0.08) for m in col_lin], lag_ratio=0.08),
                    LaggedStart(*[FadeIn(m, shift=UP * 0.08) for m in col_emb], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(m, shift=UP * 0.08) for m in col_ln], lag_ratio=0.08),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("d3_1c_dispatch"):
                r1 = SurroundingRectangle(col_lin, color=C_BLUE, buff=0.10, stroke_width=1.6)
                r2 = SurroundingRectangle(col_emb, color=C_TEAL, buff=0.10, stroke_width=1.6)
                r3 = SurroundingRectangle(col_ln, color=C_GOLD, buff=0.10, stroke_width=1.6)
                t1 = MathTex(r"\mathcal{N}(0, 0.02^2),\; b=0", font_size=20, color=C_BLUE).next_to(r1, DOWN, buff=0.12)
                t2 = MathTex(r"\mathcal{N}(0, 0.02^2)", font_size=20, color=C_TEAL).next_to(r2, DOWN, buff=0.12)
                t3 = MathTex(r"\text{keep } \gamma=1, \beta=0", font_size=20, color=C_GOLD).next_to(r3, DOWN, buff=0.12)
                self.play(
                    Create(r1), FadeIn(t1),
                    Create(r2), FadeIn(t2),
                    Create(r3), FadeIn(t3),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
                ch1_group = VGroup(root, col_lin, col_emb, col_ln, lines, r1, r2, r3, t1, t2, t3)

        # -------------------------------------------------------------------
        # CHAPTER 2: Normal Distribution with std = 0.02
        # -------------------------------------------------------------------
        with self.chapter(
            "Normal Distribution with std = 0.02",
            "Weights draw from N(0, 0.02^2), matching 1 / sqrt(d_model) across GPT-2 widths.",
            slug="ch2_bell",
        ):
            with self.microbeat("d3_2a_bell"):
                hdr2 = MathTex(r"W \sim \mathcal{N}\!\left(0,\; 0.02^2\right)", font_size=34, color=C_BLUE)
                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                ax = Axes(
                    x_range=[-0.08, 0.08, 0.02], y_range=[0, 24, 6],
                    x_length=6.4, y_length=3.8,
                    axis_config={"color": C_SILVER, "stroke_width": 1.6, "include_ticks": True},
                ).move_to([-2.25, -0.35, 0.0])

                sigma = 0.02
                gauss = ax.plot(
                    lambda x: (1.0 / (sigma * math.sqrt(2.0 * math.pi))) * math.exp(-0.5 * (x / sigma) ** 2),
                    x_range=[-0.075, 0.075],
                    color=C_BLUE,
                    stroke_width=3.0,
                )
                area = ax.get_area(gauss, x_range=[-0.02, 0.02], color=C_BLUE, opacity=0.26)

                x_lbls = VGroup(
                    MathTex(r"-0.04", font_size=18, color=C_GREY).next_to(ax.c2p(-0.04, 0), DOWN, buff=0.16),
                    MathTex(r"-0.02", font_size=19, color=C_YELLOW).next_to(ax.c2p(-0.02, 0), DOWN, buff=0.16),
                    MathTex(r"0", font_size=19, color=C_WHITE).next_to(ax.c2p(0, 0), DOWN, buff=0.16),
                    MathTex(r"+0.02", font_size=19, color=C_YELLOW).next_to(ax.c2p(0.02, 0), DOWN, buff=0.16),
                    MathTex(r"+0.04", font_size=18, color=C_GREY).next_to(ax.c2p(0.04, 0), DOWN, buff=0.16),
                )
                sig_lbl = MathTex(r"\sigma = 0.02", font_size=24, color=C_YELLOW).move_to(ax.c2p(0.0, 10.0))

                self.play(
                    Create(ax),
                    Create(gauss),
                    FadeIn(area),
                    FadeIn(x_lbls),
                    FadeIn(sig_lbl),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d3_2b_xavier"):
                xav_box = Rectangle(
                    width=4.35, height=1.28,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.14), fill_opacity=1.0,
                    stroke_color=C_TEAL, stroke_width=1.6,
                ).move_to([3.65, 1.25, 0.0])
                xav_t1 = MathTex(r"\text{Xavier Scale:}", font_size=23, color=C_TEAL)
                xav_t2 = MathTex(r"\sigma \approx \frac{1}{\sqrt{d_{\text{model}}}}", font_size=29, color=C_WHITE)
                VGroup(xav_t1, xav_t2).arrange(DOWN, buff=0.14).move_to(xav_box)
                self.play(
                    FadeIn(xav_box, shift=LEFT * 0.12),
                    Write(xav_t1), Write(xav_t2),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d3_2c_range"):
                rows = VGroup(
                    MathTex(r"d = 768  \;\Rightarrow\; 1/\sqrt{768}  \approx 0.036", font_size=21, color=C_SILVER),
                    MathTex(r"d = 1024 \;\Rightarrow\; 1/\sqrt{1024} = 0.031", font_size=21, color=C_SILVER),
                    MathTex(r"d = 1600 \;\Rightarrow\; 1/\sqrt{1600} = 0.025", font_size=21, color=C_SILVER),
                    MathTex(r"\text{GPT-2 constant: } \sigma = 0.02", font_size=22, color=C_YELLOW),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([3.65, -0.95, 0.0])
                self.play(
                    LaggedStart(*[FadeIn(r, shift=LEFT * 0.10) for r in rows], lag_ratio=0.15),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )
                ch2_group = VGroup(ax, gauss, area, x_lbls, sig_lbl, xav_box, xav_t1, xav_t2, rows)

        # -------------------------------------------------------------------
        # CHAPTER 3: Zeroing Linear Biases
        # -------------------------------------------------------------------
        with self.chapter(
            "Zeroing Linear Biases",
            "torch.nn.init.zeros_(module.bias) clears PyTorch uniform noise when bias is not None.",
            slug="ch3_bias",
        ):
            with self.microbeat("d3_3a_default"):
                hdr3 = MathTex(r"\text{torch.nn.init.zeros\_}(\text{module.bias})", font_size=33, color=C_GREEN)
                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                b_before = make_numeric_vector(
                    [0.03, -0.02, 0.04, -0.01, 0.02, -0.03],
                    color=C_RED, cell_w=0.88, cell_h=0.46, gap=0.06, font_size=21,
                    label_tex=r"\text{PyTorch default } b \sim \mathcal{U}(-k, k)",
                    label_dir=UP, horizontal=True, fmt="+.2f",
                ).move_to([0.0, 1.25, 0.0])

                self.play(
                    FadeIn(b_before, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d3_3b_zero"):
                b_after = make_numeric_vector(
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    color=C_GREEN, cell_w=0.88, cell_h=0.46, gap=0.06, font_size=21,
                    label_tex=r"\text{GPT-2 } b = \mathbf{0}",
                    label_dir=DOWN, horizontal=True, fmt=".2f",
                ).move_to([0.0, -0.45, 0.0])
                arr_z = Arrow(b_before.cells.get_bottom(), b_after.cells.get_top(), buff=0.14, color=C_GREEN, stroke_width=2.4)
                z_lbl = MathTex(r"\text{zeros\_}", font_size=22, color=C_GREEN).next_to(arr_z, RIGHT, buff=0.14)

                self.play(
                    GrowArrow(arr_z), FadeIn(z_lbl),
                    FadeIn(b_after, shift=DOWN * 0.14),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d3_3c_none"):
                guard_box = Rectangle(
                    width=8.8, height=0.82,
                    fill_color=lerp_hex("#000000", C_YELLOW, 0.12), fill_opacity=1.0,
                    stroke_color=C_YELLOW, stroke_width=1.6,
                ).move_to([0.0, -2.25, 0.0])
                guard_txt = MathTex(
                    r"\text{if module.bias is not None:} \quad (\text{guards } \text{lm\_head} \text{ with } \text{bias=False})",
                    font_size=23,
                    color=C_YELLOW,
                ).move_to(guard_box)
                self.play(
                    FadeIn(guard_box, shift=UP * 0.10),
                    Write(guard_txt),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
                ch3_group = VGroup(b_before, b_after, arr_z, z_lbl, guard_box, guard_txt)

        # -------------------------------------------------------------------
        # CHAPTER 4: Preserving LayerNorm Defaults
        # -------------------------------------------------------------------
        with self.chapter(
            "Preserving LayerNorm Defaults",
            "LayerNorm keeps PyTorch defaults (weight = 1, bias = 0) as a clean identity.",
            slug="ch4_ln",
        ):
            with self.microbeat("d3_4a_ln"):
                hdr4 = MathTex(r"\text{LayerNorm Defaults Preserved: } \gamma = \mathbf{1},\; \beta = \mathbf{0}", font_size=32, color=C_GOLD)
                self.play(FadeOut(ch3_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                gamma_v = make_numeric_vector(
                    [1.0, 1.0, 1.0, 1.0],
                    color=C_GOLD, cell_w=0.78, cell_h=0.44, gap=0.05, font_size=20,
                    label_tex=r"\gamma = \text{weight}", label_dir=UP, horizontal=True, fmt=".1f",
                ).move_to([-2.75, 1.25, 0.0])
                beta_v = make_numeric_vector(
                    [0.0, 0.0, 0.0, 0.0],
                    color=C_TEAL, cell_w=0.78, cell_h=0.44, gap=0.05, font_size=20,
                    label_tex=r"\beta = \text{bias}", label_dir=UP, horizontal=True, fmt=".1f",
                ).move_to([2.75, 1.25, 0.0])

                self.play(
                    FadeIn(gamma_v, shift=RIGHT * 0.12),
                    FadeIn(beta_v, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d3_4b_identity"):
                ln_eq = MathTex(
                    r"y = \gamma \odot \hat{x} + \beta \;=\; \mathbf{1} \odot \hat{x} + \mathbf{0} \;=\; \hat{x}",
                    font_size=28,
                    color=C_WHITE,
                ).move_to([0.0, -0.05, 0.0])
                self.play(Write(ln_eq), run_time=self.cue_time(0.76, lo=0.35, hi=1.70), rate_func=smooth)

            with self.microbeat("d3_4c_summary"):
                # Clean 3-row sharp-corner summary grid
                grid = AttentionGrid(n=3, n_cols=3, cell_w=3.25, cell_h=0.52, gap=0.04, stroke_color=C_DIM)
                grid.move_to([0.0, -1.78, 0.0])
                table_data = [
                    (r"\text{nn.Linear}", r"W \sim \mathcal{N}(0, 0.02^2)", r"b = \mathbf{0} \text{ (if present)}", C_BLUE),
                    (r"\text{nn.Embedding}", r"W \sim \mathcal{N}(0, 0.02^2)", r"\text{no bias}", C_TEAL),
                    (r"\text{nn.LayerNorm}", r"\gamma = \mathbf{1} \text{ (default)}", r"\beta = \mathbf{0} \text{ (default)}", C_GOLD),
                ]
                tbl_lbls = VGroup()
                for r, (c0, c1, c2, col) in enumerate(table_data):
                    grid.rects[r][0].set_fill(lerp_hex(C_CELL_BG, col, 0.18), opacity=1.0)
                    tbl_lbls.add(grid.make_cell_label(r, 0, c0, color=col, font_size=21))
                    tbl_lbls.add(grid.make_cell_label(r, 1, c1, color=C_WHITE, font_size=20))
                    tbl_lbls.add(grid.make_cell_label(r, 2, c2, color=C_SILVER, font_size=20))

                self.play(
                    FadeIn(grid),
                    LaggedStart(*[FadeIn(t) for t in tbl_lbls], lag_ratio=0.05),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 9:d4 — Scale down the residual projections
# ===========================================================================
class Step9D4(BeatMovingCameraScene):
    step_id = "9:d4"
    step_title = "Scale down the residual projections"

    NARRATION = [
        # Chapter 1: The Residual Stream Accumulates
        {
            "id": "d4_1a_highway",
            "narration": "In GPT two, a clean residual stream runs straight from the embeddings through all twelve transformer blocks.",
            "pause": 0.25,
        },
        {
            "id": "d4_1b_two_adds",
            "narration": "Each block adds two separate branches onto that stream, first from attention c_proj and then from MLP c_proj.",
            "pause": 0.25,
        },
        {
            "id": "d4_1c_count",
            "narration": "Across L equals twelve layers, the residual stream accumulates two times L equals twenty four independent additions.",
            "pause": 0.35,
        },
        # Chapter 2: Why Variance Grows as 1 + 2L
        {
            "id": "d4_2a_var",
            "narration": "When independent random terms are added together, their variances sum linearly instead of canceling out.",
            "pause": 0.25,
        },
        {
            "id": "d4_2b_bars",
            "narration": "If each branch contributes unit variance, then after twelve blocks the total variance swells from one up to twenty five.",
            "pause": 0.25,
        },
        {
            "id": "d4_2c_std",
            "narration": "That means activation standard deviation grows as the square root of one plus two L, reaching five times its starting scale.",
            "pause": 0.35,
        },
        # Chapter 3: Tagging c_proj with NANOGPT_SCALE_INIT
        {
            "id": "d4_3a_tag",
            "narration": "To stop that growth, we attach a custom flag NANOGPT_SCALE_INIT to both output projections that write into the residual stream.",
            "pause": 0.25,
        },
        {
            "id": "d4_3b_formula",
            "narration": "Inside _init_weights, any module carrying that flag multiplies its standard deviation by one over the square root of two times n_layer.",
            "pause": 0.25,
        },
        {
            "id": "d4_3c_value",
            "narration": "For twelve layers, zero point zero two is divided by root twenty four, shrinking those projection weights to zero point zero zero four.",
            "pause": 0.35,
        },
        # Chapter 4: Depth-Invariant Variance O(1)
        {
            "id": "d4_4a_cancel",
            "narration": "Squaring that factor gives one over two L per branch, so summing across all two L branches cancels the depth completely.",
            "pause": 0.25,
        },
        {
            "id": "d4_4b_curves",
            "narration": "Plotting activation standard deviation across all twelve blocks shows the unscaled red curve climbing while the scaled green curve stays flat.",
            "pause": 0.25,
        },
        {
            "id": "d4_4c_summary",
            "narration": "Residual projection scaling keeps activation variance order one at initialization, whether your transformer has twelve layers or ninety six.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The Residual Stream Accumulates
        # -------------------------------------------------------------------
        with self.chapter(
            "The Residual Stream Accumulates",
            "Each block adds attn.c_proj and mlp.c_proj onto x: 2 * n_layer additions total.",
            slug="ch1_stream",
        ):
            with self.microbeat("d4_1a_highway"):
                hdr = MathTex(r"\text{Residual Stream: } 2 \cdot n_{\text{layer}} \text{ Additions}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.50))
                self.set_shape_badge(
                    r"n_{\text{layer}} = 12 \;\Rightarrow\; 2L = 24",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.18, hi=0.32),
                )

                highway = Arrow([-5.75, 0.85, 0.0], [5.75, 0.85, 0.0], buff=0.0, color=C_WHITE, stroke_width=3.2)
                x0_lbl = MathTex(r"x_0", font_size=26, color=C_WHITE).next_to(highway.get_start(), UP, buff=0.16)
                xL_lbl = MathTex(r"x_{12}", font_size=26, color=C_WHITE).next_to(highway.get_end(), UP, buff=0.16)

                self.play(
                    GrowArrow(highway), FadeIn(x0_lbl), FadeIn(xL_lbl),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("d4_1b_two_adds"):
                # Show 2 blocks in detail + ellipsis + final block
                b_xs = [-3.65, -0.35, 3.65]
                branches = VGroup()
                plus_dots = VGroup()
                for idx, bx in enumerate(b_xs):
                    # Attn branch
                    ax_pos = bx - 0.74
                    mx_pos = bx + 0.74
                    a_box = make_gate_box(r"\text{attn}", r"\text{c\_proj}", color=C_BLUE, width=1.28, height=0.80)
                    a_box.move_to([ax_pos, -0.65, 0.0])
                    m_box = make_gate_box(r"\text{mlp}", r"\text{c\_proj}", color=C_TEAL, width=1.28, height=0.80)
                    m_box.move_to([mx_pos, -0.65, 0.0])

                    a_up = Arrow([ax_pos, -0.22, 0.0], [ax_pos, 0.65, 0.0], buff=0.02, color=C_BLUE, stroke_width=2.0)
                    m_up = Arrow([mx_pos, -0.22, 0.0], [mx_pos, 0.65, 0.0], buff=0.02, color=C_TEAL, stroke_width=2.0)

                    p1 = VGroup(
                        Circle(radius=0.17, color=C_BLUE, fill_color=BLACK, fill_opacity=1.0, stroke_width=1.8),
                        MathTex(r"+", font_size=22, color=C_BLUE),
                    ).move_to([ax_pos, 0.85, 0.0])
                    p2 = VGroup(
                        Circle(radius=0.17, color=C_TEAL, fill_color=BLACK, fill_opacity=1.0, stroke_width=1.8),
                        MathTex(r"+", font_size=22, color=C_TEAL),
                    ).move_to([mx_pos, 0.85, 0.0])

                    blk_lbl = MathTex(
                        r"\text{Block } 12" if idx == 2 else rf"\text{{Block }} {idx + 1}",
                        font_size=20,
                        color=C_SILVER,
                    ).move_to([bx, -1.40, 0.0])
                    branches.add(VGroup(a_box, m_box, a_up, m_up, blk_lbl))
                    plus_dots.add(p1, p2)

                dots_mid = MathTex(r"\cdots", font_size=34, color=C_GREY).move_to([1.50, -0.65, 0.0])
                self.play(
                    LaggedStart(*[FadeIn(b, shift=UP * 0.10) for b in branches], lag_ratio=0.16),
                    FadeIn(plus_dots),
                    FadeIn(dots_mid),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("d4_1c_count"):
                cnt_box = Rectangle(
                    width=8.8, height=0.78,
                    fill_color=lerp_hex("#000000", C_YELLOW, 0.12), fill_opacity=1.0,
                    stroke_color=C_YELLOW, stroke_width=1.6,
                ).move_to([0.0, -2.42, 0.0])
                cnt_txt = MathTex(
                    r"x_{12} = x_0 + \sum_{\ell=1}^{12} \left(\delta_{\text{attn}}^{(\ell)} + \delta_{\text{mlp}}^{(\ell)}\right) \quad (24 \text{ branch additions})",
                    font_size=24,
                    color=C_YELLOW,
                ).move_to(cnt_box)
                self.play(
                    FadeIn(cnt_box, shift=UP * 0.10),
                    Write(cnt_txt),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
                ch1_group = VGroup(highway, x0_lbl, xL_lbl, branches, plus_dots, dots_mid, cnt_box, cnt_txt)

        # -------------------------------------------------------------------
        # CHAPTER 2: Why Variance Grows as 1 + 2L
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Variance Grows as 1 + 2L",
            "Adding 2L unit-variance branches grows Var(x) linearly to 1 + 2L (std ~ sqrt(2L)).",
            slug="ch2_var",
        ):
            with self.microbeat("d4_2a_var"):
                hdr2 = MathTex(r"\text{Var}(x_L) = 1 + 2L \;\Longrightarrow\; \sigma(x_L) = \sqrt{1 + 2L}", font_size=32, color=C_RED)
                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                var_eq = MathTex(
                    r"\text{Var}(x + \delta_1 + \delta_2) = \text{Var}(x) + \text{Var}(\delta_1) + \text{Var}(\delta_2) = 1 + 1 + 1 = 3",
                    font_size=25,
                    color=C_SILVER,
                ).move_to([0.0, 2.28, 0.0])
                self.play(Write(var_eq), run_time=self.cue_time(0.74, lo=0.35, hi=1.60), rate_func=smooth)

            with self.microbeat("d4_2b_bars"):
                # 7 variance bars for L = 0, 2, 4, 6, 8, 10, 12
                layers = [0, 2, 4, 6, 8, 10, 12]
                bars = VGroup()
                bar_lbls = VGroup()
                val_lbls = VGroup()
                base_y = -1.75
                max_h = 3.10
                for idx, L in enumerate(layers):
                    v = 1 + 2 * L
                    h = max(0.14, (v / 25.0) * max_h)
                    x = -4.20 + idx * 1.40
                    col = lerp_hex(C_BLUE, C_RED, idx / 6.0)
                    r = Rectangle(
                        width=0.82, height=h,
                        fill_color=lerp_hex("#000000", col, 0.72), fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.6,
                    ).move_to([x, base_y + h / 2.0, 0.0])
                    bl = MathTex(rf"L={L}", font_size=20, color=C_SILVER).move_to([x, base_y - 0.28, 0.0])
                    vl = MathTex(rf"{v}", font_size=20, color=col).next_to(r, UP, buff=0.08)
                    bars.add(r)
                    bar_lbls.add(bl)
                    val_lbls.add(vl)
                base_line = Line([-4.95, base_y, 0.0], [4.95, base_y, 0.0], color=C_DIM, stroke_width=1.6)
                y_cap = MathTex(r"\text{Var}(x_L)", font_size=22, color=C_RED).move_to([-5.35, 0.25, 0.0])

                self.play(
                    Create(base_line), FadeIn(y_cap), FadeIn(bar_lbls),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(v, shift=UP * 0.06) for v in val_lbls], lag_ratio=0.10),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("d4_2c_std"):
                hi_last = SurroundingRectangle(bars[-1], color=C_RED, buff=0.08, stroke_width=2.0)
                std_note = MathTex(
                    r"\text{At } L=12:\; \text{Var} = 25 \;\Longrightarrow\; \sigma = \sqrt{25} = 5.0\times \text{ wider!}",
                    font_size=25,
                    color=C_RED,
                ).move_to([0.0, -2.58, 0.0])
                self.play(
                    Create(hi_last),
                    Write(std_note),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
                ch2_group = VGroup(var_eq, base_line, y_cap, bars, bar_lbls, val_lbls, hi_last, std_note)

        # -------------------------------------------------------------------
        # CHAPTER 3: Tagging c_proj with NANOGPT_SCALE_INIT
        # -------------------------------------------------------------------
        with self.chapter(
            "Tagging c_proj with NANOGPT_SCALE_INIT",
            "Multiply std by (2 * n_layer)**-0.5 on tagged residual output projections.",
            slug="ch3_tag",
        ):
            with self.microbeat("d4_3a_tag"):
                hdr3 = MathTex(r"\text{NANOGPT\_SCALE\_INIT} \;\longrightarrow\; \text{std} \times (2L)^{-1/2}", font_size=32, color=C_YELLOW)
                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                l1 = make_gate_box(r"\text{attn.c\_attn}", r"\sigma = 0.02", color=C_GREY, width=2.55, height=0.88)
                l2 = make_gate_box(r"\text{attn.c\_proj}", r"\text{SCALE\_INIT}=1", color=C_YELLOW, width=2.75, height=0.88)
                l3 = make_gate_box(r"\text{mlp.c\_fc}", r"\sigma = 0.02", color=C_GREY, width=2.55, height=0.88)
                l4 = make_gate_box(r"\text{mlp.c\_proj}", r"\text{SCALE\_INIT}=1", color=C_YELLOW, width=2.75, height=0.88)

                row_top = VGroup(l1, l2).arrange(RIGHT, buff=0.55)
                row_bot = VGroup(l3, l4).arrange(RIGHT, buff=0.55)
                grid_l = VGroup(row_top, row_bot).arrange(DOWN, buff=0.35).move_to([0.0, 1.15, 0.0])

                arr1 = Arrow(l1.get_right(), l2.get_left(), buff=0.06, color=C_SILVER, stroke_width=1.8)
                arr2 = Arrow(l3.get_right(), l4.get_left(), buff=0.06, color=C_SILVER, stroke_width=1.8)

                self.play(
                    FadeIn(l1), GrowArrow(arr1), FadeIn(l2),
                    FadeIn(l3), GrowArrow(arr2), FadeIn(l4),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d4_3b_formula"):
                code_box = Rectangle(
                    width=9.6, height=1.18,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.14), fill_opacity=1.0,
                    stroke_color=C_BLUE, stroke_width=1.6,
                ).move_to([0.0, -0.78, 0.0])
                c1 = MathTex(r"\text{if hasattr}(\text{module},\; \text{``NANOGPT\_SCALE\_INIT''}):", font_size=23, color=C_SILVER)
                c2 = MathTex(r"\text{std} \;*=\; (2 \cdot \text{self.config.n\_layer})^{-0.5}", font_size=26, color=C_YELLOW)
                VGroup(c1, c2).arrange(DOWN, buff=0.14).move_to(code_box)
                self.play(
                    FadeIn(code_box, shift=UP * 0.10),
                    Write(c1), Write(c2),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d4_3c_value"):
                val_pill = Rectangle(
                    width=7.8, height=0.72,
                    fill_color=C_YELLOW, fill_opacity=1.0,
                    stroke_color=C_YELLOW, stroke_width=1.4,
                ).move_to([0.0, -2.18, 0.0])
                val_txt = MathTex(
                    r"L = 12:\quad \sigma_{\text{proj}} = \frac{0.02}{\sqrt{24}} \approx 0.00408",
                    font_size=26,
                    color=BLACK,
                ).move_to(val_pill)
                self.play(
                    FadeIn(val_pill, shift=UP * 0.10),
                    FadeIn(val_txt),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
                ch3_group = VGroup(grid_l, arr1, arr2, code_box, c1, c2, val_pill, val_txt)

        # -------------------------------------------------------------------
        # CHAPTER 4: Depth-Invariant Variance O(1)
        # -------------------------------------------------------------------
        with self.chapter(
            "Depth-Invariant Variance O(1)",
            "Scaling by 1/sqrt(2L) cancels depth growth so activation variance stays O(1).",
            slug="ch4_o1",
        ):
            with self.microbeat("d4_4a_cancel"):
                hdr4 = MathTex(r"\text{Depth Cancels: } \text{Var}(x_L) = 1 + 2L \cdot \frac{1}{2L} = 2", font_size=32, color=C_GREEN)
                self.play(FadeOut(ch3_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                ax = Axes(
                    x_range=[0, 12, 2], y_range=[0, 6, 1],
                    x_length=8.0, y_length=3.35,
                    axis_config={"color": C_SILVER, "stroke_width": 1.6, "include_numbers": True, "font_size": 20},
                ).move_to([-0.25, 0.15, 0.0])
                xl = MathTex(r"\text{Block } L", font_size=21, color=C_SILVER).next_to(ax.x_axis, DOWN, buff=0.40)
                yl = MathTex(r"\sigma(x_L)", font_size=22, color=C_SILVER).next_to(ax.y_axis, LEFT, buff=0.22)

                self.play(
                    Create(ax), FadeIn(xl), FadeIn(yl),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("d4_4b_curves"):
                unscaled = ax.plot(lambda l: math.sqrt(1.0 + 2.0 * l), x_range=[0, 12], color=C_RED, stroke_width=3.2)
                scaled = ax.plot(lambda l: math.sqrt(1.0 + l / 12.0), x_range=[0, 12], color=C_GREEN, stroke_width=3.2)

                u_lbl = MathTex(r"\text{Unscaled } \sqrt{1+2L}", font_size=22, color=C_RED).next_to(ax.c2p(12, 5.0), RIGHT, buff=0.14)
                s_lbl = MathTex(r"\text{Scaled } \sqrt{2} \approx 1.41", font_size=22, color=C_GREEN).next_to(ax.c2p(12, 1.41), RIGHT, buff=0.14)
                d_u = Dot(ax.c2p(12, 5.0), color=C_RED, radius=0.08)
                d_s = Dot(ax.c2p(12, math.sqrt(2.0)), color=C_GREEN, radius=0.08)

                self.play(
                    Create(unscaled), FadeIn(d_u), FadeIn(u_lbl),
                    Create(scaled), FadeIn(d_s), FadeIn(s_lbl),
                    run_time=self.cue_time(0.82, lo=0.35, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("d4_4c_summary"):
                sum_box = Rectangle(
                    width=9.0, height=0.64,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.14), fill_opacity=1.0,
                    stroke_color=C_GREEN, stroke_width=1.6,
                ).move_to([0.0, -2.86, 0.0])
                sum_txt = MathTex(
                    r"\text{Variance stays } O(1) \text{ at init for } L=12,\; 24,\; 48,\; \text{or } 96 \text{ layers}",
                    font_size=23,
                    color=C_GREEN,
                ).move_to(sum_box)
                self.play(
                    FadeIn(sum_box, shift=UP * 0.10),
                    Write(sum_txt),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 9:e1 — Flash attention in one call
# ===========================================================================
class Step9E1(BeatMovingCameraScene):
    step_id = "9:e1"
    step_title = "Flash attention in one call"

    NARRATION = [
        # Chapter 1: Four Naive Lines Become One
        {
            "id": "e1_1a_four",
            "narration": "Standard PyTorch attention computes scores, applies the causal mask, runs softmax, and multiplies values in four separate lines.",
            "pause": 0.25,
        },
        {
            "id": "e1_1b_sdpa",
            "narration": "We replace all four lines and the mask buffer with one call to F dot scaled_dot_product_attention with is_causal set to True.",
            "pause": 0.25,
        },
        {
            "id": "e1_1c_mystery",
            "narration": "Surprisingly, FlashAttention performs slightly more arithmetic operations yet runs dramatically faster because GPUs are bottlenecked by memory traffic.",
            "pause": 0.35,
        },
        # Chapter 2: The GPU Memory Hierarchy
        {
            "id": "e1_2a_hbm",
            "narration": "A modern GPU has two very different tiers of memory, starting with huge off chip high bandwidth memory called HBM.",
            "pause": 0.25,
        },
        {
            "id": "e1_2b_sram",
            "narration": "Sitting right beside the compute cores is on chip SRAM, which is tiny at twenty megabytes but over ten times faster.",
            "pause": 0.25,
        },
        {
            "id": "e1_2c_gap",
            "narration": "Every time a kernel ships a huge tensor back and forth to HBM, the fast tensor cores sit idle waiting on data.",
            "pause": 0.35,
        },
        # Chapter 3: Naive Attention's O(T^2) HBM Bottleneck
        {
            "id": "e1_3a_mat",
            "narration": "In naive attention, the intermediate T by T score matrix grows quadratically with sequence length, reaching over a million entries per head.",
            "pause": 0.25,
        },
        {
            "id": "e1_3b_trips",
            "narration": "The four separate PyTorch ops materialize that entire T by T matrix in slow HBM, reading and writing it four times.",
            "pause": 0.25,
        },
        {
            "id": "e1_3c_waste",
            "narration": "Even torch dot compile cannot automatically discover the algorithmic rewrite needed to fuse softmax across tiles.",
            "pause": 0.35,
        },
        # Chapter 4: FlashAttention Tiling & Online Softmax
        {
            "id": "e1_4a_tile",
            "narration": "FlashAttention splits Q, K, and V into small blocks that stream from HBM straight into fast on chip SRAM.",
            "pause": 0.25,
        },
        {
            "id": "e1_4b_online",
            "narration": "Inside SRAM, a single fused kernel masks future tokens and maintains running online softmax statistics without ever writing the T by T matrix.",
            "pause": 0.25,
        },
        {
            "id": "e1_4c_win",
            "narration": "HBM memory drops from order T squared to order T with exact identical math, unlocking massive training speedups in one line of code.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Four Naive Lines Become One
        # -------------------------------------------------------------------
        with self.chapter(
            "Four Naive Lines Become One",
            "Replace 4 attention ops + mask buffer with F.scaled_dot_product_attention(..., is_causal=True).",
            slug="ch1_sdpa",
        ):
            with self.microbeat("e1_1a_four"):
                hdr = MathTex(r"\text{FlashAttention in One PyTorch Call}", font_size=34, color=C_TEAL)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.50))
                self.set_shape_badge(
                    r"q, k, v \in \mathbb{R}^{B \times n_h \times T \times h_s}",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.18, hi=0.32),
                )

                naive_ops = VGroup(
                    make_gate_box(r"\text{1. } q k^\top / \sqrt{h_s}", r"\text{write } (T, T)", color=C_RED, width=4.05, height=0.66),
                    make_gate_box(r"\text{2. masked\_fill}", r"\text{read/write } (T, T)", color=C_RED, width=4.05, height=0.66),
                    make_gate_box(r"\text{3. softmax}", r"\text{read/write } (T, T)", color=C_RED, width=4.05, height=0.66),
                    make_gate_box(r"\text{4. } \text{att} \cdot v", r"\text{read } (T, T)", color=C_RED, width=4.05, height=0.66),
                ).arrange(DOWN, buff=0.18).move_to([-3.35, 0.25, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(op, shift=RIGHT * 0.12) for op in naive_ops], lag_ratio=0.12),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("e1_1b_sdpa"):
                sdpa_box = Rectangle(
                    width=5.45, height=1.70,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.18), fill_opacity=1.0,
                    stroke_color=C_TEAL, stroke_width=2.2,
                ).move_to([2.95, 0.25, 0.0])
                s1 = MathTex(r"y = \text{F.scaled\_dot\_product\_attention}(", font_size=21, color=C_TEAL)
                s2 = MathTex(r"q,\; k,\; v,\; \text{is\_causal=True})", font_size=23, color=C_YELLOW)
                s3 = MathTex(r"\text{(no } \text{self.bias} \text{ mask buffer needed)}", font_size=19, color=C_SILVER)
                VGroup(s1, s2, s3).arrange(DOWN, buff=0.16).move_to(sdpa_box)

                rep_arr = Arrow(naive_ops.get_right(), sdpa_box.get_left(), buff=0.14, color=C_YELLOW, stroke_width=2.6)
                self.play(
                    GrowArrow(rep_arr),
                    FadeIn(sdpa_box, shift=LEFT * 0.14),
                    Write(s1), Write(s2), FadeIn(s3),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("e1_1c_mystery"):
                paradox = Rectangle(
                    width=9.2, height=0.78,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.14), fill_opacity=1.0,
                    stroke_color=C_GOLD, stroke_width=1.6,
                ).move_to([0.0, -2.25, 0.0])
                p_txt = MathTex(
                    r"\text{More FLOPs, yet } 2\text{--}4\times \text{ faster? \quad Bottleneck = Memory Bandwidth!}",
                    font_size=24,
                    color=C_GOLD,
                ).move_to(paradox)
                self.play(
                    FadeIn(paradox, shift=UP * 0.10),
                    Write(p_txt),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )
                ch1_group = VGroup(naive_ops, sdpa_box, s1, s2, s3, rep_arr, paradox, p_txt)

        # -------------------------------------------------------------------
        # CHAPTER 2: The GPU Memory Hierarchy
        # -------------------------------------------------------------------
        with self.chapter(
            "The GPU Memory Hierarchy",
            "On-chip SRAM (~19 TB/s, ~20 MB) is >10x faster than off-chip HBM (~1.5 TB/s, 40-80 GB).",
            slug="ch2_hier",
        ):
            with self.microbeat("e1_2a_hbm"):
                hdr2 = MathTex(r"\text{GPU Memory Hierarchy: HBM vs On-Chip SRAM}", font_size=33, color=C_BLUE)
                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                hbm_box = Rectangle(
                    width=9.4, height=1.35,
                    fill_color=lerp_hex("#000000", C_RED, 0.18), fill_opacity=1.0,
                    stroke_color=C_RED, stroke_width=2.0,
                ).move_to([0.0, -1.65, 0.0])
                hbm_t1 = MathTex(r"\text{HBM (Off-Chip GPU Memory)}", font_size=26, color=C_RED)
                hbm_t2 = MathTex(r"\text{Huge: } 40\text{--}80\,\text{GB} \qquad \text{Slow: } \approx 1.5\,\text{TB/s}", font_size=22, color=C_SILVER)
                VGroup(hbm_t1, hbm_t2).arrange(DOWN, buff=0.14).move_to(hbm_box)

                self.play(
                    FadeIn(hbm_box, shift=UP * 0.14),
                    Write(hbm_t1), FadeIn(hbm_t2),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("e1_2b_sram"):
                chip_frame = Rectangle(
                    width=8.6, height=1.70,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.08), fill_opacity=1.0,
                    stroke_color=C_BLUE, stroke_width=1.6,
                ).move_to([0.0, 1.35, 0.0])
                chip_lbl = MathTex(r"\text{GPU Chip (SMs)}", font_size=20, color=C_BLUE).next_to(chip_frame, UP, buff=0.08)

                sram_box = make_gate_box(r"\text{On-Chip SRAM}", r"\approx 20\,\text{MB} \;\cdot\; 19\,\text{TB/s}", color=C_TEAL, width=3.95, height=1.12)
                tc_box = make_gate_box(r"\text{Tensor Cores}", r"\text{Matrix Multiply}", color=C_YELLOW, width=3.45, height=1.12)
                VGroup(sram_box, tc_box).arrange(RIGHT, buff=0.55).move_to(chip_frame)

                fast_arr = Arrow(sram_box.get_right(), tc_box.get_left(), buff=0.06, color=C_TEAL, stroke_width=2.6)
                self.play(
                    FadeIn(chip_frame), FadeIn(chip_lbl),
                    FadeIn(sram_box), FadeIn(tc_box),
                    GrowArrow(fast_arr),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("e1_2c_gap"):
                slow_up = Arrow([-0.65, -0.92, 0.0], [-0.65, 0.45, 0.0], buff=0.04, color=C_RED, stroke_width=2.4)
                slow_dn = Arrow([0.65, 0.45, 0.0], [0.65, -0.92, 0.0], buff=0.04, color=C_RED, stroke_width=2.4)
                gap_pill = Rectangle(
                    width=3.65, height=0.54,
                    fill_color=C_YELLOW, fill_opacity=1.0,
                    stroke_color=C_YELLOW, stroke_width=1.2,
                ).move_to([3.35, -0.22, 0.0])
                gap_txt = MathTex(r"> 10\times \text{ bandwidth gap!}", font_size=22, color=BLACK).move_to(gap_pill)

                self.play(
                    GrowArrow(slow_up), GrowArrow(slow_dn),
                    FadeIn(gap_pill, shift=LEFT * 0.12), FadeIn(gap_txt),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
                ch2_group = VGroup(
                    hbm_box, hbm_t1, hbm_t2, chip_frame, chip_lbl,
                    sram_box, tc_box, fast_arr, slow_up, slow_dn, gap_pill, gap_txt,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Naive Attention's O(T^2) HBM Bottleneck
        # -------------------------------------------------------------------
        with self.chapter(
            "Naive Attention's O(T^2) HBM Bottleneck",
            "Materializing the (T, T) matrix triggers 4 costly HBM round trips.",
            slug="ch3_naive",
        ):
            with self.microbeat("e1_3a_mat"):
                hdr3 = MathTex(r"\text{Naive Attention: } 4\times O(T^2) \text{ HBM Traffic}", font_size=33, color=C_RED)
                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                att_grid = AttentionGrid(n=5, cell_w=0.54, cell_h=0.46, gap=0.04, stroke_color=C_RED)
                att_grid.move_to([-3.35, 0.25, 0.0])
                for r in range(5):
                    for c in range(5):
                        if c <= r:
                            att_grid.rects[r][c].set_fill(lerp_hex(C_CELL_BG, C_RED, 0.32), opacity=1.0)
                g_lbl = MathTex(r"(T \times T) \text{ in HBM}", font_size=23, color=C_RED).next_to(att_grid, UP, buff=0.16)
                g_sub = MathTex(r"1024^2 = 1.05\text{M / head}", font_size=20, color=C_SILVER).next_to(att_grid, DOWN, buff=0.16)

                self.play(
                    FadeIn(att_grid), FadeIn(g_lbl), FadeIn(g_sub),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("e1_3b_trips"):
                trips = VGroup()
                trip_specs = [
                    (r"\text{1. } q k^\top", r"\text{SRAM} \to \text{HBM (write } T^2\text{)}"),
                    (r"\text{2. mask}", r"\text{HBM} \leftrightarrow \text{SRAM (rw } T^2\text{)}"),
                    (r"\text{3. softmax}", r"\text{HBM} \leftrightarrow \text{SRAM (rw } T^2\text{)}"),
                    (r"\text{4. } \text{att} \cdot v", r"\text{HBM} \to \text{SRAM (read } T^2\text{)}"),
                ]
                for op_t, rw_t in trip_specs:
                    box = Rectangle(
                        width=6.35, height=0.60,
                        fill_color=lerp_hex("#000000", C_RED, 0.14), fill_opacity=1.0,
                        stroke_color=C_RED, stroke_width=1.4,
                    )
                    l1 = MathTex(op_t, font_size=21, color=C_WHITE).move_to(box.get_left() + RIGHT * 1.10)
                    l2 = MathTex(rw_t, font_size=20, color=C_RED).move_to(box.get_right() + LEFT * 2.15)
                    trips.add(VGroup(box, l1, l2))
                trips.arrange(DOWN, buff=0.18).move_to([2.45, 0.25, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(t, shift=LEFT * 0.12) for t in trips], lag_ratio=0.16),
                    run_time=self.cue_time(0.82, lo=0.35, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("e1_3c_waste"):
                w_box = Rectangle(
                    width=9.6, height=0.74,
                    fill_color=lerp_hex("#000000", C_RED, 0.18), fill_opacity=1.0,
                    stroke_color=C_RED, stroke_width=1.6,
                ).move_to([0.0, -2.38, 0.0])
                w_txt = MathTex(
                    r"\text{torch.compile cannot auto-fuse softmax across tiles } \Rightarrow \text{ needs FlashAttention}",
                    font_size=22,
                    color=C_RED,
                ).move_to(w_box)
                self.play(
                    FadeIn(w_box, shift=UP * 0.10),
                    Write(w_txt),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )
                ch3_group = VGroup(att_grid, g_lbl, g_sub, trips, w_box, w_txt)

        # -------------------------------------------------------------------
        # CHAPTER 4: FlashAttention Tiling & Online Softmax
        # -------------------------------------------------------------------
        with self.chapter(
            "FlashAttention Tiling & Online Softmax",
            "Stream Q, K, V tiles into SRAM with online softmax: O(T) HBM, never materialize (T, T).",
            slug="ch4_flash",
        ):
            with self.microbeat("e1_4a_tile"):
                hdr4 = MathTex(r"\text{FlashAttention: Tiled SRAM + Online Softmax}", font_size=33, color=C_GREEN)
                self.play(FadeOut(ch3_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                # Left: HBM holding Q, K, V tiles
                hbm_l = Rectangle(
                    width=3.20, height=3.20,
                    fill_color=lerp_hex("#000000", C_RED, 0.10), fill_opacity=1.0,
                    stroke_color=C_RED, stroke_width=1.6,
                ).move_to([-4.25, 0.40, 0.0])
                hbm_l_t = MathTex(r"\text{HBM } (O(T))", font_size=22, color=C_RED).next_to(hbm_l, UP, buff=0.10)

                q_tile = make_gate_box(r"Q_i", r"\text{block}", color=C_BLUE, width=2.20, height=0.68)
                k_tile = make_gate_box(r"K_j", r"\text{block}", color=C_TEAL, width=2.20, height=0.68)
                v_tile = make_gate_box(r"V_j", r"\text{block}", color=C_GOLD, width=2.20, height=0.68)
                tiles = VGroup(q_tile, k_tile, v_tile).arrange(DOWN, buff=0.24).move_to(hbm_l)

                # Center: On-Chip SRAM fused kernel
                sram_c = Rectangle(
                    width=4.65, height=3.20,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.14), fill_opacity=1.0,
                    stroke_color=C_TEAL, stroke_width=2.0,
                ).move_to([0.65, 0.40, 0.0])
                sram_c_t = MathTex(r"\text{On-Chip SRAM (Fused Kernel)}", font_size=22, color=C_TEAL).next_to(sram_c, UP, buff=0.10)

                in_arr = Arrow(hbm_l.get_right(), sram_c.get_left(), buff=0.10, color=C_YELLOW, stroke_width=2.4)
                in_lbl = MathTex(r"\text{tiles}", font_size=20, color=C_YELLOW).next_to(in_arr, UP, buff=0.06)

                self.play(
                    FadeIn(hbm_l), FadeIn(hbm_l_t), FadeIn(tiles),
                    FadeIn(sram_c), FadeIn(sram_c_t),
                    GrowArrow(in_arr), FadeIn(in_lbl),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("e1_4b_online"):
                # Steps inside SRAM
                k_steps = VGroup(
                    MathTex(r"S_{ij} = Q_i K_j^\top / \sqrt{h_s}", font_size=22, color=C_WHITE),
                    MathTex(r"\text{causal mask in SRAM}", font_size=21, color=C_SILVER),
                    MathTex(r"\text{update } m_i,\; \ell_i \text{ (online softmax)}", font_size=21, color=C_YELLOW),
                    MathTex(r"O_i \leftarrow \text{rescale}(O_i) + P_{ij} V_j", font_size=22, color=C_GREEN),
                ).arrange(DOWN, buff=0.22).move_to(sram_c)

                # Right: Final O written back to HBM
                out_o = make_gate_box(r"O_i", r"\text{to HBM}", color=C_GREEN, width=1.95, height=1.05)
                out_o.move_to([4.95, 0.40, 0.0])
                out_arr = Arrow(sram_c.get_right(), out_o.get_left(), buff=0.10, color=C_GREEN, stroke_width=2.4)

                self.play(
                    LaggedStart(*[FadeIn(s, shift=UP * 0.08) for s in k_steps], lag_ratio=0.16),
                    GrowArrow(out_arr),
                    FadeIn(out_o, shift=RIGHT * 0.12),
                    run_time=self.cue_time(0.82, lo=0.35, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("e1_4c_win"):
                win_box = Rectangle(
                    width=10.6, height=0.84,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.16), fill_opacity=1.0,
                    stroke_color=C_GREEN, stroke_width=1.8,
                ).move_to([0.0, -2.22, 0.0])
                win_txt = MathTex(
                    r"\text{HBM: } O(T^2) \;\longrightarrow\; O(T) \quad \cdot \quad (T,T) \text{ never materialized} \quad \cdot \quad \text{Exact math!}",
                    font_size=23,
                    color=C_GREEN,
                ).move_to(win_box)
                self.play(
                    FadeIn(win_box, shift=UP * 0.10),
                    Write(win_txt),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)
