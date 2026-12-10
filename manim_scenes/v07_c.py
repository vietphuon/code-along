"""Video 7 Part C (Self-Attention buildup) — Grant Sanderson x Karpathy 3b1b Manim CE 0.22.1 scenes.

Three scenes tracing Karpathy's progressive buildup from two Python loops to softmax-masked affinities:
  - Step7C1 (7:c1): Version 1: average the past with two loops
  - Step7C2 (7:c2): Version 2: the same averages with one matmul
  - Step7C3 (7:c3): Version 3: masked_fill and softmax
"""
from __future__ import annotations

import numpy as np
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UL,
    UP,
    UR,
    Arrow,
    Create,
    CurvedArrow,
    DashedLine,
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
    Text,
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
    C_GREEN,
    C_GREEN_D,
    C_GREY,
    C_RED,
    C_RED_D,
    C_SILVER,
    C_TEAL,
    C_TEAL_D,
    C_WHITE,
    C_YELLOW,
    FONT_MONO,
    FONT_SANS,
    heatmap_color,
    largest_remainder_round,
    lerp_hex,
    make_brackets,
    make_numeric_vector,
    make_token_chip,
)

# Shared concrete 4-token x 2-channel slice (exact running averages to 2 decimal places)
_TOKENS = ["'s'", "'p'", "'e'", "'a'"]
_X_VALS = np.array(
    [
        [0.80, -0.40],
        [-0.20, 1.20],
        [0.60, -0.20],
        [-0.40, 0.60],
    ],
    dtype=float,
)
_XBOW_VALS = np.array(
    [
        [0.80, -0.40],
        [0.30, 0.40],
        [0.40, 0.20],
        [0.20, 0.30],
    ],
    dtype=float,
)


def _causal_stair(grid: AttentionGrid, color: str = C_RED) -> VGroup:
    """Crisp red dashed staircase separating lower triangle (past) from upper triangle (future)."""
    n = min(grid.n_rows, grid.n_cols)
    pts = []
    for k in range(n):
        rect = grid.rects[k][k]
        top_r = rect.get_corner(UR) + RIGHT * 0.03 + UP * 0.03
        bot_r = rect.get_corner(DOWN + RIGHT) + RIGHT * 0.03 + DOWN * 0.03
        if k == 0:
            pts.append(rect.get_corner(UR) + RIGHT * 0.03 + UP * 0.08)
        pts.append(top_r)
        pts.append(bot_r)
        if k < n - 1:
            nxt = grid.rects[k + 1][k + 1]
            pts.append(nxt.get_corner(UR) + RIGHT * 0.03 + UP * 0.03)
    return VGroup(
        *[
            DashedLine(pts[i], pts[i + 1], color=color, stroke_width=2.4, dash_length=0.10)
            for i in range(len(pts) - 1)
            if np.linalg.norm(pts[i + 1] - pts[i]) > 1e-3
        ]
    )


def _make_2col_matrix(
    vals: np.ndarray,
    color: str,
    cell_w: float = 0.92,
    cell_h: float = 0.56,
    gap: float = 0.06,
    title_tex: str | None = None,
    row_labels: list[str] | None = None,
    filled: bool = True,
) -> tuple[AttentionGrid, list[list[MathTex | None]], VGroup]:
    """Build a 4x2 numeric matrix using AttentionGrid with optional title and left row labels."""
    grid = AttentionGrid(n=4, n_cols=2, cell_w=cell_w, cell_h=cell_h, gap=gap)
    labels: list[list[MathTex | None]] = [[None, None] for _ in range(4)]
    extra = VGroup()
    for r in range(4):
        for c in range(2):
            v = float(vals[r, c])
            if filled:
                fc = heatmap_color(v, vmin=-0.6, vmax=1.2, low="#0E1520", high=lerp_hex("#0E1520", color, 0.55))
                grid.rects[r][c].set_fill(fc, opacity=1.0).set_stroke(color, width=1.1)
                lb = grid.make_cell_label(r, c, f"{v:+.2f}", color=C_WHITE, font_size=21)
                labels[r][c] = lb
                extra.add(lb)
            else:
                grid.rects[r][c].set_fill(C_CELL_BG, opacity=1.0).set_stroke(C_DIM, width=1.0)
    if title_tex:
        t_mob = MathTex(title_tex, font_size=26, color=color)
        t_mob.next_to(grid, UP, buff=0.18)
        extra.add(t_mob)
        grid.title_mob = t_mob
    else:
        grid.title_mob = None
    if row_labels:
        rl_grp = VGroup()
        for r, rl in enumerate(row_labels):
            m = MathTex(rl, font_size=22, color=C_SILVER)
            m.next_to(grid.rects[r][0], LEFT, buff=0.22)
            rl_grp.add(m)
        extra.add(rl_grp)
        grid.row_lbls = rl_grp
    else:
        grid.row_lbls = None
    return grid, labels, extra


# ===========================================================================
# 7:c1 — Version 1: average the past with two loops
# ===========================================================================
class Step7C1(BeatMovingCameraScene):
    step_id = "7:c1"
    step_title = "Version 1: average the past with two loops"

    NARRATION = [
        # Chapter 1: Token Communication
        {
            "id": "c1_b1a_isolated",
            "narration": "Up until now, every token in our sequence has been living in total isolation.",
            "pause": 0.25,
        },
        {
            "id": "c1_b1b_causal",
            "narration": "To predict what comes next, token t should talk to the tokens before it, but never peek into the future.",
            "pause": 0.30,
        },
        {
            "id": "c1_b1c_bow",
            "narration": "The simplest way to mix past context is a bag of words average over all vectors up to time t.",
            "pause": 0.35,
        },
        # Chapter 2: The Nested Loops
        {
            "id": "c1_b2a_layout",
            "narration": "In version one, we allocate an empty tensor xbow and walk through every batch b and time step t with two Python loops.",
            "pause": 0.25,
        },
        {
            "id": "c1_b2b_slice_t0",
            "narration": "At time zero, the prefix slice xprev contains just the first token, so xbow at zero is simply x zero itself.",
            "pause": 0.28,
        },
        {
            "id": "c1_b2c_slice_t1",
            "narration": "At time one, xprev expands to cover tokens zero and one, and torch mean along dimension zero averages them channel by channel.",
            "pause": 0.32,
        },
        # Chapter 3: Sliding Prefix Average
        {
            "id": "c1_b3a_slice_t2",
            "narration": "At time two, the prefix grows to three tokens, smoothing their channels into zero point four zero and zero point two zero.",
            "pause": 0.28,
        },
        {
            "id": "c1_b3b_slice_t3",
            "narration": "Finally at time three, all four past vectors combine with equal weight one fourth to produce the last row.",
            "pause": 0.35,
        },
        {
            "id": "c1_b3c_summary",
            "narration": "Every row of xbow now holds a causal summary of its history, completely blind to anything ahead.",
            "pause": 0.35,
        },
        # Chapter 4: Why Loops Are Slow
        {
            "id": "c1_b4a_serial",
            "narration": "This loop is crystal clear, but notice how it visits every batch and time position one step at a time in Python.",
            "pause": 0.25,
        },
        {
            "id": "c1_b4b_scale",
            "narration": "For real sequences with hundreds of tokens and large batches, nested Python loops become a severe bottleneck.",
            "pause": 0.30,
        },
        {
            "id": "c1_b4c_teaser",
            "narration": "Fortunately, there is a linear algebra trick that computes all of these running averages in a single matrix multiply.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Token Communication
        # -------------------------------------------------------------------
        with self.chapter(
            "Token Communication",
            "Tokens must gather information from the past without ever peeking at future positions.",
            slug="ch1_communicate",
        ):
            # Cue 1a: Isolated tokens
            with self.microbeat("c1_b1a_isolated"):
                hdr1 = MathTex(r"x \in \mathbb{R}^{B \times T \times C}", font_size=36, color=C_BLUE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))
                self.set_shape_badge(
                    r"B=4,\; T=8,\; C=2",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.22, hi=0.40),
                )

                xs = [-3.90, -1.30, 1.30, 3.90]
                chips = VGroup()
                x_vecs = VGroup()
                walls = VGroup()

                for i, tok in enumerate(_TOKENS):
                    chip = make_token_chip(tok, rf"t={i}", color=C_BLUE, width=1.00, height=0.50)
                    chip.move_to([xs[i], 0.95, 0])
                    chips.add(chip)

                    vec = make_numeric_vector(
                        _X_VALS[i].tolist(),
                        color=C_BLUE,
                        cell_w=0.84,
                        cell_h=0.40,
                        gap=0.05,
                        font_size=22,
                        label_tex=rf"x_{i}",
                        label_dir=DOWN,
                        horizontal=False,
                    )
                    vec.move_to([xs[i], -0.65, 0])
                    x_vecs.add(vec)

                for i in range(3):
                    mid_x = 0.5 * (xs[i] + xs[i + 1])
                    wall = DashedLine([mid_x, 1.55, 0], [mid_x, -1.65, 0], color=C_DIM, stroke_width=2.0, dash_length=0.12)
                    walls.add(wall)

                iso_note = Text("No information flows between positions yet", font=FONT_SANS, font_size=19, color=C_SILVER)
                iso_note.move_to([0.0, -2.35, 0])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.14) for c in chips], lag_ratio=0.14),
                    LaggedStart(*[FadeIn(v, shift=UP * 0.14) for v in x_vecs], lag_ratio=0.14),
                    Create(walls),
                    FadeIn(iso_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.92, lo=1.40, hi=3.40, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 1b: Causal rule — past allowed, future blocked
            with self.microbeat("c1_b1b_causal"):
                t2_frame = SurroundingRectangle(chips[2], color=C_YELLOW, buff=0.07, stroke_width=2.4)
                past_arc_0 = CurvedArrow(
                    chips[0].box.get_top() + UP * 0.36,
                    chips[2].box.get_top() + UP * 0.36 + LEFT * 0.10,
                    angle=-0.42,
                    color=C_TEAL,
                    stroke_width=2.8,
                    tip_length=0.18,
                )
                past_arc_1 = CurvedArrow(
                    chips[1].box.get_top() + UP * 0.34,
                    chips[2].box.get_top() + UP * 0.34 + LEFT * 0.22,
                    angle=-0.46,
                    color=C_TEAL,
                    stroke_width=2.6,
                    tip_length=0.17,
                )
                future_arc = CurvedArrow(
                    chips[3].box.get_top() + UP * 0.34,
                    chips[2].box.get_top() + UP * 0.34 + RIGHT * 0.18,
                    angle=0.46,
                    color=C_RED,
                    stroke_width=2.5,
                    tip_length=0.17,
                )
                causal_wall = DashedLine(
                    [2.60, 2.25, 0],
                    [2.60, -1.75, 0],
                    color=C_RED,
                    stroke_width=2.8,
                    dash_length=0.12,
                )
                cross_center = np.array([2.60, 1.56, 0.0])
                red_x = VGroup(
                    Line(cross_center + UL * 0.18, cross_center + (DOWN + RIGHT) * 0.18, color=C_RED, stroke_width=3.2),
                    Line(cross_center + UR * 0.18, cross_center + (DOWN + LEFT) * 0.18, color=C_RED, stroke_width=3.2),
                )
                past_lbl = Text("past allowed (i <= t)", font=FONT_SANS, font_size=17, color=C_TEAL)
                past_lbl.move_to([-1.30, 2.38, 0])
                fut_lbl = Text("future blocked", font=FONT_SANS, font_size=17, color=C_RED)
                fut_lbl.move_to([3.55, 2.38, 0])

                self.play(
                    FadeOut(walls),
                    FadeOut(iso_note),
                    Create(t2_frame),
                    Create(past_arc_0),
                    Create(past_arc_1),
                    FadeIn(past_lbl, shift=DOWN * 0.06),
                    run_time=self.cue_time(0.48, lo=1.10, hi=2.40, leave=0.30),
                    rate_func=smooth,
                )
                self.play(
                    Create(future_arc),
                    Create(causal_wall),
                    Create(red_x),
                    FadeIn(fut_lbl, shift=DOWN * 0.06),
                    chips[3].animate.set_opacity(0.40),
                    x_vecs[3].animate.set_opacity(0.40),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.50, leave=0.30),
                    rate_func=smooth,
                )

            # Cue 1c: Bag of words average formula
            with self.microbeat("c1_b1c_bow"):
                hdr1c = MathTex(
                    r"\text{xbow}[b, t]",
                    r"=",
                    r"\frac{1}{t+1}\sum_{i=0}^{t} x[b, i]",
                    font_size=34,
                )
                hdr1c[0].set_color(C_TEAL)
                hdr1c[1].set_color(C_GREY)
                hdr1c[2].set_color(C_WHITE)
                self.set_header(hdr1c, y=3.36, run_time=self.cue_time(0.28, lo=0.38, hi=0.60))

                bow_box = Rectangle(
                    width=5.40,
                    height=0.72,
                    fill_color="#081118",
                    fill_opacity=0.95,
                    stroke_color=C_TEAL,
                    stroke_width=1.6,
                )
                bow_box.move_to([0.0, -2.35, 0])
                bow_eq = MathTex(
                    r"\text{xbow}_2 = \tfrac{1}{3}(x_0 + x_1 + x_2)",
                    font_size=26,
                    color=C_TEAL,
                ).move_to(bow_box.get_center())
                bow_card = VGroup(bow_box, bow_eq)

                self.play(
                    FadeIn(bow_card, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(x_vecs[0], color=C_TEAL, buff=0.05, stroke_width=3.0), time_width=0.6),
                    ShowPassingFlash(SurroundingRectangle(x_vecs[1], color=C_TEAL, buff=0.05, stroke_width=3.0), time_width=0.6),
                    ShowPassingFlash(SurroundingRectangle(x_vecs[2], color=C_YELLOW, buff=0.05, stroke_width=3.0), time_width=0.6),
                    run_time=self.cue_time(0.90, lo=1.20, hi=2.80, leave=0.30),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: The Nested Loops
        # -------------------------------------------------------------------
        with self.chapter(
            "The Nested Loops",
            "Walk over every batch b and time t, slice x[b, :t+1], and take torch.mean along dim 0.",
            slug="ch2_loops",
        ):
            # Cue 2a: Set up x on left, empty xbow on right, code strip at bottom
            with self.microbeat("c1_b2a_layout"):
                self.set_shape_badge(
                    r"\text{xprev}: (t{+}1,\; C) \to (C,)",
                    color=C_SILVER,
                    run_time=self.cue_time(0.14, lo=0.22, hi=0.35),
                )
                self.play(
                    FadeOut(chips),
                    FadeOut(x_vecs),
                    FadeOut(t2_frame),
                    FadeOut(past_arc_0),
                    FadeOut(past_arc_1),
                    FadeOut(future_arc),
                    FadeOut(causal_wall),
                    FadeOut(red_x),
                    FadeOut(past_lbl),
                    FadeOut(fut_lbl),
                    FadeOut(bow_card),
                    run_time=self.cue_time(0.24, lo=0.32, hi=0.50, leave=0.25),
                    rate_func=smooth,
                )

                x_grid, x_lbls, x_extra = _make_2col_matrix(
                    _X_VALS,
                    color=C_BLUE,
                    cell_w=1.02,
                    cell_h=0.56,
                    gap=0.06,
                    title_tex=r"x[b=0]",
                    row_labels=[r"t{=}0", r"t{=}1", r"t{=}2", r"t{=}3"],
                    filled=True,
                )
                x_grp = VGroup(x_grid, x_extra).move_to([-3.65, 0.35, 0])

                xbow_grid, _, xbow_extra = _make_2col_matrix(
                    _XBOW_VALS,
                    color=C_TEAL,
                    cell_w=1.02,
                    cell_h=0.56,
                    gap=0.06,
                    title_tex=r"\text{xbow}[b=0]",
                    row_labels=None,
                    filled=False,
                )
                xbow_grp = VGroup(xbow_grid, xbow_extra).move_to([3.75, 0.35, 0])

                # Minimal loop code strip at bottom
                code_bg = Rectangle(
                    width=8.60,
                    height=1.22,
                    fill_color="#070B11",
                    fill_opacity=0.95,
                    stroke_color=C_DIM,
                    stroke_width=1.4,
                )
                code_bg.move_to([0.0, -2.42, 0])
                c_line1 = Text("for b in range(B):  for t in range(T):", font=FONT_MONO, font_size=16, color=C_SILVER)
                c_line2 = Text("xprev = x[b, :t + 1]             # (t+1, C)", font=FONT_MONO, font_size=16, color=C_YELLOW)
                c_line3 = Text("xbow[b, t] = torch.mean(xprev, 0)", font=FONT_MONO, font_size=16, color=C_TEAL)
                code_lines = VGroup(c_line1, c_line2, c_line3).arrange(DOWN, buff=0.10, aligned_edge=LEFT)
                c_line2.shift(RIGHT * 0.36)
                c_line3.shift(RIGHT * 0.36)
                code_lines.move_to(code_bg.get_center())
                code_strip = VGroup(code_bg, code_lines)

                self.play(
                    FadeIn(x_grp, shift=RIGHT * 0.16),
                    FadeIn(xbow_grp, shift=LEFT * 0.16),
                    FadeIn(code_strip, shift=UP * 0.12),
                    run_time=self.cue_time(0.90, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            # Helper to build slice frame around rows 0..t of x_grid
            def _slice_rect(t_idx: int) -> SurroundingRectangle:
                rows_slice = VGroup(*[VGroup(*x_grid.rects[r]) for r in range(t_idx + 1)])
                return SurroundingRectangle(rows_slice, color=C_YELLOW, buff=0.07, stroke_width=2.4)

            def _fill_xbow_row(t_idx: int, col: str = C_TEAL) -> tuple[list, VGroup]:
                anims = []
                row_lbls = VGroup()
                for c in range(2):
                    v = float(_XBOW_VALS[t_idx, c])
                    fc = heatmap_color(v, vmin=-0.6, vmax=1.2, low="#0E1520", high=lerp_hex("#0E1520", col, 0.58))
                    anims.append(xbow_grid.rects[t_idx][c].animate.set_fill(fc, opacity=1.0).set_stroke(col, width=1.4))
                    lb = xbow_grid.make_cell_label(t_idx, c, f"{v:+.2f}", color=C_WHITE, font_size=21)
                    row_lbls.add(lb)
                return anims, row_lbls

            xbow_filled_lbls: list[VGroup] = []

            # Cue 2b: t = 0 slice
            with self.microbeat("c1_b2b_slice_t0"):
                slice_box = _slice_rect(0)
                slice_tag = MathTex(r"\text{xprev} = x[0, :1]", font_size=23, color=C_YELLOW)
                slice_tag.move_to([0.05, 1.38, 0])
                calc_box = MathTex(
                    r"\text{mean}(x_0) = [+0.80,\; -0.40]",
                    font_size=23,
                    color=C_TEAL,
                )
                calc_box.move_to([0.05, 0.52, 0])
                flow_arr = Arrow(
                    x_grid.rects[0][1].get_right() + RIGHT * 0.16,
                    xbow_grid.rects[0][0].get_left() + LEFT * 0.16,
                    buff=0,
                    color=C_YELLOW,
                    stroke_width=2.2,
                    tip_length=0.16,
                )
                r0_anims, r0_lbls = _fill_xbow_row(0)
                xbow_filled_lbls.append(r0_lbls)

                self.play(
                    Create(slice_box),
                    FadeIn(slice_tag, shift=DOWN * 0.08),
                    GrowArrow(flow_arr),
                    run_time=self.cue_time(0.42, lo=0.70, hi=1.50, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    Write(calc_box),
                    *r0_anims,
                    FadeIn(r0_lbls, scale=0.92),
                    run_time=self.cue_time(0.92, lo=0.95, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 2c: t = 1 slice
            with self.microbeat("c1_b2c_slice_t1"):
                slice_box_1 = _slice_rect(1)
                slice_tag_1 = MathTex(r"\text{xprev} = x[0, :2]", font_size=23, color=C_YELLOW)
                slice_tag_1.move_to([0.05, 1.38, 0])
                calc_1 = VGroup(
                    MathTex(r"\tfrac{1}{2}(+0.80 - 0.20) = +0.30", font_size=22, color=C_SILVER),
                    MathTex(r"\tfrac{1}{2}(-0.40 + 1.20) = +0.40", font_size=22, color=C_SILVER),
                ).arrange(DOWN, buff=0.14).move_to([0.05, -0.42, 0])
                flow_arr_1 = Arrow(
                    x_grid.rects[1][1].get_right() + RIGHT * 0.16,
                    xbow_grid.rects[1][0].get_left() + LEFT * 0.16,
                    buff=0,
                    color=C_YELLOW,
                    stroke_width=2.2,
                    tip_length=0.16,
                )
                r1_anims, r1_lbls = _fill_xbow_row(1)
                xbow_filled_lbls.append(r1_lbls)

                self.play(
                    FadeOut(slice_box),
                    FadeIn(slice_box_1),
                    FadeOut(slice_tag),
                    FadeIn(slice_tag_1),
                    FadeOut(flow_arr),
                    GrowArrow(flow_arr_1),
                    FadeOut(calc_box),
                    run_time=self.cue_time(0.36, lo=0.60, hi=1.30, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    FadeIn(calc_1, shift=UP * 0.08),
                    *r1_anims,
                    FadeIn(r1_lbls, scale=0.92),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Sliding Prefix Average
        # -------------------------------------------------------------------
        with self.chapter(
            "Sliding Prefix Average",
            "Each step expands the causal prefix by one token and writes its running mean into xbow.",
            slug="ch3_running_mean",
        ):
            # Cue 3a: t = 2 slice
            with self.microbeat("c1_b3a_slice_t2"):
                slice_box_2 = _slice_rect(2)
                slice_tag_2 = MathTex(r"\text{xprev} = x[0, :3]", font_size=23, color=C_YELLOW)
                slice_tag_2.move_to([0.05, 1.38, 0])
                calc_2 = VGroup(
                    MathTex(r"\tfrac{1}{3}(+0.80 - 0.20 + 0.60) = +0.40", font_size=21, color=C_SILVER),
                    MathTex(r"\tfrac{1}{3}(-0.40 + 1.20 - 0.20) = +0.20", font_size=21, color=C_SILVER),
                ).arrange(DOWN, buff=0.14).move_to([0.05, 0.42, 0])
                flow_arr_2 = Arrow(
                    x_grid.rects[2][1].get_right() + RIGHT * 0.16,
                    xbow_grid.rects[2][0].get_left() + LEFT * 0.16,
                    buff=0,
                    color=C_YELLOW,
                    stroke_width=2.2,
                    tip_length=0.16,
                )
                r2_anims, r2_lbls = _fill_xbow_row(2)
                xbow_filled_lbls.append(r2_lbls)

                self.play(
                    FadeOut(slice_box_1),
                    FadeIn(slice_box_2),
                    FadeOut(slice_tag_1),
                    FadeIn(slice_tag_2),
                    FadeOut(flow_arr_1),
                    GrowArrow(flow_arr_2),
                    FadeOut(calc_1),
                    run_time=self.cue_time(0.36, lo=0.60, hi=1.30, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    FadeIn(calc_2, shift=UP * 0.08),
                    *r2_anims,
                    FadeIn(r2_lbls, scale=0.92),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 3b: t = 3 slice with gentle camera focus
            with self.microbeat("c1_b3b_slice_t3"):
                self.clear_shape_badge(run_time=self.cue_time(0.10, lo=0.16, hi=0.22, leave=0.35))
                slice_box_3 = _slice_rect(3)
                slice_tag_3 = MathTex(r"\text{xprev} = x[0, :4]", font_size=23, color=C_YELLOW)
                slice_tag_3.move_to([0.05, 1.38, 0])
                calc_3 = VGroup(
                    MathTex(r"\tfrac{1}{4}(+0.80 - 0.20 + 0.60 - 0.40) = +0.20", font_size=20, color=C_YELLOW),
                    MathTex(r"\tfrac{1}{4}(-0.40 + 1.20 - 0.20 + 0.60) = +0.30", font_size=20, color=C_YELLOW),
                ).arrange(DOWN, buff=0.14).move_to([0.05, 0.42, 0])
                flow_arr_3 = Arrow(
                    x_grid.rects[3][1].get_right() + RIGHT * 0.16,
                    xbow_grid.rects[3][0].get_left() + LEFT * 0.16,
                    buff=0,
                    color=C_YELLOW,
                    stroke_width=2.2,
                    tip_length=0.16,
                )
                r3_anims, r3_lbls = _fill_xbow_row(3, col=C_GOLD)
                xbow_filled_lbls.append(r3_lbls)

                self.camera.frame.save_state()
                self.play(
                    FadeOut(slice_box_2),
                    FadeIn(slice_box_3),
                    FadeOut(slice_tag_2),
                    FadeIn(slice_tag_3),
                    FadeOut(flow_arr_2),
                    GrowArrow(flow_arr_3),
                    FadeOut(calc_2),
                    self.camera.frame.animate.scale(0.84).move_to([0.0, -0.52, 0]),
                    run_time=self.cue_time(0.40, lo=0.70, hi=1.40, leave=0.30),
                    rate_func=smooth,
                )
                self.play(
                    FadeIn(calc_3, shift=UP * 0.08),
                    *r3_anims,
                    FadeIn(r3_lbls, scale=0.92),
                    ShowPassingFlash(
                        SurroundingRectangle(VGroup(*xbow_grid.rects[3]), color=C_YELLOW, buff=0.04, stroke_width=3.2),
                        time_width=0.6,
                    ),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.50, leave=0.30),
                    rate_func=smooth,
                )

            # Cue 3c: Causal summary span bars (foreshadowing lower triangle!)
            with self.microbeat("c1_b3c_summary"):
                self.play(
                    self.camera.frame.animate.restore(),
                    FadeOut(slice_box_3),
                    FadeOut(slice_tag_3),
                    FadeOut(flow_arr_3),
                    FadeOut(calc_3),
                    run_time=self.cue_time(0.32, lo=0.45, hi=0.80, leave=0.25),
                    rate_func=smooth,
                )

                span_bars = VGroup()
                span_lbls = VGroup()
                for r in range(4):
                    row_y = xbow_grid.rects[r][0].get_center()[1]
                    cells = VGroup()
                    for c in range(4):
                        active = c <= r
                        sq = Rectangle(
                            width=0.38,
                            height=0.38,
                            fill_color=lerp_hex("#0A1219", C_TEAL, 0.45) if active else "#0A0D12",
                            fill_opacity=1.0,
                            stroke_color=C_TEAL if active else C_DIM,
                            stroke_width=1.2 if active else 0.8,
                        )
                        cells.add(sq)
                    cells.arrange(RIGHT, buff=0.05)
                    cells.move_to([0.05, row_y, 0])
                    span_bars.add(cells)
                    w_txt = MathTex(rf"\times \tfrac{{1}}{{{r+1}}}", font_size=21, color=C_GOLD)
                    w_txt.next_to(cells, RIGHT, buff=0.14)
                    span_lbls.add(w_txt)

                span_title = Text("Causal averaging footprint", font=FONT_SANS, font_size=17, color=C_TEAL)
                span_title.next_to(span_bars, UP, buff=0.18)

                self.play(
                    LaggedStart(*[FadeIn(b, shift=RIGHT * 0.12) for b in span_bars], lag_ratio=0.14),
                    LaggedStart(*[FadeIn(l, shift=RIGHT * 0.08) for l in span_lbls], lag_ratio=0.14),
                    FadeIn(span_title, shift=DOWN * 0.06),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Why Loops Are Slow
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Loops Are Slow",
            "Nested Python loops visit O(B*T) positions serially, motivating a vectorized matmul.",
            slug="ch4_bottleneck",
        ):
            # Cue 4a: Serial execution grid (B=4 x T=8)
            with self.microbeat("c1_b4a_serial"):
                hdr4 = MathTex(
                    r"\text{Serial Python loops: }",
                    r"O(B \cdot T)",
                    r"\text{ steps}",
                    font_size=34,
                )
                hdr4[0].set_color(C_SILVER)
                hdr4[1].set_color(C_RED)
                hdr4[2].set_color(C_SILVER)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.32, hi=0.50))
                self.set_shape_badge(
                    r"B \times T = 4 \times 8 = 32\text{ serial steps}",
                    color=C_RED,
                    run_time=self.cue_time(0.14, lo=0.22, hi=0.35),
                )

                self.play(
                    FadeOut(x_grp),
                    FadeOut(xbow_grp),
                    FadeOut(code_strip),
                    FadeOut(span_bars),
                    FadeOut(span_lbls),
                    FadeOut(span_title),
                    *[FadeOut(lbl) for lbl in xbow_filled_lbls],
                    run_time=self.cue_time(0.24, lo=0.32, hi=0.50, leave=0.25),
                    rate_func=smooth,
                )

                bt_grid = AttentionGrid(n=4, n_cols=8, cell_w=0.66, cell_h=0.48, gap=0.06)
                bt_grid.move_to([-1.25, 0.05, 0])
                b_lbls = VGroup(
                    *[MathTex(rf"b={r}", font_size=21, color=C_SILVER).next_to(bt_grid.rects[r][0], LEFT, buff=0.22) for r in range(4)]
                )
                t_lbls = VGroup(
                    *[MathTex(rf"t={c}", font_size=19, color=C_SILVER).next_to(bt_grid.rects[0][c], UP, buff=0.16) for c in range(8)]
                )
                self.play(
                    FadeIn(bt_grid),
                    FadeIn(b_lbls),
                    FadeIn(t_lbls),
                    run_time=self.cue_time(0.32, lo=0.45, hi=0.80, leave=0.25),
                    rate_func=smooth,
                )

                # Step through row 0 serially
                cursor = SurroundingRectangle(bt_grid.rects[0][0], color=C_YELLOW, buff=0.03, stroke_width=2.6)
                self.play(Create(cursor), run_time=0.20)
                step_anims = []
                for c in range(8):
                    step_anims.append(bt_grid.rects[0][c].animate.set_fill(lerp_hex("#0E1520", C_YELLOW, 0.38), opacity=1.0).set_stroke(C_YELLOW, width=1.4))
                self.play(
                    LaggedStart(*step_anims, lag_ratio=0.32),
                    cursor.animate.move_to(bt_grid.rects[0][7].get_center()),
                    run_time=self.cue_time(0.90, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 4b: Scale bottleneck
            with self.microbeat("c1_b4b_scale"):
                rest_anims = [
                    bt_grid.rects[r][c].animate.set_fill(lerp_hex("#0E1520", C_RED, 0.34), opacity=1.0).set_stroke(C_RED, width=1.2)
                    for r in range(1, 4)
                    for c in range(8)
                ]
                scale_note = VGroup(
                    MathTex(r"B = 64,\; T = 256", font_size=24, color=C_WHITE),
                    MathTex(r"\Rightarrow 16{,}384\text{ Python steps!}", font_size=24, color=C_RED),
                ).arrange(DOWN, buff=0.14).move_to([-1.25, -2.35, 0])

                self.play(
                    LaggedStart(*rest_anims, lag_ratio=0.06),
                    cursor.animate.move_to(bt_grid.rects[3][7].get_center()).set_color(C_RED),
                    FadeIn(scale_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 4c: Teaser for matrix multiply trick
            with self.microbeat("c1_b4c_teaser"):
                arrow_next = Arrow([2.15, 0.05, 0], [3.05, 0.05, 0], buff=0, color=C_GOLD, stroke_width=3.0, tip_length=0.20)
                mini_tri = AttentionGrid(n=4, cell_w=0.44, cell_h=0.44, gap=0.04)
                mini_tri.move_to([4.55, 0.25, 0])
                for r in range(4):
                    for c in range(4):
                        if c <= r:
                            mini_tri.rects[r][c].set_fill(lerp_hex("#0B141C", C_TEAL, 0.50), opacity=1.0).set_stroke(C_TEAL, width=1.2)
                        else:
                            mini_tri.rects[r][c].set_fill("#07090E", opacity=1.0).set_stroke(C_DIM, width=0.7)
                tri_eq = MathTex(r"\text{wei} \;@\; x", font_size=28, color=C_GOLD)
                tri_eq.next_to(mini_tri, DOWN, buff=0.24)
                tri_sub = Text("1 parallel matmul", font=FONT_SANS, font_size=17, color=C_TEAL)
                tri_sub.next_to(tri_eq, DOWN, buff=0.12)

                self.play(
                    GrowArrow(arrow_next),
                    FadeIn(mini_tri, scale=0.90),
                    Write(tri_eq),
                    FadeIn(tri_sub, shift=UP * 0.08),
                    ShowPassingFlash(SurroundingRectangle(mini_tri, color=C_GOLD, buff=0.08, stroke_width=3.2), time_width=0.65),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.30),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 7:c2 — Version 2: the same averages with one matmul
# ===========================================================================
class Step7C2(BeatMovingCameraScene):
    step_id = "7:c2"
    step_title = "Version 2: the same averages with one matmul"

    NARRATION = [
        # Chapter 1: Lower-Triangular Mask
        {
            "id": "c2_b1a_ones",
            "narration": "To replace those nested loops with matrix multiplication, start with a square T by T grid of ones.",
            "pause": 0.25,
        },
        {
            "id": "c2_b1b_tril",
            "narration": "Calling torch tril keeps the lower triangle and zeros out everything above the main diagonal.",
            "pause": 0.30,
        },
        {
            "id": "c2_b1c_meaning",
            "narration": "Each row now selects only the current and past tokens, giving us a clean causal footprint.",
            "pause": 0.32,
        },
        # Chapter 2: Row Normalization
        {
            "id": "c2_b2a_rowsum",
            "narration": "Right now, multiplying by ones would sum the past instead of averaging it, so first we sum each row.",
            "pause": 0.25,
        },
        {
            "id": "c2_b2b_keepdim",
            "narration": "Passing keepdim equals True preserves that column shape of T by one so division broadcasts cleanly across every row.",
            "pause": 0.30,
        },
        {
            "id": "c2_b2c_weights",
            "narration": "Dividing each row by its sum turns the lower triangle into exact averaging weights that sum to one.",
            "pause": 0.35,
        },
        # Chapter 3: The Matrix Multiply
        {
            "id": "c2_b3a_setup",
            "narration": "Now we line up this T by T weight matrix right beside our input sequence x.",
            "pause": 0.25,
        },
        {
            "id": "c2_b3b_rows012",
            "narration": "Matrix multiplication takes each row of wei and forms a weighted combination of the rows of x.",
            "pause": 0.28,
        },
        {
            "id": "c2_b3c_zoom_row3",
            "narration": "Zooming into row three, each quarter weight scales one past vector, and summing them produces zero point two zero and zero point three zero.",
            "pause": 0.38,
        },
        {
            "id": "c2_b3d_equiv",
            "narration": "Comparing entry by entry, xbow two matches our two-loop result from version one to machine precision.",
            "pause": 0.35,
        },
        # Chapter 4: Batched Parallelism
        {
            "id": "c2_b4a_broadcast",
            "narration": "Even better, PyTorch automatically broadcasts our T by T weight matrix across the entire batch dimension B.",
            "pause": 0.28,
        },
        {
            "id": "c2_b4b_parallel",
            "narration": "Every batch example and every time step now executes in parallel inside a single fused matrix multiply.",
            "pause": 0.30,
        },
        {
            "id": "c2_b4c_teaser",
            "narration": "Next, we will rewrite this exact same matrix using masked fill and softmax, which unlocks data-dependent attention.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Lower-Triangular Mask
        # -------------------------------------------------------------------
        with self.chapter(
            "Lower-Triangular Mask",
            "torch.tril zeros out the upper triangle so every row only sees past tokens.",
            slug="ch1_tril",
        ):
            # Cue 1a: T x T grid of ones
            with self.microbeat("c2_b1a_ones"):
                hdr1a = MathTex(r"\text{wei}", r"=", r"\text{torch.ones}(T, T)", font_size=34)
                hdr1a[0].set_color(C_TEAL)
                hdr1a[1].set_color(C_GREY)
                hdr1a[2].set_color(C_BLUE)
                self.set_header(hdr1a, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))
                self.set_shape_badge(
                    r"\text{wei}: (T, T)",
                    color=C_SILVER,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.38),
                )

                wei_grid = AttentionGrid(n=4, cell_w=1.06, cell_h=0.64, gap=0.07)
                wei_grid.move_to([0.0, -0.05, 0])

                row_tags = VGroup(
                    *[MathTex(rf"t={r}", font_size=22, color=C_SILVER).next_to(wei_grid.rects[r][0], LEFT, buff=0.26) for r in range(4)]
                )
                col_tags = VGroup(
                    *[MathTex(rf"i={c}", font_size=21, color=C_SILVER).next_to(wei_grid.rects[0][c], UP, buff=0.22) for c in range(4)]
                )

                cell_lbls: list[list[MathTex]] = []
                fill_anims, fade_anims = [], []
                for r in range(4):
                    row_l = []
                    for c in range(4):
                        lb = wei_grid.make_cell_label(r, c, "1", color=C_WHITE, font_size=24)
                        row_l.append(lb)
                        fill_anims.append(
                            wei_grid.rects[r][c].animate.set_fill(lerp_hex("#0E1520", C_BLUE, 0.34), opacity=1.0).set_stroke(C_BLUE, width=1.2)
                        )
                        fade_anims.append(FadeIn(lb, scale=0.90))
                    cell_lbls.append(row_l)

                self.play(
                    FadeIn(wei_grid),
                    FadeIn(row_tags),
                    FadeIn(col_tags),
                    LaggedStart(*fill_anims, lag_ratio=0.04),
                    LaggedStart(*fade_anims, lag_ratio=0.04),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 1b: torch.tril zeros upper triangle
            with self.microbeat("c2_b1b_tril"):
                hdr1b = MathTex(r"\text{wei}", r"=", r"\text{torch.tril}(\text{torch.ones}(T, T))", font_size=33)
                hdr1b[0].set_color(C_TEAL)
                hdr1b[1].set_color(C_GREY)
                hdr1b[2].set_color(C_TEAL)
                self.set_header(hdr1b, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))

                stair = _causal_stair(wei_grid, color=C_RED)
                upper_anims = []
                lower_anims = []
                for r in range(4):
                    for c in range(4):
                        if c > r:
                            new_z = wei_grid.make_cell_label(r, c, "0", color=C_GREY, font_size=22)
                            old_l = cell_lbls[r][c]
                            cell_lbls[r][c] = new_z
                            upper_anims.extend([
                                wei_grid.rects[r][c].animate.set_fill("#070A0F", opacity=1.0).set_stroke(C_DIM, width=0.9),
                                FadeOut(old_l),
                                FadeIn(new_z),
                            ])
                        else:
                            lower_anims.append(
                                wei_grid.rects[r][c].animate.set_fill(lerp_hex("#0B141C", C_TEAL, 0.36), opacity=1.0).set_stroke(C_TEAL, width=1.3)
                            )

                self.play(
                    Create(stair),
                    *upper_anims,
                    *lower_anims,
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 1c: Sweep causal footprint down rows 0..3
            with self.microbeat("c2_b1c_meaning"):
                row_hi = SurroundingRectangle(VGroup(*wei_grid.rects[0]), color=C_YELLOW, buff=0.05, stroke_width=2.4)
                foot_note = Text("Row t attends only to columns 0 .. t", font=FONT_SANS, font_size=19, color=C_YELLOW)
                foot_note.move_to([0.0, -2.35, 0])

                self.play(Create(row_hi), FadeIn(foot_note, shift=UP * 0.08), run_time=self.cue_time(0.26, lo=0.40, hi=0.70, leave=0.25))
                for r in (1, 2, 3):
                    target = SurroundingRectangle(VGroup(*wei_grid.rects[r]), color=C_YELLOW, buff=0.05, stroke_width=2.4)
                    self.play(
                        row_hi.animate.move_to(target.get_center()),
                        run_time=self.cue_time(0.32, lo=0.38, hi=0.65, leave=0.25),
                        rate_func=smooth,
                    )

        # -------------------------------------------------------------------
        # CHAPTER 2: Row Normalization
        # -------------------------------------------------------------------
        with self.chapter(
            "Row Normalization",
            "Dividing each row by its sum with keepdim=True turns ones into averaging weights.",
            slug="ch2_normalize",
        ):
            # Cue 2a: Compute row sums [1, 2, 3, 4]^T
            with self.microbeat("c2_b2a_rowsum"):
                hdr2 = MathTex(r"\text{wei}", r"=", r"\text{wei}", r"/", r"\text{wei.sum}(1,\;\text{keepdim=True})", font_size=31)
                hdr2[0].set_color(C_TEAL)
                hdr2[1].set_color(C_GREY)
                hdr2[2].set_color(C_TEAL)
                hdr2[3].set_color(C_GOLD)
                hdr2[4].set_color(C_GOLD)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))

                sum_col = AttentionGrid(n=4, n_cols=1, cell_w=0.84, cell_h=0.64, gap=0.07)
                sum_col.move_to([3.75, -0.05, 0])
                sum_title = MathTex(r"\text{sum}(1)", font_size=22, color=C_GOLD).next_to(sum_col, UP, buff=0.20)
                sum_lbls = VGroup()
                sum_arrs = VGroup()
                for r in range(4):
                    sum_col.rects[r][0].set_fill(lerp_hex("#0E141C", C_GOLD, 0.30), opacity=1.0).set_stroke(C_GOLD, width=1.3)
                    sl = sum_col.make_cell_label(r, 0, str(r + 1), color=C_GOLD, font_size=24)
                    sum_lbls.add(sl)
                    sum_arrs.add(
                        Arrow(
                            wei_grid.rects[r][3].get_right() + RIGHT * 0.16,
                            sum_col.rects[r][0].get_left() + LEFT * 0.16,
                            buff=0,
                            color=C_GOLD,
                            stroke_width=1.9,
                            tip_length=0.14,
                        )
                    )

                self.play(
                    FadeOut(row_hi),
                    FadeOut(foot_note),
                    FadeIn(sum_col),
                    FadeIn(sum_title, shift=DOWN * 0.08),
                    LaggedStart(*[GrowArrow(a) for a in sum_arrs], lag_ratio=0.12),
                    LaggedStart(*[FadeIn(l, scale=0.90) for l in sum_lbls], lag_ratio=0.12),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 2b: keepdim=True preserves (T, 1) for row broadcasting
            with self.microbeat("c2_b2b_keepdim"):
                self.set_shape_badge(
                    r"(T, T) \; / \; (T, 1) \to (T, T)",
                    color=C_GOLD,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.35),
                )
                shape_col_tag = MathTex(r"(T, 1)", font_size=23, color=C_GOLD)
                shape_col_tag.next_to(sum_col, DOWN, buff=0.22)
                bcast_arrs = VGroup(
                    *[
                        Arrow(
                            sum_col.rects[r][0].get_left() + LEFT * 0.14,
                            wei_grid.rects[r][3].get_right() + RIGHT * 0.14,
                            buff=0,
                            color=C_YELLOW,
                            stroke_width=2.2,
                            tip_length=0.15,
                        )
                        for r in range(4)
                    ]
                )
                div_sym = MathTex(r"\div", font_size=30, color=C_YELLOW).move_to([2.72, 1.85, 0])

                self.play(
                    FadeOut(sum_arrs),
                    FadeIn(shape_col_tag, shift=UP * 0.08),
                    FadeIn(div_sym, scale=0.90),
                    LaggedStart(*[GrowArrow(a) for a in bcast_arrs], lag_ratio=0.12),
                    ShowPassingFlash(SurroundingRectangle(sum_col, color=C_YELLOW, buff=0.06, stroke_width=3.0), time_width=0.6),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 2c: Replace lower triangle ones with exact averaging fractions 1, 1/2, 1/3, 1/4
            with self.microbeat("c2_b2c_weights"):
                frac_tex = ["1", r"\tfrac{1}{2}", r"\tfrac{1}{3}", r"\tfrac{1}{4}"]
                update_anims = []
                for r in range(4):
                    for c in range(r + 1):
                        old_l = cell_lbls[r][c]
                        new_l = wei_grid.make_cell_label(r, c, frac_tex[r], color=C_WHITE, font_size=23 if r == 0 else 25)
                        cell_lbls[r][c] = new_l
                        w_val = 1.0 / (r + 1)
                        fc = lerp_hex("#0E1A22", C_TEAL, 0.25 + 0.55 * w_val)
                        update_anims.extend([
                            wei_grid.rects[r][c].animate.set_fill(fc, opacity=1.0).set_stroke(C_TEAL, width=1.4),
                            FadeOut(old_l),
                            FadeIn(new_l),
                        ])
                row_check = VGroup(
                    *[MathTex(r"\Sigma = 1", font_size=20, color=C_GREEN).next_to(wei_grid.rects[r][3], RIGHT, buff=0.28) for r in range(4)]
                )

                self.play(
                    FadeOut(sum_col),
                    FadeOut(sum_title),
                    FadeOut(sum_lbls),
                    FadeOut(shape_col_tag),
                    FadeOut(bcast_arrs),
                    FadeOut(div_sym),
                    *update_anims,
                    LaggedStart(*[FadeIn(rc, shift=RIGHT * 0.08) for rc in row_check], lag_ratio=0.12),
                    run_time=self.cue_time(0.92, lo=1.30, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: The Matrix Multiply
        # -------------------------------------------------------------------
        with self.chapter(
            "The Matrix Multiply",
            "A single matmul wei @ x computes every causal running average in one step.",
            slug="ch3_matmul",
        ):
            # Cue 3a: Line up wei @ x = xbow2
            with self.microbeat("c2_b3a_setup"):
                hdr3 = MathTex(r"\text{xbow2}", r"=", r"\text{wei}", r"\;@\;", r"x", font_size=36)
                hdr3[0].set_color(C_GREEN)
                hdr3[1].set_color(C_GREY)
                hdr3[2].set_color(C_TEAL)
                hdr3[3].set_color(C_GOLD)
                hdr3[4].set_color(C_BLUE)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))
                self.set_shape_badge(
                    r"(T, T) \;@\; (T, C) \to (T, C)",
                    color=C_SILVER,
                    run_time=self.cue_time(0.14, lo=0.22, hi=0.35),
                )

                # Pack current wei_grid + labels + stair into one group and scale/shift left
                all_cell_lbls = VGroup(*[cell_lbls[r][c] for r in range(4) for c in range(4)])
                wei_pack = VGroup(wei_grid, all_cell_lbls, stair)
                wei_title = MathTex(r"\text{wei}\;(4\times 4)", font_size=24, color=C_TEAL)

                x_grid, _, x_extra = _make_2col_matrix(
                    _X_VALS,
                    color=C_BLUE,
                    cell_w=0.92,
                    cell_h=0.54,
                    gap=0.06,
                    title_tex=r"x\;(4\times 2)",
                    filled=True,
                )
                x_pack = VGroup(x_grid, x_extra).move_to([1.05, 0.05, 0])

                out_grid, _, out_extra = _make_2col_matrix(
                    _XBOW_VALS,
                    color=C_GREEN,
                    cell_w=0.92,
                    cell_h=0.54,
                    gap=0.06,
                    title_tex=r"\text{xbow2}\;(4\times 2)",
                    filled=False,
                )
                out_pack = VGroup(out_grid, out_extra).move_to([4.45, 0.05, 0])

                at_sym = MathTex(r"@", font_size=34, color=C_GOLD).move_to([-0.52, -0.05, 0])
                eq_sym = MathTex(r"=", font_size=34, color=C_GREY).move_to([2.75, -0.05, 0])

                self.play(
                    FadeOut(row_tags),
                    FadeOut(col_tags),
                    FadeOut(row_check),
                    wei_pack.animate.scale(0.84).move_to([-3.25, -0.05, 0]),
                    run_time=self.cue_time(0.42, lo=0.60, hi=1.10, leave=0.25),
                    rate_func=smooth,
                )
                wei_title.next_to(wei_grid, UP, buff=0.18)
                self.play(
                    FadeIn(wei_title),
                    FadeIn(at_sym),
                    FadeIn(x_pack, shift=LEFT * 0.14),
                    FadeIn(eq_sym),
                    FadeIn(out_pack, shift=LEFT * 0.14),
                    run_time=self.cue_time(0.86, lo=0.80, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 3b: Fill rows 0, 1, 2 of xbow2
            out_lbls: list[VGroup] = []
            with self.microbeat("c2_b3b_rows012"):
                row_sweep = SurroundingRectangle(VGroup(*wei_grid.rects[0]), color=C_YELLOW, buff=0.04, stroke_width=2.2)
                self.play(Create(row_sweep), run_time=0.20)
                for r in range(3):
                    r_anims = []
                    r_l = VGroup()
                    for c in range(2):
                        v = float(_XBOW_VALS[r, c])
                        fc = heatmap_color(v, vmin=-0.6, vmax=1.2, low="#0E1520", high=lerp_hex("#0E1520", C_GREEN, 0.56))
                        r_anims.append(out_grid.rects[r][c].animate.set_fill(fc, opacity=1.0).set_stroke(C_GREEN, width=1.3))
                        r_l.add(out_grid.make_cell_label(r, c, f"{v:+.2f}", color=C_WHITE, font_size=21))
                    out_lbls.append(r_l)
                    target_w = SurroundingRectangle(VGroup(*wei_grid.rects[r]), color=C_YELLOW, buff=0.04, stroke_width=2.2)
                    self.play(
                        row_sweep.animate.move_to(target_w.get_center()),
                        *r_anims,
                        FadeIn(r_l, scale=0.92),
                        run_time=self.cue_time(0.45, lo=0.55, hi=1.10, leave=0.25),
                        rate_func=smooth,
                    )

            # Cue 3c: Zoom into row 3 dot-multiplying x rows with 0.25 weights
            with self.microbeat("c2_b3c_zoom_row3"):
                self.clear_shape_badge(run_time=self.cue_time(0.10, lo=0.16, hi=0.24, leave=0.40))

                w3_hi = SurroundingRectangle(VGroup(*wei_grid.rects[3]), color=C_YELLOW, buff=0.04, stroke_width=2.4)
                x_hi = SurroundingRectangle(x_grid.grid_group, color=C_BLUE, buff=0.06, stroke_width=2.0)

                z_bg = Rectangle(
                    width=9.20,
                    height=1.22,
                    fill_color="#070B11",
                    fill_opacity=0.96,
                    stroke_color=C_YELLOW,
                    stroke_width=1.5,
                )
                z_bg.move_to([0.55, -2.42, 0])
                z_l1 = MathTex(
                    r"\text{ch}_0:\; 0.25(+0.80) + 0.25(-0.20) + 0.25(+0.60) + 0.25(-0.40) = ",
                    r"+0.20",
                    font_size=22,
                )
                z_l1[0].set_color(C_SILVER)
                z_l1[1].set_color(C_YELLOW)
                z_l2 = MathTex(
                    r"\text{ch}_1:\; 0.25(-0.40) + 0.25(+1.20) + 0.25(-0.20) + 0.25(+0.60) = ",
                    r"+0.30",
                    font_size=22,
                )
                z_l2[0].set_color(C_SILVER)
                z_l2[1].set_color(C_YELLOW)
                z_lines = VGroup(z_l1, z_l2).arrange(DOWN, buff=0.14, aligned_edge=LEFT).move_to(z_bg.get_center())
                z_bg.set_z_index(10)
                z_l1.set_z_index(15)
                z_l2.set_z_index(15)
                zoom_card = VGroup(z_bg, z_lines)

                r3_anims = []
                r3_l = VGroup()
                for c in range(2):
                    v = float(_XBOW_VALS[3, c])
                    fc = heatmap_color(v, vmin=-0.6, vmax=1.2, low="#0E1520", high=lerp_hex("#0E1520", C_GOLD, 0.58))
                    r3_anims.append(out_grid.rects[3][c].animate.set_fill(fc, opacity=1.0).set_stroke(C_YELLOW, width=1.8))
                    r3_l.add(out_grid.make_cell_label(3, c, f"{v:+.2f}", color=C_YELLOW, font_size=21))
                out_lbls.append(r3_l)

                self.camera.frame.save_state()
                self.play(
                    FadeOut(row_sweep),
                    Create(w3_hi),
                    Create(x_hi),
                    self.camera.frame.animate.scale(0.84).move_to([0.55, -0.58, 0]),
                    run_time=self.cue_time(0.32, lo=0.70, hi=1.30, leave=0.35),
                    rate_func=smooth,
                )
                self.play(
                    FadeIn(z_bg),
                    Write(z_l1),
                    Write(z_l2),
                    run_time=self.cue_time(0.54, lo=1.00, hi=1.90, leave=0.35),
                    rate_func=smooth,
                )
                self.play(
                    *r3_anims,
                    FadeIn(r3_l, scale=0.92),
                    ShowPassingFlash(SurroundingRectangle(VGroup(*out_grid.rects[3]), color=C_YELLOW, buff=0.04, stroke_width=3.2), time_width=0.6),
                    run_time=self.cue_time(0.92, lo=0.80, hi=1.60, leave=0.35),
                    rate_func=smooth,
                )

            # Cue 3d: Exact equivalence with version 1
            with self.microbeat("c2_b3d_equiv"):
                self.play(
                    FadeOut(zoom_card),
                    FadeOut(w3_hi),
                    FadeOut(x_hi),
                    run_time=self.cue_time(0.22, lo=0.28, hi=0.45, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    self.camera.frame.animate.restore(),
                    run_time=self.cue_time(0.28, lo=0.40, hi=0.65, leave=0.25),
                    rate_func=smooth,
                )

                check_bg = Rectangle(
                    width=5.80,
                    height=0.66,
                    fill_color="#07130C",
                    fill_opacity=0.95,
                    stroke_color=C_GREEN,
                    stroke_width=1.6,
                )
                check_bg.move_to([0.55, -2.35, 0])
                check_tex = MathTex(
                    r"\text{torch.allclose}(\text{xbow},\; \text{xbow2}) = \text{True}",
                    font_size=24,
                    color=C_GREEN,
                ).move_to(check_bg.get_center())
                check_card = VGroup(check_bg, check_tex)

                self.play(
                    FadeIn(check_card, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(out_grid, color=C_GREEN, buff=0.07, stroke_width=3.4), time_width=0.65),
                    run_time=self.cue_time(0.90, lo=0.90, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Batched Parallelism
        # -------------------------------------------------------------------
        with self.chapter(
            "Batched Parallelism",
            "PyTorch broadcasts (T, T) across the batch dimension B for a single fused matmul.",
            slug="ch4_batch",
        ):
            # Cue 4a: Broadcast (T, T) @ (B, T, C) -> (B, T, C)
            with self.microbeat("c2_b4a_broadcast"):
                hdr4 = MathTex(
                    r"(T, T)",
                    r"\;@\;",
                    r"(B, T, C)",
                    r"\;\longrightarrow\;",
                    r"(B, T, C)",
                    font_size=34,
                )
                hdr4[0].set_color(C_TEAL)
                hdr4[1].set_color(C_GOLD)
                hdr4[2].set_color(C_BLUE)
                hdr4[3].set_color(C_GREY)
                hdr4[4].set_color(C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))
                self.set_shape_badge(
                    r"B=4,\; T=8,\; C=2",
                    color=C_SILVER,
                    run_time=self.cue_time(0.14, lo=0.20, hi=0.32),
                )

                self.play(
                    FadeOut(wei_pack),
                    FadeOut(wei_title),
                    FadeOut(at_sym),
                    FadeOut(x_pack),
                    FadeOut(eq_sym),
                    FadeOut(out_pack),
                    FadeOut(check_card),
                    *[FadeOut(ol) for ol in out_lbls],
                    run_time=self.cue_time(0.24, lo=0.32, hi=0.48, leave=0.25),
                    rate_func=smooth,
                )

                # Single wei slab on left, 4 stacked batch slabs for x in middle
                wei_slab = AttentionGrid(n=4, cell_w=0.48, cell_h=0.48, gap=0.04)
                for r in range(4):
                    for c in range(4):
                        if c <= r:
                            wei_slab.rects[r][c].set_fill(lerp_hex("#0B141C", C_TEAL, 0.48), opacity=1.0).set_stroke(C_TEAL, width=1.1)
                        else:
                            wei_slab.rects[r][c].set_fill("#07090E", opacity=1.0).set_stroke(C_DIM, width=0.7)
                wei_slab.move_to([-4.25, 0.15, 0])
                wei_s_lbl = MathTex(r"\text{wei}\;(T, T)", font_size=23, color=C_TEAL).next_to(wei_slab, DOWN, buff=0.24)

                x_slabs = VGroup()
                bcast_lines = VGroup()
                for b in range(4):
                    sl = Rectangle(
                        width=1.65,
                        height=1.95,
                        fill_color=lerp_hex("#08111A", C_BLUE, 0.24 + 0.08 * b),
                        fill_opacity=0.92,
                        stroke_color=C_BLUE,
                        stroke_width=1.5,
                    )
                    sl.move_to([-0.25 + b * 0.28, 0.55 - b * 0.28, 0])
                    bt = MathTex(rf"b={b}", font_size=16, color=C_WHITE).move_to(sl.get_corner(UL) + RIGHT * 0.36 + DOWN * 0.14)
                    x_slabs.add(VGroup(sl, bt))
                    bcast_lines.add(
                        Arrow(
                            wei_slab.get_right() + RIGHT * 0.12,
                            sl.get_left() + LEFT * 0.06,
                            buff=0,
                            color=C_GOLD,
                            stroke_width=1.6,
                            tip_length=0.14,
                            stroke_opacity=0.75,
                        )
                    )
                x_s_lbl = MathTex(r"x\;(B, T, C)", font_size=23, color=C_BLUE).next_to(x_slabs, DOWN, buff=0.22)

                self.play(
                    FadeIn(wei_slab),
                    FadeIn(wei_s_lbl),
                    LaggedStart(*[FadeIn(s, shift=RIGHT * 0.12) for s in x_slabs], lag_ratio=0.12),
                    FadeIn(x_s_lbl),
                    LaggedStart(*[GrowArrow(a) for a in bcast_lines], lag_ratio=0.12),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 4b: Parallel fused matmul producing 4 output slabs
            with self.microbeat("c2_b4b_parallel"):
                out_slabs = VGroup()
                out_arrs = VGroup()
                x_right_x = x_slabs.get_right()[0] + 0.12
                for b in range(4):
                    sl = Rectangle(
                        width=1.65,
                        height=1.95,
                        fill_color=lerp_hex("#081510", C_GREEN, 0.26 + 0.08 * b),
                        fill_opacity=0.92,
                        stroke_color=C_GREEN,
                        stroke_width=1.5,
                    )
                    sl.move_to([3.55 + b * 0.28, 0.55 - b * 0.28, 0])
                    bt = MathTex(rf"b={b}", font_size=16, color=C_WHITE).move_to(sl.get_corner(UL) + RIGHT * 0.36 + DOWN * 0.14)
                    out_slabs.add(VGroup(sl, bt))
                out_left_x = out_slabs.get_left()[0] - 0.12
                for b in range(4):
                    ay = 0.65 - b * 0.34
                    out_arrs.add(
                        Arrow(
                            [x_right_x, ay, 0],
                            [out_left_x, ay, 0],
                            buff=0,
                            color=C_GREEN,
                            stroke_width=1.8,
                            tip_length=0.14,
                            stroke_opacity=0.82,
                        )
                    )
                out_s_lbl = MathTex(r"\text{xbow2}\;(B, T, C)", font_size=23, color=C_GREEN).next_to(out_slabs, DOWN, buff=0.22)

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in out_arrs], lag_ratio=0.06),
                    LaggedStart(*[FadeIn(s, shift=RIGHT * 0.14) for s in out_slabs], lag_ratio=0.06),
                    FadeIn(out_s_lbl),
                    ShowPassingFlash(SurroundingRectangle(wei_slab, color=C_YELLOW, buff=0.06, stroke_width=3.2), time_width=0.6),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 4c: Bridge to Version 3 (masked_fill + softmax)
            with self.microbeat("c2_b4c_teaser"):
                next_bg = Rectangle(
                    width=7.40,
                    height=0.72,
                    fill_color="#0A0E15",
                    fill_opacity=0.95,
                    stroke_color=C_GOLD,
                    stroke_width=1.5,
                )
                next_bg.move_to([0.0, -2.52, 0])
                next_eq = MathTex(
                    r"\text{Next: }\;\text{masked\_fill}(-\infty) \;\longrightarrow\; \text{softmax}(\text{dim}=-1)",
                    font_size=23,
                    color=C_GOLD,
                ).move_to(next_bg.get_center())
                next_card = VGroup(next_bg, next_eq)

                self.play(
                    FadeIn(next_card, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(out_slabs, color=C_GREEN, buff=0.08, stroke_width=3.0), time_width=0.65),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.60, leave=0.30),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 7:c3 — Version 3: masked_fill and softmax
# ===========================================================================
class Step7C3(BeatMovingCameraScene):
    step_id = "7:c3"
    step_title = "Version 3: masked_fill and softmax"

    NARRATION = [
        # Chapter 1: Raw Affinities
        {
            "id": "c3_b1a_zeros",
            "narration": "There is a third way to build this averaging matrix, and it is the one real transformers use.",
            "pause": 0.24,
        },
        {
            "id": "c3_b1b_affinity",
            "narration": "Think of this zero matrix as raw affinities telling each token how strongly it likes every other token.",
            "pause": 0.28,
        },
        {
            "id": "c3_b1c_tril_ref",
            "narration": "We also build our lower-triangular mask tril, marking the past with ones and the future with zeros.",
            "pause": 0.28,
        },
        # Chapter 2: Masking the Future
        {
            "id": "c3_b2a_where",
            "narration": "Every entry where tril equals zero lies in the future, where tokens cannot communicate.",
            "pause": 0.24,
        },
        {
            "id": "c3_b2b_masked_fill",
            "narration": "Calling masked fill stamps minus infinity into all of those upper-triangular entries of wei.",
            "pause": 0.28,
        },
        {
            "id": "c3_b2c_meaning",
            "narration": "In log-space, minus infinity means zero affinity, locking the future behind a hard causal wall.",
            "pause": 0.30,
        },
        # Chapter 3: Row-Wise Softmax
        {
            "id": "c3_b3a_formula",
            "narration": "Next we apply softmax across the last dimension, exponentiating each row and dividing by its total.",
            "pause": 0.25,
        },
        {
            "id": "c3_b3b_exp",
            "narration": "Exponentiating turns every past zero into e to the zero, which is one, while e to the minus infinity becomes zero.",
            "pause": 0.32,
        },
        {
            "id": "c3_b3c_norm",
            "narration": "Dividing each row by its sum turns those ones into exact fractions, recovering our averaging matrix.",
            "pause": 0.28,
        },
        {
            "id": "c3_b3d_xbow3",
            "narration": "Multiplying wei by x produces xbow three, identical to both earlier versions.",
            "pause": 0.30,
        },
        # Chapter 4: Gateway to Self-Attention
        {
            "id": "c3_b4a_why",
            "narration": "Why take a longer path through minus infinity and softmax just to get uniform averages?",
            "pause": 0.25,
        },
        {
            "id": "c3_b4b_data_dep",
            "narration": "Because wei does not have to start as zeros; its entries can be data-dependent affinities.",
            "pause": 0.30,
        },
        {
            "id": "c3_b4c_teaser",
            "narration": "In version four, queries and keys will fill this grid, letting every token choose what to pull from its past.",
            "pause": 0.42,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Raw Affinities
        # -------------------------------------------------------------------
        with self.chapter(
            "Raw Affinities",
            "Start with wei as zeros representing uniform raw affinities, paired with the tril mask.",
            slug="ch1_zeros",
        ):
            # Cue 1a: wei = torch.zeros((T, T))
            with self.microbeat("c3_b1a_zeros"):
                hdr1 = MathTex(r"\text{wei}", r"=", r"\text{torch.zeros}(T, T)", font_size=34)
                hdr1[0].set_color(C_TEAL)
                hdr1[1].set_color(C_GREY)
                hdr1[2].set_color(C_BLUE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))
                self.set_shape_badge(
                    r"\text{wei}: (T, T)",
                    color=C_SILVER,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.35),
                )

                wei_grid = AttentionGrid(n=4, cell_w=1.06, cell_h=0.64, gap=0.07)
                wei_grid.move_to([0.0, -0.05, 0])
                wei_lbls: list[list[MathTex]] = []
                fill_anims, fade_anims = [], []
                for r in range(4):
                    row_l = []
                    for c in range(4):
                        lb = wei_grid.make_cell_label(r, c, "0", color=C_WHITE, font_size=24)
                        row_l.append(lb)
                        fill_anims.append(
                            wei_grid.rects[r][c].animate.set_fill(lerp_hex("#0E1520", C_BLUE, 0.22), opacity=1.0).set_stroke(C_BLUE, width=1.1)
                        )
                        fade_anims.append(FadeIn(lb, scale=0.90))
                    wei_lbls.append(row_l)

                self.play(
                    FadeIn(wei_grid),
                    LaggedStart(*fill_anims, lag_ratio=0.04),
                    LaggedStart(*fade_anims, lag_ratio=0.04),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 1b: Interpret zeros as pairwise affinities
            with self.microbeat("c3_b1b_affinity"):
                r_tags = VGroup(
                    *[MathTex(rf"t_{r}", font_size=22, color=C_YELLOW).next_to(wei_grid.rects[r][0], LEFT, buff=0.26) for r in range(4)]
                )
                c_tags = VGroup(
                    *[MathTex(rf"t_{c}", font_size=22, color=C_TEAL).next_to(wei_grid.rects[0][c], UP, buff=0.22) for c in range(4)]
                )
                aff_note = Text("Raw affinity scores: how much row token likes column token", font=FONT_SANS, font_size=18, color=C_SILVER)
                aff_note.move_to([0.0, -2.35, 0])

                self.play(
                    FadeIn(r_tags, shift=RIGHT * 0.10),
                    FadeIn(c_tags, shift=DOWN * 0.10),
                    FadeIn(aff_note, shift=UP * 0.08),
                    LaggedStart(
                        *[
                            ShowPassingFlash(
                                SurroundingRectangle(wei_grid.rects[r][c], color=C_YELLOW, buff=0.02, stroke_width=2.8),
                                time_width=0.55,
                            )
                            for r, c in [(1, 0), (2, 1), (3, 0), (3, 2)]
                        ],
                        lag_ratio=0.18,
                    ),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 1c: Bring in tril reference matrix on the left
            with self.microbeat("c3_b1c_tril_ref"):
                all_wei_lbls = VGroup(*[wei_lbls[r][c] for r in range(4) for c in range(4)])
                wei_bundle = VGroup(wei_grid, all_wei_lbls, r_tags, c_tags)

                tril_grid = AttentionGrid(n=4, cell_w=0.84, cell_h=0.54, gap=0.06)
                tril_grid.move_to([-3.35, -0.05, 0])
                tril_lbls = VGroup()
                for r in range(4):
                    for c in range(4):
                        if c <= r:
                            tril_grid.rects[r][c].set_fill(lerp_hex("#0B141C", C_TEAL, 0.36), opacity=1.0).set_stroke(C_TEAL, width=1.2)
                            tril_lbls.add(tril_grid.make_cell_label(r, c, "1", color=C_TEAL, font_size=22))
                        else:
                            tril_grid.rects[r][c].set_fill("#14090A", opacity=1.0).set_stroke(C_RED, width=1.1)
                            tril_lbls.add(tril_grid.make_cell_label(r, c, "0", color=C_RED, font_size=22))
                tril_stair = _causal_stair(tril_grid, color=C_RED)
                tril_title = MathTex(r"\text{tril}", font_size=26, color=C_TEAL).next_to(tril_grid, UP, buff=0.22)
                tril_pack = VGroup(tril_grid, tril_lbls, tril_stair, tril_title)

                self.play(
                    FadeOut(aff_note),
                    wei_bundle.animate.scale(0.86).move_to([2.65, 0.08, 0]),
                    run_time=self.cue_time(0.42, lo=0.55, hi=1.00, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    FadeIn(tril_pack, shift=RIGHT * 0.16),
                    run_time=self.cue_time(0.88, lo=0.80, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Masking the Future
        # -------------------------------------------------------------------
        with self.chapter(
            "Masking the Future",
            "masked_fill replaces every future entry where tril == 0 with minus infinity.",
            slug="ch2_mask",
        ):
            # Cue 2a: Highlight upper triangle where tril == 0
            with self.microbeat("c3_b2a_where"):
                self.set_shape_badge(
                    r"\text{tril} == 0 \implies \text{future}",
                    color=C_RED,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.35),
                )
                tril_flashes = [
                    ShowPassingFlash(
                        SurroundingRectangle(tril_grid.rects[r][c], color=C_RED, buff=0.02, stroke_width=3.0),
                        time_width=0.60,
                    )
                    for r in range(4)
                    for c in range(r + 1, 4)
                ]
                wei_warn = [
                    wei_grid.rects[r][c].animate.set_stroke(C_RED, width=1.8).set_fill("#1B0B0C", opacity=1.0)
                    for r in range(4)
                    for c in range(r + 1, 4)
                ]
                map_arrow = Arrow([-1.15, 0.45, 0], [0.25, 0.45, 0], buff=0, color=C_RED, stroke_width=2.6, tip_length=0.18)
                map_lbl = MathTex(r"\text{tril} == 0", font_size=22, color=C_RED).next_to(map_arrow, UP, buff=0.10)

                self.play(
                    LaggedStart(*tril_flashes, lag_ratio=0.10),
                    GrowArrow(map_arrow),
                    FadeIn(map_lbl, shift=DOWN * 0.06),
                    *wei_warn,
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 2b: Stamp -inf into upper triangle of wei
            with self.microbeat("c3_b2b_masked_fill"):
                hdr2 = MathTex(
                    r"\text{wei}",
                    r"=",
                    r"\text{wei.masked\_fill}(\text{tril}{=}0,\;",
                    r"-\infty",
                    r")",
                    font_size=31,
                )
                hdr2[0].set_color(C_TEAL)
                hdr2[1].set_color(C_GREY)
                hdr2[2].set_color(C_SILVER)
                hdr2[3].set_color(C_RED)
                hdr2[4].set_color(C_SILVER)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))

                self.play(
                    FadeOut(tril_pack),
                    FadeOut(map_arrow),
                    FadeOut(map_lbl),
                    wei_bundle.animate.scale(1.0 / 0.86).move_to([0.0, 0.12, 0]),
                    run_time=self.cue_time(0.36, lo=0.50, hi=0.90, leave=0.25),
                    rate_func=smooth,
                )

                wei_stair = _causal_stair(wei_grid, color=C_RED)
                inf_anims = []
                for r in range(4):
                    for c in range(r + 1, 4):
                        old_l = wei_lbls[r][c]
                        new_inf = wei_grid.make_cell_label(r, c, r"-\infty", color=C_RED, font_size=23)
                        wei_lbls[r][c] = new_inf
                        inf_anims.extend([
                            wei_grid.rects[r][c].animate.set_fill("#1B090A", opacity=1.0).set_stroke(C_RED, width=1.4),
                            FadeOut(old_l),
                            FadeIn(new_inf, scale=0.90),
                        ])

                self.play(
                    Create(wei_stair),
                    LaggedStart(*inf_anims, lag_ratio=0.05),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 2c: Impenetrable causal wall in log-space
            with self.microbeat("c3_b2c_meaning"):
                wall_note = Text("Log-space mask: future tokens have zero chance of contributing", font=FONT_SANS, font_size=18, color=C_RED)
                wall_note.move_to([0.0, -2.35, 0])
                lower_glow = [
                    wei_grid.rects[r][c].animate.set_fill(lerp_hex("#0B141C", C_TEAL, 0.30), opacity=1.0).set_stroke(C_TEAL, width=1.3)
                    for r in range(4)
                    for c in range(r + 1)
                ]

                self.play(
                    FadeIn(wall_note, shift=UP * 0.08),
                    *lower_glow,
                    ShowPassingFlash(wei_stair.copy().set_color(C_YELLOW).set_stroke(width=4.0), time_width=0.65),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Row-Wise Softmax
        # -------------------------------------------------------------------
        with self.chapter(
            "Row-Wise Softmax",
            "Softmax exponentiates 0 to 1 and minus infinity to 0, then normalizes every row to sum to 1.",
            slug="ch3_softmax",
        ):
            # Cue 3a: Softmax formula
            with self.microbeat("c3_b3a_formula"):
                hdr3 = MathTex(
                    r"\text{wei}",
                    r"=",
                    r"\text{softmax}(\text{wei},\;\text{dim}=-1)",
                    r"=",
                    r"\frac{e^{w_j}}{\sum_k e^{w_k}}",
                    font_size=30,
                )
                hdr3[0].set_color(C_TEAL)
                hdr3[1].set_color(C_GREY)
                hdr3[2].set_color(C_GOLD)
                hdr3[3].set_color(C_GREY)
                hdr3[4].set_color(C_WHITE)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))
                self.set_shape_badge(
                    r"\text{dim}=-1\text{ (across each row)}",
                    color=C_GOLD,
                    run_time=self.cue_time(0.14, lo=0.22, hi=0.35),
                )

                row_arrows = VGroup(
                    *[
                        Arrow(
                            wei_grid.rects[r][0].get_left() + LEFT * 0.08,
                            wei_grid.rects[r][3].get_right() + RIGHT * 0.08,
                            buff=0,
                            color=C_GOLD,
                            stroke_width=2.0,
                            stroke_opacity=0.65,
                            tip_length=0.14,
                        ).shift(DOWN * 0.28)
                        for r in range(4)
                    ]
                )
                self.play(
                    FadeOut(wall_note),
                    LaggedStart(*[GrowArrow(a) for a in row_arrows], lag_ratio=0.14),
                    run_time=self.cue_time(0.90, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 3b: Exponentiate e^0 = 1 and e^{-inf} = 0 with camera zoom
            with self.microbeat("c3_b3b_exp"):
                self.clear_shape_badge(run_time=self.cue_time(0.10, lo=0.16, hi=0.24, leave=0.35))

                exp_bg = Rectangle(
                    width=6.80,
                    height=0.86,
                    fill_color="#070B11",
                    fill_opacity=0.96,
                    stroke_color=C_GOLD,
                    stroke_width=1.5,
                )
                exp_bg.move_to([0.0, -2.32, 0])
                exp_eq = MathTex(
                    r"e^{0} = 1",
                    r"\qquad\text{and}\qquad",
                    r"e^{-\infty} = 0",
                    font_size=26,
                )
                exp_eq[0].set_color(C_TEAL)
                exp_eq[1].set_color(C_GREY)
                exp_eq[2].set_color(C_RED)
                exp_eq.move_to(exp_bg.get_center())
                exp_bg.set_z_index(10)
                exp_eq.set_z_index(15)
                exp_card = VGroup(exp_bg, exp_eq)

                exp_anims = []
                for r in range(4):
                    for c in range(4):
                        old_l = wei_lbls[r][c]
                        if c <= r:
                            new_l = wei_grid.make_cell_label(r, c, "1", color=C_WHITE, font_size=24)
                            wei_lbls[r][c] = new_l
                            exp_anims.extend([
                                wei_grid.rects[r][c].animate.set_fill(lerp_hex("#0B141C", C_TEAL, 0.44), opacity=1.0).set_stroke(C_TEAL, width=1.4),
                                FadeOut(old_l),
                                FadeIn(new_l),
                            ])
                        else:
                            new_l = wei_grid.make_cell_label(r, c, "0", color=C_GREY, font_size=22)
                            wei_lbls[r][c] = new_l
                            exp_anims.extend([
                                wei_grid.rects[r][c].animate.set_fill("#070A0F", opacity=1.0).set_stroke(C_DIM, width=0.9),
                                FadeOut(old_l),
                                FadeIn(new_l),
                            ])

                self.camera.frame.save_state()
                self.play(
                    FadeOut(row_arrows),
                    self.camera.frame.animate.scale(0.78).move_to([0.0, -0.60, 0]),
                    FadeIn(exp_bg),
                    Write(exp_eq),
                    run_time=self.cue_time(0.40, lo=0.75, hi=1.40, leave=0.30),
                    rate_func=smooth,
                )
                self.play(
                    *exp_anims,
                    run_time=self.cue_time(0.92, lo=1.00, hi=2.20, leave=0.30),
                    rate_func=smooth,
                )

            # Cue 3c: Normalize rows -> 1, 1/2, 1/3, 1/4
            with self.microbeat("c3_b3c_norm"):
                frac_tex = ["1", r"\tfrac{1}{2}", r"\tfrac{1}{3}", r"\tfrac{1}{4}"]
                norm_anims = []
                for r in range(4):
                    for c in range(r + 1):
                        old_l = wei_lbls[r][c]
                        new_l = wei_grid.make_cell_label(r, c, frac_tex[r], color=C_WHITE, font_size=23 if r == 0 else 25)
                        wei_lbls[r][c] = new_l
                        w_val = 1.0 / (r + 1)
                        fc = lerp_hex("#0E1A22", C_TEAL, 0.25 + 0.55 * w_val)
                        norm_anims.extend([
                            wei_grid.rects[r][c].animate.set_fill(fc, opacity=1.0).set_stroke(C_TEAL, width=1.4),
                            FadeOut(old_l),
                            FadeIn(new_l),
                        ])
                row_sums_ok = VGroup(
                    *[MathTex(r"\Sigma = 1", font_size=20, color=C_GREEN).next_to(wei_grid.rects[r][3], RIGHT, buff=0.26) for r in range(4)]
                )

                self.play(
                    *norm_anims,
                    LaggedStart(*[FadeIn(rs, shift=RIGHT * 0.08) for rs in row_sums_ok], lag_ratio=0.12),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.60, leave=0.30),
                    rate_func=smooth,
                )

            # Cue 3d: xbow3 = wei @ x matches versions 1 and 2
            with self.microbeat("c3_b3d_xbow3"):
                self.play(
                    FadeOut(exp_card),
                    FadeOut(row_sums_ok),
                    FadeOut(r_tags),
                    FadeOut(c_tags),
                    self.camera.frame.animate.restore(),
                    run_time=self.cue_time(0.32, lo=0.45, hi=0.80, leave=0.25),
                    rate_func=smooth,
                )

                all_wei_lbls_now = VGroup(*[wei_lbls[r][c] for r in range(4) for c in range(4)])
                wei_mat_grp = VGroup(wei_grid, all_wei_lbls_now, wei_stair)

                x_grid, _, x_extra = _make_2col_matrix(
                    _X_VALS,
                    color=C_BLUE,
                    cell_w=0.92,
                    cell_h=0.54,
                    gap=0.06,
                    title_tex=r"x",
                    filled=True,
                )
                x_pack = VGroup(x_grid, x_extra).move_to([1.05, 0.05, 0])

                out_grid, _, out_extra = _make_2col_matrix(
                    _XBOW_VALS,
                    color=C_GREEN,
                    cell_w=0.92,
                    cell_h=0.54,
                    gap=0.06,
                    title_tex=r"\text{xbow3}",
                    filled=True,
                )
                out_pack = VGroup(out_grid, out_extra).move_to([4.45, 0.05, 0])

                at_s = MathTex(r"@", font_size=34, color=C_GOLD).move_to([-0.52, -0.05, 0])
                eq_s = MathTex(r"=", font_size=34, color=C_GREY).move_to([2.75, -0.05, 0])
                match_tag = MathTex(
                    r"\text{xbow3} = \text{xbow2} = \text{xbow}",
                    font_size=26,
                    color=C_GREEN,
                ).move_to([0.55, -2.35, 0])

                self.play(
                    wei_mat_grp.animate.scale(0.84).move_to([-3.25, -0.05, 0]),
                    FadeIn(at_s),
                    FadeIn(x_pack, shift=LEFT * 0.14),
                    FadeIn(eq_s),
                    FadeIn(out_pack, shift=LEFT * 0.14),
                    FadeIn(match_tag, shift=UP * 0.08),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Gateway to Self-Attention
        # -------------------------------------------------------------------
        with self.chapter(
            "Gateway to Self-Attention",
            "Starting from affinities lets queries and keys replace uniform zeros with learned weights.",
            slug="ch4_gateway",
        ):
            # Cue 4a: Why take the longer path?
            with self.microbeat("c3_b4a_why"):
                hdr4 = MathTex(
                    r"\text{raw affinities } \text{wei}",
                    r"\;\xrightarrow{\text{mask + softmax}}\;",
                    r"\text{causal weights}",
                    font_size=31,
                )
                hdr4[0].set_color(C_YELLOW)
                hdr4[1].set_color(C_GOLD)
                hdr4[2].set_color(C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))

                self.play(
                    FadeOut(wei_mat_grp),
                    FadeOut(at_s),
                    FadeOut(x_pack),
                    FadeOut(eq_s),
                    FadeOut(out_pack),
                    FadeOut(match_tag),
                    run_time=self.cue_time(0.24, lo=0.32, hi=0.48, leave=0.25),
                    rate_func=smooth,
                )

                # Two side-by-side grids: raw affinities (left) -> softmax weights (right)
                left_grid = AttentionGrid(n=4, cell_w=0.92, cell_h=0.58, gap=0.06)
                left_grid.move_to([-3.25, -0.05, 0])
                left_title = MathTex(r"\text{raw }\text{wei}", font_size=25, color=C_BLUE).next_to(left_grid, UP, buff=0.20)
                left_lbls: list[list[MathTex]] = []
                for r in range(4):
                    rl = []
                    for c in range(4):
                        if c <= r:
                            left_grid.rects[r][c].set_fill(lerp_hex("#0E1520", C_BLUE, 0.24), opacity=1.0).set_stroke(C_BLUE, width=1.1)
                            lb = left_grid.make_cell_label(r, c, "0", color=C_WHITE, font_size=22)
                        else:
                            left_grid.rects[r][c].set_fill("#1B090A", opacity=1.0).set_stroke(C_RED, width=1.1)
                            lb = left_grid.make_cell_label(r, c, r"-\infty", color=C_RED, font_size=21)
                        rl.append(lb)
                    left_lbls.append(rl)
                left_stair = _causal_stair(left_grid, color=C_RED)

                right_grid = AttentionGrid(n=4, cell_w=0.92, cell_h=0.58, gap=0.06)
                right_grid.move_to([3.25, -0.05, 0])
                right_title = MathTex(r"\text{softmax}(\text{wei})", font_size=25, color=C_TEAL).next_to(right_grid, UP, buff=0.20)
                frac_tex = ["1", r"\tfrac{1}{2}", r"\tfrac{1}{3}", r"\tfrac{1}{4}"]
                right_lbls: list[list[MathTex]] = []
                for r in range(4):
                    rl = []
                    for c in range(4):
                        if c <= r:
                            w_val = 1.0 / (r + 1)
                            right_grid.rects[r][c].set_fill(lerp_hex("#0E1A22", C_TEAL, 0.25 + 0.55 * w_val), opacity=1.0).set_stroke(C_TEAL, width=1.2)
                            lb = right_grid.make_cell_label(r, c, frac_tex[r], color=C_WHITE, font_size=22)
                        else:
                            right_grid.rects[r][c].set_fill("#070A0F", opacity=1.0).set_stroke(C_DIM, width=0.8)
                            lb = right_grid.make_cell_label(r, c, "0", color=C_GREY, font_size=20)
                        rl.append(lb)
                    right_lbls.append(rl)
                right_stair = _causal_stair(right_grid, color=C_RED)

                mid_arrow = Arrow([-0.92, -0.05, 0], [0.92, -0.05, 0], buff=0, color=C_GOLD, stroke_width=2.8, tip_length=0.20)
                mid_lbl = MathTex(r"\text{softmax}", font_size=23, color=C_GOLD).next_to(mid_arrow, UP, buff=0.10)

                self.play(
                    FadeIn(left_grid),
                    FadeIn(left_title),
                    FadeIn(left_stair),
                    *[FadeIn(left_lbls[r][c]) for r in range(4) for c in range(4)],
                    GrowArrow(mid_arrow),
                    FadeIn(mid_lbl),
                    FadeIn(right_grid),
                    FadeIn(right_title),
                    FadeIn(right_stair),
                    *[FadeIn(right_lbls[r][c]) for r in range(4) for c in range(4)],
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 4b: Replace zeros with data-dependent affinities
            raw_demo = np.array(
                [
                    [0.40, 0.00, 0.00, 0.00],
                    [-0.30, 1.10, 0.00, 0.00],
                    [1.20, -0.40, 0.50, 0.00],
                    [1.50, 0.80, -0.60, 0.20],
                ],
                dtype=float,
            )
            with self.microbeat("c3_b4b_data_dep"):
                aff_anims = []
                for r in range(4):
                    for c in range(r + 1):
                        val = float(raw_demo[r, c])
                        old_l = left_lbls[r][c]
                        new_l = left_grid.make_cell_label(r, c, f"{val:+.1f}", color=C_YELLOW if val > 0.7 else C_WHITE, font_size=22)
                        left_lbls[r][c] = new_l
                        fc = heatmap_color(val, vmin=-0.8, vmax=1.6, low="#131B29", high="#2E6B8A")
                        aff_anims.extend([
                            left_grid.rects[r][c].animate.set_fill(fc, opacity=1.0).set_stroke(C_YELLOW if val > 0.7 else C_BLUE, width=1.4),
                            FadeOut(old_l),
                            FadeIn(new_l),
                        ])
                new_left_title = MathTex(r"\text{data-dependent }\text{wei}", font_size=24, color=C_YELLOW).next_to(left_grid, UP, buff=0.20)

                self.play(
                    FadeOut(left_title),
                    FadeIn(new_left_title),
                    LaggedStart(*aff_anims, lag_ratio=0.04),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 4c: Softmax produces non-uniform causal weights -> handoff to Q and K (Step7C4)
            with self.microbeat("c3_b4c_teaser"):
                sm_anims = []
                for r in range(4):
                    valid = raw_demo[r, : r + 1]
                    ex = np.exp(valid - np.max(valid))
                    row_p = ex / ex.sum()
                    disp = largest_remainder_round(row_p.tolist(), decimals=2, target_sum=1.0)
                    for c in range(r + 1):
                        p = disp[c]
                        old_l = right_lbls[r][c]
                        new_l = right_grid.make_cell_label(r, c, f"{p:.2f}", color=C_YELLOW if p >= 0.45 else C_WHITE, font_size=22)
                        right_lbls[r][c] = new_l
                        fc = lerp_hex("#0E1520", C_TEAL if p < 0.45 else C_GOLD, 0.22 + 0.68 * p)
                        sm_anims.extend([
                            right_grid.rects[r][c].animate.set_fill(fc, opacity=1.0).set_stroke(C_YELLOW if p >= 0.45 else C_TEAL, width=1.5),
                            FadeOut(old_l),
                            FadeIn(new_l),
                        ])

                qk_bg = Rectangle(
                    width=7.10,
                    height=0.72,
                    fill_color="#090D14",
                    fill_opacity=0.95,
                    stroke_color=C_YELLOW,
                    stroke_width=1.5,
                )
                qk_bg.move_to([0.0, -2.45, 0])
                qk_eq = MathTex(
                    r"\text{Version 4: }\;\text{wei}_{ij} = ",
                    r"q_i",
                    r"\cdot",
                    r"k_j",
                    r"\quad(\text{Queries \& Keys})",
                    font_size=24,
                )
                qk_eq[0].set_color(C_SILVER)
                qk_eq[1].set_color(C_YELLOW)
                qk_eq[2].set_color(C_SILVER)
                qk_eq[3].set_color(C_TEAL)
                qk_eq[4].set_color(C_GOLD)
                qk_eq.move_to(qk_bg.get_center())
                qk_card = VGroup(qk_bg, qk_eq)

                self.play(
                    LaggedStart(*sm_anims, lag_ratio=0.04),
                    FadeIn(qk_card, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(right_grid, color=C_YELLOW, buff=0.07, stroke_width=3.2), time_width=0.65),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.30),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
