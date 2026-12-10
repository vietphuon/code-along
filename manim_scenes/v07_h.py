"""Video 7 (Let's build GPT) — Part H: LayerNorm1d & Pre-Norm Block (3b1b Manim CE 0.22.1).

Scenes:
  - Step7H1 (7:h1): BeatMovingCameraScene — 14 one-sentence cues in 4 chapters contrasting
    BatchNorm1d (dim=0 vertical column slice) vs LayerNorm1d (dim=1 horizontal row slice),
    computing exact row means & variances on a 4x4 batch, normalizing every row to mean 0.00
    and variance 1.00, and applying learnable gamma & beta.
  - Step7H2 (7:h2): BeatMovingCameraScene — 14 one-sentence cues in 4 chapters contrasting
    2017 Post-Norm (LN on the residual highway) vs modern GPT Pre-Norm (ln1 before self.sa,
    ln2 before self.ffwd), animating the unimpeded backward gradient identity highway across
    deep blocks and wiring Karpathy's exact 4-line Block implementation.
"""
from __future__ import annotations

import numpy as np
from manim import (
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UP,
    Arrow,
    Circle,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    GrowArrow,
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
    C_DIM,
    C_GOLD,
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
    FONT_MONO,
    FONT_SANS,
    heatmap_color,
    lerp_hex,
    make_brackets,
    make_gate_box,
    make_numeric_vector,
)


def _make_code_panel(
    lines: list[tuple[str, str]],
    accent_color: str = C_TEAL,
    font_size: int = 21,
    min_width: float = 0.0,
) -> VGroup:
    """Minimal 3b1b code block: sharp left accent bar + dark matte backdrop + monospace lines."""
    text_group = VGroup()
    for code_str, col in lines:
        t = Text(code_str, font=FONT_MONO, font_size=font_size, color=col)
        text_group.add(t)
    text_group.arrange(DOWN, aligned_edge=LEFT, buff=0.14)

    pad_x = 0.28
    pad_y = 0.20
    w = max(min_width, text_group.width + 2 * pad_x + 0.10)
    bg = Rectangle(
        width=w,
        height=text_group.height + 2 * pad_y,
        fill_color="#0A0F16",
        fill_opacity=0.95,
        stroke_color=C_DIM,
        stroke_width=1.0,
    )
    text_group.move_to(bg.get_center())
    text_group.align_to(bg, LEFT)
    text_group.shift(RIGHT * (pad_x + 0.06))

    bar = Rectangle(
        width=0.07,
        height=bg.height,
        fill_color=accent_color,
        fill_opacity=1.0,
        stroke_width=0,
    )
    bar.align_to(bg, LEFT)
    bar.align_to(bg, UP)
    grp = VGroup(bg, bar, text_group)
    grp.bg = bg
    grp.bar = bar
    grp.lines = text_group
    return grp


def _make_plus_node(radius: float = 0.24, color: str = C_GREEN) -> VGroup:
    circ = Circle(
        radius=radius,
        fill_color=lerp_hex("#000000", color, 0.18),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=2.0,
    )
    plus = MathTex("+", font_size=28, color=C_WHITE).move_to(circ.get_center())
    g = VGroup(circ, plus)
    g.circ = circ
    g.plus = plus
    return g


def _flash_outline(mob, color: str, buff: float = 0.06, stroke_width: float = 3.2):
    """Non-destructive outline flash that never overwrites a box's fill color."""
    outline = SurroundingRectangle(mob, color=color, buff=buff, stroke_width=stroke_width)
    return ShowPassingFlash(outline, time_width=0.65)


# ===========================================================================
# 7:h1 — LayerNorm1d: normalize each row, not each column
# ===========================================================================
class Step7H1(BeatMovingCameraScene):
    step_id = "7:h1"
    step_title = "LayerNorm1d: normalize each row, not each column"

    NARRATION = [
        # Chapter 1: BatchNorm vs LayerNorm
        {
            "id": "h1_1_batch_grid",
            "narration": "Here is a batch of four token vectors, each with four features stacked as rows.",
            "pause": 0.25,
        },
        {
            "id": "h1_2_bn_col",
            "narration": "BatchNorm1d slices vertically down each column, coupling examples across dimension zero.",
            "pause": 0.25,
        },
        {
            "id": "h1_3_ln_flip",
            "narration": "LayerNorm1d flips dimension zero to dimension one, slicing horizontally across each row.",
            "pause": 0.30,
        },
        {
            "id": "h1_4_no_buffers",
            "narration": "Every token normalizes its own features alone, so there are no running buffers and train matches eval.",
            "pause": 0.35,
        },
        # Chapter 2: Row Mean & Variance
        {
            "id": "h1_5_zoom_row",
            "narration": "Let us zoom in on the first token row to compute its mean and variance.",
            "pause": 0.25,
        },
        {
            "id": "h1_6_row_mean",
            "narration": "Averaging its four values gives a mean of four point zero zero, kept as a column with keepdim True.",
            "pause": 0.25,
        },
        {
            "id": "h1_7_row_var",
            "narration": "The average squared distance from that mean gives a row variance of two point five zero.",
            "pause": 0.25,
        },
        {
            "id": "h1_8_all_rows",
            "narration": "Computing every row in parallel gives one mean and variance per token, ready to broadcast.",
            "pause": 0.35,
        },
        # Chapter 3: Zero Mean, Unit Variance
        {
            "id": "h1_9_formula",
            "narration": "Next, subtract each row's mean and divide by the square root of its variance plus epsilon.",
            "pause": 0.25,
        },
        {
            "id": "h1_10_shift_scale",
            "narration": "Every row shifts to zero center and rescales to unit spread, no matter its starting range.",
            "pause": 0.30,
        },
        {
            "id": "h1_11_numberline",
            "narration": "All four token rows now share the same clean standard scale, with mean zero and variance one.",
            "pause": 0.35,
        },
        # Chapter 4: Learnable Gamma & Beta
        {
            "id": "h1_12_too_strict",
            "narration": "Locking every feature to zero mean and unit variance can be too rigid for deep layers.",
            "pause": 0.25,
        },
        {
            "id": "h1_13_apply_gb",
            "narration": "So LayerNorm multiplies each channel by a learnable scale gamma and adds an offset beta.",
            "pause": 0.30,
        },
        {
            "id": "h1_14_wrap",
            "narration": "We get rock solid training stability and full expressive freedom, in just a few lines of LayerNorm1d.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # Exact 4x4 batch with distinct row means and spreads
        x_vals = np.array(
            [
                [6.00, 2.00, 5.00, 3.00],
                [-1.00, -5.00, 1.00, -3.00],
                [1.20, 0.40, 1.60, 0.80],
                [4.00, -2.00, 6.00, 0.00],
            ],
            dtype=float,
        )
        eps = 1e-5
        row_means = x_vals.mean(axis=1, keepdims=True)  # [[4.0], [-2.0], [1.0], [2.0]]
        row_vars = x_vals.var(axis=1, ddof=0, keepdims=True)  # [[2.5], [5.0], [0.2], [10.0]]
        xhat_vals = (x_vals - row_means) / np.sqrt(row_vars + eps)

        gamma_vals = np.array([1.50, 0.50, 1.20, 0.80], dtype=float)
        beta_vals = np.array([0.30, -0.40, 0.20, 0.10], dtype=float)
        y_vals = gamma_vals * xhat_vals + beta_vals

        # -------------------------------------------------------------------
        # CHAPTER 1: BatchNorm vs LayerNorm
        # -------------------------------------------------------------------
        with self.chapter(
            "BatchNorm vs LayerNorm",
            "BatchNorm slices vertically across examples; LayerNorm flips dim=0 to dim=1 to slice horizontally across one token's features.",
            slug="ch1_bn_vs_ln",
        ):
            with self.microbeat("h1_1_batch_grid"):
                hdr1 = MathTex(r"x", r"\in", r"\mathbb{R}^{B \times C}", font_size=36)
                hdr1[0].set_color(C_BLUE)
                hdr1[1].set_color(C_GREY)
                hdr1[2].set_color(C_WHITE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))
                self.set_shape_badge(
                    r"(B, C) = (4, 4)",
                    color=C_SILVER,
                    run_time=self.cue_time(0.18, lo=0.25, hi=0.40),
                )

                grid = AttentionGrid(4, cell_w=1.06, cell_h=0.58, gap=0.05, stroke_color=C_DIM)
                grid.move_to([-2.85, 0.18, 0.0])

                row_labels = VGroup()
                for r in range(4):
                    rl = MathTex(rf"t_{r}", font_size=23, color=C_BLUE)
                    rl.next_to(grid.rects[r][0], LEFT, buff=0.26)
                    row_labels.add(rl)

                col_labels = VGroup()
                for c in range(4):
                    cl = MathTex(rf"c_{c}", font_size=22, color=C_SILVER)
                    cl.next_to(grid.rects[0][c], UP, buff=0.18)
                    col_labels.add(cl)

                row_axis_lbl = Text("examples (B)", font=FONT_SANS, font_size=15, color=C_BLUE)
                row_axis_lbl.rotate(np.pi / 2)
                row_axis_lbl.next_to(row_labels, LEFT, buff=0.22)

                col_axis_lbl = Text("features (C)", font=FONT_SANS, font_size=15, color=C_SILVER)
                col_axis_lbl.next_to(col_labels, UP, buff=0.12)

                cell_nums: list[list[MathTex]] = []
                cell_num_group = VGroup()
                for r in range(4):
                    row_list: list[MathTex] = []
                    for c in range(4):
                        v = x_vals[r, c]
                        grid.rects[r][c].set_fill(
                            heatmap_color(v, vmin=-5.5, vmax=6.5, low="#151D2B", high=C_BLUE_D),
                            opacity=1.0,
                        )
                        num = grid.make_cell_label(r, c, f"{v:+.2f}", color=C_WHITE, font_size=21)
                        row_list.append(num)
                        cell_num_group.add(num)
                    cell_nums.append(row_list)

                self.play(
                    FadeIn(grid),
                    FadeIn(row_labels),
                    FadeIn(col_labels),
                    FadeIn(row_axis_lbl),
                    FadeIn(col_axis_lbl),
                    LaggedStart(*[FadeIn(n, scale=0.92) for n in cell_num_group], lag_ratio=0.04),
                    run_time=self.cue_time(0.92, lo=1.40, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h1_2_bn_col"):
                hdr_bn = MathTex(r"\text{BatchNorm1d:}\quad", r"\text{dim} = 0", r"\;(\text{columns})", font_size=34)
                hdr_bn[0].set_color(C_WHITE)
                hdr_bn[1].set_color(C_RED)
                hdr_bn[2].set_color(C_SILVER)
                self.set_header(hdr_bn, y=3.36, run_time=self.cue_time(0.22, lo=0.35, hi=0.55))

                col0_cells = VGroup(*[grid.rects[r][0] for r in range(4)])
                bn_frame = SurroundingRectangle(col0_cells, color=C_RED, buff=0.05, stroke_width=2.6)

                bn_panel = _make_code_panel(
                    [
                        ("xmean = x.mean(0, keepdim=True)", C_RED),
                        ("xvar  = x.var(0, keepdim=True)", C_RED),
                    ],
                    accent_color=C_RED,
                    font_size=18,
                )
                bn_panel.move_to([3.25, 0.72, 0.0])

                bn_note = VGroup(
                    Text("Couples batch examples", font=FONT_SANS, font_size=18, color=C_RED),
                    Text("Needs running mean & var", font=FONT_SANS, font_size=17, color=C_SILVER),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
                bn_note.next_to(bn_panel, DOWN, buff=0.32, aligned_edge=LEFT)

                self.play(
                    Create(bn_frame),
                    FadeIn(bn_panel, shift=LEFT * 0.15),
                    FadeIn(bn_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.45, lo=0.80, hi=1.50, leave=0.30),
                    rate_func=smooth,
                )
                for c in (1, 2, 3):
                    col_target = VGroup(*[grid.rects[r][c] for r in range(4)])
                    self.play(
                        bn_frame.animate.move_to(col_target.get_center()),
                        run_time=self.cue_time(0.28, lo=0.30, hi=0.52, leave=0.25),
                        rate_func=smooth,
                    )

            with self.microbeat("h1_3_ln_flip"):
                hdr_ln = MathTex(r"\text{LayerNorm1d:}\quad", r"\text{dim} = 1", r"\;(\text{rows})", font_size=34)
                hdr_ln[0].set_color(C_WHITE)
                hdr_ln[1].set_color(C_TEAL)
                hdr_ln[2].set_color(C_SILVER)
                self.set_header(hdr_ln, y=3.36, run_time=self.cue_time(0.20, lo=0.32, hi=0.50))

                ln_panel = _make_code_panel(
                    [
                        ("xmean = x.mean(1, keepdim=True)", C_TEAL),
                        ("xvar  = x.var(1, keepdim=True)", C_TEAL),
                    ],
                    accent_color=C_TEAL,
                    font_size=18,
                )
                ln_panel.move_to(bn_panel.get_center())

                flip_tag = MathTex(r"0 \;\longrightarrow\; 1", font_size=30, color=C_YELLOW)
                flip_tag.next_to(ln_panel, UP, buff=0.26)

                row0_cells = VGroup(*[grid.rects[0][c] for c in range(4)])
                ln_frame = SurroundingRectangle(row0_cells, color=C_TEAL, buff=0.05, stroke_width=2.6)

                self.play(
                    FadeOut(bn_frame),
                    FadeOut(bn_panel),
                    FadeOut(bn_note),
                    Create(ln_frame),
                    FadeIn(ln_panel, shift=LEFT * 0.12),
                    FadeIn(flip_tag, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.45, lo=0.80, hi=1.50, leave=0.30),
                    rate_func=smooth,
                )
                for r in (1, 2, 3):
                    row_target = VGroup(*[grid.rects[r][c] for c in range(4)])
                    self.play(
                        ln_frame.animate.move_to(row_target.get_center()),
                        run_time=self.cue_time(0.28, lo=0.28, hi=0.52, leave=0.25),
                        rate_func=smooth,
                    )

            with self.microbeat("h1_4_no_buffers"):
                row_frames = VGroup(
                    *[
                        SurroundingRectangle(
                            VGroup(*[grid.rects[r][c] for c in range(4)]),
                            color=C_TEAL,
                            buff=0.04,
                            stroke_width=1.8,
                        )
                        for r in range(4)
                    ]
                )
                ln_props = VGroup(
                    MathTex(r"\text{Independent per token}", font_size=24, color=C_TEAL),
                    MathTex(r"\text{Running buffers} = 0", font_size=24, color=C_GREEN),
                    MathTex(r"\text{train} \equiv \text{eval}", font_size=25, color=C_YELLOW),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
                ln_props.next_to(ln_panel, DOWN, buff=0.34, aligned_edge=LEFT)

                self.play(
                    FadeOut(ln_frame),
                    LaggedStart(*[Create(rf) for rf in row_frames], lag_ratio=0.14),
                    LaggedStart(*[FadeIn(p, shift=RIGHT * 0.12) for p in ln_props], lag_ratio=0.18),
                    run_time=self.cue_time(0.92, lo=1.40, hi=3.10, leave=0.30),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Row Mean & Variance
        # -------------------------------------------------------------------
        with self.chapter(
            "Row Mean & Variance",
            "Compute each token's mean and variance along dim=1 with keepdim=True so subtraction broadcasts cleanly.",
            slug="ch2_row_stats",
        ):
            with self.microbeat("h1_5_zoom_row"):
                hdr2 = MathTex(
                    r"\text{xmean} = x.\text{mean}(1, \text{keepdim}=\text{True}),\quad"
                    r"\text{xvar} = x.\text{var}(1, \text{keepdim}=\text{True})",
                    font_size=26,
                    color=C_SILVER,
                )
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.32, hi=0.50))
                self.set_shape_badge(
                    r"\text{row } t_0: (1, 4)",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.18, lo=0.22, hi=0.35),
                )

                dim_anims = []
                for r in range(1, 4):
                    dim_anims.append(row_labels[r].animate.set_opacity(0.28))
                    for c in range(4):
                        dim_anims.append(grid.rects[r][c].animate.set_opacity(0.26))
                        dim_anims.append(cell_nums[r][c].animate.set_opacity(0.28))

                r0_hi = SurroundingRectangle(
                    VGroup(*[grid.rects[0][c] for c in range(4)]),
                    color=C_YELLOW,
                    buff=0.05,
                    stroke_width=2.6,
                )

                self.play(
                    FadeOut(row_frames),
                    FadeOut(ln_panel),
                    FadeOut(flip_tag),
                    FadeOut(ln_props),
                    *dim_anims,
                    Create(r0_hi),
                    self.camera.frame.animate.scale(0.88).move_to([-0.25, 0.38, 0.0]),
                    run_time=self.cue_time(0.90, lo=1.30, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h1_6_row_mean"):
                mean_x = 1.25
                mean_rects = VGroup()
                mean_txts: list[MathTex] = []
                for r in range(4):
                    rect = Rectangle(
                        width=1.06,
                        height=0.58,
                        fill_color=lerp_hex("#04070B", C_YELLOW, 0.16 if r == 0 else 0.05),
                        fill_opacity=0.95,
                        stroke_color=C_GOLD if r == 0 else C_DIM,
                        stroke_width=1.6 if r == 0 else 1.0,
                    )
                    rect.move_to([mean_x, grid.rects[r][0].get_center()[1], 0.0])
                    mean_rects.add(rect)
                    mt = MathTex(f"{row_means[r, 0]:+.2f}", font_size=21, color=C_WHITE)
                    mt.move_to(rect.get_center())
                    mean_txts.append(mt)

                mean_brackets = make_brackets(mean_rects, color=C_GOLD, buff=0.07, tick=0.09, stroke_width=1.8)
                mean_hdr = MathTex(r"\text{xmean}", font_size=24, color=C_YELLOW)
                mean_hdr.next_to(mean_rects[0], UP, buff=0.22)

                mean_calc = MathTex(
                    r"\mu_0 = \frac{6 + 2 + 5 + 3}{4} = +4.00",
                    font_size=25,
                    color=C_YELLOW,
                )
                mean_calc.move_to([2.65, 2.28, 0.0])

                mean_arrow = Arrow(
                    grid.rects[0][3].get_right() + RIGHT * 0.18,
                    mean_rects[0].get_left() + LEFT * 0.12,
                    buff=0.04,
                    color=C_YELLOW,
                    stroke_width=2.4,
                    max_tip_length_to_length_ratio=0.18,
                )

                self.play(
                    Write(mean_calc),
                    FadeIn(mean_rects),
                    FadeIn(mean_brackets),
                    FadeIn(mean_hdr),
                    GrowArrow(mean_arrow),
                    FadeIn(mean_txts[0], scale=1.12),
                    run_time=self.cue_time(0.92, lo=1.50, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h1_7_row_var"):
                var_x = 2.85
                var_rects = VGroup()
                var_txts: list[MathTex] = []
                for r in range(4):
                    rect = Rectangle(
                        width=1.06,
                        height=0.58,
                        fill_color=lerp_hex("#04070B", C_GOLD, 0.22 if r == 0 else 0.05),
                        fill_opacity=0.95,
                        stroke_color=C_GOLD if r == 0 else C_DIM,
                        stroke_width=1.6 if r == 0 else 1.0,
                    )
                    rect.move_to([var_x, grid.rects[r][0].get_center()[1], 0.0])
                    var_rects.add(rect)
                    vt = MathTex(f"{row_vars[r, 0]:.2f}", font_size=21, color=C_WHITE)
                    vt.move_to(rect.get_center())
                    var_txts.append(vt)

                var_brackets = make_brackets(var_rects, color=C_GOLD, buff=0.07, tick=0.09, stroke_width=1.8)
                var_hdr = MathTex(r"\text{xvar}", font_size=24, color=C_GOLD)
                var_hdr.next_to(var_rects[0], UP, buff=0.22)

                var_calc = MathTex(
                    r"\sigma_0^2 = \frac{2^2 + (-2)^2 + 1^2 + (-1)^2}{4} = 2.50",
                    font_size=23,
                    color=C_GOLD,
                )
                var_calc.move_to([2.40, -1.78, 0.0])

                self.play(
                    Write(var_calc),
                    FadeIn(var_rects),
                    FadeIn(var_brackets),
                    FadeIn(var_hdr),
                    FadeIn(var_txts[0], scale=1.12),
                    run_time=self.cue_time(0.92, lo=1.50, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h1_8_all_rows"):
                self.set_shape_badge(
                    r"\text{xmean, xvar: }(4, 1) \to (4, 4)",
                    color=C_TEAL,
                    run_time=self.cue_time(0.18, lo=0.22, hi=0.35),
                )

                restore_anims = []
                for r in range(1, 4):
                    restore_anims.append(row_labels[r].animate.set_opacity(1.0))
                    restore_anims.append(
                        mean_rects[r].animate.set_fill(lerp_hex("#04070B", C_YELLOW, 0.16), opacity=0.95).set_stroke(C_GOLD, width=1.4)
                    )
                    restore_anims.append(
                        var_rects[r].animate.set_fill(lerp_hex("#04070B", C_GOLD, 0.22), opacity=0.95).set_stroke(C_GOLD, width=1.4)
                    )
                    for c in range(4):
                        restore_anims.append(grid.rects[r][c].animate.set_opacity(1.0))
                        restore_anims.append(cell_nums[r][c].animate.set_opacity(1.0))

                row_arrows = VGroup(
                    mean_arrow,
                    *[
                        Arrow(
                            grid.rects[r][3].get_right() + RIGHT * 0.18,
                            mean_rects[r].get_left() + LEFT * 0.12,
                            buff=0.04,
                            color=C_YELLOW,
                            stroke_width=2.0,
                            max_tip_length_to_length_ratio=0.18,
                        )
                        for r in range(1, 4)
                    ],
                )

                bcast_note = Text(
                    "keepdim=True keeps shape (4, 1) for row broadcast",
                    font=FONT_SANS,
                    font_size=17,
                    color=C_SILVER,
                )
                bcast_note.move_to([2.05, -2.02, 0.0])

                self.play(
                    self.camera.frame.animate.scale(1.0 / 0.88).move_to(ORIGIN),
                    FadeOut(r0_hi),
                    FadeOut(mean_calc),
                    FadeOut(var_calc),
                    *restore_anims,
                    LaggedStart(*[GrowArrow(row_arrows[r]) for r in range(1, 4)], lag_ratio=0.14),
                    LaggedStart(*[FadeIn(mean_txts[r], shift=RIGHT * 0.10) for r in range(1, 4)], lag_ratio=0.14),
                    LaggedStart(*[FadeIn(var_txts[r], shift=RIGHT * 0.10) for r in range(1, 4)], lag_ratio=0.14),
                    FadeIn(bcast_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.92, lo=1.50, hi=3.30, leave=0.30),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Zero Mean, Unit Variance
        # -------------------------------------------------------------------
        with self.chapter(
            "Zero Mean, Unit Variance",
            "Subtracting xmean and dividing by sqrt(xvar + eps) puts every token row onto mean 0.00 and variance 1.00.",
            slug="ch3_normalize",
        ):
            with self.microbeat("h1_9_formula"):
                hdr3 = MathTex(
                    r"\hat{x}",
                    r"=",
                    r"\frac{x - \text{xmean}}{\sqrt{\text{xvar} + \varepsilon}}",
                    font_size=34,
                )
                hdr3[0].set_color(C_TEAL)
                hdr3[1].set_color(C_GREY)
                hdr3[2].set_color(C_WHITE)
                self.set_header(hdr3, y=3.30, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))

                eps_tag = MathTex(r"\varepsilon = 10^{-5}", font_size=24, color=C_SILVER)
                eps_tag.next_to(var_rects, RIGHT, buff=0.40)

                self.play(
                    FadeOut(bcast_note),
                    FadeIn(eps_tag, shift=LEFT * 0.10),
                    _flash_outline(mean_rects, C_YELLOW),
                    _flash_outline(var_rects, C_GOLD),
                    run_time=self.cue_time(0.90, lo=1.30, hi=2.80, leave=0.30),
                    rate_func=smooth,
                )

            with self.microbeat("h1_10_shift_scale"):
                xhat_num_group = VGroup()
                rect_recolor = []
                for r in range(4):
                    for c in range(4):
                        v = xhat_vals[r, c]
                        rect_recolor.append(
                            grid.rects[r][c].animate.set_fill(
                                heatmap_color(v, vmin=-1.6, vmax=1.6, low="#102226", high=C_TEAL_D),
                                opacity=1.0,
                            ).set_stroke(C_TEAL, width=1.1)
                        )
                        num = grid.make_cell_label(r, c, f"{v:+.2f}", color=C_WHITE, font_size=21)
                        xhat_num_group.add(num)

                zero_txts = VGroup()
                one_txts = VGroup()
                stat_recolor = []
                for r in range(4):
                    zt = MathTex("0.00", font_size=21, color=C_GREEN).move_to(mean_rects[r].get_center())
                    ot = MathTex("1.00", font_size=21, color=C_GREEN).move_to(var_rects[r].get_center())
                    zero_txts.add(zt)
                    one_txts.add(ot)
                    stat_recolor.append(
                        mean_rects[r].animate.set_fill(lerp_hex("#04070B", C_GREEN, 0.18), opacity=0.95).set_stroke(C_GREEN, width=1.4)
                    )
                    stat_recolor.append(
                        var_rects[r].animate.set_fill(lerp_hex("#04070B", C_GREEN, 0.18), opacity=0.95).set_stroke(C_GREEN, width=1.4)
                    )

                self.play(
                    FadeOut(cell_num_group),
                    FadeOut(VGroup(*mean_txts)),
                    FadeOut(VGroup(*var_txts)),
                    *rect_recolor,
                    *stat_recolor,
                    LaggedStart(*[FadeIn(n, scale=1.06) for n in xhat_num_group], lag_ratio=0.03),
                    LaggedStart(*[FadeIn(z) for z in zero_txts], lag_ratio=0.08),
                    LaggedStart(*[FadeIn(o) for o in one_txts], lag_ratio=0.08),
                    run_time=self.cue_time(0.92, lo=1.50, hi=3.30, leave=0.30),
                    rate_func=smooth,
                )

            with self.microbeat("h1_11_numberline"):
                nl_y = -2.20
                nl_line = Line([-4.60, nl_y, 0.0], [4.60, nl_y, 0.0], color=C_GREY, stroke_width=1.8)
                ticks = VGroup()
                for val in (-2, -1, 0, 1, 2):
                    tx = val * 1.80
                    tk = Line([tx, nl_y - 0.10, 0.0], [tx, nl_y + 0.10, 0.0], color=C_SILVER, stroke_width=1.6)
                    tl = MathTex(f"{val:+d}" if val != 0 else "0", font_size=20, color=C_GREEN if val == 0 else C_SILVER)
                    tl.next_to(tk, DOWN, buff=0.10)
                    ticks.add(tk, tl)

                nl_dots = VGroup()
                for r, col in ((0, C_TEAL), (3, C_BLUE)):
                    for c in range(4):
                        v = xhat_vals[r, c]
                        d = Dot([v * 1.80, nl_y + (0.14 if r == 0 else -0.14), 0.0], radius=0.07, color=col)
                        nl_dots.add(d)

                unit_span = Rectangle(
                    width=3.60,
                    height=0.50,
                    fill_color=C_GREEN,
                    fill_opacity=0.14,
                    stroke_color=C_GREEN,
                    stroke_width=1.2,
                ).move_to([0.0, nl_y, 0.0])

                span_lbl = MathTex(r"\mu = 0.00,\;\sigma^2 = 1.00", font_size=22, color=C_GREEN)
                span_lbl.move_to([0.0, -3.12, 0.0])

                self.play(
                    Create(nl_line),
                    FadeIn(ticks),
                    FadeIn(unit_span),
                    LaggedStart(*[FadeIn(d, scale=1.3) for d in nl_dots], lag_ratio=0.06),
                    FadeIn(span_lbl, shift=UP * 0.06),
                    run_time=self.cue_time(0.92, lo=1.40, hi=3.10, leave=0.30),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Learnable Gamma & Beta
        # -------------------------------------------------------------------
        with self.chapter(
            "Learnable Gamma & Beta",
            "Per-channel scale gamma and offset beta let the network recover any expressive range it needs.",
            slug="ch4_gamma_beta",
        ):
            with self.microbeat("h1_12_too_strict"):
                hdr4 = MathTex(
                    r"y",
                    r"=",
                    r"\gamma",
                    r"\odot",
                    r"\hat{x}",
                    r"+",
                    r"\beta",
                    font_size=36,
                )
                hdr4[0].set_color(C_GREEN)
                hdr4[1].set_color(C_GREY)
                hdr4[2].set_color(C_GOLD)
                hdr4[3].set_color(C_GREY)
                hdr4[4].set_color(C_TEAL)
                hdr4[5].set_color(C_GREY)
                hdr4[6].set_color(C_PURPLE)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.32, hi=0.50))
                self.set_shape_badge(
                    r"\gamma, \beta: (C,) = (4,)",
                    color=C_GOLD,
                    run_time=self.cue_time(0.18, lo=0.22, hi=0.35),
                )

                gamma_init = make_numeric_vector(
                    [1.00, 1.00, 1.00, 1.00],
                    color=C_GOLD,
                    cell_w=1.06,
                    cell_h=0.46,
                    gap=0.06,
                    font_size=21,
                    label_tex=r"\gamma\;\text{(scale)}",
                    label_dir=UP,
                    label_color=C_GOLD,
                    horizontal=True,
                    fmt=".2f",
                )
                gamma_init.move_to([3.15, 1.05, 0.0])

                beta_init = make_numeric_vector(
                    [0.00, 0.00, 0.00, 0.00],
                    color=C_PURPLE,
                    cell_w=1.06,
                    cell_h=0.46,
                    gap=0.06,
                    font_size=21,
                    label_tex=r"\beta\;\text{(shift)}",
                    label_dir=UP,
                    label_color=C_PURPLE,
                    horizontal=True,
                    fmt="+.2f",
                )
                beta_init.move_to([3.15, -0.35, 0.0])

                init_note = Text(
                    "Initialized to 1 and 0, then learned by backprop",
                    font=FONT_SANS,
                    font_size=16,
                    color=C_SILVER,
                )
                init_note.next_to(beta_init, DOWN, buff=0.30)

                self.play(
                    FadeOut(mean_rects),
                    FadeOut(mean_brackets),
                    FadeOut(mean_hdr),
                    FadeOut(zero_txts),
                    FadeOut(var_rects),
                    FadeOut(var_brackets),
                    FadeOut(var_hdr),
                    FadeOut(one_txts),
                    FadeOut(row_arrows),
                    FadeOut(eps_tag),
                    FadeOut(nl_line),
                    FadeOut(ticks),
                    FadeOut(unit_span),
                    FadeOut(nl_dots),
                    FadeOut(span_lbl),
                    FadeIn(gamma_init, shift=LEFT * 0.15),
                    FadeIn(beta_init, shift=LEFT * 0.15),
                    FadeIn(init_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.92, lo=1.40, hi=3.10, leave=0.30),
                    rate_func=smooth,
                )

            with self.microbeat("h1_13_apply_gb"):
                gamma_learned = make_numeric_vector(
                    gamma_vals.tolist(),
                    color=C_GOLD,
                    cell_w=1.06,
                    cell_h=0.46,
                    gap=0.06,
                    font_size=21,
                    label_tex=r"\gamma\;\text{(learned)}",
                    label_dir=UP,
                    label_color=C_GOLD,
                    horizontal=True,
                    fmt=".2f",
                )
                gamma_learned.move_to(gamma_init.get_center())

                beta_learned = make_numeric_vector(
                    beta_vals.tolist(),
                    color=C_PURPLE,
                    cell_w=1.06,
                    cell_h=0.46,
                    gap=0.06,
                    font_size=21,
                    label_tex=r"\beta\;\text{(learned)}",
                    label_dir=UP,
                    label_color=C_PURPLE,
                    horizontal=True,
                    fmt="+.2f",
                )
                beta_learned.move_to(beta_init.get_center())

                y_num_group = VGroup()
                y_recolor = []
                for r in range(4):
                    for c in range(4):
                        v = y_vals[r, c]
                        y_recolor.append(
                            grid.rects[r][c].animate.set_fill(
                                heatmap_color(v, vmin=-2.0, vmax=2.5, low="#0E2015", high=C_GREEN_D),
                                opacity=1.0,
                            ).set_stroke(C_GREEN, width=1.2)
                        )
                        num = grid.make_cell_label(r, c, f"{v:+.2f}", color=C_WHITE, font_size=21)
                        y_num_group.add(num)

                self.play(
                    FadeOut(gamma_init),
                    FadeOut(beta_init),
                    FadeOut(init_note),
                    FadeIn(gamma_learned),
                    FadeIn(beta_learned),
                    FadeOut(xhat_num_group),
                    *y_recolor,
                    LaggedStart(*[FadeIn(n, scale=1.06) for n in y_num_group], lag_ratio=0.03),
                    run_time=self.cue_time(0.92, lo=1.50, hi=3.30, leave=0.30),
                    rate_func=smooth,
                )

            with self.microbeat("h1_14_wrap"):
                final_code = _make_code_panel(
                    [
                        ("xmean = x.mean(1, keepdim=True)", C_TEAL),
                        ("xvar  = x.var(1, keepdim=True)", C_TEAL),
                        ("xhat  = (x - xmean) / torch.sqrt(xvar + self.eps)", C_SILVER),
                        ("self.out = self.gamma * xhat + self.beta", C_GREEN),
                    ],
                    accent_color=C_GREEN,
                    font_size=14,
                )
                final_code.move_to([3.05, -2.02, 0.0])

                self.play(
                    gamma_learned.animate.shift(UP * 0.36),
                    beta_learned.animate.shift(UP * 0.36),
                    FadeIn(final_code, shift=UP * 0.16),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.30),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 7:h2 — Pre-norm: a LayerNorm before each sublayer
# ===========================================================================
class Step7H2(BeatMovingCameraScene):
    step_id = "7:h2"
    step_title = "Pre-norm: a LayerNorm before each sublayer"

    NARRATION = [
        # Chapter 1: Post-Norm (2017)
        {
            "id": "h2_1_residual_recap",
            "narration": "Inside a Transformer block, a residual highway lets x flow straight through while sublayers add refinements.",
            "pause": 0.25,
        },
        {
            "id": "h2_2_post_norm_2017",
            "narration": "In the 2017 Attention Is All You Need paper, LayerNorm sat right after each addition.",
            "pause": 0.25,
        },
        {
            "id": "h2_3_highway_blocked",
            "narration": "Notice that both LayerNorm boxes sit directly on the main residual highway.",
            "pause": 0.30,
        },
        {
            "id": "h2_4_grad_distort",
            "narration": "During backprop, gradients rushing along that highway pass through every LayerNorm Jacobian, distorting their scale.",
            "pause": 0.35,
        },
        # Chapter 2: The Pre-Norm Shift
        {
            "id": "h2_5_move_ln",
            "narration": "Modern GPT blocks make one crucial change: they move LayerNorm off the highway onto each side branch.",
            "pause": 0.30,
        },
        {
            "id": "h2_6_ln1_sa",
            "narration": "First, ln1 normalizes x right before self-attention, then adds the result back to the untouched x.",
            "pause": 0.25,
        },
        {
            "id": "h2_7_ln2_ffwd",
            "narration": "Second, ln2 normalizes the stream right before the feed-forward network, and adds that output back.",
            "pause": 0.30,
        },
        {
            "id": "h2_8_full_block",
            "narration": "Each sublayer receives clean unit-scale inputs, while the residual highway itself is never normalized.",
            "pause": 0.35,
        },
        # Chapter 3: Unimpeded Gradient Highway
        {
            "id": "h2_9_backprop_flow",
            "narration": "Now trace the backward pass from the loss all the way back to the input.",
            "pause": 0.25,
        },
        {
            "id": "h2_10_identity_path",
            "narration": "Addition distributes gradients equally, so a pure identity copy flies straight across with zero distortion.",
            "pause": 0.30,
        },
        {
            "id": "h2_11_deep_stack",
            "narration": "Stack dozens of pre-norm blocks together, and that clean gradient highway still reaches layer one.",
            "pause": 0.35,
        },
        # Chapter 4: Exact Karpathy Code
        {
            "id": "h2_12_init_ln",
            "narration": "In our PyTorch Block class, we define self.ln1 and self.ln2 as LayerNorm layers over n_embd channels.",
            "pause": 0.25,
        },
        {
            "id": "h2_13_forward_lines",
            "narration": "Then in forward, we wrap x in self.ln1 before self.sa, and self.ln2 before self.ffwd.",
            "pause": 0.30,
        },
        {
            "id": "h2_14_wrap",
            "narration": "That four-line pre-norm pattern is the exact backbone of GPT-2, GPT-3, and modern Transformers.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # Layout coordinates for horizontal 16:9 Transformer Block
        y_hi = 0.92
        y_lo = -0.95

        x_in = -6.05
        x_tap1 = -5.15
        x_ln1_pre = -4.05
        x_sa = -2.35
        x_add1 = -1.05
        x_ln1_post = -0.02

        x_tap2 = 0.98
        x_ln2_pre = 2.02
        x_ffwd = 3.72
        x_add2 = 4.95
        x_ln2_post = 5.82
        x_out = 6.45

        # -------------------------------------------------------------------
        # CHAPTER 1: Post-Norm (2017)
        # -------------------------------------------------------------------
        with self.chapter(
            "Post-Norm (2017)",
            "The 2017 Transformer placed LayerNorm directly on the residual highway after each addition.",
            slug="ch1_post_norm",
        ):
            with self.microbeat("h2_1_residual_recap"):
                hdr1 = MathTex(r"\text{Transformer Block: Residual Highway}", font_size=34, color=C_WHITE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.22, lo=0.35, hi=0.55))
                self.set_shape_badge(
                    r"x\,(B, T, C)",
                    color=C_SILVER,
                    run_time=self.cue_time(0.18, lo=0.22, hi=0.35),
                )

                x_in_lbl = MathTex("x", font_size=30, color=C_BLUE).move_to([x_in - 0.22, y_hi, 0.0])
                x_out_lbl = MathTex(r"x'", font_size=30, color=C_BLUE).move_to([x_out + 0.16, y_hi, 0.0])

                add1 = _make_plus_node(radius=0.24, color=C_GREEN).move_to([x_add1, y_hi, 0.0])
                add2 = _make_plus_node(radius=0.24, color=C_GREEN).move_to([x_add2, y_hi, 0.0])

                hw_seg1 = Line([x_in, y_hi, 0.0], [x_add1 - 0.25, y_hi, 0.0], color=C_BLUE, stroke_width=3.6)
                hw_seg2 = Line([x_add1 + 0.25, y_hi, 0.0], [x_add2 - 0.25, y_hi, 0.0], color=C_BLUE, stroke_width=3.6)
                hw_seg3 = Arrow(
                    [x_add2 + 0.25, y_hi, 0.0],
                    [x_out, y_hi, 0.0],
                    buff=0.0,
                    color=C_BLUE,
                    stroke_width=3.6,
                    max_tip_length_to_length_ratio=0.16,
                )
                hw_group = VGroup(hw_seg1, hw_seg2, hw_seg3)

                sa_box = make_gate_box(r"\text{self.sa}", r"\text{MultiHead}", color=C_GOLD, width=1.68, height=0.86)
                sa_box.move_to([x_sa, y_lo, 0.0])

                ffwd_box = make_gate_box(r"\text{self.ffwd}", r"\text{MLP}", color=C_PURPLE, width=1.68, height=0.86)
                ffwd_box.move_to([x_ffwd, y_lo, 0.0])

                b1_down = Line([x_tap1, y_hi, 0.0], [x_tap1, y_lo, 0.0], color=C_SILVER, stroke_width=2.0)
                b1_in = Arrow(
                    [x_tap1, y_lo, 0.0],
                    sa_box.get_left(),
                    buff=0.04,
                    color=C_SILVER,
                    stroke_width=2.0,
                    max_tip_length_to_length_ratio=0.12,
                )
                b1_out = Line(sa_box.get_right(), [x_add1, y_lo, 0.0], color=C_GOLD, stroke_width=2.0)
                b1_up = Arrow(
                    [x_add1, y_lo, 0.0],
                    add1.get_bottom(),
                    buff=0.04,
                    color=C_GOLD,
                    stroke_width=2.0,
                    max_tip_length_to_length_ratio=0.14,
                )
                branch1_wires = VGroup(b1_down, b1_in, b1_out, b1_up)

                b2_down = Line([x_tap2, y_hi, 0.0], [x_tap2, y_lo, 0.0], color=C_SILVER, stroke_width=2.0)
                b2_in = Arrow(
                    [x_tap2, y_lo, 0.0],
                    ffwd_box.get_left(),
                    buff=0.04,
                    color=C_SILVER,
                    stroke_width=2.0,
                    max_tip_length_to_length_ratio=0.12,
                )
                b2_out = Line(ffwd_box.get_right(), [x_add2, y_lo, 0.0], color=C_PURPLE, stroke_width=2.0)
                b2_up = Arrow(
                    [x_add2, y_lo, 0.0],
                    add2.get_bottom(),
                    buff=0.04,
                    color=C_PURPLE,
                    stroke_width=2.0,
                    max_tip_length_to_length_ratio=0.14,
                )
                branch2_wires = VGroup(b2_down, b2_in, b2_out, b2_up)

                tap_dot1 = Dot([x_tap1, y_hi, 0.0], radius=0.06, color=C_BLUE)
                tap_dot2 = Dot([x_tap2, y_hi, 0.0], radius=0.06, color=C_BLUE)

                hw_label = Text("residual highway", font=FONT_SANS, font_size=17, color=C_BLUE)
                hw_label.move_to([-2.95, y_hi + 0.42, 0.0])

                self.play(
                    FadeIn(x_in_lbl),
                    Create(hw_group),
                    FadeIn(add1),
                    FadeIn(add2),
                    FadeIn(tap_dot1),
                    FadeIn(tap_dot2),
                    FadeIn(x_out_lbl),
                    FadeIn(hw_label, shift=DOWN * 0.08),
                    Create(branch1_wires),
                    FadeIn(sa_box, scale=0.95),
                    Create(branch2_wires),
                    FadeIn(ffwd_box, scale=0.95),
                    run_time=self.cue_time(0.92, lo=1.50, hi=3.30, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h2_2_post_norm_2017"):
                hdr_post = MathTex(
                    r"\text{Post-Norm (2017):}\quad",
                    r"x = \text{LN}\big(x + \text{sublayer}(x)\big)",
                    font_size=32,
                )
                hdr_post[0].set_color(C_RED)
                hdr_post[1].set_color(C_WHITE)
                self.set_header(hdr_post, y=3.36, run_time=self.cue_time(0.22, lo=0.35, hi=0.55))

                ln1_box = make_gate_box(r"\text{LN}", color=C_RED, width=0.94, height=0.62)
                ln1_box.move_to([x_ln1_post, y_hi, 0.0])

                ln2_box = make_gate_box(r"\text{LN}", color=C_RED, width=0.94, height=0.62)
                ln2_box.move_to([x_ln2_post, y_hi, 0.0])

                self.play(
                    FadeIn(ln1_box, shift=DOWN * 0.25),
                    FadeIn(ln2_box, shift=DOWN * 0.25),
                    run_time=self.cue_time(0.90, lo=1.30, hi=2.80, leave=0.30),
                    rate_func=smooth,
                )

            with self.microbeat("h2_3_highway_blocked"):
                warn1 = SurroundingRectangle(ln1_box, color=C_RED, buff=0.07, stroke_width=2.4)
                warn2 = SurroundingRectangle(ln2_box, color=C_RED, buff=0.07, stroke_width=2.4)

                block_tag = Text(
                    "LayerNorm sits directly on the residual highway",
                    font=FONT_SANS,
                    font_size=19,
                    color=C_RED,
                )
                block_tag.move_to([0.0, -2.30, 0.0])

                self.play(
                    Create(warn1),
                    Create(warn2),
                    hw_group.animate.set_color(C_RED_D),
                    FadeIn(block_tag, shift=UP * 0.10),
                    run_time=self.cue_time(0.90, lo=1.20, hi=2.80, leave=0.30),
                    rate_func=smooth,
                )

            with self.microbeat("h2_4_grad_distort"):
                grad_dot = Dot([x_out, y_hi + 0.52, 0.0], radius=0.11, color=C_RED)
                grad_lbl = MathTex(r"\frac{\partial L}{\partial x}", font_size=26, color=C_RED)
                grad_lbl.next_to(grad_dot, UP, buff=0.12)

                jac2 = MathTex(r"\times J_{\text{LN}}", font_size=24, color=C_RED)
                jac2.move_to([x_ln2_post, y_hi + 0.92, 0.0])
                jac1 = MathTex(r"\times J_{\text{LN}}", font_size=24, color=C_RED)
                jac1.move_to([x_ln1_post, y_hi + 0.92, 0.0])

                self.play(
                    FadeOut(hw_label),
                    FadeIn(grad_dot),
                    FadeIn(grad_lbl),
                    run_time=self.cue_time(0.20, lo=0.30, hi=0.50, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    grad_dot.animate.move_to([x_ln2_post, y_hi + 0.52, 0.0]),
                    grad_lbl.animate.next_to([x_ln2_post, y_hi + 0.52, 0.0], UP, buff=0.12),
                    run_time=self.cue_time(0.22, lo=0.35, hi=0.60, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    _flash_outline(ln2_box, C_YELLOW, buff=0.08),
                    FadeIn(jac2, shift=UP * 0.10),
                    grad_dot.animate.scale(0.78).move_to([x_ln1_post, y_hi + 0.52, 0.0]),
                    grad_lbl.animate.scale(0.85).move_to([x_ln1_post, y_hi + 0.92, 0.0]).set_opacity(0.0),
                    run_time=self.cue_time(0.45, lo=0.70, hi=1.30, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    _flash_outline(ln1_box, C_YELLOW, buff=0.08),
                    FadeIn(jac1, shift=UP * 0.10),
                    grad_dot.animate.scale(0.75).move_to([x_in, y_hi + 0.52, 0.0]),
                    run_time=self.cue_time(0.55, lo=0.65, hi=1.20, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: The Pre-Norm Shift
        # -------------------------------------------------------------------
        with self.chapter(
            "The Pre-Norm Shift",
            "Modern GPT moves ln1 and ln2 onto the side branches before each sublayer, leaving the highway untouched.",
            slug="ch2_pre_norm",
        ):
            with self.microbeat("h2_5_move_ln"):
                hdr_pre = MathTex(
                    r"\text{Pre-Norm (GPT):}\quad",
                    r"x = x + \text{sublayer}\big(\text{LN}(x)\big)",
                    font_size=32,
                )
                hdr_pre[0].set_color(C_TEAL)
                hdr_pre[1].set_color(C_WHITE)
                self.set_header(hdr_pre, y=3.36, run_time=self.cue_time(0.22, lo=0.35, hi=0.55))

                ln1_pre = make_gate_box(r"\text{ln1}", color=C_TEAL, width=1.00, height=0.68)
                ln1_pre.move_to([x_ln1_pre, y_lo, 0.0])

                ln2_pre = make_gate_box(r"\text{ln2}", color=C_TEAL, width=1.00, height=0.68)
                ln2_pre.move_to([x_ln2_pre, y_lo, 0.0])

                b1_in_new = Arrow(
                    [x_tap1, y_lo, 0.0],
                    ln1_pre.get_left(),
                    buff=0.04,
                    color=C_SILVER,
                    stroke_width=2.0,
                    max_tip_length_to_length_ratio=0.18,
                )
                b1_mid_new = Arrow(
                    ln1_pre.get_right(),
                    sa_box.get_left(),
                    buff=0.04,
                    color=C_TEAL,
                    stroke_width=2.2,
                    max_tip_length_to_length_ratio=0.18,
                )
                b2_in_new = Arrow(
                    [x_tap2, y_lo, 0.0],
                    ln2_pre.get_left(),
                    buff=0.04,
                    color=C_SILVER,
                    stroke_width=2.0,
                    max_tip_length_to_length_ratio=0.18,
                )
                b2_mid_new = Arrow(
                    ln2_pre.get_right(),
                    ffwd_box.get_left(),
                    buff=0.04,
                    color=C_TEAL,
                    stroke_width=2.2,
                    max_tip_length_to_length_ratio=0.18,
                )

                hw_clean_lbl = Text("unobstructed residual highway", font=FONT_SANS, font_size=17, color=C_GREEN)
                hw_clean_lbl.move_to([0.0, y_hi + 0.44, 0.0])

                self.play(
                    FadeOut(warn1),
                    FadeOut(warn2),
                    FadeOut(block_tag),
                    FadeOut(grad_dot),
                    FadeOut(grad_lbl),
                    FadeOut(jac1),
                    FadeOut(jac2),
                    FadeOut(b1_in),
                    FadeOut(b2_in),
                    ln1_box.animate.move_to(ln1_pre.get_center()),
                    ln2_box.animate.move_to(ln2_pre.get_center()),
                    hw_group.animate.set_color(C_GREEN),
                    run_time=self.cue_time(0.55, lo=0.90, hi=1.70, leave=0.30),
                    rate_func=smooth,
                )
                self.play(
                    FadeOut(ln1_box),
                    FadeOut(ln2_box),
                    FadeIn(ln1_pre),
                    FadeIn(ln2_pre),
                    Create(b1_in_new),
                    Create(b1_mid_new),
                    Create(b2_in_new),
                    Create(b2_mid_new),
                    FadeIn(hw_clean_lbl, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.75, lo=0.70, hi=1.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h2_6_ln1_sa"):
                eq1 = MathTex(
                    r"x = x + \text{self.sa}\big(",
                    r"\text{self.ln1}(x)",
                    r"\big)",
                    font_size=26,
                )
                eq1[0].set_color(C_WHITE)
                eq1[1].set_color(C_TEAL)
                eq1[2].set_color(C_WHITE)
                eq1.move_to([-3.05, -2.18, 0.0])

                flash_sa = VGroup(b1_down.copy(), b1_in_new.copy(), b1_mid_new.copy(), b1_out.copy(), b1_up.copy())
                flash_sa.set_color(C_TEAL).set_stroke(width=4.0)

                self.play(
                    self.camera.frame.animate.scale(0.82).move_to([-2.80, -0.15, 0.0]),
                    FadeIn(eq1, shift=UP * 0.10),
                    run_time=self.cue_time(0.45, lo=0.75, hi=1.30, leave=0.30),
                    rate_func=smooth,
                )
                self.play(
                    ShowPassingFlash(flash_sa, time_width=0.45),
                    _flash_outline(ln1_pre, C_YELLOW, buff=0.06),
                    _flash_outline(sa_box, C_GOLD, buff=0.06),
                    run_time=self.cue_time(0.80, lo=0.80, hi=1.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h2_7_ln2_ffwd"):
                eq2 = MathTex(
                    r"x = x + \text{self.ffwd}\big(",
                    r"\text{self.ln2}(x)",
                    r"\big)",
                    font_size=26,
                )
                eq2[0].set_color(C_WHITE)
                eq2[1].set_color(C_TEAL)
                eq2[2].set_color(C_WHITE)
                eq2.move_to([3.05, -2.18, 0.0])

                flash_ffwd = VGroup(b2_down.copy(), b2_in_new.copy(), b2_mid_new.copy(), b2_out.copy(), b2_up.copy())
                flash_ffwd.set_color(C_TEAL).set_stroke(width=4.0)

                self.play(
                    self.camera.frame.animate.move_to([2.95, -0.15, 0.0]),
                    FadeIn(eq2, shift=UP * 0.10),
                    run_time=self.cue_time(0.45, lo=0.75, hi=1.30, leave=0.30),
                    rate_func=smooth,
                )
                self.play(
                    ShowPassingFlash(flash_ffwd, time_width=0.45),
                    _flash_outline(ln2_pre, C_YELLOW, buff=0.06),
                    _flash_outline(ffwd_box, C_PURPLE, buff=0.06),
                    run_time=self.cue_time(0.80, lo=0.80, hi=1.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h2_8_full_block"):
                self.set_shape_badge(
                    r"x\,(B, T, 32)\;\text{unchanged on highway}",
                    color=C_GREEN,
                    run_time=self.cue_time(0.18, lo=0.22, hi=0.35),
                )
                hw_flash = Line([x_in, y_hi, 0.0], [x_out, y_hi, 0.0], color=C_YELLOW, stroke_width=5.0)
                self.play(
                    self.camera.frame.animate.scale(1.0 / 0.82).move_to(ORIGIN),
                    ShowPassingFlash(hw_flash, time_width=0.45),
                    run_time=self.cue_time(0.90, lo=1.30, hi=2.80, leave=0.30),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Unimpeded Gradient Highway
        # -------------------------------------------------------------------
        with self.chapter(
            "Unimpeded Gradient Highway",
            "Without LayerNorm on the residual path, backward gradients flow cleanly through an exact identity path.",
            slug="ch3_grad_highway",
        ):
            with self.microbeat("h2_9_backprop_flow"):
                hdr_grad = MathTex(
                    r"\frac{\partial L}{\partial x_{\text{in}}}",
                    r"=",
                    r"\frac{\partial L}{\partial x_{\text{out}}}",
                    r"\cdot\Big(",
                    r"I",
                    r"+",
                    r"\frac{\partial F}{\partial x}",
                    r"\Big)",
                    font_size=31,
                )
                hdr_grad[0].set_color(C_GREEN)
                hdr_grad[1].set_color(C_GREY)
                hdr_grad[2].set_color(C_GREEN)
                hdr_grad[3].set_color(C_SILVER)
                hdr_grad[4].set_color(C_YELLOW)
                hdr_grad[5].set_color(C_SILVER)
                hdr_grad[6].set_color(C_TEAL)
                hdr_grad[7].set_color(C_SILVER)
                self.set_header(hdr_grad, y=3.32, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))

                bwd_arrow = Arrow(
                    [x_out, y_hi + 0.56, 0.0],
                    [x_in, y_hi + 0.56, 0.0],
                    buff=0.0,
                    color=C_GREEN,
                    stroke_width=3.6,
                    max_tip_length_to_length_ratio=0.035,
                )
                bwd_lbl = MathTex(r"\text{backward gradient } \frac{\partial L}{\partial x}", font_size=23, color=C_GREEN)
                bwd_lbl.move_to([1.95, y_hi + 1.00, 0.0])

                self.play(
                    FadeOut(hw_clean_lbl),
                    FadeOut(eq1),
                    FadeOut(eq2),
                    GrowArrow(bwd_arrow),
                    FadeIn(bwd_lbl, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.90, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h2_10_identity_path"):
                id_badge1 = MathTex(r"\times I", font_size=26, color=C_YELLOW)
                id_badge1.move_to([x_add1, y_hi + 0.96, 0.0])

                id_badge2 = MathTex(r"\times I", font_size=26, color=C_YELLOW)
                id_badge2.move_to([x_add2, y_hi + 0.96, 0.0])

                bwd_pulse = Line([x_out, y_hi + 0.56, 0.0], [x_in, y_hi + 0.56, 0.0], color=C_YELLOW, stroke_width=5.4)

                id_note = Text(
                    "Pure identity gradient copy passes every addition untouched",
                    font=FONT_SANS,
                    font_size=19,
                    color=C_GREEN,
                )
                id_note.move_to([0.0, -2.25, 0.0])

                self.play(
                    ShowPassingFlash(bwd_pulse, time_width=0.35),
                    FadeIn(id_badge2, scale=1.12),
                    FadeIn(id_badge1, scale=1.12),
                    FadeIn(id_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.92, lo=1.40, hi=3.10, leave=0.30),
                    rate_func=smooth,
                )

            with self.microbeat("h2_11_deep_stack"):
                single_block_group = VGroup(
                    x_in_lbl,
                    x_out_lbl,
                    hw_group,
                    add1,
                    add2,
                    tap_dot1,
                    tap_dot2,
                    sa_box,
                    ffwd_box,
                    ln1_pre,
                    ln2_pre,
                    b1_down,
                    b1_in_new,
                    b1_mid_new,
                    b1_out,
                    b1_up,
                    b2_down,
                    b2_in_new,
                    b2_mid_new,
                    b2_out,
                    b2_up,
                    bwd_arrow,
                    bwd_lbl,
                    id_badge1,
                    id_badge2,
                    id_note,
                )

                stack_y = 0.25
                block_xs = [-4.05, -1.65, 1.65, 4.05]
                block_titles = [r"\text{Block } 1", r"\text{Block } 2", r"\text{Block } L{-}1", r"\text{Block } L"]
                stack_blocks = VGroup()
                for bx, bt in zip(block_xs, block_titles):
                    box = Rectangle(
                        width=1.82,
                        height=1.32,
                        fill_color="#0A1219",
                        fill_opacity=1.0,
                        stroke_color=C_TEAL,
                        stroke_width=1.6,
                    ).move_to([bx, stack_y - 0.55, 0.0])
                    lbl = MathTex(bt, font_size=23, color=C_WHITE).move_to([bx, stack_y - 0.30, 0.0])
                    sub = MathTex(r"\text{ln1}\!\to\!\text{sa},\;\text{ln2}\!\to\!\text{ffwd}", font_size=16, color=C_TEAL)
                    sub.move_to([bx, stack_y - 0.84, 0.0])
                    tap_l = Line([bx - 0.58, stack_y + 0.58, 0.0], [bx - 0.58, stack_y + 0.11, 0.0], color=C_SILVER, stroke_width=1.6)
                    tap_r = Arrow(
                        [bx + 0.58, stack_y + 0.11, 0.0],
                        [bx + 0.58, stack_y + 0.58, 0.0],
                        buff=0.02,
                        color=C_GOLD,
                        stroke_width=1.6,
                        max_tip_length_to_length_ratio=0.28,
                    )
                    pnode = _make_plus_node(radius=0.16, color=C_GREEN).move_to([bx + 0.58, stack_y + 0.58, 0.0])
                    stack_blocks.add(VGroup(box, lbl, sub, tap_l, tap_r, pnode))

                dots_mid = MathTex(r"\cdots", font_size=38, color=C_SILVER).move_to([0.0, stack_y - 0.55, 0.0])

                deep_hw = Line([-5.65, stack_y + 0.58, 0.0], [5.65, stack_y + 0.58, 0.0], color=C_GREEN, stroke_width=4.0)
                loss_lbl = MathTex(r"\text{Loss}", font_size=26, color=C_RED).move_to([6.15, stack_y + 0.58, 0.0])
                inp_lbl = MathTex(r"x_0", font_size=26, color=C_BLUE).move_to([-6.05, stack_y + 0.58, 0.0])

                deep_grad_arrow = Arrow(
                    [5.55, stack_y + 1.08, 0.0],
                    [-5.55, stack_y + 1.08, 0.0],
                    buff=0.0,
                    color=C_GREEN,
                    stroke_width=3.6,
                    max_tip_length_to_length_ratio=0.03,
                )
                deep_grad_lbl = Text(
                    "Clean gradient highway reaches Layer 1 across deep GPT stacks",
                    font=FONT_SANS,
                    font_size=18,
                    color=C_GREEN,
                )
                deep_grad_lbl.next_to(deep_grad_arrow, UP, buff=0.16)

                deep_stack_group = VGroup(
                    deep_hw,
                    stack_blocks,
                    dots_mid,
                    loss_lbl,
                    inp_lbl,
                    deep_grad_arrow,
                    deep_grad_lbl,
                )

                self.play(
                    FadeOut(single_block_group),
                    Create(deep_hw),
                    LaggedStart(*[FadeIn(sb, shift=UP * 0.14) for sb in stack_blocks], lag_ratio=0.12),
                    FadeIn(dots_mid),
                    FadeIn(loss_lbl),
                    FadeIn(inp_lbl),
                    run_time=self.cue_time(0.55, lo=0.90, hi=1.70, leave=0.30),
                    rate_func=smooth,
                )
                deep_pulse = Line([5.55, stack_y + 1.08, 0.0], [-5.55, stack_y + 1.08, 0.0], color=C_YELLOW, stroke_width=5.4)
                self.play(
                    GrowArrow(deep_grad_arrow),
                    FadeIn(deep_grad_lbl, shift=DOWN * 0.08),
                    ShowPassingFlash(deep_pulse, time_width=0.35),
                    run_time=self.cue_time(0.75, lo=0.75, hi=1.50, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Exact Karpathy Code
        # -------------------------------------------------------------------
        with self.chapter(
            "Exact Karpathy Code",
            "Four lines in Block define self.ln1 and self.ln2 and apply them right before self.sa and self.ffwd.",
            slug="ch4_code_block",
        ):
            with self.microbeat("h2_12_init_ln"):
                hdr_code = MathTex(r"\text{Block: Pre-Norm Implementation}", font_size=34, color=C_TEAL)
                self.set_header(hdr_code, y=3.36, run_time=self.cue_time(0.22, lo=0.32, hi=0.50))
                self.set_shape_badge(
                    r"\text{nn.LayerNorm}(n_{\text{embd}}),\; n_{\text{embd}} = 32",
                    color=C_TEAL,
                    run_time=self.cue_time(0.18, lo=0.22, hi=0.35),
                )

                mini_y = 1.92
                mini_hw = Line([-4.60, mini_y, 0.0], [4.60, mini_y, 0.0], color=C_GREEN, stroke_width=3.2)
                mini_x_l = MathTex("x", font_size=24, color=C_BLUE).next_to(mini_hw, LEFT, buff=0.16)
                mini_x_r = MathTex("x'", font_size=24, color=C_BLUE).next_to(mini_hw, RIGHT, buff=0.16)

                m_ln1 = make_gate_box(r"\text{ln1}", color=C_TEAL, width=0.86, height=0.46).move_to([-2.75, mini_y - 0.80, 0.0])
                m_sa = make_gate_box(r"\text{sa}", color=C_GOLD, width=0.86, height=0.46).move_to([-1.50, mini_y - 0.80, 0.0])
                m_add1 = _make_plus_node(radius=0.17, color=C_GREEN).move_to([-0.55, mini_y, 0.0])

                m_ln2 = make_gate_box(r"\text{ln2}", color=C_TEAL, width=0.86, height=0.46).move_to([1.35, mini_y - 0.80, 0.0])
                m_ffwd = make_gate_box(r"\text{ffwd}", color=C_PURPLE, width=0.92, height=0.46).move_to([2.65, mini_y - 0.80, 0.0])
                m_add2 = _make_plus_node(radius=0.17, color=C_GREEN).move_to([3.65, mini_y, 0.0])

                mini_wires = VGroup(
                    Line([-3.65, mini_y, 0.0], [-3.65, mini_y - 0.80, 0.0], color=C_SILVER, stroke_width=1.6),
                    Line([-3.65, mini_y - 0.80, 0.0], m_ln1.get_left(), color=C_SILVER, stroke_width=1.6),
                    Line(m_ln1.get_right(), m_sa.get_left(), color=C_TEAL, stroke_width=1.8),
                    Line(m_sa.get_right(), [-0.55, mini_y - 0.80, 0.0], color=C_GOLD, stroke_width=1.6),
                    Line([-0.55, mini_y - 0.80, 0.0], m_add1.get_bottom(), color=C_GOLD, stroke_width=1.6),
                    Line([0.45, mini_y, 0.0], [0.45, mini_y - 0.80, 0.0], color=C_SILVER, stroke_width=1.6),
                    Line([0.45, mini_y - 0.80, 0.0], m_ln2.get_left(), color=C_SILVER, stroke_width=1.6),
                    Line(m_ln2.get_right(), m_ffwd.get_left(), color=C_TEAL, stroke_width=1.8),
                    Line(m_ffwd.get_right(), [3.65, mini_y - 0.80, 0.0], color=C_PURPLE, stroke_width=1.6),
                    Line([3.65, mini_y - 0.80, 0.0], m_add2.get_bottom(), color=C_PURPLE, stroke_width=1.6),
                )
                mini_diag = VGroup(mini_hw, mini_x_l, mini_x_r, mini_wires, m_ln1, m_sa, m_add1, m_ln2, m_ffwd, m_add2)

                init_code = _make_code_panel(
                    [
                        ("# inside Block.__init__", C_GREY),
                        ("self.ln1 = nn.LayerNorm(n_embd)", C_TEAL),
                        ("self.ln2 = nn.LayerNorm(n_embd)", C_TEAL),
                    ],
                    accent_color=C_TEAL,
                    font_size=21,
                    min_width=6.05,
                )
                init_code.move_to([0.0, -0.45, 0.0])

                self.play(
                    FadeOut(deep_stack_group),
                    FadeIn(mini_diag, shift=DOWN * 0.14),
                    FadeIn(init_code, shift=UP * 0.14),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h2_13_forward_lines"):
                fwd_code = _make_code_panel(
                    [
                        ("# inside Block.forward", C_GREY),
                        ("x = x + self.sa(self.ln1(x))", C_GREEN),
                        ("x = x + self.ffwd(self.ln2(x))", C_GREEN),
                    ],
                    accent_color=C_GREEN,
                    font_size=21,
                    min_width=6.05,
                )
                fwd_code.next_to(init_code, DOWN, buff=0.30)
                fwd_code.align_to(init_code, LEFT)

                self.play(
                    FadeIn(fwd_code, shift=UP * 0.14),
                    _flash_outline(m_ln1, C_YELLOW, buff=0.05),
                    _flash_outline(m_ln2, C_YELLOW, buff=0.05),
                    run_time=self.cue_time(0.92, lo=1.40, hi=3.10, leave=0.30),
                    rate_func=smooth,
                )

            with self.microbeat("h2_14_wrap"):
                mini_flash = Line([-4.60, mini_y, 0.0], [4.60, mini_y, 0.0], color=C_YELLOW, stroke_width=4.8)
                final_frame = SurroundingRectangle(
                    VGroup(init_code, fwd_code),
                    color=C_GREEN,
                    buff=0.14,
                    stroke_width=1.6,
                )

                self.play(
                    Create(final_frame),
                    ShowPassingFlash(mini_flash, time_width=0.45),
                    run_time=self.cue_time(0.90, lo=1.30, hi=2.90, leave=0.30),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
