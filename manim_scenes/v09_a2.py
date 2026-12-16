"""Video 9 Part A (second half) — Grant Sanderson x Karpathy 3b1b Manim CE 0.22.1 scenes.

Four scenes covering the second half of GPT-2 124M nn.Module (step01_gpt2_module.py):
  - Step9A5 (9:a5): Attention: scores, causal mask, softmax
  - Step9A6 (9:a6): Attention: join the heads, project out
  - Step9A7 (9:a7): Forward: token plus position embeddings
  - Step9A8 (9:a8): Forward: blocks, ln_f, lm_head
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
    C_PURPLE_D,
    C_RED,
    C_RED_D,
    C_SILVER,
    C_TEAL,
    C_TEAL_D,
    C_WHITE,
    C_YELLOW,
    heatmap_color,
    largest_remainder_round,
    lerp_hex,
    make_brackets,
    make_embedding_table,
    make_gate_box,
    make_numeric_vector,
    make_vector_column,
    make_vocab_spectrum,
)


def _make_slab(
    width: float,
    height: float,
    color: str,
    n_rows: int = 4,
    n_cols: int = 4,
    fill_t: float = 0.16,
    stroke_width: float = 1.4,
) -> VGroup:
    """Sharp-corner 2D matrix slab with subtle etched grid lines."""
    outer = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, fill_t),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=stroke_width,
    )
    lines = VGroup()
    for r in range(1, n_rows):
        y = -height / 2.0 + r * (height / n_rows)
        lines.add(Line([-width / 2.0, y, 0.0], [width / 2.0, y, 0.0], color=color, stroke_width=0.7, stroke_opacity=0.45))
    for c in range(1, n_cols):
        x = -width / 2.0 + c * (width / n_cols)
        lines.add(Line([x, -height / 2.0, 0.0], [x, height / 2.0, 0.0], color=color, stroke_width=0.7, stroke_opacity=0.45))
    g = VGroup(outer, lines)
    g.outer = outer
    g.lines = lines
    return g


def _make_head_stack(
    width: float,
    height: float,
    colors: list[str],
    n_rows: int = 4,
    n_cols: int = 4,
    dx: float = 0.14,
    dy: float = 0.12,
) -> VGroup:
    """Stacked parallel head slices (back to front) to illustrate the nh batch axis."""
    stack = VGroup()
    n = len(colors)
    for i in range(n - 1, -1, -1):
        slab = _make_slab(
            width=width,
            height=height,
            color=colors[i],
            n_rows=n_rows,
            n_cols=n_cols,
            fill_t=0.14 if i == 0 else 0.08,
            stroke_width=1.5 if i == 0 else 1.0,
        )
        slab.shift(RIGHT * (i * dx) + UP * (i * dy))
        stack.add(slab)
    return stack


# ===========================================================================
# 9:a5 — Attention: scores, causal mask, softmax
# ===========================================================================
class Step9A5(BeatMovingCameraScene):
    step_id = "9:a5"
    step_title = "Attention: scores, causal mask, softmax"

    NARRATION = [
        # Chapter 1: Scaled Dot-Product Scores
        {
            "id": "a5_1a_qk",
            "narration": "With queries and keys shaped as B by n_h by T by h_s, we compute every head's attention scores in one batched multiply.",
            "pause": 0.25,
        },
        {
            "id": "a5_1b_matmul",
            "narration": "Transposing the last two axes of k lets q at k transpose produce a T by T score grid for all twelve heads in parallel.",
            "pause": 0.25,
        },
        {
            "id": "a5_1c_scale",
            "narration": "Dividing by the square root of head size sixty four scales each score by one eighth so softmax never saturates.",
            "pause": 0.35,
        },
        # Chapter 2: Causal Mask Across All Heads
        {
            "id": "a5_2a_bias",
            "narration": "Because GPT two is autoregressive, we slice the registered lower triangular bias buffer to the current sequence length T.",
            "pause": 0.25,
        },
        {
            "id": "a5_2b_mask",
            "narration": "Broadcasting over batch and heads, every entry above the diagonal where bias equals zero marks a forbidden future token.",
            "pause": 0.25,
        },
        {
            "id": "a5_2c_neginf",
            "narration": "Masked fill overwrites all future positions with negative infinity while preserving every past and present score.",
            "pause": 0.35,
        },
        # Chapter 3: Row-Wise Softmax Probabilities
        {
            "id": "a5_3a_exp",
            "narration": "Next, softmax along the last dimension exponentiates each row, sending negative infinity straight to exact zero.",
            "pause": 0.25,
        },
        {
            "id": "a5_3b_rows",
            "narration": "Every row now sums cleanly to one, turning raw affinities into a causal probability distribution over earlier tokens.",
            "pause": 0.25,
        },
        {
            "id": "a5_3c_dist",
            "narration": "For token t three, the attention weights tell this head exactly how much to read from each earlier token.",
            "pause": 0.35,
        },
        # Chapter 4: Weighted Sum of Values
        {
            "id": "a5_4a_vmat",
            "narration": "Finally, we multiply the T by T attention probabilities by the value tensor v of shape B by n_h by T by h_s.",
            "pause": 0.25,
        },
        {
            "id": "a5_4b_combine",
            "narration": "Each output token blends the past value rows according to its softmax weights, gathering context from across the sequence.",
            "pause": 0.25,
        },
        {
            "id": "a5_4c_out",
            "narration": "The result y holds all twelve head outputs in parallel with shape B by n_h by T by h_s, ready to be reassembled.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        raw_scores = [
            [12.8, 7.2, -4.0, 9.6],
            [6.4, 14.4, 8.0, -2.4],
            [-3.2, 9.6, 11.2, 6.4],
            [4.0, 11.2, 9.6, 12.8],
        ]
        scaled_scores = [[v / 8.0 for v in row] for row in raw_scores]

        probs: list[list[float]] = []
        for r in range(4):
            row_vals = [math.exp(scaled_scores[r][c]) for c in range(r + 1)]
            s = sum(row_vals)
            normed = [x / s for x in row_vals]
            rounded = largest_remainder_round(normed, decimals=2, target_sum=1.0)
            probs.append(rounded + [0.0] * (3 - r))

        # -------------------------------------------------------------------
        # CHAPTER 1: Scaled Dot-Product Scores
        # -------------------------------------------------------------------
        with self.chapter(
            "Scaled Dot-Product Scores",
            "Batched 4D matmul q @ k.transpose(-2, -1) / sqrt(hs) builds (B, nh, T, T) scores.",
            slug="ch1_scores",
        ):
            with self.microbeat("a5_1a_qk"):
                hdr = MathTex(
                    r"\text{att} = (q \,@\, k^{\top}) \cdot \frac{1}{\sqrt{h_s}}",
                    font_size=34,
                    color=C_BLUE,
                )
                self.set_header(hdr, y=3.34, run_time=self.cue_time(0.24, lo=0.22, hi=0.45))
                self.set_shape_badge(
                    r"n_h=12,\; h_s=64",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.18, hi=0.30),
                )

                q_stack = _make_head_stack(1.35, 1.85, [C_BLUE, C_TEAL, C_GOLD], n_rows=4, n_cols=3)
                q_stack.move_to([-4.65, 0.10, 0.0])
                q_lbl = MathTex(r"q", font_size=30, color=C_BLUE).next_to(q_stack, UP, buff=0.18)
                q_shp = MathTex(r"(B, n_h, T, h_s)", font_size=20, color=C_SILVER).next_to(q_stack, DOWN, buff=0.18)

                at_sym = MathTex(r"@", font_size=32, color=C_WHITE).move_to([-3.20, 0.10, 0.0])

                kt_stack = _make_head_stack(1.85, 1.35, [C_TEAL, C_BLUE, C_GOLD], n_rows=3, n_cols=4)
                kt_stack.move_to([-1.65, 0.10, 0.0])
                kt_lbl = MathTex(r"k^{\top}", font_size=30, color=C_TEAL).next_to(kt_stack, UP, buff=0.18)
                kt_shp = MathTex(r"(B, n_h, h_s, T)", font_size=20, color=C_SILVER).next_to(kt_stack, DOWN, buff=0.18)

                self.play(
                    FadeIn(q_stack, shift=RIGHT * 0.14),
                    FadeIn(q_lbl),
                    FadeIn(q_shp),
                    FadeIn(at_sym),
                    FadeIn(kt_stack, shift=LEFT * 0.14),
                    FadeIn(kt_lbl),
                    FadeIn(kt_shp),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a5_1b_matmul"):
                eq_sym = MathTex(r"=", font_size=32, color=C_WHITE).move_to([-0.15, 0.10, 0.0])

                # Back head echo frames behind the main AttentionGrid
                grid = AttentionGrid(4, cell_w=0.92, cell_h=0.56, gap=0.05)
                grid.move_to([2.65, 0.10, 0.0])

                back_heads = VGroup()
                for idx, col in [(2, C_GOLD), (1, C_TEAL)]:
                    echo = Rectangle(
                        width=grid.grid_group.width + 0.04,
                        height=grid.grid_group.height + 0.04,
                        fill_color=lerp_hex("#000000", col, 0.07),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.0,
                    )
                    echo.move_to(grid.grid_group.get_center() + RIGHT * (idx * 0.16) + UP * (idx * 0.14))
                    back_heads.add(echo)
                back_heads.set_z_index(-2)

                row_lbls = VGroup(
                    *[
                        MathTex(rf"t_{r}", font_size=20, color=C_BLUE).next_to(grid.rects[r][0], LEFT, buff=0.22)
                        for r in range(4)
                    ]
                )
                col_lbls = VGroup(
                    *[
                        MathTex(rf"t_{c}", font_size=20, color=C_TEAL).next_to(grid.rects[0][c], UP, buff=0.28)
                        for c in range(4)
                    ]
                )
                att_shp = MathTex(r"(B, n_h, T, T)", font_size=21, color=C_SILVER).next_to(grid, DOWN, buff=0.20)

                raw_txts = VGroup()
                rect_anims = []
                for r in range(4):
                    for c in range(4):
                        v = raw_scores[r][c]
                        fill = heatmap_color(v, vmin=-5.0, vmax=15.0, low="#131B26", high=C_BLUE_D)
                        rect_anims.append(grid.rects[r][c].animate.set_fill(fill, opacity=1.0))
                        t = grid.make_cell_label(r, c, f"{v:.1f}", color=C_WHITE, font_size=21)
                        raw_txts.add(t)

                self.play(
                    FadeIn(eq_sym),
                    FadeIn(back_heads),
                    FadeIn(grid),
                    FadeIn(row_lbls),
                    FadeIn(col_lbls),
                    FadeIn(att_shp),
                    *rect_anims,
                    LaggedStart(*[FadeIn(t) for t in raw_txts], lag_ratio=0.03),
                    run_time=self.cue_time(0.80, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("a5_1c_scale"):
                scale_tag = MathTex(
                    r"\times \frac{1}{\sqrt{64}} = \times \frac{1}{8}",
                    font_size=26,
                    color=C_YELLOW,
                ).move_to([2.65, -2.55, 0.0])

                scaled_txts = VGroup()
                scaled_anims = []
                for r in range(4):
                    for c in range(4):
                        v = scaled_scores[r][c]
                        fill = heatmap_color(v, vmin=-0.8, vmax=2.0, low="#131B26", high=C_BLUE_D)
                        scaled_anims.append(grid.rects[r][c].animate.set_fill(fill, opacity=1.0))
                        t = grid.make_cell_label(r, c, f"{v:.2f}", color=C_WHITE, font_size=21)
                        scaled_txts.add(t)

                self.play(
                    FadeIn(scale_tag, shift=UP * 0.12),
                    FadeOut(raw_txts),
                    *scaled_anims,
                    FadeIn(scaled_txts),
                    run_time=self.cue_time(0.78, lo=0.40, hi=2.00),
                    rate_func=smooth,
                )

                left_qk = VGroup(q_stack, q_lbl, q_shp, at_sym, kt_stack, kt_lbl, kt_shp, eq_sym)

        # -------------------------------------------------------------------
        # CHAPTER 2: Causal Mask Across All Heads
        # -------------------------------------------------------------------
        with self.chapter(
            "Causal Mask Across All Heads",
            "self.bias[:, :, :T, :T] == 0 masks every future token with -inf across all heads.",
            slug="ch2_mask",
        ):
            with self.microbeat("a5_2a_bias"):
                hdr2 = MathTex(
                    r"\text{att.masked\_fill}(\text{bias}[:,:,:T,:T] == 0,\; -\infty)",
                    font_size=31,
                    color=C_RED,
                )
                self.set_header(hdr2, y=3.34, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                bias_grid = AttentionGrid(4, cell_w=0.72, cell_h=0.50, gap=0.04)
                bias_grid.move_to([-3.25, 0.10, 0.0])
                bias_title = MathTex(r"\text{self.bias}[:,:,:T,:T]", font_size=24, color=C_GOLD).next_to(
                    bias_grid, UP, buff=0.18
                )
                bias_shp = MathTex(r"(1, 1, T, T)\;\text{broadcasts}", font_size=20, color=C_SILVER).next_to(
                    bias_grid, DOWN, buff=0.18
                )

                bias_txts = VGroup()
                for r in range(4):
                    for c in range(4):
                        is_past = c <= r
                        bias_grid.rects[r][c].set_fill(
                            lerp_hex("#000000", C_GREEN if is_past else C_RED, 0.22),
                            opacity=1.0,
                        )
                        bias_grid.rects[r][c].set_stroke(C_GREEN if is_past else C_RED, width=1.1)
                        lbl = bias_grid.make_cell_label(
                            r,
                            c,
                            "1" if is_past else "0",
                            color=C_GREEN if is_past else C_RED,
                            font_size=21,
                        )
                        bias_txts.add(lbl)

                self.play(
                    FadeOut(left_qk),
                    FadeOut(scale_tag),
                    FadeIn(bias_grid, shift=RIGHT * 0.15),
                    FadeIn(bias_title),
                    FadeIn(bias_shp),
                    FadeIn(bias_txts),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a5_2b_mask"):
                mask_arrow = Arrow(
                    bias_grid.get_right() + RIGHT * 0.18,
                    grid.get_left() + LEFT * 0.65,
                    color=C_RED,
                    stroke_width=2.6,
                    buff=0.0,
                )
                mask_arrow_lbl = MathTex(r"\text{bias} == 0", font_size=21, color=C_RED).next_to(
                    mask_arrow, UP, buff=0.10
                )

                future_boxes = VGroup()
                future_anims = []
                for r in range(4):
                    for c in range(r + 1, 4):
                        future_anims.append(
                            grid.rects[r][c].animate.set_stroke(C_RED, width=2.0).set_fill(C_RED_D, opacity=0.85)
                        )
                        future_boxes.add(
                            SurroundingRectangle(bias_grid.rects[r][c], color=C_RED, buff=0.02, stroke_width=1.5)
                        )

                self.play(
                    GrowArrow(mask_arrow),
                    FadeIn(mask_arrow_lbl),
                    LaggedStart(*[Create(fb) for fb in future_boxes], lag_ratio=0.08),
                    *future_anims,
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a5_2c_neginf"):
                # Replace upper-triangle text with -inf
                to_fade_out = VGroup()
                neginf_txts = VGroup()
                kept_txts = VGroup()
                idx_flat = 0
                for r in range(4):
                    for c in range(4):
                        cell_txt = scaled_txts[idx_flat]
                        idx_flat += 1
                        if c > r:
                            to_fade_out.add(cell_txt)
                            ni = grid.make_cell_label(r, c, r"-\infty", color=C_RED, font_size=22)
                            neginf_txts.add(ni)
                        else:
                            kept_txts.add(cell_txt)

                self.play(
                    FadeOut(to_fade_out),
                    FadeIn(neginf_txts),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )
                bias_panel = VGroup(bias_grid, bias_title, bias_shp, bias_txts, future_boxes, mask_arrow, mask_arrow_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 3: Row-Wise Softmax Probabilities
        # -------------------------------------------------------------------
        with self.chapter(
            "Row-Wise Softmax Probabilities",
            "F.softmax(att, dim=-1) zeroes out -inf and turns each row into a distribution.",
            slug="ch3_softmax",
        ):
            with self.microbeat("a5_3a_exp"):
                hdr3 = MathTex(
                    r"\text{att} = \operatorname{softmax}(\text{att},\; \text{dim}=-1)",
                    font_size=34,
                    color=C_TEAL,
                )
                self.set_header(hdr3, y=3.34, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                att_grp = VGroup(back_heads, grid, row_lbls, col_lbls, att_shp, kept_txts, neginf_txts)

                exp_note = MathTex(r"e^{-\infty} = 0", font_size=28, color=C_TEAL).move_to([3.35, 1.95, 0.0])

                self.play(
                    FadeOut(bias_panel),
                    att_grp.animate.shift(LEFT * 4.95),
                    run_time=self.cue_time(0.42, lo=0.28, hi=0.80),
                    rate_func=smooth,
                )
                # Build zero_anims and zero_txts AFTER shifting att_grp so rects stay in place!
                zero_txts = VGroup()
                zero_anims = []
                for r in range(4):
                    for c in range(r + 1, 4):
                        zero_anims.append(
                            grid.rects[r][c].animate.set_fill("#090C11", opacity=1.0).set_stroke(C_DIM, width=0.9)
                        )
                        zero_txts.add(grid.make_cell_label(r, c, "0", color=C_GREY, font_size=20))

                self.play(
                    FadeIn(exp_note, shift=DOWN * 0.10),
                    FadeOut(neginf_txts),
                    *zero_anims,
                    FadeIn(zero_txts),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("a5_3b_rows"):
                prob_txts = VGroup()
                prob_anims = []
                row_sums = VGroup()
                for r in range(4):
                    for c in range(r + 1):
                        p = probs[r][c]
                        fill = heatmap_color(p, vmin=0.0, vmax=1.0, low="#101B24", high=C_TEAL_D)
                        prob_anims.append(grid.rects[r][c].animate.set_fill(fill, opacity=1.0))
                        pt = grid.make_cell_label(r, c, f"{p:.2f}", color=C_WHITE, font_size=21)
                        prob_txts.add(pt)
                    s_lbl = MathTex(r"\Sigma=1.00", font_size=19, color=C_GREEN).next_to(
                        grid.rects[r][3], RIGHT, buff=0.28
                    )
                    row_sums.add(s_lbl)

                self.play(
                    FadeOut(kept_txts),
                    *prob_anims,
                    FadeIn(prob_txts),
                    LaggedStart(*[FadeIn(s, shift=RIGHT * 0.08) for s in row_sums], lag_ratio=0.14),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a5_3c_dist"):
                row3_hi = SurroundingRectangle(
                    VGroup(*[grid.rects[3][c] for c in range(4)]),
                    color=C_YELLOW,
                    buff=0.05,
                    stroke_width=2.0,
                )

                # Sharp-corner bar chart for row t_3 distribution on the right
                bar_title = MathTex(r"\text{Row } t_3 \text{ weights (sum } = 1.00\text{)}", font_size=23, color=C_YELLOW)
                bar_title.move_to([3.35, 1.15, 0.0])
                bars_grp = VGroup()
                for c in range(4):
                    p = probs[3][c]
                    bw = max(0.24, p * 4.4)
                    tok_l = MathTex(rf"t_{c}", font_size=21, color=C_SILVER)
                    bar = Rectangle(
                        width=bw,
                        height=0.34,
                        fill_color=lerp_hex("#000000", C_TEAL if c < 3 else C_YELLOW, 0.72),
                        fill_opacity=1.0,
                        stroke_color=C_TEAL if c < 3 else C_YELLOW,
                        stroke_width=1.4,
                    )
                    val_l = MathTex(f"{p:.2f}", font_size=20, color=C_WHITE)
                    y_row = 0.50 - c * 0.52
                    tok_l.move_to([1.55, y_row, 0.0])
                    bar.move_to([2.00 + bw / 2.0, y_row, 0.0])
                    val_l.next_to(bar, RIGHT, buff=0.14)
                    bars_grp.add(VGroup(tok_l, bar, val_l))

                self.play(
                    Create(row3_hi),
                    FadeIn(bar_title),
                    LaggedStart(*[FadeIn(b, shift=RIGHT * 0.10) for b in bars_grp], lag_ratio=0.14),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )
                ch3_right = VGroup(exp_note, bar_title, bars_grp, row_sums)

        # -------------------------------------------------------------------
        # CHAPTER 4: Weighted Sum of Values
        # -------------------------------------------------------------------
        with self.chapter(
            "Weighted Sum of Values",
            "y = att @ v blends past value rows into (B, nh, T, hs) outputs.",
            slug="ch4_values",
        ):
            with self.microbeat("a5_4a_vmat"):
                hdr4 = MathTex(r"y = \text{att} \,@\, v", font_size=34, color=C_GOLD)
                self.set_header(hdr4, y=3.34, run_time=self.cue_time(0.22, lo=0.20, hi=0.40))
                self.set_shape_badge(
                    r"(B, n_h, T, T) \times (B, n_h, T, h_s) \to (B, n_h, T, h_s)",
                    color=C_GOLD,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.32),
                )

                att_all = VGroup(back_heads, grid, row_lbls, col_lbls, att_shp, prob_txts, zero_txts, row3_hi)

                v_grid = AttentionGrid(4, n_cols=3, cell_w=0.52, cell_h=0.48, gap=0.04)
                v_grid.move_to([0.65, 0.10, 0.0])
                row_cols = [C_BLUE, C_TEAL, C_PURPLE, C_GOLD]
                for r in range(4):
                    for c in range(3):
                        v_grid.rects[r][c].set_fill(lerp_hex("#000000", row_cols[r], 0.34), opacity=1.0)
                        v_grid.rects[r][c].set_stroke(row_cols[r], width=1.0)
                v_lbl = MathTex(r"v", font_size=28, color=C_GOLD).next_to(v_grid, UP, buff=0.16)
                v_shp = MathTex(r"(B, n_h, T, h_s)", font_size=19, color=C_SILVER).next_to(v_grid, DOWN, buff=0.18)

                at2 = MathTex(r"@", font_size=30, color=C_WHITE).move_to([-1.10, 0.10, 0.0])

                self.play(
                    FadeOut(ch3_right),
                    att_all.animate.scale(0.80).move_to([-3.75, 0.05, 0.0]),
                    FadeIn(at2),
                    FadeIn(v_grid, shift=LEFT * 0.12),
                    FadeIn(v_lbl),
                    FadeIn(v_shp),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a5_4b_combine"):
                eq2 = MathTex(r"=", font_size=30, color=C_WHITE).move_to([2.45, 0.95, 0.0])
                y_grid = AttentionGrid(4, n_cols=3, cell_w=0.52, cell_h=0.48, gap=0.04)
                y_grid.move_to([4.25, 0.10, 0.0])
                for r in range(4):
                    for c in range(3):
                        blend = lerp_hex(C_TEAL, C_GOLD, r / 3.0)
                        y_grid.rects[r][c].set_fill(lerp_hex("#000000", blend, 0.36), opacity=1.0)
                        y_grid.rects[r][c].set_stroke(blend, width=1.1)
                y_lbl = MathTex(r"y", font_size=28, color=C_GREEN).next_to(y_grid, UP, buff=0.28)
                y_shp = MathTex(r"(B, n_h, T, h_s)", font_size=19, color=C_GREEN).next_to(y_grid, DOWN, buff=0.18)

                # Weighted blending lines from v rows into y row 3
                blend_lines = VGroup()
                for r in range(4):
                    w = probs[3][r]
                    ln = Line(
                        v_grid.rects[r][2].get_right() + RIGHT * 0.12,
                        y_grid.rects[3][0].get_left() + LEFT * 0.12,
                        color=C_YELLOW if r == 3 else C_TEAL,
                        stroke_width=1.0 + 3.2 * w,
                        stroke_opacity=0.45 + 0.55 * w,
                    )
                    blend_lines.add(ln)

                y_row3_hi = SurroundingRectangle(
                    VGroup(*[y_grid.rects[3][c] for c in range(3)]),
                    color=C_YELLOW,
                    buff=0.04,
                    stroke_width=1.8,
                )

                self.play(
                    FadeIn(eq2),
                    FadeIn(y_grid, shift=RIGHT * 0.10),
                    FadeIn(y_lbl),
                    FadeIn(y_shp),
                    LaggedStart(*[Create(ln) for ln in blend_lines], lag_ratio=0.12),
                    Create(y_row3_hi),
                    run_time=self.cue_time(0.80, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a5_4c_out"):
                y_back = VGroup()
                for idx, col in [(2, C_GOLD), (1, C_TEAL)]:
                    ec = Rectangle(
                        width=y_grid.grid_group.width + 0.04,
                        height=y_grid.grid_group.height + 0.04,
                        fill_color=lerp_hex("#000000", col, 0.08),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.0,
                    )
                    ec.move_to(y_grid.grid_group.get_center() + RIGHT * (idx * 0.14) + UP * (idx * 0.12))
                    y_back.add(ec)
                y_back.set_z_index(-2)

                summary = MathTex(
                    r"\text{All } 12 \text{ heads computed in parallel} \;\to\; y \in \mathbb{R}^{B \times n_h \times T \times h_s}",
                    font_size=24,
                    color=C_GREEN,
                ).move_to([0.0, -2.68, 0.0])

                self.play(
                    FadeIn(y_back),
                    ShowPassingFlash(blend_lines.copy().set_color(C_YELLOW), time_width=0.45),
                    FadeIn(summary, shift=UP * 0.12),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
        self.finish(tail=0.45)


# ===========================================================================
# 9:a6 — Attention: join the heads, project out
# ===========================================================================
class Step9A6(BeatMovingCameraScene):
    step_id = "9:a6"
    step_title = "Attention: join the heads, project out"

    NARRATION = [
        # Chapter 1: Swap Heads and Time
        {
            "id": "a6_1a_input",
            "narration": "After multiplying attention weights by values, y has shape B by n_h by T by h_s, grouped head by head.",
            "pause": 0.25,
        },
        {
            "id": "a6_1b_transpose",
            "narration": "Calling transpose one comma two swaps the head and time axes so each token owns its head slices together.",
            "pause": 0.25,
        },
        {
            "id": "a6_1c_layout",
            "narration": "Logically the shape is now B by T by n_h by h_s, but transpose never moves a single byte in memory.",
            "pause": 0.35,
        },
        # Chapter 2: Why contiguous() Matters
        {
            "id": "a6_2a_memory",
            "narration": "In physical RAM, the elements are still stored head by head, so one token's head slices sit far apart.",
            "pause": 0.25,
        },
        {
            "id": "a6_2b_stride",
            "narration": "Calling view directly on a transposed tensor crashes because view requires a single contiguous block of memory.",
            "pause": 0.25,
        },
        {
            "id": "a6_2c_copy",
            "narration": "Calling contiguous packs every token's head slices right next to each other in a fresh memory buffer.",
            "pause": 0.35,
        },
        # Chapter 3: Concatenate With view(B, T, C)
        {
            "id": "a6_3a_view",
            "narration": "Now view B comma T comma C flattens n_h times h_s back into C with zero additional memory copy.",
            "pause": 0.25,
        },
        {
            "id": "a6_3b_concat",
            "narration": "All twelve sixty four dimensional head outputs sit side by side inside one seven hundred sixty eight channel vector.",
            "pause": 0.25,
        },
        {
            "id": "a6_3c_isolated",
            "narration": "Yet right after concatenation, each head still occupies its own isolated slice of channels without mixing.",
            "pause": 0.35,
        },
        # Chapter 4: Cross-Head Mixing via self.c_proj
        {
            "id": "a6_4a_proj",
            "narration": "The final linear layer c_proj multiplies by a C by C weight matrix to combine information across every head.",
            "pause": 0.25,
        },
        {
            "id": "a6_4b_mix",
            "narration": "Every output channel can now read from head zero, head one, and every other head simultaneously.",
            "pause": 0.25,
        },
        {
            "id": "a6_4c_residual",
            "narration": "With shape B by T by C restored, y leaves attention ready to be added straight back into the residual stream.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        head_cols = [C_BLUE, C_TEAL, C_GOLD]
        n_heads = 3
        n_toks = 3

        def _make_cell(h: int, t: int, w: float = 0.88, h_box: float = 0.44) -> VGroup:
            box = Rectangle(
                width=w,
                height=h_box,
                fill_color=lerp_hex("#000000", head_cols[h], 0.26),
                fill_opacity=1.0,
                stroke_color=head_cols[h],
                stroke_width=1.4,
            )
            lbl = MathTex(rf"H_{h} t_{t}", font_size=20, color=C_WHITE).move_to(box)
            return VGroup(box, lbl)

        # -------------------------------------------------------------------
        # CHAPTER 1: Swap Heads and Time
        # -------------------------------------------------------------------
        with self.chapter(
            "Swap Heads and Time",
            "y.transpose(1, 2) regroups (B, nh, T, hs) into (B, T, nh, hs).",
            slug="ch1_transpose",
        ):
            with self.microbeat("a6_1a_input"):
                hdr = MathTex(
                    r"y.\text{transpose}(1, 2) \;:\; (B, n_h, T, h_s) \to (B, T, n_h, h_s)",
                    font_size=31,
                    color=C_BLUE,
                )
                self.set_header(hdr, y=3.34, run_time=self.cue_time(0.24, lo=0.22, hi=0.45))
                self.set_shape_badge(r"(B, n_h, T, h_s)", color=C_BLUE, run_time=self.cue_time(0.18, lo=0.18, hi=0.30))

                # 3 head groups arranged horizontally, each with T=3 token rows
                cells: list[list[VGroup]] = [[_make_cell(h, t) for t in range(n_toks)] for h in range(n_heads)]
                head_titles = VGroup()
                head_frames = VGroup()
                for h in range(n_heads):
                    col_grp = VGroup(*[cells[h][t] for t in range(n_toks)]).arrange(DOWN, buff=0.10)
                    col_grp.move_to([-3.2 + h * 3.2, 0.25, 0.0])
                    fr = SurroundingRectangle(col_grp, color=head_cols[h], buff=0.12, stroke_width=1.3)
                    tt = MathTex(rf"\text{{Head}}\; {h}", font_size=23, color=head_cols[h]).next_to(fr, UP, buff=0.14)
                    head_frames.add(fr)
                    head_titles.add(tt)

                all_cells = VGroup(*[cells[h][t] for h in range(n_heads) for t in range(n_toks)])
                self.play(
                    LaggedStart(*[FadeIn(fr) for fr in head_frames], lag_ratio=0.15),
                    FadeIn(head_titles),
                    LaggedStart(*[FadeIn(c, shift=UP * 0.10) for c in all_cells], lag_ratio=0.06),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a6_1b_transpose"):
                # Target: 3 token rows (t_0, t_1, t_2), each having H_0, H_1, H_2 side by side
                move_anims = []
                tok_labels = VGroup()
                for t in range(n_toks):
                    y_pos = 1.15 - t * 0.92
                    tl = MathTex(rf"\text{{Token}}\; t_{t}", font_size=22, color=C_SILVER).move_to([-3.25, y_pos, 0.0])
                    tok_labels.add(tl)
                    for h in range(n_heads):
                        x_pos = -1.20 + h * 1.25
                        move_anims.append(cells[h][t].animate.move_to([x_pos, y_pos, 0.0]))

                self.play(
                    FadeOut(head_frames),
                    FadeOut(head_titles),
                    *move_anims,
                    FadeIn(tok_labels, shift=RIGHT * 0.12),
                    run_time=self.cue_time(0.80, lo=0.40, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("a6_1c_layout"):
                self.set_shape_badge(r"(B, T, n_h, h_s)", color=C_GOLD, run_time=self.cue_time(0.22, lo=0.18, hi=0.35))
                row_frames = VGroup()
                for t in range(n_toks):
                    rf = SurroundingRectangle(
                        VGroup(*[cells[h][t] for h in range(n_heads)]),
                        color=C_SILVER,
                        buff=0.08,
                        stroke_width=1.2,
                    )
                    row_frames.add(rf)
                meta_note = MathTex(
                    r"\text{Logical shape updated — RAM order unchanged!}",
                    font_size=24,
                    color=C_GOLD,
                ).move_to([0.0, -2.42, 0.0])

                self.play(
                    LaggedStart(*[Create(rf) for rf in row_frames], lag_ratio=0.14),
                    FadeIn(meta_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )
                ch1_view = VGroup(all_cells, tok_labels, row_frames, meta_note)

        # -------------------------------------------------------------------
        # CHAPTER 2: Why .contiguous() Matters
        # -------------------------------------------------------------------
        with self.chapter(
            "Why contiguous() Matters",
            "Transposed memory is strided; contiguous() packs token slices for .view().",
            slug="ch2_contiguous",
        ):
            with self.microbeat("a6_2a_memory"):
                hdr2 = MathTex(
                    r"y.\text{transpose}(1, 2).\text{contiguous}()",
                    font_size=34,
                    color=C_RED,
                )
                self.set_header(hdr2, y=3.34, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                ram_lbl = MathTex(r"\text{Physical RAM (head-major, strided):}", font_size=22, color=C_SILVER)
                ram_lbl.move_to([-3.35, 1.85, 0.0])

                # 9 cells in head-major order: H0t0, H0t1, H0t2, H1t0, H1t1, H1t2, H2t0, H2t1, H2t2
                old_ram = VGroup()
                for h in range(n_heads):
                    for t in range(n_toks):
                        c = _make_cell(h, t, w=1.08, h_box=0.52)
                        old_ram.add(c)
                old_ram.arrange(RIGHT, buff=0.08).move_to([0.0, 1.12, 0.0])

                self.play(
                    FadeOut(ch1_view),
                    FadeIn(ram_lbl),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.08) for c in old_ram], lag_ratio=0.06),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a6_2b_stride"):
                # Highlight t_0 cells at indices 0, 3, 6 with red stride jump arcs
                t0_indices = [0, 3, 6]
                t0_hi = VGroup(*[SurroundingRectangle(old_ram[i], color=C_RED, buff=0.03, stroke_width=2.0) for i in t0_indices])
                arc1 = CurvedArrow(
                    old_ram[0].get_top() + UP * 0.05,
                    old_ram[3].get_top() + UP * 0.05,
                    angle=-0.45,
                    color=C_RED,
                    stroke_width=2.2,
                )
                arc2 = CurvedArrow(
                    old_ram[3].get_top() + UP * 0.05,
                    old_ram[6].get_top() + UP * 0.05,
                    angle=-0.45,
                    color=C_RED,
                    stroke_width=2.2,
                )
                err_box = Rectangle(
                    width=8.60,
                    height=0.62,
                    fill_color=lerp_hex("#000000", C_RED, 0.18),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.6,
                ).move_to([0.0, -0.25, 0.0])
                err_txt = MathTex(
                    r"\text{.view}(B, T, C) \;\Rightarrow\; \text{RuntimeError: tensor is not contiguous}",
                    font_size=23,
                    color=C_RED,
                ).move_to(err_box)

                self.play(
                    Create(t0_hi),
                    Create(arc1),
                    Create(arc2),
                    FadeIn(err_box),
                    Write(err_txt),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a6_2c_copy"):
                new_lbl = MathTex(r"\text{After .contiguous() (token-major RAM):}", font_size=22, color=C_GREEN)
                new_lbl.move_to([-3.25, -0.95, 0.0])

                # 9 cells in token-major order: H0t0, H1t0, H2t0 | H0t1, H1t1, H2t1 | H0t2, H1t2, H2t2
                new_ram = VGroup()
                for t in range(n_toks):
                    for h in range(n_heads):
                        c = _make_cell(h, t, w=1.08, h_box=0.52)
                        new_ram.add(c)
                new_ram.arrange(RIGHT, buff=0.08).move_to([0.0, -1.68, 0.0])

                # Group brackets under each token's contiguous chunk
                tok_braces = VGroup()
                for t in range(n_toks):
                    chunk = VGroup(new_ram[t * 3], new_ram[t * 3 + 1], new_ram[t * 3 + 2])
                    ul = Line(
                        chunk.get_left() + DOWN * 0.36,
                        chunk.get_right() + DOWN * 0.36,
                        color=C_GREEN,
                        stroke_width=2.0,
                    )
                    lbl = MathTex(rf"t_{t}\text{{ contiguous}}", font_size=19, color=C_GREEN).next_to(ul, DOWN, buff=0.08)
                    tok_braces.add(VGroup(ul, lbl))

                self.play(
                    FadeOut(err_box),
                    FadeOut(err_txt),
                    FadeOut(arc1),
                    FadeOut(arc2),
                    FadeOut(t0_hi),
                    FadeIn(new_lbl),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.14) for c in new_ram], lag_ratio=0.06),
                    FadeIn(tok_braces),
                    run_time=self.cue_time(0.80, lo=0.40, hi=2.00),
                    rate_func=smooth,
                )
                ch2_top = VGroup(ram_lbl, old_ram, new_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 3: Concatenate With .view(B, T, C)
        # -------------------------------------------------------------------
        with self.chapter(
            "Concatenate With view(B, T, C)",
            "view(B, T, C) stitches all nh head slices side by side with zero copy.",
            slug="ch3_view",
        ):
            with self.microbeat("a6_3a_view"):
                hdr3 = MathTex(
                    r"y = y.\text{view}(B, T, C) \quad (C = n_h \cdot h_s = 768)",
                    font_size=32,
                    color=C_TEAL,
                )
                self.set_header(hdr3, y=3.34, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"(B, T, C) = (B, T, 768)", color=C_TEAL, run_time=self.cue_time(0.18, lo=0.18, hi=0.30))

                # Stack the 3 contiguous token rows vertically into a (T, C) matrix
                stack_anims = []
                row_lbls3 = VGroup()
                for t in range(n_toks):
                    y_pos = 1.05 - t * 0.88
                    rl = MathTex(rf"t_{t}", font_size=23, color=C_SILVER).move_to([-2.45, y_pos, 0.0])
                    row_lbls3.add(rl)
                    for h in range(n_heads):
                        idx = t * 3 + h
                        x_pos = -1.25 + h * 1.12
                        stack_anims.append(new_ram[idx].animate.move_to([x_pos, y_pos, 0.0]))

                self.play(
                    FadeOut(ch2_top),
                    FadeOut(tok_braces),
                    *stack_anims,
                    FadeIn(row_lbls3),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a6_3b_concat"):
                # Close the gaps between head slices inside each token row
                tight_anims = []
                for t in range(n_toks):
                    y_pos = 1.05 - t * 0.88
                    for h in range(n_heads):
                        idx = t * 3 + h
                        x_pos = -1.08 + h * 1.08
                        tight_anims.append(new_ram[idx].animate.move_to([x_pos, y_pos, 0.0]))

                outer_brackets = make_brackets(
                    Rectangle(width=3.24, height=2.36).move_to([0.0, 0.17, 0.0]),
                    color=C_TEAL,
                    buff=0.12,
                    tick=0.12,
                )
                dim_note = MathTex(
                    r"\underbrace{64}_{H_0} + \underbrace{64}_{H_1} + \cdots + \underbrace{64}_{H_{11}} = 768",
                    font_size=23,
                    color=C_SILVER,
                ).move_to([0.0, -2.05, 0.0])

                self.play(
                    *tight_anims,
                    Create(outer_brackets),
                    FadeIn(dim_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a6_3c_isolated"):
                # Show vertical dashed barriers between head subspaces
                div1 = DashedLine([-0.54, 1.55, 0.0], [-0.54, -1.22, 0.0], color=C_YELLOW, stroke_width=2.0)
                div2 = DashedLine([0.54, 1.55, 0.0], [0.54, -1.22, 0.0], color=C_YELLOW, stroke_width=2.0)
                iso_lbl = MathTex(
                    r"\text{Heads are concatenated, not yet mixed!}",
                    font_size=24,
                    color=C_YELLOW,
                ).move_to([0.0, 2.08, 0.0])

                self.play(
                    Create(div1),
                    Create(div2),
                    FadeIn(iso_lbl, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )
                concat_mat = VGroup(new_ram, row_lbls3, outer_brackets)

        # -------------------------------------------------------------------
        # CHAPTER 4: Cross-Head Mixing via self.c_proj
        # -------------------------------------------------------------------
        with self.chapter(
            "Cross-Head Mixing via c_proj",
            "self.c_proj(y) applies a C x C linear map to blend all head subspaces.",
            slug="ch4_cproj",
        ):
            with self.microbeat("a6_4a_proj"):
                hdr4 = MathTex(
                    r"y = \text{self.c\_proj}(y) \quad (768 \to 768)",
                    font_size=34,
                    color=C_GREEN,
                )
                self.set_header(hdr4, y=3.34, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                cproj_box = make_gate_box(r"\text{c\_proj}", r"768 \times 768", color=C_PURPLE, width=2.25, height=1.35)
                cproj_box.move_to([0.55, 0.15, 0.0])

                arr_in = Arrow(
                    [-1.65, 0.15, 0.0],
                    cproj_box.get_left() + LEFT * 0.10,
                    color=C_SILVER,
                    stroke_width=2.4,
                    buff=0.0,
                )

                self.play(
                    FadeOut(div1),
                    FadeOut(div2),
                    FadeOut(iso_lbl),
                    FadeOut(dim_note),
                    concat_mat.animate.scale(0.76).move_to([-3.65, 0.15, 0.0]),
                    GrowArrow(arr_in),
                    FadeIn(cproj_box, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a6_4b_mix"):
                # Output blended (T, C) matrix on the right
                out_grid = AttentionGrid(3, n_cols=3, cell_w=0.80, cell_h=0.44, gap=0.04)
                out_grid.move_to([4.15, 0.15, 0.0])
                for r in range(3):
                    for c in range(3):
                        blended = lerp_hex(C_GREEN, C_TEAL, (r + c) / 4.0)
                        out_grid.rects[r][c].set_fill(lerp_hex("#000000", blended, 0.36), opacity=1.0)
                        out_grid.rects[r][c].set_stroke(blended, width=1.1)

                arr_out = Arrow(
                    cproj_box.get_right() + RIGHT * 0.10,
                    out_grid.get_left() + LEFT * 0.14,
                    color=C_GREEN,
                    stroke_width=2.4,
                    buff=0.0,
                )

                # Cross-head mixing rays inside/around c_proj
                mix_rays = VGroup()
                for i in range(3):
                    for j in range(3):
                        y0 = 0.50 - i * 0.35
                        y1 = 0.50 - j * 0.35
                        ray = Line(
                            cproj_box.get_left() + RIGHT * 0.10 + UP * (y0 - 0.15),
                            cproj_box.get_right() + LEFT * 0.10 + UP * (y1 - 0.15),
                            color=head_cols[i],
                            stroke_width=1.1,
                            stroke_opacity=0.42,
                        )
                        mix_rays.add(ray)

                self.play(
                    Create(mix_rays),
                    GrowArrow(arr_out),
                    FadeIn(out_grid, shift=RIGHT * 0.12),
                    run_time=self.cue_time(0.80, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a6_4c_residual"):
                out_lbl = MathTex(r"y \in \mathbb{R}^{B \times T \times C}", font_size=24, color=C_GREEN).next_to(
                    out_grid, DOWN, buff=0.20
                )
                res_note = MathTex(
                    r"x \leftarrow x + \text{attn}(\text{ln\_1}(x))",
                    font_size=26,
                    color=C_GREEN,
                ).move_to([0.0, -2.52, 0.0])

                self.play(
                    FadeIn(out_lbl),
                    ShowPassingFlash(mix_rays.copy().set_color(C_YELLOW), time_width=0.45),
                    FadeIn(res_note, shift=UP * 0.12),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
        self.finish(tail=0.45)


# ===========================================================================
# 9:a7 — Forward: token plus position embeddings
# ===========================================================================
class Step9A7(BeatMovingCameraScene):
    step_id = "9:a7"
    step_title = "Forward: token plus position embeddings"

    NARRATION = [
        # Chapter 1: Input Batch and Context Guard
        {
            "id": "a7_1a_idx",
            "narration": "GPT forward begins with an integer tensor idx of shape B by T holding BPE token IDs for every sequence.",
            "pause": 0.25,
        },
        {
            "id": "a7_1b_assert",
            "narration": "First we assert that T is at most block size one thousand twenty four so position indices never overflow the table.",
            "pause": 0.25,
        },
        {
            "id": "a7_1c_arange",
            "narration": "Next, torch dot arange creates positions zero through T minus one directly on the same device as idx.",
            "pause": 0.35,
        },
        # Chapter 2: Token Embedding Lookup wte(idx)
        {
            "id": "a7_2a_wte",
            "narration": "The token embedding table wte stores fifty thousand two hundred fifty seven learned vectors of width seven hundred sixty eight.",
            "pause": 0.25,
        },
        {
            "id": "a7_2b_lookup",
            "narration": "Passing idx into wte replaces each integer token ID with its corresponding row from the vocabulary table.",
            "pause": 0.25,
        },
        {
            "id": "a7_2c_tokshape",
            "narration": "This lookup expands the two dimensional index batch into tok_emb of shape B by T by C.",
            "pause": 0.35,
        },
        # Chapter 3: Position Embedding Lookup wpe(pos)
        {
            "id": "a7_3a_wpe",
            "narration": "Because self attention has no built in sense of order, wpe stores one learned vector for each position up to block size.",
            "pause": 0.25,
        },
        {
            "id": "a7_3b_poslookup",
            "narration": "Passing pos into wpe fetches rows zero through T minus one to encode where each token sits in the sequence.",
            "pause": 0.25,
        },
        {
            "id": "a7_3c_posshape",
            "narration": "Notice that pos_emb has shape T by C with no batch dimension because every sequence shares the same positions.",
            "pause": 0.35,
        },
        # Chapter 4: Broadcasting Addition tok_emb + pos_emb
        {
            "id": "a7_4a_broadcast",
            "narration": "When we compute x equals tok_emb plus pos_emb, PyTorch broadcasts pos_emb across the batch dimension B automatically.",
            "pause": 0.25,
        },
        {
            "id": "a7_4b_sum",
            "narration": "Each position vector adds elementwise into every sequence's token vector, fusing identity and location into one representation.",
            "pause": 0.25,
        },
        {
            "id": "a7_4c_same_tok",
            "narration": "Even if the exact same token ID appears twice, distinct position vectors ensure the Transformer treats each place differently.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Input Batch & Context Guard
        # -------------------------------------------------------------------
        with self.chapter(
            "Input Batch and Context Guard",
            "idx (B, T) checks T <= block_size and builds pos = torch.arange(0, T).",
            slug="ch1_idx",
        ):
            with self.microbeat("a7_1a_idx"):
                hdr = MathTex(
                    r"\text{idx} \in \mathbb{Z}^{B \times T} \quad (B=2,\; T=4)",
                    font_size=34,
                    color=C_BLUE,
                )
                self.set_header(hdr, y=3.34, run_time=self.cue_time(0.24, lo=0.22, hi=0.45))
                self.set_shape_badge(r"\text{idx}: (B, T)", color=C_BLUE, run_time=self.cue_time(0.18, lo=0.18, hi=0.30))

                idx_grid = AttentionGrid(2, n_cols=4, cell_w=1.22, cell_h=0.58, gap=0.05)
                idx_grid.move_to([0.0, 1.15, 0.0])
                token_ids = [
                    [15496, 11, 314, 1101],
                    [464, 2068, 318, 257],
                ]
                id_txts = VGroup()
                for r in range(2):
                    for c in range(4):
                        idx_grid.rects[r][c].set_fill(lerp_hex("#000000", C_BLUE, 0.16), opacity=1.0)
                        idx_grid.rects[r][c].set_stroke(C_BLUE, width=1.1)
                        id_txts.add(idx_grid.make_cell_label(r, c, str(token_ids[r][c]), color=C_WHITE, font_size=22))
                b_lbls = VGroup(
                    MathTex(r"b=0", font_size=21, color=C_SILVER).next_to(idx_grid.rects[0][0], LEFT, buff=0.25),
                    MathTex(r"b=1", font_size=21, color=C_SILVER).next_to(idx_grid.rects[1][0], LEFT, buff=0.25),
                )
                self.play(
                    FadeIn(idx_grid, shift=DOWN * 0.12),
                    FadeIn(id_txts),
                    FadeIn(b_lbls),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a7_1b_assert"):
                # Context length bar gauge
                bar_bg = Rectangle(
                    width=7.6,
                    height=0.36,
                    fill_color=C_CELL_BG,
                    fill_opacity=1.0,
                    stroke_color=C_DIM,
                    stroke_width=1.4,
                ).move_to([0.0, -0.45, 0.0])
                bar_fill = Rectangle(
                    width=1.4,
                    height=0.32,
                    fill_color=C_GREEN,
                    fill_opacity=0.85,
                    stroke_width=0.0,
                ).align_to(bar_bg, LEFT).shift(RIGHT * 0.02)
                bar_fill.set_y(bar_bg.get_center()[1])
                assert_lbl = MathTex(
                    r"\text{assert } T \le \text{block\_size} \quad (4 \le 1024 \;\checkmark)",
                    font_size=24,
                    color=C_GREEN,
                ).next_to(bar_bg, UP, buff=0.14)
                max_lbl = MathTex(r"1024", font_size=19, color=C_GREY).next_to(bar_bg, RIGHT, buff=0.14)

                self.play(
                    FadeIn(bar_bg),
                    GrowFromEdge(bar_fill, LEFT),
                    FadeIn(assert_lbl),
                    FadeIn(max_lbl),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a7_1c_arange"):
                pos_grid = AttentionGrid(1, n_cols=4, cell_w=1.22, cell_h=0.54, gap=0.05)
                pos_grid.move_to([0.0, -2.05, 0.0])
                pos_txts = VGroup()
                for c in range(4):
                    pos_grid.rects[0][c].set_fill(lerp_hex("#000000", C_GOLD, 0.20), opacity=1.0)
                    pos_grid.rects[0][c].set_stroke(C_GOLD, width=1.2)
                    pos_txts.add(pos_grid.make_cell_label(0, c, str(c), color=C_YELLOW, font_size=23))
                pos_lbl = MathTex(r"\text{pos} = \text{arange}(0, T)", font_size=23, color=C_GOLD).next_to(
                    pos_grid, LEFT, buff=0.28
                )
                dev_lbl = MathTex(r"\text{shape } (T,)", font_size=20, color=C_SILVER).next_to(pos_grid, RIGHT, buff=0.22)

                self.play(
                    FadeIn(pos_grid, shift=UP * 0.12),
                    FadeIn(pos_txts),
                    FadeIn(pos_lbl),
                    FadeIn(dev_lbl),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
                ch1_all = VGroup(idx_grid, id_txts, b_lbls, bar_bg, bar_fill, assert_lbl, max_lbl, pos_grid, pos_txts, pos_lbl, dev_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: Token Embedding Lookup wte(idx)
        # -------------------------------------------------------------------
        with self.chapter(
            "Token Embedding Lookup",
            "tok_emb = self.transformer.wte(idx) maps (B, T) IDs to (B, T, C).",
            slug="ch2_wte",
        ):
            with self.microbeat("a7_2a_wte"):
                hdr2 = MathTex(
                    r"\text{tok\_emb} = \text{self.transformer.wte}(\text{idx})",
                    font_size=33,
                    color=C_BLUE,
                )
                self.set_header(hdr2, y=3.34, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                wte_tbl = make_embedding_table(
                    r"\text{wte}\;(50257 \times 768)",
                    [
                        r"\text{row } 11 \;:\; [-0.14,\; 0.52,\; \dots]",
                        r"\text{row } 314 \;:\; [0.81,\; -0.23,\; \dots]",
                        r"\text{row } 464 \;:\; [0.35,\; 0.67,\; \dots]",
                        r"\text{row } 1101 \;:\; [-0.42,\; 0.19,\; \dots]",
                        r"\text{row } 15496 \;:\; [0.63,\; 0.11,\; \dots]",
                    ],
                    highlight_indices=[0, 1, 4],
                    color=C_BLUE,
                    width=3.55,
                    row_h=0.44,
                    font_size=18,
                )
                wte_tbl.move_to([-2.95, 0.05, 0.0])

                self.play(
                    FadeOut(ch1_all),
                    FadeIn(wte_tbl, shift=RIGHT * 0.15),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a7_2b_lookup"):
                # Lookup arrows from highlighted wte rows into tok_emb slab
                tok_stack = _make_head_stack(2.85, 2.05, [C_BLUE, C_BLUE_D], n_rows=4, n_cols=5, dx=0.24, dy=0.22)
                tok_stack.move_to([3.05, 0.05, 0.0])

                arrows_wte = VGroup(
                    Arrow(wte_tbl.rows[4].get_right() + RIGHT * 0.08, tok_stack.get_left() + LEFT * 0.10 + UP * 0.62, color=C_YELLOW, stroke_width=2.0, buff=0.0),
                    Arrow(wte_tbl.rows[0].get_right() + RIGHT * 0.08, tok_stack.get_left() + LEFT * 0.10 + UP * 0.16, color=C_BLUE, stroke_width=2.0, buff=0.0),
                    Arrow(wte_tbl.rows[1].get_right() + RIGHT * 0.08, tok_stack.get_left() + LEFT * 0.10 + DOWN * 0.30, color=C_BLUE, stroke_width=2.0, buff=0.0),
                )

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in arrows_wte], lag_ratio=0.18),
                    FadeIn(tok_stack, shift=RIGHT * 0.14),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a7_2c_tokshape"):
                self.set_shape_badge(r"\text{tok\_emb}: (B, T, 768)", color=C_BLUE, run_time=self.cue_time(0.20, lo=0.18, hi=0.32))
                tok_title = MathTex(r"\text{tok\_emb}", font_size=26, color=C_BLUE).next_to(tok_stack, UP, buff=0.18)
                tok_dims = MathTex(r"(B=2,\; T=4,\; C=768)", font_size=21, color=C_SILVER).next_to(tok_stack, DOWN, buff=0.20)
                self.play(
                    FadeIn(tok_title),
                    FadeIn(tok_dims),
                    ShowPassingFlash(arrows_wte.copy().set_color(C_YELLOW), time_width=0.45),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )
                ch2_all = VGroup(wte_tbl, arrows_wte, tok_stack, tok_title, tok_dims)

        # -------------------------------------------------------------------
        # CHAPTER 3: Position Embedding Lookup wpe(pos)
        # -------------------------------------------------------------------
        with self.chapter(
            "Position Embedding Lookup",
            "pos_emb = self.transformer.wpe(pos) fetches (T, C) learned position vectors.",
            slug="ch3_wpe",
        ):
            with self.microbeat("a7_3a_wpe"):
                hdr3 = MathTex(
                    r"\text{pos\_emb} = \text{self.transformer.wpe}(\text{pos})",
                    font_size=33,
                    color=C_GOLD,
                )
                self.set_header(hdr3, y=3.34, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                wpe_tbl = make_embedding_table(
                    r"\text{wpe}\;(1024 \times 768)",
                    [
                        r"\text{pos } 0 \;:\; [0.21,\; -0.09,\; \dots]",
                        r"\text{pos } 1 \;:\; [-0.17,\; 0.34,\; \dots]",
                        r"\text{pos } 2 \;:\; [0.44,\; 0.12,\; \dots]",
                        r"\text{pos } 3 \;:\; [-0.08,\; -0.41,\; \dots]",
                        r"\vdots",
                    ],
                    highlight_indices=[0, 1, 2, 3],
                    color=C_GOLD,
                    width=3.55,
                    row_h=0.44,
                    font_size=18,
                )
                wpe_tbl.move_to([-2.95, 0.05, 0.0])

                self.play(
                    FadeOut(ch2_all),
                    FadeIn(wpe_tbl, shift=RIGHT * 0.15),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a7_3b_poslookup"):
                pos_slab = _make_slab(2.85, 2.05, C_GOLD, n_rows=4, n_cols=5, fill_t=0.20, stroke_width=1.6)
                pos_slab.move_to([3.05, 0.05, 0.0])

                arrows_wpe = VGroup(
                    *[
                        Arrow(
                            wpe_tbl.rows[r].get_right() + RIGHT * 0.08,
                            pos_slab.get_left() + LEFT * 0.10 + UP * (0.72 - r * 0.48),
                            color=C_GOLD,
                            stroke_width=1.9,
                            buff=0.0,
                        )
                        for r in range(4)
                    ]
                )

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in arrows_wpe], lag_ratio=0.14),
                    FadeIn(pos_slab, shift=RIGHT * 0.14),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a7_3c_posshape"):
                self.set_shape_badge(r"\text{pos\_emb}: (T, 768)", color=C_GOLD, run_time=self.cue_time(0.20, lo=0.18, hi=0.32))
                pos_title = MathTex(r"\text{pos\_emb}", font_size=26, color=C_GOLD).next_to(pos_slab, UP, buff=0.18)
                pos_dims = MathTex(r"(T=4,\; C=768) \;\text{— single 2D slab}", font_size=21, color=C_YELLOW).next_to(
                    pos_slab, DOWN, buff=0.20
                )
                self.play(
                    FadeIn(pos_title),
                    FadeIn(pos_dims),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )
                ch3_all = VGroup(wpe_tbl, arrows_wpe, pos_slab, pos_title, pos_dims)

        # -------------------------------------------------------------------
        # CHAPTER 4: Broadcasting Addition tok_emb + pos_emb
        # -------------------------------------------------------------------
        with self.chapter(
            "Broadcasting Addition",
            "x = tok_emb + pos_emb broadcasts (T, C) across batch B into (B, T, C).",
            slug="ch4_broadcast",
        ):
            with self.microbeat("a7_4a_broadcast"):
                hdr4 = MathTex(
                    r"x = \text{tok\_emb} + \text{pos\_emb}",
                    font_size=34,
                    color=C_TEAL,
                )
                self.set_header(hdr4, y=3.34, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"x: (B, T, 768)", color=C_TEAL, run_time=self.cue_time(0.18, lo=0.18, hi=0.30))

                t_stack = _make_head_stack(2.10, 1.65, [C_BLUE, C_BLUE_D], n_rows=4, n_cols=4, dx=0.22, dy=0.20)
                t_stack.move_to([-4.20, 0.55, 0.0])
                t_lbl = MathTex(r"\text{tok\_emb}", font_size=23, color=C_BLUE).next_to(t_stack, UP, buff=0.14)
                t_shp = MathTex(r"(B, T, C)", font_size=20, color=C_SILVER).next_to(t_stack, DOWN, buff=0.14)

                plus_sym = MathTex(r"+", font_size=34, color=C_WHITE).move_to([-2.35, 0.55, 0.0])

                p_front = _make_slab(2.10, 1.65, C_GOLD, n_rows=4, n_cols=4, fill_t=0.22, stroke_width=1.6)
                p_front.move_to([-0.55, 0.45, 0.0])
                p_ghost = _make_slab(2.10, 1.65, C_GOLD, n_rows=4, n_cols=4, fill_t=0.08, stroke_width=1.1)
                p_ghost.move_to(p_front.get_center())
                p_ghost.set_z_index(-1)
                p_lbl = MathTex(r"\text{pos\_emb}", font_size=23, color=C_GOLD).next_to(p_front, UP, buff=0.34)
                p_shp = MathTex(r"(1 \to B,\; T, C)", font_size=20, color=C_YELLOW).next_to(p_front, DOWN, buff=0.14)

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(t_stack),
                    FadeIn(t_lbl),
                    FadeIn(t_shp),
                    FadeIn(plus_sym),
                    FadeIn(p_front),
                    FadeIn(p_ghost),
                    FadeIn(p_lbl),
                    FadeIn(p_shp),
                    run_time=self.cue_time(0.45, lo=0.28, hi=0.95),
                    rate_func=smooth,
                )
                self.play(
                    p_ghost.animate.shift(RIGHT * 0.22 + UP * 0.20),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.20),
                    rate_func=smooth,
                )

            with self.microbeat("a7_4b_sum"):
                eq_sym = MathTex(r"=", font_size=34, color=C_WHITE).move_to([1.35, 0.55, 0.0])
                x_stack = _make_head_stack(2.10, 1.65, [C_TEAL, C_TEAL_D], n_rows=4, n_cols=4, dx=0.22, dy=0.20)
                x_stack.move_to([3.35, 0.55, 0.0])
                x_lbl = MathTex(r"x", font_size=26, color=C_TEAL).next_to(x_stack, UP, buff=0.14)
                x_shp = MathTex(r"(B, T, 768)", font_size=20, color=C_TEAL).next_to(x_stack, DOWN, buff=0.14)

                self.play(
                    FadeIn(eq_sym),
                    FadeIn(x_stack, shift=RIGHT * 0.14),
                    FadeIn(x_lbl),
                    FadeIn(x_shp),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a7_4c_same_tok"):
                # Concrete same-token-different-position contrast at bottom
                v_a = make_numeric_vector([0.63, 0.11, -0.20], color=C_BLUE, cell_w=0.68, cell_h=0.34, horizontal=True, label_tex=r"\text{tok } 42 + \text{pos } 0", label_dir=DOWN, font_size=19)
                v_a.move_to([-2.95, -2.05, 0.0])
                neq = MathTex(r"\neq", font_size=34, color=C_YELLOW).move_to([0.0, -2.05, 0.0])
                v_b = make_numeric_vector([0.25, 0.54, 0.15], color=C_TEAL, cell_w=0.68, cell_h=0.34, horizontal=True, label_tex=r"\text{tok } 42 + \text{pos } 1", label_dir=DOWN, font_size=19)
                v_b.move_to([2.95, -2.05, 0.0])

                self.play(
                    FadeIn(v_a, shift=UP * 0.10),
                    FadeIn(neq),
                    FadeIn(v_b, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
        self.finish(tail=0.45)


# ===========================================================================
# 9:a8 — Forward: blocks, ln_f, lm_head
# ===========================================================================
class Step9A8(BeatMovingCameraScene):
    step_id = "9:a8"
    step_title = "Forward: blocks, ln_f, lm_head"

    NARRATION = [
        # Chapter 1: Entering the Transformer Stack
        {
            "id": "a8_1a_stream",
            "narration": "With token and position embeddings combined into x, we send the residual stream through the stack of Transformer blocks.",
            "pause": 0.25,
        },
        {
            "id": "a8_1b_loop",
            "narration": "A simple for loop runs x sequentially through every block in self dot transformer dot h, twelve layers deep in GPT two.",
            "pause": 0.25,
        },
        {
            "id": "a8_1c_shape_inv",
            "narration": "Each block refines the representation with attention and an MLP while keeping the tensor shape strictly B by T by C.",
            "pause": 0.35,
        },
        # Chapter 2: Residual Accumulation and Final LayerNorm
        {
            "id": "a8_2a_drift",
            "narration": "Because GPT two uses pre norm blocks, twenty four residual branches have added directly onto x without normalizing the stream itself.",
            "pause": 0.25,
        },
        {
            "id": "a8_2b_lnf",
            "narration": "After the final block, self dot transformer dot ln_f applies one last LayerNorm across the seven hundred sixty eight channels.",
            "pause": 0.25,
        },
        {
            "id": "a8_2c_normed",
            "narration": "Each token vector is centered back to zero mean and unit variance before entering the output classifier.",
            "pause": 0.35,
        },
        # Chapter 3: Projecting to Vocabulary with lm_head
        {
            "id": "a8_3a_lmhead",
            "narration": "Next, self dot lm_head projects each seven hundred sixty eight dimensional vector out to fifty thousand two hundred fifty seven logits.",
            "pause": 0.25,
        },
        {
            "id": "a8_3b_expand",
            "narration": "Every position in the batch expands in parallel, turning shape B by T by C into B by T by vocab size.",
            "pause": 0.25,
        },
        {
            "id": "a8_3c_nobias",
            "narration": "Notice lm_head has no bias term, making each logit a pure dot product ready for weight tying with wte.",
            "pause": 0.35,
        },
        # Chapter 4: Reading the Next-Token Logits
        {
            "id": "a8_4a_spectrum",
            "narration": "For any token position t, its fifty thousand two hundred fifty seven logits score every possible next token in the vocabulary.",
            "pause": 0.25,
        },
        {
            "id": "a8_4b_positions",
            "narration": "All B times T positions produce next token predictions simultaneously in one forward pass.",
            "pause": 0.25,
        },
        {
            "id": "a8_4c_summary",
            "narration": "From integer IDs to embeddings, twelve blocks, ln_f, and lm_head, the full GPT two forward pass is now complete.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Entering the Transformer Stack
        # -------------------------------------------------------------------
        with self.chapter(
            "Entering the Transformer Stack",
            "for block in self.transformer.h: x = block(x) preserves (B, T, C) across 12 layers.",
            slug="ch1_blocks",
        ):
            with self.microbeat("a8_1a_stream"):
                hdr = MathTex(
                    r"\text{for block in self.transformer.h:}\quad x = \text{block}(x)",
                    font_size=31,
                    color=C_BLUE,
                )
                self.set_header(hdr, y=3.34, run_time=self.cue_time(0.24, lo=0.22, hi=0.45))
                self.set_shape_badge(r"x: (B, T, 768)", color=C_BLUE, run_time=self.cue_time(0.18, lo=0.18, hi=0.30))

                x_in = make_gate_box(r"x", r"(B, T, 768)", color=C_TEAL, width=1.65, height=0.92)
                x_in.move_to([-5.15, 0.20, 0.0])

                # 5 visible blocks representing h[0], h[1], h[2], ..., h[11]
                block_labels = [r"h[0]", r"h[1]", r"h[2]", r"\dots", r"h[11]"]
                blocks = VGroup()
                for idx, bl in enumerate(block_labels):
                    if bl == r"\dots":
                        b_mob = MathTex(r"\cdots", font_size=36, color=C_GREY)
                    else:
                        b_mob = make_gate_box(bl, r"\text{Attn+MLP}", color=C_BLUE, width=1.42, height=1.18)
                    blocks.add(b_mob)
                blocks.arrange(RIGHT, buff=0.36).move_to([0.95, 0.20, 0.0])

                conns = VGroup()
                prev_right = x_in.get_right()
                for b_mob in blocks:
                    conns.add(Arrow(prev_right + RIGHT * 0.04, b_mob.get_left() + LEFT * 0.04, color=C_DIM, stroke_width=2.0, buff=0.0))
                    prev_right = b_mob.get_right()

                self.play(
                    FadeIn(x_in, shift=RIGHT * 0.14),
                    LaggedStart(*[FadeIn(b, shift=UP * 0.12) for b in blocks], lag_ratio=0.12),
                    Create(conns),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a8_1b_loop"):
                # Animate a yellow residual packet traversing through h[0] -> h[1] -> h[2] -> h[11]
                pkt = Rectangle(
                    width=0.28,
                    height=0.28,
                    fill_color=C_YELLOW,
                    fill_opacity=1.0,
                    stroke_color=C_WHITE,
                    stroke_width=1.2,
                ).move_to(x_in.get_center())
                hi_boxes = [blocks[0], blocks[1], blocks[2], blocks[4]]
                self.play(FadeIn(pkt), run_time=0.18)
                step_t = self.cue_time(0.78, lo=0.40, hi=1.80) / len(hi_boxes)
                for b_mob in hi_boxes:
                    self.play(
                        pkt.animate.move_to(b_mob.get_center()),
                        b_mob.box.animate.set_stroke(C_YELLOW, width=2.4),
                        run_time=max(0.18, step_t),
                        rate_func=smooth,
                    )

            with self.microbeat("a8_1c_shape_inv"):
                inv_note = MathTex(
                    r"\text{Shape invariant across all } n_{\text{layer}} = 12 \text{ blocks: } (B, T, 768)",
                    font_size=24,
                    color=C_TEAL,
                ).move_to([0.0, -2.05, 0.0])
                self.play(
                    FadeOut(pkt),
                    FadeIn(inv_note, shift=UP * 0.12),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.60),
                    rate_func=smooth,
                )
                ch1_all = VGroup(x_in, blocks, conns, inv_note)

        # -------------------------------------------------------------------
        # CHAPTER 2: Residual Accumulation & Final LayerNorm
        # -------------------------------------------------------------------
        with self.chapter(
            "Final LayerNorm ln_f",
            "self.transformer.ln_f(x) re-centers the accumulated residual stream.",
            slug="ch2_lnf",
        ):
            with self.microbeat("a8_2a_drift"):
                hdr2 = MathTex(
                    r"x = \text{self.transformer.ln\_f}(x)",
                    font_size=34,
                    color=C_GOLD,
                )
                self.set_header(hdr2, y=3.34, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                # Wide drifted channel bars on the left
                drifted_vals = [3.8, -2.9, 4.4, -1.7, 3.1, -4.1]
                v_drift = make_numeric_vector(
                    drifted_vals,
                    color=C_RED,
                    cell_w=0.84,
                    cell_h=0.38,
                    gap=0.05,
                    font_size=20,
                    label_tex=r"x_{12}\;\text{(unnormalized)}",
                    label_dir=DOWN,
                    ellipsis=True,
                )
                v_drift.move_to([-3.75, 0.15, 0.0])

                drift_stat = MathTex(r"\mu \neq 0,\;\; \sigma \gg 1", font_size=22, color=C_RED).next_to(
                    v_drift, UP, buff=0.16
                )

                self.play(
                    FadeOut(ch1_all),
                    FadeIn(v_drift, shift=RIGHT * 0.14),
                    FadeIn(drift_stat),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a8_2b_lnf"):
                lnf_box = make_gate_box(r"\text{ln\_f}", r"\text{LayerNorm}(768)", color=C_GOLD, width=2.45, height=1.22)
                lnf_box.move_to([0.0, 0.15, 0.0])
                arr_ln1 = Arrow(v_drift.get_right() + RIGHT * 0.18, lnf_box.get_left() + LEFT * 0.12, color=C_RED, stroke_width=2.3, buff=0.0)

                self.play(
                    GrowArrow(arr_ln1),
                    FadeIn(lnf_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("a8_2c_normed"):
                normed_vals = [1.10, -0.92, 1.28, -0.56, 0.88, -1.28]
                v_norm = make_numeric_vector(
                    normed_vals,
                    color=C_GREEN,
                    cell_w=0.84,
                    cell_h=0.38,
                    gap=0.05,
                    font_size=20,
                    label_tex=r"\text{ln\_f}(x_{12})",
                    label_dir=DOWN,
                    ellipsis=True,
                )
                v_norm.move_to([3.75, 0.15, 0.0])
                norm_stat = MathTex(r"\mu = 0,\;\; \sigma = 1", font_size=22, color=C_GREEN).next_to(
                    v_norm, UP, buff=0.16
                )
                arr_ln2 = Arrow(lnf_box.get_right() + RIGHT * 0.12, v_norm.get_left() + LEFT * 0.18, color=C_GREEN, stroke_width=2.3, buff=0.0)

                self.play(
                    GrowArrow(arr_ln2),
                    FadeIn(v_norm, shift=RIGHT * 0.14),
                    FadeIn(norm_stat),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )
                ch2_all = VGroup(v_drift, drift_stat, arr_ln1, lnf_box, arr_ln2, v_norm, norm_stat)

        # -------------------------------------------------------------------
        # CHAPTER 3: Projecting to Vocabulary with lm_head
        # -------------------------------------------------------------------
        with self.chapter(
            "Projecting to Vocabulary",
            "logits = self.lm_head(x) expands (B, T, 768) into (B, T, 50257).",
            slug="ch3_lmhead",
        ):
            with self.microbeat("a8_3a_lmhead"):
                hdr3 = MathTex(
                    r"\text{logits} = \text{self.lm\_head}(x)",
                    font_size=34,
                    color=C_PURPLE,
                )
                self.set_header(hdr3, y=3.34, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"(B, T, 768) \to (B, T, 50257)", color=C_PURPLE, run_time=self.cue_time(0.18, lo=0.18, hi=0.30))

                x_slab = _make_slab(1.55, 1.50, C_GREEN, n_rows=4, n_cols=3, fill_t=0.22, stroke_width=1.6)
                x_slab.move_to([-4.60, 0.15, 0.0])
                x_lbl3 = MathTex(r"x", font_size=26, color=C_GREEN).next_to(x_slab, UP, buff=0.16)
                x_shp3 = MathTex(r"(B, T, 768)", font_size=20, color=C_SILVER).next_to(x_slab, DOWN, buff=0.16)

                lm_box = make_gate_box(r"\text{lm\_head}", r"768 \to 50257", color=C_PURPLE, width=2.45, height=1.65)
                lm_box.move_to([-0.85, 0.15, 0.0])
                arr_lm1 = Arrow(x_slab.get_right() + RIGHT * 0.12, lm_box.get_left() + LEFT * 0.12, color=C_GREEN, stroke_width=2.4, buff=0.0)

                self.play(
                    FadeOut(ch2_all),
                    FadeIn(x_slab, shift=RIGHT * 0.12),
                    FadeIn(x_lbl3),
                    FadeIn(x_shp3),
                    GrowArrow(arr_lm1),
                    FadeIn(lm_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a8_3b_expand"):
                # Tall wide logits slab representing 50,257 vocab channels
                log_slab = _make_slab(3.35, 2.35, C_PURPLE, n_rows=4, n_cols=10, fill_t=0.20, stroke_width=1.6)
                log_slab.move_to([3.65, 0.15, 0.0])
                log_lbl = MathTex(r"\text{logits}", font_size=26, color=C_YELLOW).next_to(log_slab, UP, buff=0.16)
                log_shp = MathTex(r"(B, T, 50257)", font_size=21, color=C_YELLOW).next_to(log_slab, DOWN, buff=0.16)

                # Fan-out lines showing 768 -> 50257 expansion
                fan_lines = VGroup(
                    Line(lm_box.get_right() + RIGHT * 0.06, log_slab.get_top() + LEFT * (3.35 / 2.0) + LEFT * 0.08, color=C_PURPLE, stroke_width=1.6),
                    Line(lm_box.get_right() + RIGHT * 0.06, log_slab.get_left() + LEFT * 0.08, color=C_PURPLE, stroke_width=2.0),
                    Line(lm_box.get_right() + RIGHT * 0.06, log_slab.get_bottom() + LEFT * (3.35 / 2.0) + LEFT * 0.08, color=C_PURPLE, stroke_width=1.6),
                )

                self.play(
                    Create(fan_lines),
                    FadeIn(log_slab, shift=RIGHT * 0.14),
                    FadeIn(log_lbl),
                    FadeIn(log_shp),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a8_3c_nobias"):
                nobias_tag = MathTex(
                    r"\text{nn.Linear}(768, 50257, \text{bias=False}) \;\longrightarrow\; \text{ready for weight tying}",
                    font_size=23,
                    color=C_SILVER,
                ).move_to([0.0, -2.42, 0.0])
                self.play(
                    FadeIn(nobias_tag, shift=UP * 0.10),
                    ShowPassingFlash(fan_lines.copy().set_color(C_YELLOW), time_width=0.45),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )
                ch3_all = VGroup(x_slab, x_lbl3, x_shp3, arr_lm1, lm_box, fan_lines, log_slab, log_lbl, log_shp, nobias_tag)

        # -------------------------------------------------------------------
        # CHAPTER 4: Reading the Next-Token Logits
        # -------------------------------------------------------------------
        with self.chapter(
            "Next-Token Logits",
            "Every position t outputs 50,257 raw scores predicting token t + 1.",
            slug="ch4_logits",
        ):
            with self.microbeat("a8_4a_spectrum"):
                hdr4 = MathTex(
                    r"\text{logits}[b, t, :] \in \mathbb{R}^{50257}",
                    font_size=34,
                    color=C_YELLOW,
                )
                self.set_header(hdr4, y=3.34, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                rng = np.random.default_rng(42)
                heights = list(rng.uniform(0.20, 1.05, size=48))
                hi_idx = 31
                heights[hi_idx] = 2.15
                spec = make_vocab_spectrum(
                    heights,
                    highlight_idx=hi_idx,
                    bar_w=0.14,
                    gap=0.05,
                    max_h=2.05,
                    base_color=C_BLUE_D,
                    hi_color=C_YELLOW,
                )
                spec.move_to([0.0, 0.72, 0.0])

                # Crisp BLACK text on yellow fill badge for top candidate
                top_bar = spec.bars[hi_idx]
                win_bg = Rectangle(
                    width=2.30,
                    height=0.40,
                    fill_color=C_YELLOW,
                    fill_opacity=1.0,
                    stroke_width=0.0,
                ).next_to(top_bar, UP, buff=0.14)
                win_txt = MathTex(r"\text{argmax} \to \text{next token}", font_size=19, color=BLACK).move_to(win_bg)

                vocab_lbl = MathTex(r"0 \xleftarrow{\qquad 50{,}257 \text{ vocabulary tokens} \qquad} 50256", font_size=20, color=C_GREY)
                vocab_lbl.next_to(spec.baseline, DOWN, buff=0.14)

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(spec.baseline),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in spec.bars], lag_ratio=0.015),
                    FadeIn(win_bg),
                    FadeIn(win_txt),
                    FadeIn(vocab_lbl),
                    run_time=self.cue_time(0.80, lo=0.40, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("a8_4b_positions"):
                pos_note = MathTex(
                    r"\text{All } B \times T \text{ positions predict } t+1 \text{ in parallel}",
                    font_size=24,
                    color=C_TEAL,
                ).move_to([0.0, -1.05, 0.0])
                self.play(
                    FadeIn(pos_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("a8_4c_summary"):
                # End-to-end GPT-2 forward strip at bottom
                stages = [
                    (r"\text{idx}", C_BLUE),
                    (r"\text{wte}+\text{wpe}", C_GOLD),
                    (r"12 \times \text{Block}", C_TEAL),
                    (r"\text{ln\_f}", C_GREEN),
                    (r"\text{lm\_head}", C_PURPLE),
                    (r"\text{logits}", C_YELLOW),
                ]
                strip = VGroup()
                for st_tex, st_col in stages:
                    box = Rectangle(
                        width=1.62,
                        height=0.56,
                        fill_color=lerp_hex("#000000", st_col, 0.18),
                        fill_opacity=1.0,
                        stroke_color=st_col,
                        stroke_width=1.4,
                    )
                    lbl = MathTex(st_tex, font_size=20, color=C_WHITE if st_col != C_YELLOW else C_YELLOW).move_to(box)
                    strip.add(VGroup(box, lbl))
                strip.arrange(RIGHT, buff=0.32).move_to([0.0, -2.25, 0.0])

                s_arrows = VGroup(
                    *[
                        Arrow(
                            strip[i].get_right() + RIGHT * 0.03,
                            strip[i + 1].get_left() + LEFT * 0.03,
                            color=C_SILVER,
                            stroke_width=1.8,
                            buff=0.0,
                        )
                        for i in range(len(stages) - 1)
                    ]
                )

                self.play(
                    LaggedStart(*[FadeIn(s, shift=RIGHT * 0.10) for s in strip], lag_ratio=0.10),
                    Create(s_arrows),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )
        self.finish(tail=0.45)
