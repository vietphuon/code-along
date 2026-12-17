"""Video 7 (Let's build GPT) Part B — Bigram Baseline: 3b1b Manim CE 0.22.1 scenes.

Four scenes matching the full Grant Sanderson 3b1b craft bar:
  - Step7B1 (7:b1): BeatMovingCameraScene, 12 one-sentence cues in 4 chapters:
    nn.Embedding(vocab_size, vocab_size) lookup table, (B, T) -> (B, T, C) row plucking,
    zero context beyond current token, 65 x 65 = 4,225 parameter baseline.
  - Step7B2 (7:b2): BeatMovingCameraScene, 12 one-sentence cues in 4 chapters:
    Why PyTorch F.cross_entropy expects channels C in dim 1, flattening (B, T, C) -> (B*T, C)
    and targets (B, T) -> (B*T,), softmax + negative log likelihood, uniform -ln(1/65) ~ 4.17 check.
  - Step7B3 (7:b3): BeatMovingCameraScene, 12 one-sentence cues in 4 chapters:
    Autoregressive generate(): slicing logits[:, -1, :], softmax to probabilities,
    torch.multinomial sampling, torch.cat along dim=1, and why keeping full history future-proofs GPT.
  - Step7B4 (7:b4): BeatMovingCameraScene, 12 one-sentence cues in 4 chapters:
    AdamW 4-step update loop, noisy single-batch loss vs @torch.no_grad() estimate_loss(200),
    plateau around 2.49 with real Tiny Shakespeare samples, and why Part C introduces context.
"""
from __future__ import annotations

import math

import numpy as np
from manim import (
    BLACK,
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Axes,
    Create,
    CurvedArrow,
    DashedLine,
    DashedVMobject,
    Dot,
    FadeIn,
    FadeOut,
    GrowArrow,
    GrowFromEdge,
    Indicate,
    LaggedStart,
    Line,
    MathTex,
    Rectangle,
    ShowPassingFlash,
    SurroundingRectangle,
    VGroup,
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
    make_brackets,
    make_gate_box,
    make_numeric_vector,
    make_vocab_spectrum,
)


def _sharp_bar(width: float, height: float, color: str, stroke_width: float = 1.5) -> Rectangle:
    return Rectangle(
        width=width,
        height=max(0.05, height),
        fill_color=lerp_hex("#080C12", color, 0.72),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=stroke_width,
    )


def _token_tile(
    label_tex: str,
    color: str = C_BLUE,
    width: float = 0.76,
    height: float = 0.56,
    font_size: int = 24,
    solid_highlight: bool = False,
) -> VGroup:
    fill = color if solid_highlight else lerp_hex("#060A10", color, 0.22)
    txt_col = BLACK if solid_highlight else C_WHITE
    box = Rectangle(
        width=width,
        height=height,
        fill_color=fill,
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.8 if solid_highlight else 1.5,
    )
    txt = MathTex(label_tex, font_size=font_size, color=txt_col).move_to(box)
    if txt.width > width - 0.10:
        txt.scale_to_fit_width(width - 0.10)
    g = VGroup(box, txt)
    g.box = box
    g.txt = txt
    return g


# ===========================================================================
# 7:b1 — Bigram: each token reads its logits off a table
# ===========================================================================
class Step7B1(BeatMovingCameraScene):
    step_id = "7:b1"
    step_title = "Bigram: each token reads its logits off a table"

    NARRATION = [
        # Chapter 1: One Table of Logits
        {
            "id": "b1a_lookup_table",
            "narration": "A bigram model is the simplest possible neural language model: a single lookup table with 65 rows and 65 columns.",
            "pause": 0.28,
        },
        {
            "id": "b1b_row_meaning",
            "narration": "Row i stores 65 raw scores predicting how likely every vocabulary character is to follow token i next.",
            "pause": 0.30,
        },
        {
            "id": "b1c_no_layers",
            "narration": "There are no hidden layers and no weights to multiply, because the row itself is already the next-token prediction.",
            "pause": 0.34,
        },
        # Chapter 2: Batch Indexing (B, T) to (B, T, C)
        {
            "id": "b2a_input_idx",
            "narration": "Now feed in a batch of token indices with shape B by T, such as 4 rows of 8 characters.",
            "pause": 0.28,
        },
        {
            "id": "b2b_pluck_row",
            "narration": "For each integer at position b and time t, the embedding layer plucks that exact row straight out of the table.",
            "pause": 0.30,
        },
        {
            "id": "b2c_btc_tensor",
            "narration": "Stacking one length 65 vector behind every entry lifts the 2D index grid into a 3D tensor of shape B, T, C.",
            "pause": 0.34,
        },
        # Chapter 3: Zero Context Beyond One Token
        {
            "id": "b3a_same_token",
            "narration": "Notice a striking limitation: every position looks up its row using only its own integer ID.",
            "pause": 0.28,
        },
        {
            "id": "b3b_identical_rows",
            "narration": "Because both copies of the letter i have the same token ID, they fetch the exact same row of 65 logits.",
            "pause": 0.30,
        },
        {
            "id": "b3c_no_talking",
            "narration": "Tokens never talk to each other here, so the model cannot tell whether i followed F or C.",
            "pause": 0.34,
        },
        # Chapter 4: A Clean Baseline
        {
            "id": "b4a_total_params",
            "narration": "With 65 rows and 65 columns, the entire bigram model holds just 4,225 learnable numbers.",
            "pause": 0.28,
        },
        {
            "id": "b4b_exact_match",
            "narration": "In PyTorch, calling the embedding table on idx returns logits with shape 4 by 8 by 65 in a single line.",
            "pause": 0.30,
        },
        {
            "id": "b4c_next_loss",
            "narration": "Next, we measure how wrong these 65 raw scores are by reshaping them for PyTorch cross entropy.",
            "pause": 0.42,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: One Table of Logits
        # -------------------------------------------------------------------
        with self.chapter(
            "One Table of Logits",
            "nn.Embedding(65, 65) stores a 65-score next-token row for every vocabulary character.",
            slug="ch1_table",
        ):
            with self.microbeat("b1a_lookup_table"):
                hdr1 = MathTex(
                    r"\text{nn.Embedding}(V,\,V)",
                    r"\quad (V = 65)",
                    font_size=33,
                )
                hdr1[0].set_color(C_BLUE)
                hdr1[1].set_color(C_SILVER)
                self.set_header(hdr1, y=3.35, run_time=self.cue_time(0.24, lo=0.30, hi=0.55))
                self.set_shape_badge(
                    r"W:\;(65,\,65)",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.32),
                )

                grid = AttentionGrid(5, cell_w=0.92, cell_h=0.54, gap=0.05)
                grid.move_to([0.0, 0.05, 0.0])

                row_ids = [r"0", r"1", r"43", r"58", r"64"]
                col_ids = [r"0", r"1", r"43", r"58", r"64"]
                sample_vals = [
                    [0.12, -0.45, 0.84, 0.31, -0.22],
                    [-0.18, 0.05, 1.12, 0.64, -0.30],
                    [-0.40, 1.48, -0.15, 0.92, -0.71],
                    [0.25, 0.77, 1.35, -0.28, -0.12],
                    [-0.62, 0.19, 0.44, -0.09, 0.33],
                ]
                row_lbls = VGroup()
                col_lbls = VGroup()
                cell_lbls = VGroup()
                for i in range(5):
                    rl = MathTex(row_ids[i], font_size=21, color=C_SILVER)
                    rl.next_to(grid.rects[i][0], LEFT, buff=0.28)
                    row_lbls.add(rl)
                    cl = MathTex(col_ids[i], font_size=21, color=C_SILVER)
                    cl.next_to(grid.rects[0][i], UP, buff=0.22)
                    col_lbls.add(cl)

                row_axis = MathTex(r"\text{token } i", font_size=22, color=C_BLUE)
                row_axis.next_to(row_lbls, LEFT, buff=0.28)
                col_axis = MathTex(r"\text{next-token logit } c \in \{0,\dots,64\}", font_size=22, color=C_TEAL)
                col_axis.next_to(col_lbls, UP, buff=0.16)

                for r in range(5):
                    for c in range(5):
                        v = sample_vals[r][c]
                        mag = min(1.0, abs(v) / 1.5)
                        col = C_BLUE if v >= 0 else C_RED
                        grid.rects[r][c].set_fill(
                            lerp_hex("#080D14", col, 0.14 + 0.42 * mag), opacity=1.0
                        )
                        grid.rects[r][c].set_stroke(C_DIM, width=1.0)
                        t = grid.make_cell_label(r, c, f"{v:+.2f}", color=C_WHITE, font_size=18)
                        grid.texts[r][c] = t
                        cell_lbls.add(t)

                self.play(
                    FadeIn(grid),
                    FadeIn(row_lbls),
                    FadeIn(col_lbls),
                    FadeIn(row_axis),
                    FadeIn(col_axis),
                    FadeIn(cell_lbls),
                    run_time=self.cue_time(0.85, lo=0.90, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_row_meaning"):
                row2_group = VGroup(*grid.rects[2])
                row_hi = SurroundingRectangle(row2_group, color=C_YELLOW, buff=0.05, stroke_width=2.4)
                tok_tag = MathTex(r"i = 43\;(\text{`e'})", font_size=22, color=C_YELLOW)
                tok_tag.next_to(row_hi, RIGHT, buff=0.26)
                row_note = MathTex(
                    r"\text{Row } 43 \text{ scores every candidate next character } 0\dots 64",
                    font_size=23,
                    color=C_TEAL,
                ).move_to([0.0, -2.05, 0.0])

                self.play(
                    Create(row_hi),
                    row_lbls[2].animate.set_color(C_YELLOW),
                    *[grid.rects[2][c].animate.set_stroke(C_YELLOW, width=1.5) for c in range(5)],
                    FadeIn(tok_tag, shift=LEFT * 0.10),
                    FadeIn(row_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.85, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_no_layers"):
                vec_row = make_numeric_vector(
                    [-0.40, 1.48, -0.15, 0.92, -0.71],
                    color=C_TEAL,
                    cell_w=0.82,
                    cell_h=0.40,
                    gap=0.06,
                    font_size=19,
                    horizontal=True,
                    ellipsis=True,
                ).move_to([0.45, -2.78, 0.0])
                vec_lbl = MathTex(r"W[43] =", font_size=23, color=C_YELLOW)
                vec_lbl.next_to(vec_row, LEFT, buff=0.18)

                self.play(
                    FadeOut(row_note),
                    FadeIn(vec_lbl, shift=UP * 0.08),
                    FadeIn(vec_row, shift=UP * 0.08),
                    ShowPassingFlash(row_hi.copy().set_color(C_TEAL), time_width=0.5),
                    run_time=self.cue_time(0.85, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch1_all = VGroup(
                    grid, row_lbls, col_lbls, row_axis, col_axis, cell_lbls, row_hi, tok_tag, vec_lbl, vec_row
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Batch Indexing (B, T) to (B, T, C)
        # -------------------------------------------------------------------
        with self.chapter(
            "Batch Indexing",
            "Indexing the (65, 65) table with a (B, T) integer grid yields a (B, T, C) logit tensor.",
            slug="ch2_batch_indexing",
        ):
            with self.microbeat("b2a_input_idx"):
                hdr2 = MathTex(
                    r"\text{idx}:\;(B,\,T)",
                    r"\;\longrightarrow\;",
                    r"\text{logits}:\;(B,\,T,\,C)",
                    font_size=31,
                )
                hdr2[0].set_color(C_BLUE)
                hdr2[1].set_color(C_SILVER)
                hdr2[2].set_color(C_TEAL)
                self.play(
                    FadeOut(ch1_all),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr2, y=3.35, run_time=self.cue_time(0.24, lo=0.26, hi=0.48))
                self.set_shape_badge(
                    r"\text{idx}:\;(4,\,8)",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                idx_grid = AttentionGrid(4, n_cols=4, cell_w=0.68, cell_h=0.50, gap=0.05)
                idx_grid.move_to([-4.25, -0.05, 0.0])
                idx_vals = [
                    [24, 43, 58, 5],
                    [15, 39, 1, 43],
                    [52, 47, 57, 58],
                    [1, 61, 43, 56],
                ]
                idx_nums = VGroup()
                for r in range(4):
                    for c in range(4):
                        idx_grid.rects[r][c].set_fill(lerp_hex("#060A10", C_BLUE, 0.16), opacity=1.0)
                        idx_grid.rects[r][c].set_stroke(C_BLUE_D, width=1.0)
                        t = idx_grid.make_cell_label(r, c, str(idx_vals[r][c]), color=C_WHITE, font_size=19)
                        idx_nums.add(t)
                idx_title = MathTex(r"\text{idx}\;(B=4,\,T=8)", font_size=23, color=C_BLUE)
                idx_title.next_to(idx_grid, UP, buff=0.22)

                self.play(
                    FadeIn(idx_grid),
                    FadeIn(idx_nums),
                    FadeIn(idx_title),
                    run_time=self.cue_time(0.85, lo=0.75, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_pluck_row"):
                # Mini embedding table in center
                tbl_labels = [r"\text{row } 0", r"\vdots", r"\text{row } 42", r"\text{row } 43", r"\vdots", r"\text{row } 64"]
                tbl_rows = VGroup()
                for i in range(6):
                    is_hit = i == 3
                    rbox = Rectangle(
                        width=1.75,
                        height=0.34,
                        fill_color=C_YELLOW if is_hit else lerp_hex("#070B12", C_BLUE, 0.14),
                        fill_opacity=1.0,
                        stroke_color=C_YELLOW if is_hit else C_DIM,
                        stroke_width=1.8 if is_hit else 1.0,
                    )
                    rlbl = MathTex(
                        tbl_labels[i],
                        font_size=18,
                        color=BLACK if is_hit else C_SILVER,
                    ).move_to(rbox)
                    tbl_rows.add(VGroup(rbox, rlbl))
                tbl_rows.arrange(DOWN, buff=0.05)
                tbl_frame = Rectangle(
                    width=tbl_rows.width + 0.16,
                    height=tbl_rows.height + 0.16,
                    fill_opacity=0.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.4,
                ).move_to(tbl_rows)
                tbl_title = MathTex(r"W\;(65 \times 65)", font_size=22, color=C_BLUE).next_to(tbl_frame, UP, buff=0.18)
                mini_tbl = VGroup(tbl_title, tbl_frame, tbl_rows).move_to([-0.15, -0.05, 0.0])

                # Highlight cell (1, 3) = 43 with crisp BLACK text on YELLOW fill
                hit_rect = idx_grid.rects[1][3]
                hit_num = idx_nums[1 * 4 + 3]
                arr_to_tbl = Arrow(
                    hit_rect.get_right() + RIGHT * 0.24,
                    tbl_rows[3][0].get_left() + LEFT * 0.10,
                    buff=0.06,
                    color=C_YELLOW,
                    stroke_width=2.6,
                    max_tip_length_to_length_ratio=0.16,
                )

                self.play(
                    FadeIn(mini_tbl),
                    hit_rect.animate.set_fill(C_YELLOW, opacity=1.0).set_stroke(C_YELLOW, width=2.0),
                    hit_num.animate.set_color(BLACK),
                    GrowArrow(arr_to_tbl),
                    run_time=self.cue_time(0.88, lo=0.85, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_btc_tensor"):
                self.set_shape_badge(
                    r"\text{logits}:\;(4,\,8,\,65)",
                    color=C_TEAL,
                    run_time=self.cue_time(0.18, lo=0.18, hi=0.32),
                )

                # 2.5D isometric stacked slices representing (B=4, T=8, C=65)
                layers = VGroup()
                depth_dx, depth_dy = 0.22, 0.14
                for d in range(4, -1, -1):
                    col = C_TEAL if d == 0 else lerp_hex("#09161B", C_TEAL_D, 0.45 + 0.12 * (4 - d))
                    slab = Rectangle(
                        width=2.35,
                        height=1.95,
                        fill_color=lerp_hex("#050A0E", col, 0.30 if d == 0 else 0.18),
                        fill_opacity=0.95,
                        stroke_color=col,
                        stroke_width=1.6 if d == 0 else 1.0,
                    ).move_to([3.65 + d * depth_dx, -0.30 + d * depth_dy, 0.0])
                    layers.add(slab)

                # Etched 4x4 grid lines on front slab
                front = layers[-1]
                front_lines = VGroup()
                for r in range(1, 4):
                    y = front.get_bottom()[1] + r * (front.height / 4.0)
                    front_lines.add(Line([front.get_left()[0], y, 0], [front.get_right()[0], y, 0], color=C_TEAL_D, stroke_width=0.9))
                for c in range(1, 4):
                    x = front.get_left()[0] + c * (front.width / 4.0)
                    front_lines.add(Line([x, front.get_bottom()[1], 0], [x, front.get_top()[1], 0], color=C_TEAL_D, stroke_width=0.9))

                # Highlighted (1, 3, :) fiber piercing through C=65 depth
                cell_w_f = front.width / 4.0
                cell_h_f = front.height / 4.0
                fx = front.get_left()[0] + 3.5 * cell_w_f
                fy = front.get_top()[1] - 1.5 * cell_h_f
                fiber = Line(
                    [fx, fy, 0.0],
                    [fx + 4 * depth_dx, fy + 4 * depth_dy, 0.0],
                    color=C_YELLOW,
                    stroke_width=4.0,
                )
                fiber_dot = Dot([fx, fy, 0.0], radius=0.07, color=C_YELLOW)

                lbl_b = MathTex(r"B=4", font_size=20, color=C_BLUE).move_to(
                    [front.get_left()[0] - 0.52, front.get_top()[1] - 0.25, 0.0]
                )
                lbl_t = MathTex(r"T=8", font_size=20, color=C_BLUE).next_to(front, DOWN, buff=0.16)
                lbl_c = MathTex(r"C=65", font_size=20, color=C_YELLOW).move_to(
                    [front.get_right()[0] + 0.88, front.get_top()[1] + 0.44, 0.0]
                )
                out_title = MathTex(r"\text{logits}\;(B,\,T,\,C)", font_size=23, color=C_TEAL).move_to([4.05, 1.85, 0.0])

                arr_to_out = Arrow(
                    tbl_rows[3][0].get_right() + RIGHT * 0.14,
                    [front.get_left()[0] - 0.08, tbl_rows[3][0].get_center()[1], 0.0],
                    buff=0.06,
                    color=C_TEAL,
                    stroke_width=2.6,
                    max_tip_length_to_length_ratio=0.16,
                )

                self.play(
                    GrowArrow(arr_to_out),
                    FadeIn(layers),
                    FadeIn(front_lines),
                    FadeIn(out_title),
                    FadeIn(VGroup(lbl_b, lbl_t, lbl_c)),
                    Create(fiber),
                    FadeIn(fiber_dot),
                    run_time=self.cue_time(0.86, lo=0.85, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch2_all = VGroup(
                    idx_grid, idx_nums, idx_title,
                    mini_tbl, arr_to_tbl, arr_to_out,
                    layers, front_lines, fiber, fiber_dot,
                    lbl_b, lbl_t, lbl_c, out_title,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Zero Context Beyond One Token
        # -------------------------------------------------------------------
        with self.chapter(
            "Zero Context Beyond One Token",
            "Identical token IDs always fetch the exact same row, regardless of earlier tokens.",
            slug="ch3_zero_context",
        ):
            with self.microbeat("b3a_same_token"):
                hdr3 = MathTex(
                    r"\text{Bigram Context: Only } x_t \text{ Predicts } y_t",
                    font_size=31,
                    color=C_GOLD,
                )
                self.play(
                    FadeOut(ch2_all),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr3, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45))
                self.set_shape_badge(
                    r"\text{context} = 1\text{ token}",
                    color=C_GOLD,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                seq = ["F", "i", "r", "s", "t", r"\textvisiblespace", "C", "i"]
                xs8 = np.linspace(-4.55, 4.55, 8)
                seq_tiles = VGroup()
                pos_lbls = VGroup()
                for t_idx, ch in enumerate(seq):
                    is_i = t_idx in (1, 7)
                    tile = _token_tile(
                        rf"\text{{{ch}}}" if ch != r"\textvisiblespace" else r"\text{\textvisiblespace}",
                        color=C_YELLOW if is_i else C_BLUE,
                        width=0.92,
                        height=0.66,
                        font_size=26,
                        solid_highlight=is_i,
                    ).move_to([xs8[t_idx], 1.35, 0.0])
                    pl = MathTex(rf"t={t_idx}", font_size=18, color=C_YELLOW if is_i else C_GREY)
                    pl.next_to(tile, UP, buff=0.12)
                    seq_tiles.add(tile)
                    pos_lbls.add(pl)

                self.play(
                    FadeIn(seq_tiles),
                    FadeIn(pos_lbls),
                    run_time=self.cue_time(0.85, lo=0.75, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_identical_rows"):
                # Both 'i' tokens point to the exact same row box W[47]
                shared_row = Rectangle(
                    width=4.6,
                    height=0.66,
                    fill_color=lerp_hex("#060E12", C_TEAL, 0.24),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.8,
                ).move_to([0.0, -0.65, 0.0])
                shared_txt = MathTex(
                    r"W[\text{`i'}] = [+0.21,\; +1.34,\; -0.42,\; \dots]",
                    font_size=22,
                    color=C_WHITE,
                ).move_to(shared_row)
                shared_box = VGroup(shared_row, shared_txt)

                a_left = Arrow(
                    seq_tiles[1].get_bottom() + DOWN * 0.06,
                    shared_row.get_top() + LEFT * 1.15 + UP * 0.04,
                    buff=0.06,
                    color=C_YELLOW,
                    stroke_width=2.5,
                )
                a_right = Arrow(
                    seq_tiles[7].get_bottom() + DOWN * 0.06,
                    shared_row.get_top() + RIGHT * 1.15 + UP * 0.04,
                    buff=0.06,
                    color=C_YELLOW,
                    stroke_width=2.5,
                )
                eq_same = MathTex(
                    r"\text{logits}[b, 1] \equiv \text{logits}[b, 7]",
                    font_size=26,
                    color=C_YELLOW,
                ).move_to([0.0, -1.75, 0.0])

                self.play(
                    GrowArrow(a_left),
                    GrowArrow(a_right),
                    FadeIn(shared_box, shift=UP * 0.10),
                    FadeIn(eq_same, shift=UP * 0.10),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3c_no_talking"):
                # Blocked red dashed arcs from F -> i and C -> i
                blk1 = DashedVMobject(
                    CurvedArrow(
                        seq_tiles[0].get_top() + UP * 0.36,
                        seq_tiles[1].get_top() + UP * 0.36,
                        angle=-0.55,
                        color=C_RED,
                        stroke_width=2.2,
                        tip_length=0.12,
                    ),
                    num_dashes=10,
                )
                blk2 = DashedVMobject(
                    CurvedArrow(
                        seq_tiles[6].get_top() + UP * 0.36,
                        seq_tiles[7].get_top() + UP * 0.36,
                        angle=-0.55,
                        color=C_RED,
                        stroke_width=2.2,
                        tip_length=0.12,
                    ),
                    num_dashes=10,
                )
                x1 = MathTex(r"\times", font_size=26, color=C_RED).move_to(blk1.get_top() + UP * 0.08)
                x2 = MathTex(r"\times", font_size=26, color=C_RED).move_to(blk2.get_top() + UP * 0.08)
                no_talk = MathTex(
                    r"\text{No communication across time } t \;\Rightarrow\; \text{blind to `F' vs `C'}",
                    font_size=23,
                    color=C_RED,
                ).move_to([0.0, -2.55, 0.0])

                self.play(
                    Create(blk1),
                    Create(blk2),
                    FadeIn(x1),
                    FadeIn(x2),
                    FadeIn(no_talk, shift=UP * 0.08),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )
                ch3_all = VGroup(seq_tiles, pos_lbls, shared_box, a_left, a_right, eq_same, blk1, blk2, x1, x2, no_talk)

        # -------------------------------------------------------------------
        # CHAPTER 4: A Clean Baseline
        # -------------------------------------------------------------------
        with self.chapter(
            "A Clean Baseline",
            "Just 4,225 parameters turn (4, 8) token IDs into (4, 8, 65) logits in one line.",
            slug="ch4_baseline",
        ):
            with self.microbeat("b4a_total_params"):
                hdr4 = MathTex(
                    r"65 \times 65 = 4{,}225 \text{ learnable parameters}",
                    font_size=31,
                    color=C_TEAL,
                )
                self.play(
                    FadeOut(ch3_all),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr4, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45))
                self.set_shape_badge(
                    r"V^2 = 4{,}225",
                    color=C_TEAL,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                sq = Rectangle(
                    width=2.6,
                    height=2.6,
                    fill_color=lerp_hex("#060B12", C_BLUE, 0.22),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=2.0,
                ).move_to([-3.2, 0.0, 0.0])
                sq_lines = VGroup()
                for k in range(1, 6):
                    frac = k / 6.0
                    sq_lines.add(
                        Line(
                            [sq.get_left()[0], sq.get_bottom()[1] + frac * sq.height, 0],
                            [sq.get_right()[0], sq.get_bottom()[1] + frac * sq.height, 0],
                            color=C_BLUE_D,
                            stroke_width=0.8,
                        )
                    )
                    sq_lines.add(
                        Line(
                            [sq.get_left()[0] + frac * sq.width, sq.get_bottom()[1], 0],
                            [sq.get_left()[0] + frac * sq.width, sq.get_top()[1], 0],
                            color=C_BLUE_D,
                            stroke_width=0.8,
                        )
                    )
                sq_lbl_l = MathTex(r"65", font_size=24, color=C_SILVER).next_to(sq, LEFT, buff=0.18)
                sq_lbl_t = MathTex(r"65", font_size=24, color=C_SILVER).next_to(sq, UP, buff=0.16)
                sq_center = MathTex(r"4{,}225", font_size=30, color=C_YELLOW).move_to(sq)

                self.play(
                    FadeIn(sq),
                    FadeIn(sq_lines),
                    FadeIn(sq_lbl_l),
                    FadeIn(sq_lbl_t),
                    FadeIn(sq_center),
                    run_time=self.cue_time(0.85, lo=0.75, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_exact_match"):
                code_box = Rectangle(
                    width=6.2,
                    height=2.1,
                    fill_color="#070B11",
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.6,
                ).move_to([2.45, 0.15, 0.0])
                line1 = MathTex(
                    r"\text{table} = \text{nn.Embedding}(65,\, 65)",
                    font_size=24,
                    color=C_BLUE,
                ).move_to([2.45, 0.65, 0.0])
                line2 = MathTex(
                    r"\text{logits} = \text{table}(\text{idx})",
                    font_size=24,
                    color=C_TEAL,
                ).move_to([2.45, 0.05, 0.0])
                line3 = MathTex(
                    r"(4,\,8) \;\longrightarrow\; (4,\,8,\,65)",
                    font_size=24,
                    color=C_YELLOW,
                ).move_to([2.45, -0.52, 0.0])

                self.play(
                    FadeIn(code_box),
                    FadeIn(line1, shift=UP * 0.08),
                    FadeIn(line2, shift=UP * 0.08),
                    FadeIn(line3, shift=UP * 0.08),
                    run_time=self.cue_time(0.85, lo=0.75, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_next_loss"):
                next_tag = MathTex(
                    r"\text{Next: reshape } (4,\,8,\,65) \;\longrightarrow\; F.\text{cross\_entropy}",
                    font_size=25,
                    color=C_GOLD,
                ).move_to([0.0, -2.25, 0.0])
                next_hi = SurroundingRectangle(next_tag, color=C_YELLOW, buff=0.14, stroke_width=1.8)
                self.play(
                    FadeIn(next_tag, shift=UP * 0.10),
                    Create(next_hi),
                    run_time=self.cue_time(0.80, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 7:b2 — The loss: reshape to (B*T, C) for cross_entropy
# ===========================================================================
class Step7B2(BeatMovingCameraScene):
    step_id = "7:b2"
    step_title = "The loss: reshape to (B*T, C) for cross_entropy"

    NARRATION = [
        # Chapter 1: The PyTorch Shape Mismatch
        {
            "id": "b1a_btc_ready",
            "narration": "Our bigram forward pass outputs logits of shape B, T, C, which is 4 by 8 by 65.",
            "pause": 0.28,
        },
        {
            "id": "b1b_ce_expects",
            "narration": "PyTorch cross entropy expects the class channels C in dimension 1, not buried in dimension 2.",
            "pause": 0.30,
        },
        {
            "id": "b1c_stretch_idea",
            "narration": "Because every time step in every batch is an independent prediction, we can stretch B and T into one flat list.",
            "pause": 0.34,
        },
        # Chapter 2: Flattening with view
        {
            "id": "b2a_view_logits",
            "narration": "Calling logits dot view of B times T by C merges 4 batches of 8 tokens into 32 rows of 65 logits.",
            "pause": 0.28,
        },
        {
            "id": "b2b_view_targets",
            "narration": "We flatten targets from 4 by 8 into a matching 1D vector of 32 integer labels.",
            "pause": 0.30,
        },
        {
            "id": "b2c_aligned_rows",
            "narration": "Now row k of logits holds 65 scores, and entry k of targets names the single correct next token.",
            "pause": 0.34,
        },
        # Chapter 3: Cross Entropy on One Row
        {
            "id": "b3a_softmax_row",
            "narration": "Cross entropy first turns each row of 65 logits into probabilities via softmax.",
            "pause": 0.28,
        },
        {
            "id": "b3b_neg_log_prob",
            "narration": "It then plucks the probability assigned to the true target token and takes its negative natural log.",
            "pause": 0.30,
        },
        {
            "id": "b3c_mean_32",
            "narration": "Averaging those 32 negative log probabilities produces a single scalar loss for the entire batch.",
            "pause": 0.34,
        },
        # Chapter 4: The Uniform Sanity Check
        {
            "id": "b4a_uniform_guess",
            "narration": "Before any training, random weights should behave roughly like a uniform guess across all 65 characters.",
            "pause": 0.28,
        },
        {
            "id": "b4b_417_math",
            "narration": "The negative log of 1 over 65 equals natural log of 65, which is 4.174.",
            "pause": 0.30,
        },
        {
            "id": "b4c_ready_generate",
            "narration": "When our untrained model reports a loss near 4.7, we know the wiring is sound and we are ready to generate text.",
            "pause": 0.42,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The PyTorch Shape Mismatch
        # -------------------------------------------------------------------
        with self.chapter(
            "The PyTorch Shape Mismatch",
            "F.cross_entropy expects channels C in dim 1, so (B, T, C) must be reshaped.",
            slug="ch1_mismatch",
        ):
            with self.microbeat("b1a_btc_ready"):
                hdr1 = MathTex(
                    r"\text{logits}:\;(B,\,T,\,C) = (4,\,8,\,65)",
                    font_size=32,
                    color=C_BLUE,
                )
                self.set_header(hdr1, y=3.35, run_time=self.cue_time(0.24, lo=0.28, hi=0.52))
                self.set_shape_badge(
                    r"(4,\,8,\,65)",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                # Top row: actual shape (B=4, T=8, C=65)
                act_tag = MathTex(r"\text{Have:}", font_size=24, color=C_SILVER).move_to([-4.6, 1.25, 0.0])
                b_box = make_gate_box(r"B = 4", r"\text{dim } 0", color=C_BLUE, width=1.85, height=0.95).move_to([-2.1, 1.25, 0.0])
                t_box = make_gate_box(r"T = 8", r"\text{dim } 1", color=C_BLUE, width=1.85, height=0.95).move_to([0.2, 1.25, 0.0])
                c_box = make_gate_box(r"C = 65", r"\text{dim } 2", color=C_TEAL, width=1.85, height=0.95).move_to([2.5, 1.25, 0.0])
                have_row = VGroup(act_tag, b_box, t_box, c_box)

                self.play(
                    FadeIn(have_row, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.85, lo=0.75, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_ce_expects"):
                exp_tag = MathTex(r"\text{Want:}", font_size=24, color=C_GOLD).move_to([-4.6, -0.75, 0.0])
                n_box = make_gate_box(r"N", r"\text{dim } 0", color=C_GOLD, width=1.85, height=0.95).move_to([-2.1, -0.75, 0.0])
                ce_c_box = make_gate_box(r"C = 65", r"\text{dim } 1", color=C_TEAL, width=1.85, height=0.95).move_to([0.2, -0.75, 0.0])
                want_row = VGroup(exp_tag, n_box, ce_c_box)

                clash = Arrow(
                    t_box.get_bottom() + DOWN * 0.05,
                    ce_c_box.get_top() + UP * 0.05,
                    buff=0.06,
                    color=C_RED,
                    stroke_width=3.0,
                )
                clash_lbl = MathTex(
                    r"\text{dim } 1 \text{ mismatch: } T \neq C",
                    font_size=23,
                    color=C_RED,
                ).next_to(clash, RIGHT, buff=0.28)

                self.play(
                    FadeIn(want_row, shift=UP * 0.10),
                    GrowArrow(clash),
                    FadeIn(clash_lbl, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_stretch_idea"):
                merge_box = SurroundingRectangle(VGroup(b_box, t_box), color=C_YELLOW, buff=0.12, stroke_width=2.2)
                merge_lbl = MathTex(
                    r"N = B \cdot T = 4 \times 8 = 32 \;\Rightarrow\; (32,\, 65)",
                    font_size=25,
                    color=C_YELLOW,
                ).move_to([0.0, -2.25, 0.0])

                self.play(
                    Create(merge_box),
                    FadeOut(clash),
                    FadeOut(clash_lbl),
                    FadeIn(merge_lbl, shift=UP * 0.10),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )
                ch1_all = VGroup(have_row, want_row, merge_box, merge_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: Flattening with view
        # -------------------------------------------------------------------
        with self.chapter(
            "Flattening with view",
            "logits.view(B*T, C) and targets.view(B*T) align all 32 predictions row by row.",
            slug="ch2_view_flatten",
        ):
            with self.microbeat("b2a_view_logits"):
                hdr2 = MathTex(
                    r"\text{logits.view}(B \cdot T,\,C) \;\longrightarrow\; (32,\,65)",
                    font_size=31,
                    color=C_TEAL,
                )
                self.play(
                    FadeOut(ch1_all),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr2, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45))
                self.set_shape_badge(
                    r"\text{logits}:\;(32,\,65)",
                    color=C_TEAL,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                batch_cols = [C_BLUE, C_TEAL, C_GOLD, C_PURPLE]
                # Left: 4 separate (8, 65) batch slabs
                left_slabs = VGroup()
                for b in range(4):
                    s = Rectangle(
                        width=2.1,
                        height=0.72,
                        fill_color=lerp_hex("#060A10", batch_cols[b], 0.30),
                        fill_opacity=1.0,
                        stroke_color=batch_cols[b],
                        stroke_width=1.6,
                    )
                    lbl = MathTex(rf"b={b}\;(8 \times 65)", font_size=19, color=C_WHITE).move_to(s)
                    left_slabs.add(VGroup(s, lbl))
                left_slabs.arrange(DOWN, buff=0.22).move_to([-3.65, -0.15, 0.0])
                left_title = MathTex(r"(4,\,8,\,65)", font_size=23, color=C_SILVER).next_to(left_slabs, UP, buff=0.22)

                # Right: stacked flat (32, 65) matrix
                flat_slabs = VGroup()
                for b in range(4):
                    s = Rectangle(
                        width=2.6,
                        height=0.82,
                        fill_color=lerp_hex("#060A10", batch_cols[b], 0.32),
                        fill_opacity=1.0,
                        stroke_color=batch_cols[b],
                        stroke_width=1.4,
                    )
                    lbl = MathTex(rf"\text{{rows }} {b*8}\dots {b*8+7}", font_size=18, color=C_WHITE).move_to(s)
                    flat_slabs.add(VGroup(s, lbl))
                flat_slabs.arrange(DOWN, buff=0.02).move_to([0.55, -0.15, 0.0])
                flat_brackets = make_brackets(flat_slabs, color=C_SILVER, buff=0.09, tick=0.10, stroke_width=2.0)
                flat_title = MathTex(r"\text{logits}\;(32,\,65)", font_size=23, color=C_TEAL).next_to(flat_slabs, UP, buff=0.22)

                arr_view = Arrow(
                    left_slabs.get_right() + RIGHT * 0.16,
                    flat_brackets[0].get_left() + LEFT * 0.16,
                    buff=0.06,
                    color=C_YELLOW,
                    stroke_width=2.6,
                )
                view_lbl = MathTex(r".\text{view}(32, 65)", font_size=19, color=C_YELLOW).next_to(arr_view, UP, buff=0.10)

                self.play(
                    FadeIn(left_slabs),
                    FadeIn(left_title),
                    GrowArrow(arr_view),
                    FadeIn(view_lbl),
                    FadeIn(flat_slabs),
                    FadeIn(flat_brackets),
                    FadeIn(flat_title),
                    run_time=self.cue_time(0.88, lo=0.85, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_view_targets"):
                self.set_shape_badge(
                    r"\text{targets}:\;(32,)",
                    color=C_GOLD,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                tgt_slabs = VGroup()
                sample_y = [r"43, 58, \dots", r"39, 43, \dots", r"47, 57, \dots", r"61, 43, \dots"]
                for b in range(4):
                    s = Rectangle(
                        width=1.45,
                        height=0.82,
                        fill_color=lerp_hex("#0A0805", batch_cols[b], 0.24),
                        fill_opacity=1.0,
                        stroke_color=C_GOLD,
                        stroke_width=1.4,
                    )
                    lbl = MathTex(sample_y[b], font_size=17, color=C_WHITE).move_to(s)
                    tgt_slabs.add(VGroup(s, lbl))
                tgt_slabs.arrange(DOWN, buff=0.02).move_to([3.85, -0.15, 0.0])
                tgt_brackets = make_brackets(tgt_slabs, color=C_GOLD, buff=0.08, tick=0.09, stroke_width=2.0)
                tgt_title = MathTex(r"\text{targets}\;(32,)", font_size=23, color=C_GOLD).next_to(tgt_slabs, UP, buff=0.22)

                self.play(
                    FadeIn(tgt_slabs, shift=LEFT * 0.14),
                    FadeIn(tgt_brackets),
                    FadeIn(tgt_title),
                    run_time=self.cue_time(0.85, lo=0.75, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_aligned_rows"):
                # Highlight row k across both logits and targets
                row_k_l = Rectangle(
                    width=2.6,
                    height=0.26,
                    fill_color=C_YELLOW,
                    fill_opacity=0.28,
                    stroke_color=C_YELLOW,
                    stroke_width=2.0,
                ).move_to([0.55, 0.28, 0.0])
                row_k_r = Rectangle(
                    width=1.45,
                    height=0.26,
                    fill_color=C_YELLOW,
                    fill_opacity=0.28,
                    stroke_color=C_YELLOW,
                    stroke_width=2.0,
                ).move_to([3.85, 0.28, 0.0])
                pair_arr = Arrow(
                    row_k_r.get_left() + LEFT * 0.10,
                    row_k_l.get_right() + RIGHT * 0.10,
                    buff=0.06,
                    color=C_YELLOW,
                    stroke_width=2.4,
                )
                pair_note = MathTex(
                    r"\text{Row } k: \text{65 scores compared against true token } y_k",
                    font_size=23,
                    color=C_YELLOW,
                ).move_to([0.0, -2.45, 0.0])

                self.play(
                    Create(row_k_l),
                    Create(row_k_r),
                    GrowArrow(pair_arr),
                    FadeIn(pair_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.85, lo=0.75, hi=1.95, leave=0.25),
                    rate_func=smooth,
                )
                ch2_all = VGroup(
                    left_slabs, left_title, arr_view, view_lbl,
                    flat_slabs, flat_brackets, flat_title,
                    tgt_slabs, tgt_brackets, tgt_title,
                    row_k_l, row_k_r, pair_arr, pair_note,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Cross Entropy on One Row
        # -------------------------------------------------------------------
        with self.chapter(
            "Cross Entropy on One Row",
            "Softmax turns logits into probabilities, then -ln(p[y_k]) scores the true target.",
            slug="ch3_cross_entropy",
        ):
            with self.microbeat("b3a_softmax_row"):
                hdr3 = MathTex(
                    r"\mathcal{L}_k = -\ln p(y_k)",
                    font_size=33,
                    color=C_GOLD,
                )
                self.play(
                    FadeOut(ch2_all),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr3, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45))
                self.set_shape_badge(
                    r"\sum_{c=0}^{64} p_c = 1",
                    color=C_TEAL,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                # Left panel: 10-bar softmax distribution for row k
                probs_vals = [0.04, 0.09, 0.03, 0.14, 0.02, 0.24, 0.05, 0.18, 0.06, 0.15]
                spec_title = MathTex(r"\text{softmax}(\text{logits}_k)", font_size=23, color=C_TEAL).move_to([-3.25, 1.95, 0.0])
                spec = make_vocab_spectrum(
                    probs_vals,
                    highlight_idx=5,
                    bar_w=0.34,
                    gap=0.10,
                    max_h=2.25,
                    base_color=C_BLUE,
                    hi_color=C_YELLOW,
                ).move_to([-3.25, 0.05, 0.0])
                yk_lbl = MathTex(r"y_k", font_size=22, color=C_YELLOW).next_to(spec.bars[5], DOWN, buff=0.16)
                pk_lbl = MathTex(r"p(y_k)", font_size=21, color=C_YELLOW).next_to(spec.bars[5], UP, buff=0.12)

                self.play(
                    FadeIn(spec_title),
                    FadeIn(spec.baseline),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in spec.bars], lag_ratio=0.06),
                    FadeIn(yk_lbl),
                    FadeIn(pk_lbl),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_neg_log_prob"):
                # Right panel: -ln(p) curve on (0, 1]
                ax = Axes(
                    x_range=[0.0, 1.05, 0.25],
                    y_range=[0.0, 5.0, 1.0],
                    x_length=4.5,
                    y_length=3.1,
                    axis_config={"color": C_SILVER, "stroke_width": 1.6, "include_tip": False},
                ).move_to([2.95, 0.15, 0.0])
                x_ax_lbl = MathTex(r"p(y_k)", font_size=21, color=C_SILVER).next_to(ax.x_axis, DOWN, buff=0.18)
                y_ax_lbl = MathTex(r"-\ln p", font_size=21, color=C_GOLD).next_to(ax.y_axis, UP, buff=0.14)

                curve = ax.plot(lambda p: -math.log(p), x_range=[0.012, 1.0], color=C_GOLD, stroke_width=2.6)
                pt_low = Dot(ax.c2p(1.0 / 65.0, math.log(65.0)), radius=0.08, color=C_RED)
                lbl_low = MathTex(r"(1/65,\;4.17)", font_size=19, color=C_RED).next_to(pt_low, RIGHT, buff=0.14)
                pt_hi = Dot(ax.c2p(0.80, -math.log(0.80)), radius=0.08, color=C_GREEN)
                lbl_hi = MathTex(r"(0.80,\;0.22)", font_size=19, color=C_GREEN).next_to(pt_hi, UP, buff=0.14)

                self.play(
                    FadeIn(ax),
                    FadeIn(x_ax_lbl),
                    FadeIn(y_ax_lbl),
                    Create(curve),
                    FadeIn(pt_low),
                    FadeIn(lbl_low),
                    FadeIn(pt_hi),
                    FadeIn(lbl_hi),
                    run_time=self.cue_time(0.88, lo=0.85, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3c_mean_32"):
                mean_eq = MathTex(
                    r"\mathcal{L} = \frac{1}{B \cdot T}\sum_{k=1}^{32} -\ln p_k(y_k)",
                    font_size=27,
                    color=C_WHITE,
                ).move_to([0.0, -2.45, 0.0])
                mean_box = SurroundingRectangle(mean_eq, color=C_TEAL, buff=0.14, stroke_width=1.6)
                self.play(
                    FadeIn(mean_eq, shift=UP * 0.10),
                    Create(mean_box),
                    run_time=self.cue_time(0.85, lo=0.75, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )
                ch3_all = VGroup(
                    spec_title, spec, yk_lbl, pk_lbl,
                    ax, x_ax_lbl, y_ax_lbl, curve, pt_low, lbl_low, pt_hi, lbl_hi,
                    mean_eq, mean_box,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: The Uniform Sanity Check
        # -------------------------------------------------------------------
        with self.chapter(
            "The Uniform Sanity Check",
            "A random 65-way guess gives -ln(1/65) ~ 4.17, verifying our loss wiring.",
            slug="ch4_sanity_check",
        ):
            with self.microbeat("b4a_uniform_guess"):
                hdr4 = MathTex(
                    r"\text{Sanity Check: Uniform Guess Across } V = 65",
                    font_size=31,
                    color=C_TEAL,
                )
                self.play(
                    FadeOut(ch3_all),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr4, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45))
                self.set_shape_badge(
                    r"-\ln(1/65) \approx 4.174",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                uni_spec = make_vocab_spectrum(
                    [1.0 / 65.0] * 65,
                    highlight_idx=32,
                    bar_w=0.09,
                    gap=0.03,
                    max_h=1.15,
                    base_color=C_BLUE,
                    hi_color=C_YELLOW,
                ).move_to([0.0, 0.95, 0.0])
                uni_line = DashedLine(
                    [uni_spec.get_left()[0], uni_spec.bars[0].get_top()[1], 0.0],
                    [uni_spec.get_right()[0], uni_spec.bars[0].get_top()[1], 0.0],
                    color=C_TEAL,
                    stroke_width=1.6,
                )
                uni_lbl = MathTex(r"p_c = \frac{1}{65} \quad \forall\, c \in \{0,\dots,64\}", font_size=23, color=C_TEAL)
                uni_lbl.next_to(uni_line, UP, buff=0.18)

                self.play(
                    FadeIn(uni_spec.baseline),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in uni_spec.bars], lag_ratio=0.015),
                    Create(uni_line),
                    FadeIn(uni_lbl),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_417_math"):
                eq_417 = MathTex(
                    r"-\ln\!\left(\frac{1}{65}\right) = \ln(65) \approx 4.174",
                    font_size=31,
                    color=C_YELLOW,
                ).move_to([-2.45, -1.35, 0.0])

                # Mini sharp bar pair: Uniform 4.17 vs Init 4.73
                base_c = Line([1.3, -2.25, 0.0], [5.1, -2.25, 0.0], color=C_DIM, stroke_width=1.4)
                h_uni = 1.65 * (4.17 / 5.0)
                h_init = 1.65 * (4.73 / 5.0)
                b_uni = _sharp_bar(1.05, h_uni, C_TEAL).move_to([2.35, -2.25 + h_uni / 2.0, 0.0])
                b_init = _sharp_bar(1.05, h_init, C_GOLD).move_to([4.05, -2.25 + h_init / 2.0, 0.0])
                n_uni = MathTex(r"4.17", font_size=21, color=C_TEAL).next_to(b_uni, UP, buff=0.10)
                n_init = MathTex(r"4.73", font_size=21, color=C_GOLD).next_to(b_init, UP, buff=0.10)
                l_uni = MathTex(r"\text{Uniform}", font_size=18, color=C_SILVER).next_to(b_uni, DOWN, buff=0.14)
                l_init = MathTex(r"\text{Init}", font_size=18, color=C_GOLD).next_to(b_init, DOWN, buff=0.14)

                self.play(
                    FadeIn(eq_417, shift=UP * 0.10),
                    FadeIn(base_c),
                    GrowFromEdge(b_uni, DOWN),
                    GrowFromEdge(b_init, DOWN),
                    FadeIn(VGroup(n_uni, n_init, l_uni, l_init)),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_ready_generate"):
                ok_box = SurroundingRectangle(
                    VGroup(b_uni, b_init, n_uni, n_init, l_uni, l_init),
                    color=C_GREEN,
                    buff=0.16,
                    stroke_width=1.8,
                )
                ok_lbl = MathTex(r"\text{Loss verified }\checkmark", font_size=24, color=C_GREEN).next_to(eq_417, DOWN, buff=0.32)
                self.play(
                    Create(ok_box),
                    FadeIn(ok_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.80, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 7:b3 — generate: add one sampled token at a time
# ===========================================================================
class Step7B3(BeatMovingCameraScene):
    step_id = "7:b3"
    step_title = "generate: add one sampled token at a time"

    NARRATION = [
        # Chapter 1: Forward Pass and Last-Step Slice
        {
            "id": "b1a_start_prompt",
            "narration": "Generation starts with a prompt tensor idx of shape B by T, even just a single newline token of zeros.",
            "pause": 0.28,
        },
        {
            "id": "b1b_slice_last",
            "narration": "The model returns logits for every time step, so we slice logits colon, minus one, colon to keep only the final position.",
            "pause": 0.30,
        },
        {
            "id": "b1c_why_last",
            "narration": "Only that last time step predicts what comes after the current end of the sequence.",
            "pause": 0.34,
        },
        # Chapter 2: Softmax to Probabilities
        {
            "id": "b2a_raw_logits",
            "narration": "Those 65 numbers are unconstrained raw logits that can be positive or negative.",
            "pause": 0.28,
        },
        {
            "id": "b2b_softmax_probs",
            "narration": "Applying softmax along the last dimension exponentiates and normalizes them into positive probabilities summing to one.",
            "pause": 0.30,
        },
        {
            "id": "b2c_dist_ready",
            "narration": "Now every character in the vocabulary owns a slice of probability proportional to its score.",
            "pause": 0.34,
        },
        # Chapter 3: Multinomial Sampling and Concatenation
        {
            "id": "b3a_multinomial",
            "narration": "Instead of always picking the top score, torch dot multinomial draws one random token weighted by those probabilities.",
            "pause": 0.28,
        },
        {
            "id": "b3b_torch_cat",
            "narration": "Then torch dot cat appends idx next along dimension 1, stretching the sequence from length T to T plus one.",
            "pause": 0.30,
        },
        {
            "id": "b3c_prompt_intact",
            "narration": "Every original prompt token stays untouched at the front while each new prediction grows the right edge.",
            "pause": 0.34,
        },
        # Chapter 4: The Autoregressive Loop
        {
            "id": "b4a_loop_repeat",
            "narration": "The loop repeats max new tokens times, feeding the lengthened sequence straight back into the model.",
            "pause": 0.28,
        },
        {
            "id": "b4b_bigram_wasteful",
            "narration": "Passing the entire history feels wasteful for a bigram model, since it still only reads the very last token.",
            "pause": 0.30,
        },
        {
            "id": "b4c_future_proof",
            "narration": "Keeping the full history in generate now means this exact same loop will work unchanged when we add self-attention.",
            "pause": 0.42,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Forward Pass and Last-Step Slice
        # -------------------------------------------------------------------
        with self.chapter(
            "Forward Pass and Last-Step Slice",
            "Run self(idx) and slice logits[:, -1, :] to keep only the last time step.",
            slug="ch1_slice_last",
        ):
            with self.microbeat("b1a_start_prompt"):
                hdr1 = MathTex(
                    r"\text{generate}(\text{idx},\;\text{max\_new\_tokens})",
                    font_size=32,
                    color=C_BLUE,
                )
                self.set_header(hdr1, y=3.35, run_time=self.cue_time(0.24, lo=0.28, hi=0.52))
                self.set_shape_badge(
                    r"\text{idx}:\;(B,\,T)",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                toks = [r"\text{\textbackslash n}", r"\text{F}", r"\text{i}"]
                xs3 = [-2.2, -0.8, 0.6]
                prompt_tiles = VGroup()
                logit_cols = VGroup()
                arrows_down = VGroup()
                for i, ch in enumerate(toks):
                    t = _token_tile(ch, color=C_BLUE, width=0.95, height=0.62, font_size=24).move_to([xs3[i], 1.55, 0.0])
                    ti = MathTex(rf"t={i}", font_size=18, color=C_GREY).next_to(t, UP, buff=0.10)
                    prompt_tiles.add(VGroup(t, ti))

                    col_box = Rectangle(
                        width=0.95,
                        height=1.55,
                        fill_color=lerp_hex("#060D12", C_TEAL, 0.24),
                        fill_opacity=1.0,
                        stroke_color=C_TEAL,
                        stroke_width=1.5,
                    ).move_to([xs3[i], -0.65, 0.0])
                    col_lbl = MathTex(rf"\ell_{i}\;(65)", font_size=20, color=C_WHITE).move_to(col_box)
                    logit_cols.add(VGroup(col_box, col_lbl))

                    arr = Arrow(
                        t.get_bottom() + DOWN * 0.05,
                        col_box.get_top() + UP * 0.05,
                        buff=0.05,
                        color=C_SILVER,
                        stroke_width=2.0,
                    )
                    arrows_down.add(arr)

                self.play(
                    FadeIn(prompt_tiles),
                    LaggedStart(*[GrowArrow(a) for a in arrows_down], lag_ratio=0.15),
                    FadeIn(logit_cols),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_slice_last"):
                hdr1b = MathTex(
                    r"\text{logits} = \text{logits}[:, -1, :]",
                    r"\quad (B,\,T,\,C) \to (B,\,C)",
                    font_size=30,
                )
                hdr1b[0].set_color(C_YELLOW)
                hdr1b[1].set_color(C_SILVER)
                self.set_header(hdr1b, y=3.35, run_time=self.cue_time(0.24, lo=0.26, hi=0.48))
                self.set_shape_badge(
                    r"\text{logits}[:,-1,:]:\;(B,\,C)",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                last_hi = SurroundingRectangle(logit_cols[2], color=C_YELLOW, buff=0.08, stroke_width=2.4)
                last_tag = MathTex(r"t = -1 \text{ (keep)}", font_size=21, color=C_YELLOW).next_to(last_hi, DOWN, buff=0.16)

                self.play(
                    logit_cols[0].animate.set_opacity(0.22),
                    logit_cols[1].animate.set_opacity(0.22),
                    arrows_down[0].animate.set_opacity(0.22),
                    arrows_down[1].animate.set_opacity(0.22),
                    Create(last_hi),
                    FadeIn(last_tag, shift=UP * 0.08),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_why_last"):
                ghost_slot = DashedVMobject(
                    Rectangle(width=0.95, height=0.62, stroke_color=C_YELLOW, stroke_width=2.0),
                    num_dashes=18,
                ).move_to([2.35, 1.55, 0.0])
                ghost_q = MathTex(r"?", font_size=28, color=C_YELLOW).move_to(ghost_slot)
                pred_arr = CurvedArrow(
                    logit_cols[2].get_right() + RIGHT * 0.12,
                    ghost_slot.get_bottom() + DOWN * 0.08,
                    angle=0.45,
                    color=C_YELLOW,
                    stroke_width=2.6,
                    tip_length=0.15,
                )
                pred_lbl = MathTex(r"\text{predicts } t=3", font_size=21, color=C_YELLOW).next_to(ghost_slot, UP, buff=0.14)

                self.play(
                    Create(ghost_slot),
                    FadeIn(ghost_q),
                    Create(pred_arr),
                    FadeIn(pred_lbl),
                    run_time=self.cue_time(0.85, lo=0.75, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )
                ch1_all = VGroup(prompt_tiles, logit_cols, arrows_down, last_hi, last_tag, ghost_slot, ghost_q, pred_arr, pred_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: Softmax to Probabilities
        # -------------------------------------------------------------------
        with self.chapter(
            "Softmax to Probabilities",
            "F.softmax(logits, dim=-1) turns raw scores into a probability distribution summing to 1.",
            slug="ch2_softmax",
        ):
            with self.microbeat("b2a_raw_logits"):
                hdr2 = MathTex(
                    r"p = F.\text{softmax}(\text{logits},\;\text{dim}=-1)",
                    font_size=31,
                    color=C_TEAL,
                )
                self.play(
                    FadeOut(ch1_all),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr2, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45))
                self.set_shape_badge(
                    r"\text{logits}:\;(B,\,65)",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                # Signed raw logit bars around y = 0.25 baseline
                chars6 = ["r", "n", "s", "t", "e", "z"]
                raw_vals = [2.10, 1.40, 1.00, 0.55, -0.45, -1.35]
                y0 = 0.25
                xs6 = np.linspace(-3.2, 3.2, 6)
                zero_line = Line([-4.1, y0, 0.0], [4.1, y0, 0.0], color=C_SILVER, stroke_width=1.4)
                raw_bars = VGroup()
                raw_nums = VGroup()
                ch_lbls = VGroup()
                for i, (ch, val) in enumerate(zip(chars6, raw_vals)):
                    h = abs(val) * 0.72
                    col = C_BLUE if val >= 0 else C_RED
                    bar = _sharp_bar(0.72, h, col)
                    bar.move_to([xs6[i], y0 + (h / 2.0 if val >= 0 else -h / 2.0), 0.0])
                    num = MathTex(f"{val:+.2f}", font_size=19, color=col)
                    if val >= 0:
                        num.next_to(bar, UP, buff=0.10)
                    else:
                        num.next_to(bar, DOWN, buff=0.10)
                    cl = MathTex(rf"\text{{{ch}}}", font_size=22, color=C_WHITE).move_to([xs6[i], -1.65, 0.0])
                    raw_bars.add(bar)
                    raw_nums.add(num)
                    ch_lbls.add(cl)

                self.play(
                    FadeIn(zero_line),
                    FadeIn(raw_bars),
                    FadeIn(raw_nums),
                    FadeIn(ch_lbls),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_softmax_probs"):
                self.set_shape_badge(
                    r"\text{probs}:\;(B,\,65)",
                    color=C_TEAL,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                probs6 = [0.44, 0.22, 0.15, 0.09, 0.06, 0.04]
                y_base = -0.85
                prob_line = Line([-4.1, y_base, 0.0], [4.1, y_base, 0.0], color=C_SILVER, stroke_width=1.4)
                prob_bars = VGroup()
                prob_nums = VGroup()
                for i, p in enumerate(probs6):
                    h = p * 5.2
                    col = C_TEAL if i == 0 else C_BLUE
                    bar = _sharp_bar(0.72, h, col).move_to([xs6[i], y_base + h / 2.0, 0.0])
                    num = MathTex(f"{p:.2f}", font_size=20, color=col).next_to(bar, UP, buff=0.10)
                    prob_bars.add(bar)
                    prob_nums.add(num)

                self.play(
                    FadeOut(VGroup(zero_line, raw_bars, raw_nums)),
                    FadeIn(prob_line),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in prob_bars], lag_ratio=0.08),
                    FadeIn(prob_nums),
                    ch_lbls.animate.move_to([0.0, -1.25, 0.0]),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_dist_ready"):
                # Cumulative [0, 1] probability strip at bottom
                strip_w = 8.4
                strip_x0 = -strip_w / 2.0
                strip_y = -2.25
                seg_cols = [C_TEAL, C_BLUE, C_GOLD, C_PURPLE, C_BLUE_D, C_DIM]
                strip = VGroup()
                cur_x = strip_x0
                for ch, p, col in zip(chars6, probs6, seg_cols):
                    w = p * strip_w
                    r = Rectangle(
                        width=w,
                        height=0.52,
                        fill_color=lerp_hex("#060A10", col, 0.72),
                        fill_opacity=1.0,
                        stroke_color=BLACK,
                        stroke_width=1.2,
                    ).move_to([cur_x + w / 2.0, strip_y, 0.0])
                    if w >= 0.65:
                        tl = MathTex(rf"\text{{{ch}}}\;({p:.2f})", font_size=17, color=C_WHITE).move_to(r)
                        strip.add(VGroup(r, tl))
                    else:
                        strip.add(VGroup(r))
                    cur_x += w
                lbl_0 = MathTex("0", font_size=19, color=C_SILVER).next_to(strip, LEFT, buff=0.14)
                lbl_1 = MathTex("1", font_size=19, color=C_SILVER).next_to(strip, RIGHT, buff=0.14)

                self.play(
                    FadeIn(strip, shift=UP * 0.12),
                    FadeIn(lbl_0),
                    FadeIn(lbl_1),
                    run_time=self.cue_time(0.86, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )
                ch2_bars = VGroup(prob_line, prob_bars, prob_nums, ch_lbls)
                ch2_strip = VGroup(strip, lbl_0, lbl_1)

        # -------------------------------------------------------------------
        # CHAPTER 3: Multinomial Sampling and Concatenation
        # -------------------------------------------------------------------
        with self.chapter(
            "Multinomial Sampling and Concatenation",
            "torch.multinomial samples one next token and torch.cat appends it on dim 1.",
            slug="ch3_sample_cat",
        ):
            with self.microbeat("b3a_multinomial"):
                hdr3 = MathTex(
                    r"\text{idx\_next} = \text{multinomial}(p,\,1)",
                    r"\;\longrightarrow\;",
                    r"\text{cat}((\text{idx},\,\text{idx\_next}),\,\text{dim}=1)",
                    font_size=26,
                )
                hdr3[0].set_color(C_YELLOW)
                hdr3[1].set_color(C_SILVER)
                hdr3[2].set_color(C_GREEN)
                self.play(
                    FadeOut(ch2_bars),
                    ch2_strip.animate.move_to([0.0, 1.45, 0.0]),
                    run_time=self.cue_time(0.32, lo=0.30, hi=0.55, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr3, y=3.35, run_time=self.cue_time(0.22, lo=0.22, hi=0.42))
                self.set_shape_badge(
                    r"\text{idx\_next}:\;(B,\,1)",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                # Needle lands inside 'r' (x around -2.35 on the 8.4-wide strip)
                sample_x = -2.35
                needle = Arrow(
                    [sample_x, 2.38, 0.0],
                    [sample_x, 1.76, 0.0],
                    buff=0.04,
                    color=C_YELLOW,
                    stroke_width=3.2,
                )
                new_tok = _token_tile(
                    r"\text{r}",
                    color=C_YELLOW,
                    width=0.92,
                    height=0.64,
                    font_size=26,
                    solid_highlight=True,
                ).move_to([2.45, -0.35, 0.0])
                new_lbl = MathTex(r"\text{idx\_next}\;(B, 1)", font_size=20, color=C_YELLOW).next_to(new_tok, DOWN, buff=0.14)

                self.play(
                    GrowArrow(needle),
                    FadeIn(new_tok, shift=DOWN * 0.16),
                    FadeIn(new_lbl),
                    run_time=self.cue_time(0.86, lo=0.75, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_torch_cat"):
                self.set_shape_badge(
                    r"\text{idx}:\;(B,\,T+1)",
                    color=C_GREEN,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                seq3 = VGroup(
                    _token_tile(r"\text{\textbackslash n}", color=C_BLUE, width=0.92, height=0.64, font_size=24),
                    _token_tile(r"\text{F}", color=C_BLUE, width=0.92, height=0.64, font_size=26),
                    _token_tile(r"\text{i}", color=C_BLUE, width=0.92, height=0.64, font_size=26),
                ).arrange(RIGHT, buff=0.16).move_to([-1.25, -0.35, 0.0])

                target_x = seq3[-1].get_right()[0] + 0.16 + 0.92 / 2.0
                self.play(
                    FadeIn(seq3),
                    FadeOut(new_lbl),
                    run_time=self.cue_time(0.32, lo=0.30, hi=0.55, leave=0.35),
                    rate_func=smooth,
                )
                self.play(
                    new_tok.animate.move_to([target_x, -0.35, 0.0]),
                    run_time=self.cue_time(0.85, lo=0.65, hi=1.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3c_prompt_intact"):
                pre_brace = Line(
                    [seq3.get_left()[0], -0.95, 0.0],
                    [seq3.get_right()[0], -0.95, 0.0],
                    color=C_BLUE,
                    stroke_width=2.4,
                )
                pre_lbl = MathTex(r"\text{original prompt }(T=3)", font_size=20, color=C_BLUE).next_to(pre_brace, DOWN, buff=0.12)
                app_brace = Line(
                    [new_tok.get_left()[0], -0.95, 0.0],
                    [new_tok.get_right()[0], -0.95, 0.0],
                    color=C_GREEN,
                    stroke_width=2.4,
                )
                app_lbl = MathTex(r"+1\text{ sampled}", font_size=20, color=C_GREEN).next_to(app_brace, DOWN, buff=0.12)

                self.play(
                    Create(pre_brace),
                    FadeIn(pre_lbl),
                    Create(app_brace),
                    FadeIn(app_lbl),
                    run_time=self.cue_time(0.85, lo=0.75, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )
                ch3_all = VGroup(ch2_strip, needle, seq3, new_tok, pre_brace, pre_lbl, app_brace, app_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 4: The Autoregressive Loop
        # -------------------------------------------------------------------
        with self.chapter(
            "The Autoregressive Loop",
            "Repeating the loop grows idx one token at a time and works unchanged for full GPT.",
            slug="ch4_autoregressive",
        ):
            with self.microbeat("b4a_loop_repeat"):
                hdr4 = MathTex(
                    r"\text{Autoregressive Rollout: } T \to T+1 \to T+2 \to \dots",
                    font_size=30,
                    color=C_TEAL,
                )
                self.play(
                    FadeOut(ch3_all),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr4, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45))
                self.set_shape_badge(
                    r"(B,\,T) \to (B,\,T+N)",
                    color=C_TEAL,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                roll_chars = [r"\text{\textbackslash n}", r"\text{F}", r"\text{i}", r"\text{r}", r"\text{s}", r"\text{t}"]
                roll_tiles = VGroup()
                for i, ch in enumerate(roll_chars):
                    is_new = i >= 3
                    t = _token_tile(
                        ch,
                        color=C_TEAL if is_new else C_BLUE,
                        width=0.92,
                        height=0.64,
                        font_size=25,
                    )
                    roll_tiles.add(t)
                roll_tiles.arrange(RIGHT, buff=0.14).move_to([0.0, 0.95, 0.0])

                loop_arc = CurvedArrow(
                    roll_tiles[-1].get_bottom() + DOWN * 0.14,
                    roll_tiles[0].get_bottom() + DOWN * 0.14,
                    angle=-0.38,
                    color=C_GOLD,
                    stroke_width=2.4,
                    tip_length=0.16,
                )
                loop_lbl = MathTex(
                    r"\text{feed full }\text{idx}\text{ back into }\text{self(idx)}",
                    font_size=22,
                    color=C_GOLD,
                ).next_to(loop_arc, DOWN, buff=0.16)

                self.play(
                    FadeIn(roll_tiles[:3]),
                    LaggedStart(*[FadeIn(t, shift=LEFT * 0.14) for t in roll_tiles[3:]], lag_ratio=0.28),
                    Create(loop_arc),
                    FadeIn(loop_lbl),
                    run_time=self.cue_time(0.88, lo=0.85, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_bigram_wasteful"):
                note_waste = MathTex(
                    r"\text{Bigram only reads } x_{-1}\text{, ignoring } x_0 \dots x_{-2}",
                    font_size=23,
                    color=C_SILVER,
                ).move_to([0.0, -1.65, 0.0])
                last_ring = SurroundingRectangle(roll_tiles[-1], color=C_YELLOW, buff=0.07, stroke_width=2.2)
                self.play(
                    *[t.animate.set_opacity(0.32) for t in roll_tiles[:-1]],
                    roll_tiles[-1].box.animate.set_fill(C_YELLOW, opacity=1.0).set_stroke(C_YELLOW, width=2.0),
                    roll_tiles[-1].txt.animate.set_color(BLACK),
                    Create(last_ring),
                    FadeIn(note_waste, shift=UP * 0.08),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_future_proof"):
                future_lbl = MathTex(
                    r"\text{Same }\text{generate()}\text{ loop powers Self-Attention and full GPT }\checkmark",
                    font_size=24,
                    color=C_GREEN,
                ).move_to([0.0, -2.42, 0.0])
                future_box = SurroundingRectangle(future_lbl, color=C_GREEN, buff=0.14, stroke_width=1.8)
                self.play(
                    *[t.animate.set_opacity(1.0) for t in roll_tiles[:-1]],
                    FadeIn(future_lbl, shift=UP * 0.10),
                    Create(future_box),
                    run_time=self.cue_time(0.82, lo=0.70, hi=1.85, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 7:b4 — Train the bigram model with AdamW and estimate_loss
# ===========================================================================
class Step7B4(BeatMovingCameraScene):
    step_id = "7:b4"
    step_title = "Train the bigram model with AdamW and estimate_loss"

    NARRATION = [
        # Chapter 1: The Four-Line AdamW Step
        {
            "id": "b1a_adamw_setup",
            "narration": "To train the 65 by 65 lookup table, we hand its parameters to AdamW with a learning rate of 0.01.",
            "pause": 0.28,
        },
        {
            "id": "b1b_four_steps",
            "narration": "Each iteration clears old gradients, runs a forward pass on a random batch, backpropagates the loss, and nudges the table.",
            "pause": 0.30,
        },
        {
            "id": "b1c_table_shifts",
            "narration": "Rows for common pairs like t followed by h grow sharper, while impossible character jumps get pushed down.",
            "pause": 0.34,
        },
        # Chapter 2: Why Single-Batch Loss Is Noisy
        {
            "id": "b2a_lucky_unlucky",
            "narration": "Printing the loss of one random 32 by 8 batch produces a jagged, noisy curve because every batch is slightly lucky or unlucky.",
            "pause": 0.28,
        },
        {
            "id": "b2b_estimate_loss",
            "narration": "Our estimate loss helper wraps evaluation in torch no grad, switches to eval mode, and averages 200 fresh batches.",
            "pause": 0.30,
        },
        {
            "id": "b2c_train_restore",
            "narration": "Skipping gradients saves memory and speed, and restoring model dot train keeps layers like dropout ready for training.",
            "pause": 0.34,
        },
        # Chapter 3: The Bigram Plateau Around 2.49
        {
            "id": "b3a_fast_drop",
            "narration": "Over 3,000 steps of AdamW, validation loss plunges from 4.73 straight down to roughly 2.49.",
            "pause": 0.28,
        },
        {
            "id": "b3b_before_after",
            "narration": "Comparing samples shows clear progress: pure random punctuation turns into pronounceable, Shakespeare-like letter pairs.",
            "pause": 0.30,
        },
        {
            "id": "b3c_still_gibberish",
            "narration": "Yet the text is still gibberish, and training for ten times longer cannot break past that 2.49 floor.",
            "pause": 0.34,
        },
        # Chapter 4: Why Part C Needs Context
        {
            "id": "b4a_memory_one",
            "narration": "That plateau is not an optimizer bug; it is the hard information limit of looking at only one character.",
            "pause": 0.28,
        },
        {
            "id": "b4b_need_history",
            "narration": "To spell real words and hold grammar across lines, token t must gather information from earlier tokens zero through t.",
            "pause": 0.30,
        },
        {
            "id": "b4c_bridge_part_c",
            "narration": "In Part C, we break the bigram ceiling by letting tokens average their past, the exact seed of self-attention.",
            "pause": 0.42,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The Four-Line AdamW Step
        # -------------------------------------------------------------------
        with self.chapter(
            "The Four-Line AdamW Step",
            "AdamW updates the 65 x 65 table via zero_grad, forward, backward, and step.",
            slug="ch1_adamw_loop",
        ):
            with self.microbeat("b1a_adamw_setup"):
                hdr1 = MathTex(
                    r"\text{optimizer} = \text{AdamW}(m.\text{parameters}(),\;\text{lr}=10^{-2})",
                    font_size=29,
                    color=C_BLUE,
                )
                self.set_header(hdr1, y=3.35, run_time=self.cue_time(0.24, lo=0.28, hi=0.52))
                self.set_shape_badge(
                    r"4{,}225\text{ params}",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                g1 = make_gate_box(r"\text{zero\_grad}", r"\text{clear}", color=C_SILVER, width=2.2, height=0.92)
                g2 = make_gate_box(r"\text{forward}", r"\text{logits, loss}", color=C_BLUE, width=2.2, height=0.92)
                g3 = make_gate_box(r"\text{backward}", r"\nabla W", color=C_GOLD, width=2.2, height=0.92)
                g4 = make_gate_box(r"\text{step}", r"W \leftarrow W - \Delta", color=C_GREEN, width=2.2, height=0.92)
                gates = VGroup(g1, g2, g3, g4).arrange(RIGHT, buff=0.62).move_to([0.0, 1.25, 0.0])

                g_arrows = VGroup()
                for i in range(3):
                    g_arrows.add(
                        Arrow(
                            gates[i].get_right() + RIGHT * 0.04,
                            gates[i + 1].get_left() + LEFT * 0.04,
                            buff=0.04,
                            color=C_SILVER,
                            stroke_width=2.2,
                        )
                    )

                self.play(
                    FadeIn(gates, shift=DOWN * 0.10),
                    LaggedStart(*[GrowArrow(a) for a in g_arrows], lag_ratio=0.15),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_four_steps"):
                # Pulse through the 4-stage pipeline
                flashes = [
                    ShowPassingFlash(gates[i].box.copy().set_color(C_YELLOW).set_stroke(width=3.2), time_width=0.5)
                    for i in range(4)
                ]
                loop_lbl = MathTex(
                    r"\text{repeat for } 3{,}000 \text{ batches } (B=32,\,T=8)",
                    font_size=23,
                    color=C_SILVER,
                ).move_to([0.0, 0.25, 0.0])

                self.play(
                    LaggedStart(*flashes, lag_ratio=0.22),
                    FadeIn(loop_lbl),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_table_shifts"):
                # Mini 4x4 character transition slice showing 't'->'h', 'h'->'e' sharpening
                mini = AttentionGrid(4, cell_w=0.92, cell_h=0.46, gap=0.04).move_to([0.0, -1.45, 0.0])
                chs = ["t", "h", "e", r"\textvisiblespace"]
                vals = [
                    [-0.8, +2.4, +0.9, +1.1],
                    [-0.9, -1.2, +2.6, +0.2],
                    [+0.4, -0.5, -0.7, +2.1],
                    [+1.8, +1.2, +0.3, -1.4],
                ]
                r_lbls = VGroup()
                c_lbls = VGroup()
                c_nums = VGroup()
                for i, ch in enumerate(chs):
                    tx = rf"\text{{{ch}}}" if ch != r"\textvisiblespace" else r"\text{\textvisiblespace}"
                    rl = MathTex(tx, font_size=20, color=C_SILVER).next_to(mini.rects[i][0], LEFT, buff=0.24)
                    cl = MathTex(tx, font_size=20, color=C_SILVER).next_to(mini.rects[0][i], UP, buff=0.16)
                    r_lbls.add(rl)
                    c_lbls.add(cl)
                    for j in range(4):
                        v = vals[i][j]
                        hi = v >= 2.0
                        col = C_GREEN if hi else (C_BLUE if v > 0 else C_RED)
                        mini.rects[i][j].set_fill(
                            lerp_hex("#080C12", col, 0.50 if hi else 0.18), opacity=1.0
                        )
                        mini.rects[i][j].set_stroke(C_GREEN if hi else C_DIM, width=1.6 if hi else 0.9)
                        c_nums.add(mini.make_cell_label(i, j, f"{v:+.1f}", color=C_WHITE, font_size=17))

                self.play(
                    FadeOut(loop_lbl),
                    FadeIn(mini),
                    FadeIn(r_lbls),
                    FadeIn(c_lbls),
                    FadeIn(c_nums),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )
                ch1_all = VGroup(gates, g_arrows, mini, r_lbls, c_lbls, c_nums)

        # -------------------------------------------------------------------
        # CHAPTER 2: Why Single-Batch Loss Is Noisy
        # -------------------------------------------------------------------
        with self.chapter(
            "Smoothing Loss with estimate_loss",
            "Averaging 200 batches under @torch.no_grad() and model.eval() removes batch noise.",
            slug="ch2_noisy_loss",
        ):
            with self.microbeat("b2a_lucky_unlucky"):
                hdr2 = MathTex(
                    r"\text{Single-Batch Loss vs }\text{estimate\_loss}()",
                    font_size=31,
                    color=C_GOLD,
                )
                self.play(
                    FadeOut(ch1_all),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr2, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45))
                self.set_shape_badge(
                    r"B=32,\;T=8",
                    color=C_GOLD,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                ax = Axes(
                    x_range=[0, 3000, 600],
                    y_range=[2.0, 5.0, 0.5],
                    x_length=7.2,
                    y_length=4.1,
                    axis_config={"color": C_SILVER, "stroke_width": 1.6, "include_tip": False},
                ).move_to([-1.65, -0.20, 0.0])
                x_lbl = MathTex(r"\text{step}", font_size=21, color=C_SILVER).next_to(ax.x_axis, DOWN, buff=0.18)
                y_lbl = MathTex(r"\text{loss}", font_size=21, color=C_SILVER).next_to(ax.y_axis, UP, buff=0.14)
                tick_0 = MathTex("0", font_size=18, color=C_GREY).next_to(ax.c2p(0, 2.0), DOWN, buff=0.14)
                tick_3k = MathTex("3000", font_size=18, color=C_GREY).next_to(ax.c2p(3000, 2.0), DOWN, buff=0.14)
                tick_25 = MathTex("2.5", font_size=18, color=C_GREY).next_to(ax.c2p(0, 2.5), LEFT, buff=0.14)
                tick_47 = MathTex("4.7", font_size=18, color=C_GREY).next_to(ax.c2p(0, 4.7), LEFT, buff=0.14)

                # Deterministic noisy single-batch curve
                xs_n = np.linspace(0, 3000, 65)
                base_curve = 2.49 + 2.24 * np.exp(-xs_n / 340.0)
                rng = np.random.default_rng(1337)
                noisy_y = np.clip(base_curve + rng.normal(0.0, 0.16, size=len(xs_n)), 2.08, 4.95)
                noisy_pts = [ax.c2p(float(x), float(y)) for x, y in zip(xs_n, noisy_y)]
                noisy_path = VGroup(*[
                    Line(noisy_pts[i], noisy_pts[i + 1], color=C_RED, stroke_width=1.6, stroke_opacity=0.68)
                    for i in range(len(noisy_pts) - 1)
                ])
                noisy_tag = MathTex(r"\text{1 batch (noisy)}", font_size=20, color=C_RED).move_to([3.85, 1.55, 0.0])

                self.play(
                    FadeIn(ax),
                    FadeIn(VGroup(x_lbl, y_lbl, tick_0, tick_3k, tick_25, tick_47)),
                    Create(noisy_path),
                    FadeIn(noisy_tag),
                    run_time=self.cue_time(0.88, lo=0.85, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_estimate_loss"):
                self.set_shape_badge(
                    r"\text{eval\_iters}=200",
                    color=C_TEAL,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                # Smooth train/val curves from estimate_loss
                xs_s = np.linspace(0, 3000, 11)
                tr_y = [4.73, 2.82, 2.58, 2.52, 2.49, 2.47, 2.46, 2.46, 2.45, 2.45, 2.45]
                va_y = [4.73, 2.84, 2.60, 2.54, 2.51, 2.50, 2.49, 2.49, 2.49, 2.49, 2.49]
                tr_pts = [ax.c2p(float(x), float(y)) for x, y in zip(xs_s, tr_y)]
                va_pts = [ax.c2p(float(x), float(y)) for x, y in zip(xs_s, va_y)]
                tr_path = VGroup(*[Line(tr_pts[i], tr_pts[i + 1], color=C_BLUE, stroke_width=2.8) for i in range(len(tr_pts) - 1)])
                va_path = VGroup(*[Line(va_pts[i], va_pts[i + 1], color=C_GOLD, stroke_width=2.8) for i in range(len(va_pts) - 1)])

                helper_box = Rectangle(
                    width=3.85,
                    height=2.25,
                    fill_color="#070B11",
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.6,
                ).move_to([4.15, -0.30, 0.0])
                h_l1 = MathTex(r"\text{@torch.no\_grad()}", font_size=20, color=C_YELLOW).move_to([4.15, 0.42, 0.0])
                h_l2 = MathTex(r"\text{model.eval()}", font_size=20, color=C_TEAL).move_to([4.15, -0.04, 0.0])
                h_l3 = MathTex(r"\text{mean of } 200 \text{ batches}", font_size=19, color=C_WHITE).move_to([4.15, -0.52, 0.0])
                h_l4 = MathTex(r"\text{model.train()}", font_size=20, color=C_GREEN).move_to([4.15, -0.98, 0.0])
                helper_grp = VGroup(helper_box, h_l1, h_l2, h_l3, h_l4)

                self.play(
                    noisy_path.animate.set_opacity(0.22),
                    Create(tr_path),
                    Create(va_path),
                    FadeIn(helper_grp, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.88, lo=0.85, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_train_restore"):
                hi_nograd = SurroundingRectangle(h_l1, color=C_YELLOW, buff=0.06, stroke_width=1.6)
                hi_train = SurroundingRectangle(h_l4, color=C_GREEN, buff=0.06, stroke_width=1.6)
                self.play(
                    Create(hi_nograd),
                    Create(hi_train),
                    run_time=self.cue_time(0.82, lo=0.70, hi=1.85, leave=0.25),
                    rate_func=smooth,
                )
                ch2_keep_plot = VGroup(ax, x_lbl, y_lbl, tick_0, tick_3k, tick_25, tick_47, noisy_path, tr_path, va_path)
                ch2_side = VGroup(noisy_tag, helper_grp, hi_nograd, hi_train)

        # -------------------------------------------------------------------
        # CHAPTER 3: The Bigram Plateau Around 2.49
        # -------------------------------------------------------------------
        with self.chapter(
            "The Bigram Plateau Around 2.49",
            "Loss drops from 4.73 to 2.49, producing pronounceable gibberish that stalls at 2.49.",
            slug="ch3_plateau",
        ):
            with self.microbeat("b3a_fast_drop"):
                hdr3 = MathTex(
                    r"\text{Validation Loss: } 4.73 \;\longrightarrow\; 2.49 \text{ (Plateau)}",
                    font_size=31,
                    color=C_GOLD,
                )
                self.set_header(hdr3, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45))
                self.set_shape_badge(
                    r"\text{val loss} \approx 2.49",
                    color=C_GOLD,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                ceil_line = DashedLine(
                    ax.c2p(0, 2.49),
                    ax.c2p(3000, 2.49),
                    color=C_RED,
                    stroke_width=2.0,
                )
                end_dot = Dot(ax.c2p(3000, 2.49), radius=0.09, color=C_YELLOW)
                ceil_lbl = MathTex(r"2.49\text{ floor}", font_size=22, color=C_RED).next_to(end_dot, UP, buff=0.18)

                self.play(
                    FadeOut(ch2_side),
                    Create(ceil_line),
                    FadeIn(end_dot),
                    FadeIn(ceil_lbl),
                    run_time=self.cue_time(0.86, lo=0.75, hi=1.95, leave=0.25),
                    rate_func=smooth,
                )
                ch3_plot_all = VGroup(ch2_keep_plot, ceil_line, end_dot, ceil_lbl)

            with self.microbeat("b3b_before_after"):
                self.play(
                    FadeOut(ch3_plot_all),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )

                # Before and After sample panels
                bef_box = Rectangle(
                    width=10.8,
                    height=1.55,
                    fill_color="#120909",
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.6,
                ).move_to([0.0, 1.05, 0.0])
                bef_hdr = MathTex(r"\text{Before training (val loss } 4.73\text{):}", font_size=22, color=C_RED).move_to([-3.15, 1.48, 0.0])
                bef_txt = MathTex(
                    r"\text{``SKIcLT;AcELMoTbvZv C?nq-QE33:CJqkOKH''}",
                    font_size=23,
                    color=C_SILVER,
                ).move_to([0.0, 0.78, 0.0])

                aft_box = Rectangle(
                    width=10.8,
                    height=1.55,
                    fill_color="#071216",
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.6,
                ).move_to([0.0, -1.00, 0.0])
                aft_hdr = MathTex(r"\text{After 3,000 steps (val loss } 2.49\text{):}", font_size=22, color=C_TEAL).move_to([-2.95, -0.57, 0.0])
                aft_txt = MathTex(
                    r"\text{``Shisacas le / Heiet havenuke g h hough jooo me''}",
                    font_size=23,
                    color=C_WHITE,
                ).move_to([0.0, -1.27, 0.0])

                self.play(
                    FadeIn(VGroup(bef_box, bef_hdr, bef_txt), shift=DOWN * 0.10),
                    FadeIn(VGroup(aft_box, aft_hdr, aft_txt), shift=UP * 0.10),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.05, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3c_still_gibberish"):
                wall_lbl = MathTex(
                    r"\text{Hard Bigram Ceiling: } \sim 2.49 \text{ (cannot spell real words)}",
                    font_size=24,
                    color=C_RED,
                ).move_to([0.0, -2.50, 0.0])
                wall_hi = SurroundingRectangle(wall_lbl, color=C_RED, buff=0.12, stroke_width=1.6)
                self.play(
                    FadeIn(wall_lbl, shift=UP * 0.08),
                    Create(wall_hi),
                    run_time=self.cue_time(0.84, lo=0.70, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )
                ch3_samples = VGroup(bef_box, bef_hdr, bef_txt, aft_box, aft_hdr, aft_txt, wall_lbl, wall_hi)

        # -------------------------------------------------------------------
        # CHAPTER 4: Why Part C Needs Context
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Part C Needs Context",
            "Breaking the 2.49 ceiling requires token t to gather context from 0..t.",
            slug="ch4_why_part_c",
        ):
            with self.microbeat("b4a_memory_one"):
                hdr4 = MathTex(
                    r"\text{Why Bigram Plateaus: Context Length} = 1",
                    font_size=31,
                    color=C_GOLD,
                )
                self.play(
                    FadeOut(ch3_samples),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr4, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45))
                self.set_shape_badge(
                    r"\text{context} = 1 \to t+1",
                    color=C_TEAL,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30),
                )

                word = ["B", "e", "f", "o", "r", "e"]
                xs6 = np.linspace(-3.4, 3.4, 6)
                w_tiles = VGroup()
                for i, ch in enumerate(word):
                    is_t = i == 4
                    tile = _token_tile(
                        rf"\text{{{ch}}}",
                        color=C_YELLOW if is_t else C_BLUE,
                        width=0.92,
                        height=0.66,
                        font_size=26,
                        solid_highlight=is_t,
                    ).move_to([xs6[i], 0.95, 0.0])
                    if not is_t:
                        tile.set_opacity(0.28)
                    w_tiles.add(tile)
                t_lbl = MathTex(r"x_t", font_size=22, color=C_YELLOW).next_to(w_tiles[4], DOWN, buff=0.16)

                self.play(
                    FadeIn(w_tiles),
                    FadeIn(t_lbl),
                    run_time=self.cue_time(0.85, lo=0.75, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_need_history"):
                ctx_arcs = VGroup()
                for i in range(4):
                    ctx_arcs.add(
                        CurvedArrow(
                            w_tiles[i].get_top() + UP * 0.06,
                            w_tiles[4].get_top() + UP * 0.06,
                            angle=-0.42,
                            color=C_TEAL,
                            stroke_width=2.2,
                            tip_length=0.13,
                        )
                    )
                ctx_lbl = MathTex(
                    r"\text{Token } t \text{ must read past tokens } 0 \dots t",
                    font_size=24,
                    color=C_TEAL,
                ).move_to([0.0, -0.55, 0.0])

                self.play(
                    *[w_tiles[i].animate.set_opacity(1.0) for i in range(4)],
                    LaggedStart(*[Create(a) for a in ctx_arcs], lag_ratio=0.15),
                    FadeIn(ctx_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_bridge_part_c"):
                b_bi = make_gate_box(r"\text{Bigram}", r"\text{val } 2.49", color=C_BLUE, width=2.55, height=0.92)
                b_bow = make_gate_box(r"\text{Part C: xbow}", r"\text{average } 0\dots t", color=C_TEAL, width=2.75, height=0.92)
                b_sa = make_gate_box(r"\text{Self-Attention}", r"\text{weighted } 0\dots t", color=C_GOLD, width=2.85, height=0.92)
                road = VGroup(b_bi, b_bow, b_sa).arrange(RIGHT, buff=0.70).move_to([0.0, -2.05, 0.0])
                a1 = Arrow(b_bi.get_right() + RIGHT * 0.05, b_bow.get_left() + LEFT * 0.05, buff=0.04, color=C_SILVER, stroke_width=2.2)
                a2 = Arrow(b_bow.get_right() + RIGHT * 0.05, b_sa.get_left() + LEFT * 0.05, buff=0.04, color=C_SILVER, stroke_width=2.2)
                hi_c = SurroundingRectangle(b_bow, color=C_YELLOW, buff=0.10, stroke_width=2.0)

                self.play(
                    FadeIn(road, shift=UP * 0.12),
                    GrowArrow(a1),
                    GrowArrow(a2),
                    Create(hi_c),
                    run_time=self.cue_time(0.84, lo=0.75, hi=1.95, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)
