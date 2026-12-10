"""Video 7 (Let's build GPT) Parts E-G: Multi-Head Attention, Feed-Forward, Residual Blocks.

3Blue1Brown Manim CE 0.22.1 explainer scenes matching Step7C4 / Step7D1 craft:
  - Step7E1 (7:e1): MultiHeadAttention: heads side by side (4 parallel heads x 8 = 32, torch.cat)
  - Step7F1 (7:f1): FeedFoward: a Linear and a ReLU per token (per-token Linear(32,32) + ReLU clamp)
  - Step7G1 (7:g1): Block: attention then feed-forward, with residuals (highway, self.proj, 4x FFN, grad flow)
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
    Axes,
    Circle,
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
    Text,
    TransformFromCopy,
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
    C_GREY,
    C_PURPLE,
    C_RED,
    C_SILVER,
    C_TEAL,
    C_WHITE,
    C_YELLOW,
    FONT_SANS,
    largest_remainder_round,
    lerp_hex,
    make_brackets,
    make_gate_box,
    make_numeric_vector,
    make_token_chip,
    make_vector_column,
)


# ===========================================================================
# 7:e1 — MultiHeadAttention: heads side by side
# ===========================================================================
class Step7E1(BeatMovingCameraScene):
    step_id = "7:e1"
    step_title = "MultiHeadAttention: heads side by side"

    NARRATION = [
        # Chapter 1: Why Multiple Heads
        {
            "id": "b1a_single_limit",
            "narration": "A single attention head blends the past through just one set of weights.",
            "pause": 0.25,
        },
        {
            "id": "b1b_many_questions",
            "narration": "Yet tokens in language have many different things to talk about at once.",
            "pause": 0.25,
        },
        {
            "id": "b1c_four_channels",
            "narration": "One channel might track vowels and consonants, another punctuation, another local syntax, and another long range echoes.",
            "pause": 0.35,
        },
        {
            "id": "b1d_group_conv",
            "narration": "Just like group convolutions, running independent heads in parallel gives each token multiple communication channels.",
            "pause": 0.35,
        },
        # Chapter 2: Splitting Channels
        {
            "id": "b2a_budget",
            "narration": "Instead of making the vector four times larger, we keep the same thirty two channel budget.",
            "pause": 0.25,
        },
        {
            "id": "b2b_divide",
            "narration": "We split thirty two dimensions across four heads, giving each head a size of eight.",
            "pause": 0.30,
        },
        {
            "id": "b2c_modulelist",
            "narration": "In PyTorch, an nn dot ModuleList holds these four independent Head modules side by side.",
            "pause": 0.35,
        },
        # Chapter 3: Parallel Attention Maps
        {
            "id": "b3a_four_grids",
            "narration": "Every head receives the same input x, but applies its own query, key, and value projections.",
            "pause": 0.25,
        },
        {
            "id": "b3b_distinct_patterns",
            "narration": "So all four heads compute four completely different causal attention maps at the same time.",
            "pause": 0.30,
        },
        {
            "id": "b3c_zoom_compare",
            "narration": "Zooming in, head one locks onto nearby consonants while head two reaches back to earlier punctuation.",
            "pause": 0.35,
        },
        {
            "id": "b3d_four_outputs",
            "narration": "Each head produces an output tensor of shape B by T by eight.",
            "pause": 0.35,
        },
        # Chapter 4: Concatenate Back to C
        {
            "id": "b4a_cat_dim",
            "narration": "To recombine them, torch dot cat stitches the four eight wide strips along the last dimension.",
            "pause": 0.25,
        },
        {
            "id": "b4b_restore_32",
            "narration": "Four times eight restores the exact thirty two channels, preserving shape B by T by thirty two.",
            "pause": 0.30,
        },
        {
            "id": "b4c_takeaway",
            "narration": "Later in the residual block, a linear projection will mix these concatenated heads together, but already our tokens converse across four rich channels at once.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        head_colors = [C_YELLOW, C_TEAL, C_BLUE, C_PURPLE]
        head_roles = ["vowels / consonants", "punctuation", "local syntax", "long-range echo"]
        tokens = ["'s'", "','", "'p'", "'a'"]

        # 4 distinct causal attention matrices (rows sum to 1.00)
        head_weights = [
            # Head 1 (Yellow): vowel 'a' locks onto consonants 's' & 'p'
            [
                [1.00, 0.00, 0.00, 0.00],
                [0.45, 0.55, 0.00, 0.00],
                [0.72, 0.08, 0.20, 0.00],
                [0.42, 0.06, 0.46, 0.06],
            ],
            # Head 2 (Teal): reaches back to punctuation ',' at t_1
            [
                [1.00, 0.00, 0.00, 0.00],
                [0.15, 0.85, 0.00, 0.00],
                [0.10, 0.74, 0.16, 0.00],
                [0.08, 0.68, 0.14, 0.10],
            ],
            # Head 3 (Blue): local syntax (strong previous-token diagonal)
            [
                [1.00, 0.00, 0.00, 0.00],
                [0.64, 0.36, 0.00, 0.00],
                [0.12, 0.58, 0.30, 0.00],
                [0.06, 0.14, 0.62, 0.18],
            ],
            # Head 4 (Purple): long-range echo anchored on t_0
            [
                [1.00, 0.00, 0.00, 0.00],
                [0.82, 0.18, 0.00, 0.00],
                [0.76, 0.12, 0.12, 0.00],
                [0.70, 0.08, 0.10, 0.12],
            ],
        ]

        # -------------------------------------------------------------------
        # CHAPTER 1: Why Multiple Heads
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Multiple Heads",
            "One attention head gives a single channel; language needs parallel heads asking different questions.",
            slug="ch1_why_multi",
        ):
            with self.microbeat("b1a_single_limit"):
                hdr1 = MathTex(r"\text{Single Head: } 1 \text{ communication channel}", font_size=34)
                hdr1.set_color(C_SILVER)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.24, lo=0.32, hi=0.55))
                self.set_shape_badge(
                    r"\text{1 head: } (B, T, 32)",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.22, hi=0.40),
                )

                single_grid = AttentionGrid(4, cell_w=0.72, cell_h=0.52, gap=0.04)
                single_grid.move_to([-2.75, 0.05, 0])
                sg_title = MathTex(r"\text{Head}_1", font_size=26, color=C_BLUE)
                sg_title.next_to(single_grid, UP, buff=0.18)

                sg_labels = VGroup()
                for r in range(4):
                    for c in range(4):
                        w = head_weights[0][r][c]
                        if c > r:
                            single_grid.rects[r][c].set_fill("#090C11", opacity=1.0)
                            lbl = single_grid.make_cell_label(r, c, "0", color=C_DIM, font_size=18)
                        else:
                            single_grid.rects[r][c].set_fill(
                                lerp_hex("#0C1520", C_BLUE, 0.16 + 0.72 * w), opacity=1.0
                            )
                            lbl = single_grid.make_cell_label(r, c, f"{w:.2f}", color=C_WHITE, font_size=18)
                        sg_labels.add(lbl)

                tok_row = VGroup()
                for i, tok in enumerate(tokens):
                    ch = make_token_chip(tok, rf"t_{i}", color=C_SILVER, width=0.82, height=0.44)
                    tok_row.add(ch)
                tok_row.arrange(RIGHT, buff=0.38)
                tok_row.move_to([2.65, 0.55, 0])

                single_arc = CurvedArrow(
                    tok_row[3].box.get_bottom() + DOWN * 0.12,
                    tok_row[0].box.get_bottom() + DOWN * 0.12,
                    angle=-0.42,
                    color=C_BLUE,
                    stroke_width=2.6,
                    tip_length=0.16,
                )
                single_note = Text("only 1 blend per token", font=FONT_SANS, font_size=18, color=C_GREY)
                single_note.next_to(single_arc, DOWN, buff=0.22)

                self.play(
                    FadeIn(single_grid),
                    FadeIn(sg_title),
                    FadeIn(sg_labels),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.12) for c in tok_row], lag_ratio=0.12),
                    Create(single_arc),
                    FadeIn(single_note),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_many_questions"):
                q_prompt = Text(
                    "What if a token needs several distinct signals at once?",
                    font=FONT_SANS,
                    font_size=21,
                    color=C_WHITE,
                )
                q_prompt.move_to([2.65, -1.65, 0])
                tok_hi = SurroundingRectangle(tok_row[3], color=C_YELLOW, buff=0.06, stroke_width=2.0)

                self.play(
                    Create(tok_hi),
                    FadeOut(single_note),
                    single_grid.animate.set_opacity(0.35),
                    sg_labels.animate.set_opacity(0.35),
                    sg_title.animate.set_opacity(0.35),
                    FadeIn(q_prompt, shift=UP * 0.10),
                    run_time=self.cue_time(0.90, lo=1.00, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_four_channels"):
                # Fade single-head diagram, show 4 parallel communication channels radiating from tokens
                self.play(
                    FadeOut(single_grid),
                    FadeOut(sg_labels),
                    FadeOut(sg_title),
                    FadeOut(single_arc),
                    FadeOut(tok_hi),
                    FadeOut(q_prompt),
                    tok_row.animate.move_to([0.0, 1.85, 0]),
                    run_time=self.cue_time(0.28, lo=0.45, hi=0.80, leave=0.30),
                    rate_func=smooth,
                )

                ch_boxes = VGroup()
                ch_arrows = VGroup()
                ch_x = [-4.50, -1.50, 1.50, 4.50]
                src_targets = [
                    (tok_row[3], tok_row[2]),
                    (tok_row[3], tok_row[1]),
                    (tok_row[2], tok_row[1]),
                    (tok_row[3], tok_row[0]),
                ]
                for i in range(4):
                    col = head_colors[i]
                    box = Rectangle(
                        width=2.55,
                        height=1.22,
                        fill_color=lerp_hex("#000000", col, 0.14),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.8,
                    )
                    box.move_to([ch_x[i], -0.85, 0])
                    h_lbl = MathTex(rf"\text{{Head}}_{{{i + 1}}}", font_size=26, color=col)
                    r_lbl = Text(head_roles[i], font=FONT_SANS, font_size=16, color=C_WHITE)
                    inner = VGroup(h_lbl, r_lbl).arrange(DOWN, buff=0.14).move_to(box)
                    ch_boxes.add(VGroup(box, inner))

                    arr = Arrow(
                        tok_row[3 if i != 2 else 2].box.get_bottom() + DOWN * 0.08,
                        box.get_top() + UP * 0.06,
                        buff=0.06,
                        color=col,
                        stroke_width=2.0,
                        tip_length=0.16,
                    )
                    ch_arrows.add(arr)

                self.play(
                    LaggedStart(
                        *[FadeIn(VGroup(ch_arrows[i], ch_boxes[i]), shift=DOWN * 0.14) for i in range(4)],
                        lag_ratio=0.22,
                    ),
                    run_time=self.cue_time(0.92, lo=1.60, hi=3.80, leave=0.30),
                    rate_func=smooth,
                )

            with self.microbeat("b1d_group_conv"):
                hdr1d = MathTex(
                    r"\text{MultiHeadAttention: }",
                    r"4 \text{ parallel communication channels}",
                    font_size=34,
                )
                hdr1d[0].set_color(C_WHITE)
                hdr1d[1].set_color(C_TEAL)
                self.set_header(hdr1d, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))

                gc_note = Text(
                    "Like group convolutions: multiple independent channels in parallel",
                    font=FONT_SANS,
                    font_size=19,
                    color=C_SILVER,
                )
                gc_note.move_to([0.0, -2.25, 0])

                self.play(
                    FadeIn(gc_note, shift=UP * 0.10),
                    LaggedStart(
                        *[
                            ShowPassingFlash(
                                SurroundingRectangle(ch_boxes[i], color=head_colors[i], buff=0.04, stroke_width=2.6),
                                time_width=0.5,
                            )
                            for i in range(4)
                        ],
                        lag_ratio=0.15,
                    ),
                    run_time=self.cue_time(0.90, lo=1.30, hi=2.80, leave=0.30),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Splitting Channels
        # -------------------------------------------------------------------
        with self.chapter(
            "Splitting Channels",
            "Keep the 32-channel budget constant by dividing into 4 heads of size 8 inside nn.ModuleList.",
            slug="ch2_split_channels",
        ):
            with self.microbeat("b2a_budget"):
                hdr2 = MathTex(
                    r"C = 32",
                    r"\;\longrightarrow\;",
                    r"4 \text{ heads} \times 8 \text{ dims}",
                    font_size=34,
                )
                hdr2[0].set_color(C_BLUE)
                hdr2[1].set_color(C_GREY)
                hdr2[2].set_color(C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.32, hi=0.55))
                self.set_shape_badge(
                    r"n_{\text{embd}} = 32",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.38),
                )

                self.play(
                    FadeOut(tok_row),
                    FadeOut(ch_boxes),
                    FadeOut(ch_arrows),
                    FadeOut(gc_note),
                    run_time=self.cue_time(0.24, lo=0.35, hi=0.60, leave=0.25),
                )

                # Build 32-cell contiguous channel bar (4 groups of 8 cells)
                seg_groups = VGroup()
                cell_w = 0.28
                cell_h = 0.56
                cell_gap = 0.03
                for h_idx in range(4):
                    seg = VGroup()
                    for k in range(8):
                        r = Rectangle(
                            width=cell_w,
                            height=cell_h,
                            fill_color=lerp_hex("#0D1520", C_BLUE, 0.30 + 0.35 * ((k % 3) / 2.0)),
                            fill_opacity=1.0,
                            stroke_color=C_BLUE,
                            stroke_width=0.9,
                        )
                        seg.add(r)
                    seg.arrange(RIGHT, buff=cell_gap)
                    seg_groups.add(seg)
                seg_groups.arrange(RIGHT, buff=cell_gap)
                seg_groups.move_to([0.0, 1.35, 0])

                full_brace_lbl = MathTex(r"x \in \mathbb{R}^{B \times T \times 32} \quad (32 \text{ channels})", font_size=26, color=C_BLUE)
                full_brace_lbl.next_to(seg_groups, UP, buff=0.24)

                self.play(
                    FadeIn(full_brace_lbl, shift=DOWN * 0.10),
                    LaggedStart(*[FadeIn(seg, shift=UP * 0.10) for seg in seg_groups], lag_ratio=0.10),
                    run_time=self.cue_time(0.90, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_divide"):
                self.set_shape_badge(
                    r"\text{head\_size} = 32 // 4 = 8",
                    color=C_TEAL,
                    run_time=self.cue_time(0.18, lo=0.22, hi=0.40),
                )

                split_x = [-4.65, -1.55, 1.55, 4.65]
                recolor_anims = []
                dim_lbls = VGroup()
                for i in range(4):
                    col = head_colors[i]
                    target_seg = seg_groups[i].copy()
                    target_seg.move_to([split_x[i], 1.35, 0])
                    for k, cell in enumerate(target_seg):
                        cell.set_fill(lerp_hex("#0A0F14", col, 0.28 + 0.36 * ((k % 3) / 2.0)), opacity=1.0)
                        cell.set_stroke(col, width=1.2)
                    recolor_anims.append(seg_groups[i].animate.become(target_seg))
                    dl = MathTex(rf"d_h = 8", font_size=22, color=col)
                    dl.move_to([split_x[i], 1.92, 0])
                    dim_lbls.add(dl)

                self.play(
                    FadeOut(full_brace_lbl),
                    *recolor_anims,
                    LaggedStart(*[FadeIn(dl, shift=DOWN * 0.08) for dl in dim_lbls], lag_ratio=0.10),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_modulelist"):
                head_boxes = VGroup()
                head_arrows = VGroup()
                for i in range(4):
                    col = head_colors[i]
                    hb = make_gate_box(rf"\text{{Head}}_{{{i + 1}}}", r"\text{head\_size}=8", color=col, width=2.25, height=0.88)
                    hb.move_to([split_x[i], -0.10, 0])
                    head_boxes.add(hb)
                    arr = Arrow(
                        [split_x[i], 1.00, 0],
                        hb.get_top() + UP * 0.05,
                        buff=0.04,
                        color=col,
                        stroke_width=2.0,
                        max_tip_length_to_length_ratio=0.18,
                    )
                    head_arrows.add(arr)

                ml_frame = DashedVMobject(
                    Rectangle(width=12.15, height=1.55, stroke_color=C_GREY, stroke_width=1.5),
                    num_dashes=64,
                ).move_to([0.0, -0.10, 0])
                ml_tag = MathTex(
                    r"\texttt{self.heads = nn.ModuleList([Head(8) for \_ in range(4)])}",
                    font_size=24,
                    color=C_SILVER,
                )
                ml_tag.next_to(ml_frame, DOWN, buff=0.28)

                self.play(
                    Create(ml_frame),
                    LaggedStart(*[GrowArrow(a) for a in head_arrows], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(hb, shift=DOWN * 0.12) for hb in head_boxes], lag_ratio=0.12),
                    FadeIn(ml_tag, shift=UP * 0.10),
                    run_time=self.cue_time(0.92, lo=1.40, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Parallel Attention Maps
        # -------------------------------------------------------------------
        with self.chapter(
            "Parallel Attention Maps",
            "All 4 heads project the same x into distinct Q, K, V subspaces and compute 4 causal grids in parallel.",
            slug="ch3_parallel_heads",
        ):
            with self.microbeat("b3a_four_grids"):
                hdr3 = MathTex(
                    r"h_i(x) = \text{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{8}}\right) V_i",
                    font_size=33,
                )
                hdr3.set_color(C_WHITE)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))
                self.set_shape_badge(
                    r"4 \times (B, T, T) \text{ causal}",
                    color=C_SILVER,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.38),
                )

                # Shift head_boxes up neatly to make room for 4 causal grids below
                self.play(
                    FadeOut(seg_groups),
                    FadeOut(dim_lbls),
                    FadeOut(head_arrows),
                    FadeOut(ml_frame),
                    FadeOut(ml_tag),
                    head_boxes.animate.shift(UP * 1.95),
                    run_time=self.cue_time(0.32, lo=0.45, hi=0.80, leave=0.25),
                    rate_func=smooth,
                )

                qkv_tags = VGroup()
                for i in range(4):
                    qt = MathTex(rf"Q_{{{i+1}}},\, K_{{{i+1}}},\, V_{{{i+1}}}", font_size=20, color=head_colors[i])
                    qt.next_to(head_boxes[i], DOWN, buff=0.14)
                    qkv_tags.add(qt)

                self.play(
                    LaggedStart(*[FadeIn(qt, shift=DOWN * 0.08) for qt in qkv_tags], lag_ratio=0.10),
                    run_time=self.cue_time(0.85, lo=0.80, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_distinct_patterns"):
                grids = VGroup()
                grid_lbls = VGroup()
                role_caps = VGroup()
                for i in range(4):
                    col = head_colors[i]
                    g = AttentionGrid(4, cell_w=0.48, cell_h=0.38, gap=0.03)
                    g.move_to([split_x[i], -0.45, 0])
                    g_lbls = VGroup()
                    for r in range(4):
                        for c in range(4):
                            w = head_weights[i][r][c]
                            if c > r:
                                g.rects[r][c].set_fill("#080B10", opacity=1.0)
                                t = g.make_cell_label(r, c, "0", color=C_DIM, font_size=13)
                            else:
                                fill_col = "#B89A1C" if col == C_YELLOW else col
                                g.rects[r][c].set_fill(
                                    lerp_hex("#0B1016", fill_col, 0.14 + 0.72 * w), opacity=1.0
                                )
                                t = g.make_cell_label(r, c, f"{w:.2f}", color=C_WHITE, font_size=13)
                            g_lbls.add(t)
                    rc = Text(head_roles[i], font=FONT_SANS, font_size=14, color=col)
                    rc.next_to(g, DOWN, buff=0.14)
                    grids.add(g)
                    grid_lbls.add(g_lbls)
                    role_caps.add(rc)

                self.play(
                    LaggedStart(
                        *[FadeIn(VGroup(grids[i], grid_lbls[i], role_caps[i]), shift=DOWN * 0.12) for i in range(4)],
                        lag_ratio=0.14,
                    ),
                    run_time=self.cue_time(0.92, lo=1.30, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3c_zoom_compare"):
                # Smoothly zoom camera onto Head 1 & Head 2 to contrast their attention maps
                self.camera.frame.save_state()
                hi_h1 = SurroundingRectangle(grids[0].rects[3][2], color=C_YELLOW, buff=0.03, stroke_width=2.4)
                hi_h2 = SurroundingRectangle(grids[1].rects[3][1], color=C_TEAL, buff=0.03, stroke_width=2.4)

                self.play(
                    self.camera.frame.animate.set_width(6.6).move_to([-3.10, -0.58, 0]),
                    run_time=self.cue_time(0.45, lo=0.80, hi=1.50, leave=0.30),
                    rate_func=smooth,
                )
                self.play(
                    Create(hi_h1),
                    Create(hi_h2),
                    run_time=self.cue_time(0.85, lo=0.70, hi=1.80, leave=0.30),
                    rate_func=smooth,
                )

            with self.microbeat("b3d_four_outputs"):
                self.set_shape_badge(
                    r"\text{each } h_i(x): (B, T, 8)",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )
                out_strips = VGroup()
                out_lbls = VGroup()
                for i in range(4):
                    col = head_colors[i]
                    strip = VGroup()
                    for k in range(8):
                        c_rect = Rectangle(
                            width=0.25,
                            height=0.44,
                            fill_color=lerp_hex("#0B1016", col, 0.30 + 0.50 * (((k + i) % 4) / 3.0)),
                            fill_opacity=1.0,
                            stroke_color=col,
                            stroke_width=0.9,
                        )
                        strip.add(c_rect)
                    strip.arrange(RIGHT, buff=0.025)
                    strip.move_to([split_x[i], -2.42, 0])
                    ol = MathTex(r"(B, T, 8)", font_size=19, color=col)
                    ol.next_to(strip, DOWN, buff=0.12)
                    out_strips.add(strip)
                    out_lbls.add(ol)

                self.play(
                    self.camera.frame.animate.restore(),
                    FadeOut(hi_h1),
                    FadeOut(hi_h2),
                    run_time=self.cue_time(0.42, lo=0.70, hi=1.30, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    LaggedStart(
                        *[FadeIn(VGroup(out_strips[i], out_lbls[i]), shift=UP * 0.12) for i in range(4)],
                        lag_ratio=0.12,
                    ),
                    run_time=self.cue_time(0.90, lo=0.90, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Concatenate Back to C
        # -------------------------------------------------------------------
        with self.chapter(
            "Concatenate Back to C",
            "torch.cat stitches the four (B, T, 8) strips along dim=-1 back into (B, T, 32).",
            slug="ch4_concat",
        ):
            with self.microbeat("b4a_cat_dim"):
                hdr4 = MathTex(
                    r"\texttt{torch.cat(}",
                    r"[h_1(x),\, h_2(x),\, h_3(x),\, h_4(x)]",
                    r",\;\texttt{dim=-1)}",
                    font_size=31,
                )
                hdr4[0].set_color(C_WHITE)
                hdr4[1].set_color(C_TEAL)
                hdr4[2].set_color(C_YELLOW)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))

                # Clear upper grids, lift out_strips cleanly to center stage
                self.play(
                    FadeOut(head_boxes),
                    FadeOut(qkv_tags),
                    FadeOut(grids),
                    FadeOut(grid_lbls),
                    FadeOut(role_caps),
                    out_strips.animate.shift(UP * 2.80),
                    out_lbls.animate.shift(UP * 2.80),
                    run_time=self.cue_time(0.42, lo=0.60, hi=1.20, leave=0.25),
                    rate_func=smooth,
                )

                # Compute stitched target positions
                target_strips = out_strips.copy()
                target_strips.arrange(RIGHT, buff=0.04)
                target_strips.move_to([0.0, 0.38, 0])

                self.play(
                    FadeOut(out_lbls),
                    *[out_strips[i].animate.move_to(target_strips[i].get_center()) for i in range(4)],
                    run_time=self.cue_time(0.92, lo=1.00, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_restore_32"):
                self.set_shape_badge(
                    r"\text{out}: (B, T, 32)",
                    color=C_GREEN,
                    run_time=self.cue_time(0.18, lo=0.22, hi=0.38),
                )
                stitched_brackets = make_brackets(out_strips, color=C_WHITE, buff=0.10, tick=0.12, stroke_width=2.2)
                eq_32 = MathTex(
                    r"4 \times 8 = 32 \text{ channels} \quad \Longrightarrow \quad (B, T, 32)",
                    font_size=28,
                    color=C_GREEN,
                )
                eq_32.next_to(out_strips, UP, buff=0.45)

                seg_tags = VGroup()
                for i in range(4):
                    st = MathTex(rf"h_{{{i+1}}}: 8", font_size=21, color=head_colors[i])
                    st.next_to(out_strips[i], DOWN, buff=0.24)
                    seg_tags.add(st)

                self.play(
                    Create(stitched_brackets),
                    FadeIn(eq_32, shift=DOWN * 0.10),
                    LaggedStart(*[FadeIn(st, shift=UP * 0.08) for st in seg_tags], lag_ratio=0.10),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_takeaway"):
                proj_arrow = Arrow(
                    [0.0, -0.58, 0],
                    [0.0, -1.42, 0],
                    buff=0.05,
                    color=C_GREY,
                    stroke_width=2.0,
                    max_tip_length_to_length_ratio=0.18,
                )
                proj_box = DashedVMobject(
                    Rectangle(width=5.40, height=0.72, stroke_color=C_TEAL, stroke_width=1.6),
                    num_dashes=42,
                ).move_to([0.0, -1.85, 0])
                proj_lbl = MathTex(
                    r"\text{Later in Block: }\texttt{self.proj} \text{ mixes all 4 heads}",
                    font_size=22,
                    color=C_TEAL,
                ).move_to(proj_box)

                self.play(
                    GrowArrow(proj_arrow),
                    Create(proj_box),
                    FadeIn(proj_lbl),
                    ShowPassingFlash(
                        SurroundingRectangle(out_strips, color=C_YELLOW, buff=0.06, stroke_width=2.4),
                        time_width=0.45,
                    ),
                    run_time=self.cue_time(0.88, lo=1.40, hi=3.20, leave=0.35),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 7:f1 — FeedFoward: a Linear and a ReLU per token
# ===========================================================================
class Step7F1(BeatMovingCameraScene):
    step_id = "7:f1"
    step_title = "FeedFoward: a Linear and a ReLU per token"

    NARRATION = [
        # Chapter 1: Talk Then Think
        {
            "id": "b1a_after_attn",
            "narration": "Right after multi-head attention, every token has gathered fresh context from the past.",
            "pause": 0.25,
        },
        {
            "id": "b1b_too_fast",
            "narration": "Going straight from attention to vocabulary logits leaves tokens no time to digest what they just heard.",
            "pause": 0.30,
        },
        {
            "id": "b1c_think_privately",
            "narration": "Attention is where tokens communicate, while the feed-forward layer is where each token thinks privately.",
            "pause": 0.35,
        },
        # Chapter 2: Per-Token Independence
        {
            "id": "b2a_same_mlp",
            "narration": "The exact same FeedFoward module is applied independently to every position along the sequence.",
            "pause": 0.25,
        },
        {
            "id": "b2b_no_cross_talk",
            "narration": "Notice there are zero arrows crossing between tokens, so position two never peeks at position zero or one.",
            "pause": 0.30,
        },
        {
            "id": "b2c_shared_weights",
            "narration": "Every token passes its thirty two dimensional vector through the exact same shared weight matrix.",
            "pause": 0.35,
        },
        # Chapter 3: Linear Mix and ReLU
        {
            "id": "b3a_linear_step",
            "narration": "Inside FeedFoward, the first layer is a Linear map from n embd to n embd that mixes the thirty two channels.",
            "pause": 0.25,
        },
        {
            "id": "b3b_signed_coords",
            "narration": "That linear transform produces both positive and negative coordinates inside the vector.",
            "pause": 0.25,
        },
        {
            "id": "b3c_relu_curve",
            "narration": "Next comes a ReLU nonlinearity, defined simply as the maximum of zero and z.",
            "pause": 0.30,
        },
        {
            "id": "b3d_clamp_zero",
            "narration": "Watch every negative bar snap flat to zero while every positive coordinate passes straight through untouched.",
            "pause": 0.40,
        },
        # Chapter 4: Shape Preserved, Ready to Predict
        {
            "id": "b4a_nonneg_out",
            "narration": "After ReLU, every coordinate across the batch is guaranteed to be zero or greater.",
            "pause": 0.25,
        },
        {
            "id": "b4b_shape_same",
            "narration": "The tensor keeps its exact shape of B by T by thirty two, ready for the language model head.",
            "pause": 0.30,
        },
        {
            "id": "b4c_recap",
            "narration": "Communication followed by private per-token computation gives the network its first real rhythm.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        tokens = ["'s'", "'p'", "'e'", "'a'"]
        lane_x = [-4.20, -1.40, 1.40, 4.20]

        # Representative 8-dim slice of token t_2 before and after Linear(32, 32)
        in_vals = [0.62, -0.45, 0.28, -0.74, 0.85, -0.22, 0.40, -0.58]
        lin_vals = [1.18, -0.92, 0.64, -1.34, 0.48, -0.55, 1.42, -0.78]
        relu_vals = [max(0.0, v) for v in lin_vals]

        # -------------------------------------------------------------------
        # CHAPTER 1: Talk Then Think
        # -------------------------------------------------------------------
        with self.chapter(
            "Talk Then Think",
            "Attention lets tokens communicate; FeedFoward lets each token think privately on what it gathered.",
            slug="ch1_talk_think",
        ):
            with self.microbeat("b1a_after_attn"):
                hdr1 = MathTex(
                    r"\text{MultiHeadAttention}",
                    r"\;\longrightarrow\;",
                    r"\text{Tokens gather context}",
                    font_size=33,
                )
                hdr1[0].set_color(C_BLUE)
                hdr1[1].set_color(C_GREY)
                hdr1[2].set_color(C_TEAL)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))
                self.set_shape_badge(
                    r"x: (B, T, 32)",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.38),
                )

                tok_chips = VGroup()
                for i, tok in enumerate(tokens):
                    ch = make_token_chip(tok, rf"t_{i}", color=C_BLUE, width=0.92, height=0.48)
                    ch.move_to([lane_x[i], 1.55, 0])
                    tok_chips.add(ch)

                comm_arcs = VGroup()
                for dst in range(1, 4):
                    for src in range(dst):
                        arc = CurvedArrow(
                            tok_chips[src].box.get_bottom() + DOWN * 0.08,
                            tok_chips[dst].box.get_bottom() + DOWN * 0.08,
                            angle=0.34,
                            color=C_TEAL if (dst - src) == 1 else C_YELLOW,
                            stroke_width=2.0,
                            tip_length=0.14,
                        )
                        comm_arcs.add(arc)

                comm_lbl = Text("Communication: tokens talk to each other", font=FONT_SANS, font_size=19, color=C_TEAL)
                comm_lbl.move_to([0.0, -0.75, 0])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.12) for c in tok_chips], lag_ratio=0.12),
                    LaggedStart(*[Create(a) for a in comm_arcs], lag_ratio=0.10),
                    FadeIn(comm_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_too_fast"):
                rush_box = make_gate_box(r"\texttt{lm\_head}", r"32 \to 65", color=C_RED, width=2.20, height=0.78)
                rush_box.move_to([0.0, -2.05, 0])
                rush_targets_x = [-0.75, -0.25, 0.25, 0.75]
                rush_arrows = VGroup(
                    *[
                        Arrow(
                            tok_chips[i].box.get_bottom() + DOWN * 0.12,
                            [rush_targets_x[i], rush_box.get_top()[1] + 0.05, 0],
                            buff=0.06,
                            color=C_RED,
                            stroke_width=1.6,
                            stroke_opacity=0.72,
                            tip_length=0.14,
                        )
                        for i in range(4)
                    ]
                )
                rush_note = Text("No time to compute on gathered data!", font=FONT_SANS, font_size=18, color=C_RED)
                rush_note.next_to(rush_box, DOWN, buff=0.22)

                self.play(
                    comm_arcs.animate.set_stroke(opacity=0.18),
                    FadeOut(comm_lbl),
                    LaggedStart(*[GrowArrow(a) for a in rush_arrows], lag_ratio=0.08),
                    FadeIn(rush_box, shift=UP * 0.10),
                    FadeIn(rush_note),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_think_privately"):
                hdr1c = MathTex(
                    r"\text{Attention (talk)}",
                    r"\;\longrightarrow\;",
                    r"\text{FeedFoward (think)}",
                    font_size=34,
                )
                hdr1c[0].set_color(C_BLUE)
                hdr1c[1].set_color(C_GREY)
                hdr1c[2].set_color(C_GOLD)
                self.set_header(hdr1c, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))

                think_lbl = Text("Computation: each token thinks privately", font=FONT_SANS, font_size=20, color=C_GOLD)
                think_lbl.move_to([0.0, -2.35, 0])

                priv_arrows = VGroup(
                    *[
                        Arrow(
                            tok_chips[i].box.get_bottom() + DOWN * 0.10,
                            [lane_x[i], -1.65, 0],
                            buff=0.06,
                            color=C_GOLD,
                            stroke_width=2.4,
                            max_tip_length_to_length_ratio=0.12,
                        )
                        for i in range(4)
                    ]
                )

                self.play(
                    FadeOut(comm_arcs),
                    FadeOut(rush_arrows),
                    FadeOut(rush_box),
                    FadeOut(rush_note),
                    LaggedStart(*[GrowArrow(a) for a in priv_arrows], lag_ratio=0.10),
                    FadeIn(think_lbl, shift=UP * 0.10),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Per-Token Independence
        # -------------------------------------------------------------------
        with self.chapter(
            "Per-Token Independence",
            "Every token passes independently through the exact same FeedFoward weights with zero cross-talk.",
            slug="ch2_per_token",
        ):
            with self.microbeat("b2a_same_mlp"):
                hdr2 = MathTex(
                    r"\texttt{FeedFoward}(x_t) = \text{ReLU}(W x_t + b)",
                    font_size=34,
                )
                hdr2.set_color(C_GOLD)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))
                self.set_shape_badge(
                    r"\text{independent per token } t",
                    color=C_GOLD,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.38),
                )

                ff_boxes = VGroup()
                in_vecs = VGroup()
                out_vecs = VGroup()
                top_arrs = VGroup()
                bot_arrs = VGroup()
                rng = np.random.default_rng(7)
                for i in range(4):
                    v_in = make_vector_column(
                        rng.uniform(-0.9, 0.9, size=5).tolist(),
                        color=C_BLUE,
                        cell_w=0.28,
                        cell_h=0.14,
                        gap=0.03,
                    )
                    v_in.move_to([lane_x[i], 0.72, 0])
                    in_vecs.add(v_in)

                    fb = make_gate_box(r"\text{FFWD}", r"32 \to 32", color=C_GOLD, width=1.68, height=0.76)
                    fb.move_to([lane_x[i], -0.62, 0])
                    ff_boxes.add(fb)

                    v_out = make_vector_column(
                        np.maximum(0.0, rng.uniform(-0.4, 1.0, size=5)).tolist(),
                        color=C_GREEN,
                        cell_w=0.28,
                        cell_h=0.14,
                        gap=0.03,
                    )
                    v_out.move_to([lane_x[i], -2.02, 0])
                    out_vecs.add(v_out)

                    a1 = Arrow(v_in.get_bottom() + DOWN * 0.04, fb.get_top() + UP * 0.04, buff=0.04, color=C_BLUE, stroke_width=1.8, max_tip_length_to_length_ratio=0.22)
                    a2 = Arrow(fb.get_bottom() + DOWN * 0.04, v_out.get_top() + UP * 0.04, buff=0.04, color=C_GREEN, stroke_width=1.8, max_tip_length_to_length_ratio=0.22)
                    top_arrs.add(a1)
                    bot_arrs.add(a2)

                self.play(
                    FadeOut(priv_arrows),
                    FadeOut(think_lbl),
                    tok_chips.animate.shift(UP * 0.45),
                    LaggedStart(*[FadeIn(in_vecs[i], shift=DOWN * 0.10) for i in range(4)], lag_ratio=0.08),
                    LaggedStart(*[GrowArrow(a) for a in top_arrs], lag_ratio=0.08),
                    LaggedStart(*[FadeIn(ff_boxes[i], shift=DOWN * 0.10) for i in range(4)], lag_ratio=0.10),
                    LaggedStart(*[GrowArrow(a) for a in bot_arrs], lag_ratio=0.08),
                    LaggedStart(*[FadeIn(out_vecs[i], shift=DOWN * 0.10) for i in range(4)], lag_ratio=0.08),
                    run_time=self.cue_time(0.92, lo=1.30, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_no_cross_talk"):
                dividers = VGroup(
                    *[
                        DashedLine(
                            [x_mid, 2.25, 0],
                            [x_mid, -2.65, 0],
                            color=C_DIM,
                            stroke_width=1.6,
                            dash_length=0.12,
                        )
                        for x_mid in [-2.80, 0.0, 2.80]
                    ]
                )
                no_cross_lbl = Text("Zero cross-token interaction", font=FONT_SANS, font_size=18, color=C_SILVER)
                no_cross_lbl.move_to([0.0, -3.02, 0])
                hi_lane2 = SurroundingRectangle(
                    VGroup(tok_chips[2], in_vecs[2], ff_boxes[2], out_vecs[2]),
                    color=C_YELLOW,
                    buff=0.14,
                    stroke_width=1.8,
                )

                self.play(
                    LaggedStart(*[Create(d) for d in dividers], lag_ratio=0.12),
                    Create(hi_lane2),
                    FadeIn(no_cross_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_shared_weights"):
                shared_line = VGroup(
                    *[
                        DashedLine(
                            ff_boxes[i].get_right() + RIGHT * 0.04,
                            ff_boxes[i + 1].get_left() + LEFT * 0.04,
                            color=C_GOLD,
                            stroke_width=1.8,
                            dash_length=0.09,
                        )
                        for i in range(3)
                    ]
                )
                shared_tag = MathTex(r"\text{shared } W \in \mathbb{R}^{32 \times 32}", font_size=22, color=C_GOLD)
                shared_tag.move_to([0.0, 0.08, 0])
                shared_bg = Rectangle(
                    width=shared_tag.width + 0.24,
                    height=shared_tag.height + 0.12,
                    fill_color="#000000",
                    fill_opacity=0.88,
                    stroke_width=0,
                ).move_to(shared_tag)

                self.play(
                    FadeOut(hi_lane2),
                    Create(shared_line),
                    FadeIn(shared_bg),
                    FadeIn(shared_tag),
                    LaggedStart(*[Indicate(fb.main, color=C_YELLOW, scale_factor=1.08) for fb in ff_boxes], lag_ratio=0.10),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Linear Mix and ReLU
        # -------------------------------------------------------------------
        with self.chapter(
            "Linear Mix and ReLU",
            "Inside one token: Linear(32, 32) mixes channels into signed values, then ReLU clamps negatives to 0.",
            slug="ch3_linear_relu",
        ):
            with self.microbeat("b3a_linear_step"):
                hdr3 = MathTex(
                    r"\texttt{nn.Sequential(}",
                    r"\texttt{nn.Linear(32, 32)}",
                    r",\;",
                    r"\texttt{nn.ReLU()}",
                    r"\texttt{)}",
                    font_size=30,
                )
                hdr3[0].set_color(C_SILVER)
                hdr3[1].set_color(C_BLUE)
                hdr3[2].set_color(C_SILVER)
                hdr3[3].set_color(C_GREEN)
                hdr3[4].set_color(C_SILVER)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))
                self.set_shape_badge(
                    r"x_2 \in \mathbb{R}^{32} \text{ (8 coords shown)}",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.38),
                )

                self.play(
                    FadeOut(tok_chips),
                    FadeOut(in_vecs),
                    FadeOut(ff_boxes),
                    FadeOut(out_vecs),
                    FadeOut(top_arrs),
                    FadeOut(bot_arrs),
                    FadeOut(dividers),
                    FadeOut(no_cross_lbl),
                    FadeOut(shared_line),
                    FadeOut(shared_bg),
                    FadeOut(shared_tag),
                    run_time=self.cue_time(0.28, lo=0.38, hi=0.65, leave=0.25),
                )

                # Left side: live signed bar chart for 8 coordinates of token t_2
                chart_x0 = -5.45
                chart_base_y = -0.15
                bar_w = 0.44
                bar_gap = 0.14
                bar_scale = 1.25

                zero_line = Line(
                    [chart_x0 - 0.35, chart_base_y, 0],
                    [chart_x0 + 8 * (bar_w + bar_gap) + 0.15, chart_base_y, 0],
                    color=C_SILVER,
                    stroke_width=1.6,
                )
                zero_lbl = MathTex("0", font_size=20, color=C_SILVER).next_to(zero_line, LEFT, buff=0.10)
                chart_title = MathTex(r"x_2 \text{ (input)}", font_size=25, color=C_BLUE)
                chart_title.move_to([chart_x0 + 2.10, 2.25, 0])

                bars = VGroup()
                val_lbls = VGroup()
                idx_lbls = VGroup()
                for i, v in enumerate(in_vals):
                    bx = chart_x0 + i * (bar_w + bar_gap) + bar_w / 2.0
                    h = max(0.05, abs(v) * bar_scale)
                    col = C_BLUE if v >= 0 else C_RED
                    b = Rectangle(
                        width=bar_w,
                        height=h,
                        fill_color=lerp_hex("#090E14", col, 0.72),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.3,
                    )
                    b.move_to([bx, chart_base_y + (h / 2.0 if v >= 0 else -h / 2.0), 0])
                    bars.add(b)

                    vl = MathTex(f"{v:+.1f}", font_size=16, color=C_WHITE)
                    vl.next_to(b, UP if v >= 0 else DOWN, buff=0.08)
                    val_lbls.add(vl)

                    il = MathTex(rf"c_{i}", font_size=16, color=C_GREY)
                    il.move_to([bx, -2.42, 0])
                    idx_lbls.add(il)

                self.play(
                    Create(zero_line),
                    FadeIn(zero_lbl),
                    FadeIn(chart_title),
                    LaggedStart(*[FadeIn(bars[i]) for i in range(8)], lag_ratio=0.06),
                    LaggedStart(*[FadeIn(val_lbls[i]) for i in range(8)], lag_ratio=0.06),
                    FadeIn(idx_lbls),
                    run_time=self.cue_time(0.90, lo=1.10, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_signed_coords"):
                # Animate bars morphing to z = W x_2 + b (mixed positive and negative values)
                chart_title_z = MathTex(r"z = W x_2 + b", font_size=25, color=C_GOLD)
                chart_title_z.move_to(chart_title.get_center())

                new_bars = VGroup()
                new_lbls = VGroup()
                for i, v in enumerate(lin_vals):
                    bx = chart_x0 + i * (bar_w + bar_gap) + bar_w / 2.0
                    h = max(0.05, abs(v) * bar_scale)
                    col = C_TEAL if v >= 0 else C_RED
                    b = Rectangle(
                        width=bar_w,
                        height=h,
                        fill_color=lerp_hex("#090E14", col, 0.78),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.4,
                    )
                    b.move_to([bx, chart_base_y + (h / 2.0 if v >= 0 else -h / 2.0), 0])
                    new_bars.add(b)

                    vl = MathTex(f"{v:+.1f}", font_size=16, color=C_WHITE if v >= 0 else C_RED)
                    vl.next_to(b, UP if v >= 0 else DOWN, buff=0.08)
                    new_lbls.add(vl)

                self.play(
                    FadeOut(chart_title),
                    FadeIn(chart_title_z),
                    FadeOut(val_lbls),
                    *[bars[i].animate.become(new_bars[i]) for i in range(8)],
                    FadeIn(new_lbls),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )
                chart_title = chart_title_z
                val_lbls = new_lbls

            with self.microbeat("b3c_relu_curve"):
                # Right side: crisp ReLU(z) = max(0, z) graph with live dots for all 8 coordinates
                ax = Axes(
                    x_range=[-1.8, 1.8, 0.9],
                    y_range=[-0.4, 1.8, 0.9],
                    x_length=4.50,
                    y_length=3.15,
                    axis_config={
                        "color": C_GREY,
                        "stroke_width": 1.6,
                        "include_tip": True,
                        "tip_width": 0.14,
                        "tip_height": 0.16,
                    },
                )
                ax.move_to([3.35, -0.10, 0])
                x_ax_lbl = MathTex("z", font_size=22, color=C_SILVER).next_to(ax.x_axis.get_end(), RIGHT, buff=0.10)
                y_ax_lbl = MathTex(r"\text{ReLU}(z)", font_size=22, color=C_GREEN).next_to(ax.y_axis.get_end(), UP, buff=0.10)

                relu_neg = Line(ax.c2p(-1.7, 0.0), ax.c2p(0.0, 0.0), color=C_RED, stroke_width=3.2)
                relu_pos = Line(ax.c2p(0.0, 0.0), ax.c2p(1.7, 1.7), color=C_GREEN, stroke_width=3.4)
                relu_eq = MathTex(r"\text{ReLU}(z) = \max(0, z)", font_size=24, color=C_GREEN)
                relu_eq.move_to([3.35, 2.25, 0])

                # Plot input dots on y = z diagonal first
                diag_line = DashedLine(ax.c2p(-1.5, -0.35), ax.c2p(1.7, 1.7), color=C_DIM, stroke_width=1.2)
                coord_dots = VGroup()
                for v in lin_vals:
                    dot_y = max(-0.35, v)
                    d = Dot(ax.c2p(v, dot_y), radius=0.065, color=C_TEAL if v >= 0 else C_RED)
                    coord_dots.add(d)

                self.play(
                    Create(ax),
                    FadeIn(x_ax_lbl),
                    FadeIn(y_ax_lbl),
                    FadeIn(relu_eq, shift=DOWN * 0.08),
                    Create(relu_neg),
                    Create(relu_pos),
                    LaggedStart(*[FadeIn(d, scale=0.6) for d in coord_dots], lag_ratio=0.06),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3d_clamp_zero"):
                self.set_shape_badge(
                    r"\text{all entries } \ge 0",
                    color=C_GREEN,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.38),
                )
                chart_title_r = MathTex(r"\text{ReLU}(z) \ge 0", font_size=25, color=C_GREEN)
                chart_title_r.move_to(chart_title.get_center())

                clamp_anims = []
                new_relu_lbls = VGroup()
                for i, v in enumerate(lin_vals):
                    bx = chart_x0 + i * (bar_w + bar_gap) + bar_w / 2.0
                    rv = relu_vals[i]
                    if v < 0:
                        flat_b = Rectangle(
                            width=bar_w,
                            height=0.05,
                            fill_color=C_DIM,
                            fill_opacity=1.0,
                            stroke_color=C_GREY,
                            stroke_width=1.0,
                        )
                        flat_b.move_to([bx, chart_base_y, 0])
                        clamp_anims.append(bars[i].animate.become(flat_b))
                        clamp_anims.append(coord_dots[i].animate.move_to(ax.c2p(v, 0.0)).set_color(C_GREY))
                        rl = MathTex("0.0", font_size=16, color=C_GREY)
                        rl.move_to([bx, chart_base_y + 0.24, 0])
                        new_relu_lbls.add(rl)
                    else:
                        h = max(0.05, rv * bar_scale)
                        pos_b = Rectangle(
                            width=bar_w,
                            height=h,
                            fill_color=lerp_hex("#090E14", C_GREEN, 0.80),
                            fill_opacity=1.0,
                            stroke_color=C_GREEN,
                            stroke_width=1.5,
                        )
                        pos_b.move_to([bx, chart_base_y + h / 2.0, 0])
                        clamp_anims.append(bars[i].animate.become(pos_b))
                        clamp_anims.append(coord_dots[i].animate.set_color(C_GREEN))
                        rl = MathTex(f"+{rv:.1f}", font_size=16, color=C_GREEN)
                        rl.next_to(pos_b, UP, buff=0.08)
                        new_relu_lbls.add(rl)

                self.play(
                    FadeOut(chart_title),
                    FadeIn(chart_title_r),
                    FadeOut(val_lbls),
                    *clamp_anims,
                    FadeIn(new_relu_lbls),
                    run_time=self.cue_time(0.92, lo=1.40, hi=2.90, leave=0.30),
                    rate_func=smooth,
                )
                chart_title = chart_title_r
                val_lbls = new_relu_lbls

        # -------------------------------------------------------------------
        # CHAPTER 4: Shape Preserved, Ready to Predict
        # -------------------------------------------------------------------
        with self.chapter(
            "Shape Preserved",
            "Every coordinate is now non-negative and (B, T, 32) flows cleanly into the language model head.",
            slug="ch4_shape_out",
        ):
            with self.microbeat("b4a_nonneg_out"):
                hdr4 = MathTex(
                    r"\text{FeedFoward}: (B, T, 32) \;\longrightarrow\; (B, T, 32)",
                    font_size=33,
                )
                hdr4.set_color(C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))

                self.play(
                    FadeOut(zero_line),
                    FadeOut(zero_lbl),
                    FadeOut(chart_title),
                    FadeOut(bars),
                    FadeOut(val_lbls),
                    FadeOut(idx_lbls),
                    FadeOut(ax),
                    FadeOut(x_ax_lbl),
                    FadeOut(y_ax_lbl),
                    FadeOut(relu_neg),
                    FadeOut(relu_pos),
                    FadeOut(relu_eq),
                    FadeOut(coord_dots),
                    run_time=self.cue_time(0.28, lo=0.38, hi=0.65, leave=0.25),
                )

                # Show 4 clean non-negative output vectors across the sequence
                nonneg_cols = VGroup()
                nonneg_lbls = VGroup()
                sample_pos = [
                    [0.92, 0.00, 0.45, 0.00, 1.15],
                    [0.00, 0.78, 0.00, 0.62, 0.34],
                    [1.18, 0.00, 0.64, 0.00, 0.48],
                    [0.54, 0.88, 0.00, 1.05, 0.00],
                ]
                for i in range(4):
                    vc = make_numeric_vector(
                        sample_pos[i],
                        color=C_GREEN,
                        cell_w=0.66,
                        cell_h=0.32,
                        gap=0.04,
                        font_size=18,
                        label_tex=rf"t_{i}",
                        label_dir=UP,
                        label_color=C_SILVER,
                        fmt=".2f",
                    )
                    vc.move_to([lane_x[i], 0.55, 0])
                    nonneg_cols.add(vc)

                ge_note = MathTex(r"\text{every entry } \ge 0", font_size=25, color=C_GREEN)
                ge_note.move_to([0.0, -1.25, 0])

                self.play(
                    LaggedStart(*[FadeIn(vc, shift=UP * 0.12) for vc in nonneg_cols], lag_ratio=0.10),
                    FadeIn(ge_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_shape_same"):
                self.set_shape_badge(
                    r"(B, T, 32) \to \texttt{lm\_head}",
                    color=C_TEAL,
                    run_time=self.cue_time(0.18, lo=0.22, hi=0.38),
                )

                lm_box = make_gate_box(r"\texttt{lm\_head}", r"32 \to 65 \text{ logits}", color=C_TEAL, width=2.85, height=0.82)
                lm_box.move_to([0.0, -2.18, 0])
                lm_targets_x = [-0.96, -0.32, 0.32, 0.96]
                lm_arrs = VGroup(
                    *[
                        Arrow(
                            nonneg_cols[i].get_bottom() + DOWN * 0.08,
                            [lm_targets_x[i], lm_box.get_top()[1] + 0.05, 0],
                            buff=0.06,
                            color=C_TEAL,
                            stroke_width=1.8,
                            tip_length=0.14,
                        )
                        for i in range(4)
                    ]
                )

                self.play(
                    FadeOut(ge_note),
                    LaggedStart(*[GrowArrow(a) for a in lm_arrs], lag_ratio=0.08),
                    FadeIn(lm_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_recap"):
                # Clean summary ribbon at bottom-left / center: Communication -> Computation
                rhythm = MathTex(
                    r"\underbrace{\text{MultiHeadAttention}}_{\text{communicate}}",
                    r"\;\longrightarrow\;",
                    r"\underbrace{\text{FeedFoward}}_{\text{compute privately}}",
                    font_size=28,
                )
                rhythm[0].set_color(C_BLUE)
                rhythm[1].set_color(C_GREY)
                rhythm[2].set_color(C_GOLD)
                rhythm.move_to([0.0, 2.28, 0])

                self.play(
                    nonneg_cols.animate.shift(DOWN * 0.32),
                    lm_arrs.animate.shift(DOWN * 0.12),
                    FadeIn(rhythm, shift=DOWN * 0.12),
                    Indicate(lm_box.main, color=C_YELLOW, scale_factor=1.08),
                    run_time=self.cue_time(0.90, lo=1.30, hi=2.90, leave=0.35),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 7:g1 — Block: attention then feed-forward, with residuals
# ===========================================================================
class Step7G1(BeatMovingCameraScene):
    step_id = "7:g1"
    step_title = "Block: attention then feed-forward, with residuals"

    NARRATION = [
        # Chapter 1: The Transformer Block
        {
            "id": "b1a_interleave",
            "narration": "A Transformer interleaves communication and computation inside a reusable Block.",
            "pause": 0.25,
        },
        {
            "id": "b1b_sublayers",
            "narration": "Each Block holds multi-head attention self dot sa, then feed-forward self dot ffwd.",
            "pause": 0.25,
        },
        {
            "id": "b1c_deep_problem",
            "narration": "Stacking many blocks makes the network deep, which quickly becomes hard to optimize.",
            "pause": 0.30,
        },
        # Chapter 2: Residual Highway
        {
            "id": "b2a_fork_add",
            "narration": "Residual connections fix this: we fork off the main stream, compute a delta, and add it back.",
            "pause": 0.25,
        },
        {
            "id": "b2b_two_eqs",
            "narration": "In code, x equals x plus self dot sa of x, then x equals x plus self dot ffwd of x.",
            "pause": 0.25,
        },
        {
            "id": "b2c_highway_visual",
            "narration": "Think of x as an unbroken express highway, while each sublayer merges updates onto the road.",
            "pause": 0.30,
        },
        {
            "id": "b2d_zero_init",
            "narration": "Even if every block weight starts at zero, the residual path carries x straight through untouched.",
            "pause": 0.30,
        },
        # Chapter 3: Projections and 4x Widening
        {
            "id": "b3a_sa_proj",
            "narration": "To project back onto the highway, MultiHeadAttention now adds a linear layer self dot proj.",
            "pause": 0.25,
        },
        {
            "id": "b3b_ffwd_4x",
            "narration": "Following the Transformer paper, FeedFoward widens its hidden layer by a factor of four.",
            "pause": 0.25,
        },
        {
            "id": "b3c_bottleneck",
            "narration": "Thirty two channels expand to one hundred twenty eight, pass through ReLU, and project back to thirty two.",
            "pause": 0.30,
        },
        {
            "id": "b3d_more_compute",
            "narration": "That wider inner layer gives each token four times more scratchpad space to think.",
            "pause": 0.30,
        },
        # Chapter 4: Unimpeded Gradient Flow
        {
            "id": "b4a_backprop",
            "narration": "Why do residuals make deep networks train so cleanly from step zero?",
            "pause": 0.25,
        },
        {
            "id": "b4b_add_distributes",
            "narration": "In backprop, an addition gate distributes the gradient equally to both of its branches.",
            "pause": 0.25,
        },
        {
            "id": "b4c_superhighway",
            "narration": "So gradients race straight from the loss to the inputs along the highway, unimpeded by deep sublayers.",
            "pause": 0.30,
        },
        {
            "id": "b4d_stack_blocks",
            "narration": "The highway trains from step zero, and the attention and feed-forward branches smoothly come online.",
            "pause": 0.40,
        },
    ]

    def _make_add_node(self, pos: list[float], color: str = C_TEAL) -> VGroup:
        c = Circle(radius=0.26, fill_color="#000000", fill_opacity=1.0, stroke_color=color, stroke_width=2.2)
        c.move_to(pos)
        plus = MathTex("+", font_size=30, color=color).move_to(c)
        g = VGroup(c, plus)
        g.circle = c
        g.plus = plus
        return g

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The Transformer Block
        # -------------------------------------------------------------------
        with self.chapter(
            "The Transformer Block",
            "A Block pairs multi-head attention with feed-forward, ready to be stacked deep.",
            slug="ch1_block",
        ):
            with self.microbeat("b1a_interleave"):
                hdr1 = MathTex(r"\text{Transformer Block: Communication} + \text{Computation}", font_size=33)
                hdr1.set_color(C_WHITE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))
                self.set_shape_badge(
                    r"\texttt{class Block(nn.Module)}",
                    color=C_SILVER,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.38),
                )

                x_in = MathTex("x", font_size=34, color=C_WHITE).move_to([-5.35, 0.0, 0])
                sa_box = make_gate_box(r"\texttt{self.sa}", r"\text{MultiHeadAttention}", color=C_BLUE, width=2.85, height=1.05)
                sa_box.move_to([-2.05, 0.0, 0])
                ff_box = make_gate_box(r"\texttt{self.ffwd}", r"\text{FeedFoward}", color=C_GOLD, width=2.85, height=1.05)
                ff_box.move_to([2.05, 0.0, 0])
                x_out = MathTex("x'", font_size=34, color=C_WHITE).move_to([5.35, 0.0, 0])

                a_in = Arrow(x_in.get_right() + RIGHT * 0.12, sa_box.get_left() + LEFT * 0.06, buff=0.04, color=C_SILVER, stroke_width=2.2, max_tip_length_to_length_ratio=0.14)
                a_mid = Arrow(sa_box.get_right() + RIGHT * 0.06, ff_box.get_left() + LEFT * 0.06, buff=0.04, color=C_SILVER, stroke_width=2.2, max_tip_length_to_length_ratio=0.14)
                a_out = Arrow(ff_box.get_right() + RIGHT * 0.06, x_out.get_left() + LEFT * 0.12, buff=0.04, color=C_SILVER, stroke_width=2.2, max_tip_length_to_length_ratio=0.14)

                blk_frame = DashedVMobject(
                    Rectangle(width=7.85, height=2.25, stroke_color=C_GREY, stroke_width=1.5),
                    num_dashes=56,
                ).move_to([0.0, 0.0, 0])
                blk_lbl = MathTex(r"\text{Block}", font_size=24, color=C_SILVER).next_to(blk_frame, UP, buff=0.18)

                self.play(
                    FadeIn(x_in),
                    GrowArrow(a_in),
                    FadeIn(sa_box, shift=UP * 0.10),
                    GrowArrow(a_mid),
                    FadeIn(ff_box, shift=UP * 0.10),
                    GrowArrow(a_out),
                    FadeIn(x_out),
                    Create(blk_frame),
                    FadeIn(blk_lbl),
                    run_time=self.cue_time(0.92, lo=1.40, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_sublayers"):
                c_tag = Text("communicate (4 heads x 8)", font=FONT_SANS, font_size=16, color=C_BLUE)
                c_tag.next_to(sa_box, DOWN, buff=0.20)
                f_tag = Text("compute per token", font=FONT_SANS, font_size=16, color=C_GOLD)
                f_tag.next_to(ff_box, DOWN, buff=0.20)

                self.play(
                    Indicate(sa_box.main, color=C_YELLOW, scale_factor=1.08),
                    FadeIn(c_tag, shift=UP * 0.08),
                    run_time=self.cue_time(0.45, lo=0.70, hi=1.50, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    Indicate(ff_box.main, color=C_YELLOW, scale_factor=1.08),
                    FadeIn(f_tag, shift=UP * 0.08),
                    run_time=self.cue_time(0.88, lo=0.70, hi=1.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_deep_problem"):
                # Briefly show 3 stacked blocks without residuals and a fading gradient arrow
                single_blk_grp = VGroup(x_in, a_in, sa_box, a_mid, ff_box, a_out, x_out, blk_frame, blk_lbl, c_tag, f_tag)
                self.play(
                    FadeOut(single_blk_grp),
                    run_time=self.cue_time(0.24, lo=0.35, hi=0.55, leave=0.25),
                )

                stack_boxes = VGroup()
                stack_arrs = VGroup()
                sx = [-3.90, 0.0, 3.90]
                for i in range(3):
                    b = make_gate_box(rf"\text{{Block }}_{{{i+1}}}", r"\text{sa} \to \text{ffwd}", color=C_BLUE_D, width=2.40, height=1.10)
                    b.move_to([sx[i], 0.20, 0])
                    stack_boxes.add(b)
                for i in range(2):
                    ar = Arrow(stack_boxes[i].get_right() + RIGHT * 0.08, stack_boxes[i + 1].get_left() + LEFT * 0.08, buff=0.04, color=C_GREY, stroke_width=2.0, max_tip_length_to_length_ratio=0.14)
                    stack_arrs.add(ar)

                fade_grad = Line([5.25, -1.15, 0], [-5.25, -1.15, 0], stroke_width=3.2)
                fade_grad.set_color([C_RED, C_DIM])
                vanish_lbl = Text("Without residuals: gradients attenuate through deep stacks", font=FONT_SANS, font_size=19, color=C_RED)
                vanish_lbl.move_to([0.0, -1.78, 0])

                self.play(
                    LaggedStart(*[FadeIn(b, shift=UP * 0.10) for b in stack_boxes], lag_ratio=0.12),
                    LaggedStart(*[GrowArrow(a) for a in stack_arrs], lag_ratio=0.14),
                    Create(fade_grad),
                    FadeIn(vanish_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Residual Highway
        # -------------------------------------------------------------------
        with self.chapter(
            "Residual Highway",
            "x = x + self.sa(x) and x = x + self.ffwd(x) keep an unbroken express highway.",
            slug="ch2_residual",
        ):
            with self.microbeat("b2a_fork_add"):
                hdr2 = MathTex(
                    r"x = x + \texttt{self.sa}(x)",
                    r",\qquad",
                    r"x = x + \texttt{self.ffwd}(x)",
                    font_size=31,
                )
                hdr2[0].set_color(C_BLUE)
                hdr2[1].set_color(C_GREY)
                hdr2[2].set_color(C_GOLD)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))
                self.set_shape_badge(
                    r"\text{residual connections}",
                    color=C_TEAL,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.38),
                )

                self.play(
                    FadeOut(stack_boxes),
                    FadeOut(stack_arrs),
                    FadeOut(fade_grad),
                    FadeOut(vanish_lbl),
                    run_time=self.cue_time(0.24, lo=0.35, hi=0.55, leave=0.25),
                )

                # Build the canonical Residual Highway diagram (used across Ch2, Ch3, Ch4!)
                y_hw = 1.05
                y_sub = -1.05

                # Main unbroken horizontal highway rail
                hw_x_start, hw_x_end = -5.75, 5.75
                hw_add1_x = -0.55
                hw_add2_x = 4.65
                hw_fork1_x = -4.65
                hw_fork2_x = 0.55

                x_start_lbl = MathTex("x", font_size=32, color=C_WHITE).move_to([hw_x_start - 0.35, y_hw, 0])
                x_end_lbl = MathTex(r"x_{\text{out}}", font_size=30, color=C_WHITE).move_to([hw_x_end + 0.48, y_hw, 0])

                hw_seg1 = Line([hw_x_start, y_hw, 0], [hw_add1_x - 0.28, y_hw, 0], color=C_TEAL, stroke_width=3.8)
                add1 = self._make_add_node([hw_add1_x, y_hw, 0], color=C_TEAL)
                hw_seg2 = Line([hw_add1_x + 0.28, y_hw, 0], [hw_add2_x - 0.28, y_hw, 0], color=C_TEAL, stroke_width=3.8)
                add2 = self._make_add_node([hw_add2_x, y_hw, 0], color=C_TEAL)
                hw_seg3 = Arrow([hw_add2_x + 0.28, y_hw, 0], [hw_x_end, y_hw, 0], buff=0.0, color=C_TEAL, stroke_width=3.8, max_tip_length_to_length_ratio=0.22)

                hw_label = Text("Residual Highway", font=FONT_SANS, font_size=18, color=C_TEAL)
                hw_label.move_to([-2.65, y_hw + 0.56, 0])

                # Branch 1: self.sa
                sa_sub = make_gate_box(r"\texttt{self.sa}", r"4 \text{ heads} + \texttt{proj}", color=C_BLUE, width=2.60, height=0.92)
                sa_sub.move_to([(hw_fork1_x + hw_add1_x) / 2.0, y_sub, 0])
                f1_down = Line([hw_fork1_x, y_hw, 0], [hw_fork1_x, y_sub, 0], color=C_BLUE, stroke_width=2.2)
                f1_in = Arrow([hw_fork1_x, y_sub, 0], sa_sub.get_left(), buff=0.04, color=C_BLUE, stroke_width=2.2, max_tip_length_to_length_ratio=0.22)
                f1_out = Line(sa_sub.get_right(), [hw_add1_x, y_sub, 0], color=C_BLUE, stroke_width=2.2)
                f1_up = Arrow([hw_add1_x, y_sub, 0], [hw_add1_x, y_hw - 0.28, 0], buff=0.02, color=C_BLUE, stroke_width=2.2, max_tip_length_to_length_ratio=0.14)
                fork1_dot = Dot([hw_fork1_x, y_hw, 0], radius=0.07, color=C_TEAL)
                branch1 = VGroup(fork1_dot, f1_down, f1_in, sa_sub, f1_out, f1_up)

                # Branch 2: self.ffwd
                ff_sub = make_gate_box(r"\texttt{self.ffwd}", r"32 \to 128 \to 32", color=C_GOLD, width=2.60, height=0.92)
                ff_sub.move_to([(hw_fork2_x + hw_add2_x) / 2.0, y_sub, 0])
                f2_down = Line([hw_fork2_x, y_hw, 0], [hw_fork2_x, y_sub, 0], color=C_GOLD, stroke_width=2.2)
                f2_in = Arrow([hw_fork2_x, y_sub, 0], ff_sub.get_left(), buff=0.04, color=C_GOLD, stroke_width=2.2, max_tip_length_to_length_ratio=0.22)
                f2_out = Line(ff_sub.get_right(), [hw_add2_x, y_sub, 0], color=C_GOLD, stroke_width=2.2)
                f2_up = Arrow([hw_add2_x, y_sub, 0], [hw_add2_x, y_hw - 0.28, 0], buff=0.02, color=C_GOLD, stroke_width=2.2, max_tip_length_to_length_ratio=0.14)
                fork2_dot = Dot([hw_fork2_x, y_hw, 0], radius=0.07, color=C_TEAL)
                branch2 = VGroup(fork2_dot, f2_down, f2_in, ff_sub, f2_out, f2_up)

                self.play(
                    FadeIn(x_start_lbl),
                    Create(hw_seg1),
                    FadeIn(add1),
                    Create(hw_seg2),
                    FadeIn(add2),
                    Create(hw_seg3),
                    FadeIn(x_end_lbl),
                    FadeIn(hw_label, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.55, lo=0.90, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    FadeIn(branch1, shift=DOWN * 0.12),
                    FadeIn(branch2, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.88, lo=0.80, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_two_eqs"):
                eq1_tag = MathTex(r"x + \texttt{sa}(x)", font_size=22, color=C_BLUE)
                eq1_tag.next_to(add1, UP, buff=0.16)
                eq2_tag = MathTex(r"x + \texttt{ffwd}(x)", font_size=22, color=C_GOLD)
                eq2_tag.next_to(add2, UP, buff=0.16)

                self.play(
                    Indicate(sa_sub.main, color=C_YELLOW, scale_factor=1.08),
                    Indicate(add1.plus, color=C_YELLOW, scale_factor=1.22),
                    FadeIn(eq1_tag, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.46, lo=0.75, hi=1.60, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    Indicate(ff_sub.main, color=C_YELLOW, scale_factor=1.08),
                    Indicate(add2.plus, color=C_YELLOW, scale_factor=1.22),
                    FadeIn(eq2_tag, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.88, lo=0.75, hi=1.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_highway_visual"):
                delta1 = MathTex(r"+\,\Delta_{\text{sa}}", font_size=21, color=C_BLUE).next_to(f1_up, RIGHT, buff=0.10)
                delta2 = MathTex(r"+\,\Delta_{\text{ffwd}}", font_size=21, color=C_GOLD).next_to(f2_up, RIGHT, buff=0.10)

                hw_flash = Line([hw_x_start, y_hw, 0], [hw_x_end, y_hw, 0], color=C_YELLOW, stroke_width=5.0)
                self.play(
                    ShowPassingFlash(hw_flash, time_width=0.35),
                    FadeIn(delta1, shift=UP * 0.08),
                    FadeIn(delta2, shift=UP * 0.08),
                    run_time=self.cue_time(0.92, lo=1.30, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2d_zero_init"):
                zero_note = MathTex(
                    r"\text{If sublayer weights} = 0:\quad x + 0 + 0 = x",
                    font_size=25,
                    color=C_GREEN,
                )
                zero_note.move_to([0.0, -2.35, 0])

                hw_flash2 = Line([hw_x_start, y_hw, 0], [hw_x_end, y_hw, 0], color=C_GREEN, stroke_width=5.2)
                self.play(
                    branch1.animate.set_opacity(0.24),
                    branch2.animate.set_opacity(0.24),
                    delta1.animate.set_opacity(0.24),
                    delta2.animate.set_opacity(0.24),
                    FadeIn(zero_note, shift=UP * 0.08),
                    ShowPassingFlash(hw_flash2, time_width=0.40),
                    run_time=self.cue_time(0.92, lo=1.30, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Projections and 4x Widening
        # -------------------------------------------------------------------
        with self.chapter(
            "Projections & 4x Widening",
            "MultiHeadAttention adds self.proj, and FeedFoward widens 32 -> 128 -> 32 before rejoining the highway.",
            slug="ch3_proj_4x",
        ):
            with self.microbeat("b3a_sa_proj"):
                hdr3 = MathTex(
                    r"\texttt{self.proj}: 32 \to 32",
                    r"\qquad\text{and}\qquad",
                    r"\texttt{FeedFoward}: 32 \to 128 \to 32",
                    font_size=30,
                )
                hdr3[0].set_color(C_TEAL)
                hdr3[1].set_color(C_GREY)
                hdr3[2].set_color(C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))
                self.set_shape_badge(
                    r"4 \times n_{\text{embd}} = 128",
                    color=C_GOLD,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.38),
                )

                # Hide highway temporarily to present a crystal-clear side-by-side detail of sa.proj and 4x ffwd
                highway_grp = VGroup(
                    x_start_lbl, x_end_lbl, hw_seg1, add1, hw_seg2, add2, hw_seg3, hw_label,
                    branch1, branch2, eq1_tag, eq2_tag, delta1, delta2,
                )
                self.play(
                    FadeOut(zero_note),
                    FadeOut(highway_grp),
                    run_time=self.cue_time(0.26, lo=0.35, hi=0.55, leave=0.25),
                )

                # Left panel: MultiHeadAttention + self.proj
                sa_panel_title = MathTex(r"\texttt{MultiHeadAttention}", font_size=26, color=C_BLUE)
                sa_panel_title.move_to([-3.35, 2.05, 0])

                mini_heads = VGroup()
                h_cols = [C_YELLOW, C_TEAL, C_BLUE, C_PURPLE]
                for i in range(4):
                    mh = Rectangle(
                        width=0.98,
                        height=0.46,
                        fill_color=lerp_hex("#000000", h_cols[i], 0.18),
                        fill_opacity=1.0,
                        stroke_color=h_cols[i],
                        stroke_width=1.5,
                    )
                    ml = MathTex(rf"H_{{{i+1}}}", font_size=19, color=h_cols[i]).move_to(mh)
                    mini_heads.add(VGroup(mh, ml))
                mini_heads.arrange(RIGHT, buff=0.14).move_to([-3.35, 1.15, 0])

                cat_box = make_gate_box(r"\texttt{torch.cat}", r"4 \times 8 = 32", color=C_BLUE, width=2.95, height=0.68)
                cat_box.move_to([-3.35, -0.05, 0])
                proj_box = make_gate_box(r"\texttt{self.proj}", r"\text{Linear}(32, 32)", color=C_TEAL, width=2.95, height=0.78)
                proj_box.move_to([-3.35, -1.40, 0])

                a_h_cat = Arrow(mini_heads.get_bottom() + DOWN * 0.05, cat_box.get_top() + UP * 0.05, buff=0.04, color=C_BLUE, stroke_width=2.0, max_tip_length_to_length_ratio=0.22)
                a_cat_proj = Arrow(cat_box.get_bottom() + DOWN * 0.05, proj_box.get_top() + UP * 0.05, buff=0.04, color=C_TEAL, stroke_width=2.2, max_tip_length_to_length_ratio=0.22)
                proj_note = Text("projects back into residual pathway", font=FONT_SANS, font_size=15, color=C_TEAL)
                proj_note.next_to(proj_box, DOWN, buff=0.20)

                sa_detail = VGroup(sa_panel_title, mini_heads, a_h_cat, cat_box, a_cat_proj, proj_box, proj_note)

                self.play(
                    FadeIn(sa_panel_title),
                    FadeIn(mini_heads, shift=DOWN * 0.10),
                    GrowArrow(a_h_cat),
                    FadeIn(cat_box, shift=DOWN * 0.10),
                    GrowArrow(a_cat_proj),
                    FadeIn(proj_box, shift=DOWN * 0.10),
                    FadeIn(proj_note),
                    run_time=self.cue_time(0.92, lo=1.30, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_ffwd_4x"):
                # Right panel: FeedFoward 32 -> 128 -> ReLU -> 32
                v_div = DashedLine([0.0, 2.35, 0], [0.0, -2.40, 0], color=C_DIM, stroke_width=1.4)
                ff_panel_title = MathTex(r"\texttt{FeedFoward } (4\times \text{ inner width})", font_size=26, color=C_GOLD)
                ff_panel_title.move_to([3.35, 2.05, 0])

                bar_in = Rectangle(width=1.35, height=0.46, fill_color=lerp_hex("#000000", C_BLUE, 0.25), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.6)
                bar_in.move_to([3.35, 1.15, 0])
                lbl_in = MathTex(r"C = 32", font_size=20, color=C_WHITE).move_to(bar_in)

                bar_mid = Rectangle(width=5.10, height=0.56, fill_color=lerp_hex("#000000", C_GOLD, 0.28), fill_opacity=1.0, stroke_color=C_GOLD, stroke_width=1.8)
                bar_mid.move_to([3.35, -0.10, 0])
                lbl_mid = MathTex(r"4C = 128 \quad (\text{Linear} + \text{ReLU})", font_size=20, color=C_YELLOW).move_to(bar_mid)

                self.play(
                    Create(v_div),
                    FadeIn(ff_panel_title),
                    FadeIn(VGroup(bar_in, lbl_in), shift=DOWN * 0.10),
                    FadeIn(VGroup(bar_mid, lbl_mid), scale=0.75),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3c_bottleneck"):
                bar_out = Rectangle(width=1.35, height=0.46, fill_color=lerp_hex("#000000", C_TEAL, 0.25), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.6)
                bar_out.move_to([3.35, -1.40, 0])
                lbl_out = MathTex(r"C = 32", font_size=20, color=C_WHITE).move_to(bar_out)

                exp_l = Line(bar_in.get_corner(DOWN + LEFT), bar_mid.get_corner(UP + LEFT), color=C_GOLD, stroke_width=1.5)
                exp_r = Line(bar_in.get_corner(DOWN + RIGHT), bar_mid.get_corner(UP + RIGHT), color=C_GOLD, stroke_width=1.5)
                con_l = Line(bar_mid.get_corner(DOWN + LEFT), bar_out.get_corner(UP + LEFT), color=C_TEAL, stroke_width=1.5)
                con_r = Line(bar_mid.get_corner(DOWN + RIGHT), bar_out.get_corner(UP + RIGHT), color=C_TEAL, stroke_width=1.5)
                ff_note = Text("expand 4x, ReLU, then project back", font=FONT_SANS, font_size=15, color=C_GOLD)
                ff_note.next_to(bar_out, DOWN, buff=0.20)

                self.play(
                    Create(exp_l),
                    Create(exp_r),
                    Create(con_l),
                    Create(con_r),
                    FadeIn(VGroup(bar_out, lbl_out), shift=DOWN * 0.10),
                    FadeIn(ff_note),
                    run_time=self.cue_time(0.92, lo=1.30, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3d_more_compute"):
                self.play(
                    Indicate(lbl_mid, color=C_WHITE, scale_factor=1.08),
                    Indicate(proj_box.main, color=C_YELLOW, scale_factor=1.08),
                    ShowPassingFlash(
                        SurroundingRectangle(bar_mid, color=C_YELLOW, buff=0.04, stroke_width=2.6),
                        time_width=0.45,
                    ),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.50, leave=0.30),
                    rate_func=smooth,
                )
                ff_detail = VGroup(
                    v_div, ff_panel_title, bar_in, lbl_in, bar_mid, lbl_mid,
                    bar_out, lbl_out, exp_l, exp_r, con_l, con_r, ff_note,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Unimpeded Gradient Flow
        # -------------------------------------------------------------------
        with self.chapter(
            "Unimpeded Gradient Flow",
            "Addition distributes gradients equally to both branches, forming a direct backward superhighway.",
            slug="ch4_grad_flow",
        ):
            with self.microbeat("b4a_backprop"):
                hdr4 = MathTex(
                    r"\frac{\partial (x + f(x))}{\partial x}",
                    r"=",
                    r"1",
                    r"+",
                    r"\frac{\partial f(x)}{\partial x}",
                    font_size=34,
                )
                hdr4[0].set_color(C_WHITE)
                hdr4[1].set_color(C_GREY)
                hdr4[2].set_color(C_RED)
                hdr4[3].set_color(C_GREY)
                hdr4[4].set_color(C_GOLD)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.55))
                self.set_shape_badge(
                    r"\text{backprop along } + \text{ highway}",
                    color=C_RED,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.38),
                )

                # Bring back the full Residual Highway diagram cleanly
                branch1.set_opacity(0.45)
                branch2.set_opacity(0.45)
                delta1.set_opacity(0.45)
                delta2.set_opacity(0.45)
                self.play(
                    FadeOut(sa_detail),
                    FadeOut(ff_detail),
                    FadeIn(highway_grp),
                    run_time=self.cue_time(0.88, lo=0.90, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_add_distributes"):
                # Show backward gradient arriving at add2 and splitting equally (x1 straight, x1 down)
                grad_in = Arrow([hw_x_end + 0.15, y_hw + 0.30, 0], [hw_add2_x + 0.30, y_hw + 0.30, 0], buff=0.0, color=C_RED, stroke_width=3.6, max_tip_length_to_length_ratio=0.18)
                grad_lbl = MathTex(r"\frac{\partial \mathcal{L}}{\partial x}", font_size=24, color=C_RED)
                grad_lbl.move_to([5.65, y_hw + 0.88, 0])

                split_straight = Arrow([hw_add2_x - 0.30, y_hw + 0.30, 0], [hw_add2_x - 1.75, y_hw + 0.30, 0], buff=0.0, color=C_RED, stroke_width=3.4, max_tip_length_to_length_ratio=0.18)
                split_down = Arrow([hw_add2_x - 0.22, y_hw - 0.32, 0], [hw_add2_x - 0.22, y_sub + 0.18, 0], buff=0.0, color=C_RED, stroke_width=2.6, max_tip_length_to_length_ratio=0.16)

                dist_note = Text("Addition copies the gradient equally to both branches", font=FONT_SANS, font_size=19, color=C_RED)
                dist_note.move_to([0.0, -2.35, 0])

                self.play(
                    GrowArrow(grad_in),
                    FadeIn(grad_lbl),
                    Indicate(add2.plus, color=C_RED, scale_factor=1.25),
                    GrowArrow(split_straight),
                    GrowArrow(split_down),
                    FadeIn(dist_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_superhighway"):
                # Unimpeded gradient superhighway racing right-to-left past both sublayers
                grad_rail = Arrow([hw_x_end, y_hw + 0.30, 0], [hw_x_start, y_hw + 0.30, 0], buff=0.0, color=C_RED, stroke_width=4.2, max_tip_length_to_length_ratio=0.04)
                grad_flash_1 = Line([hw_x_end, y_hw + 0.30, 0], [hw_x_start, y_hw + 0.30, 0], color=C_YELLOW, stroke_width=6.0)
                grad_flash_2 = Line([hw_x_end, y_hw + 0.30, 0], [hw_x_start, y_hw + 0.30, 0], color=C_RED, stroke_width=6.0)
                split_down1 = Arrow([hw_add1_x - 0.22, y_hw - 0.32, 0], [hw_add1_x - 0.22, y_sub + 0.18, 0], buff=0.0, color=C_RED, stroke_width=2.6, max_tip_length_to_length_ratio=0.16)

                self.play(
                    FadeOut(grad_in),
                    FadeOut(split_straight),
                    Create(grad_rail),
                    GrowArrow(split_down1),
                    ShowPassingFlash(grad_flash_1, time_width=0.35),
                    run_time=self.cue_time(0.58, lo=0.90, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    ShowPassingFlash(grad_flash_2, time_width=0.40),
                    run_time=self.cue_time(0.88, lo=0.70, hi=1.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4d_stack_blocks"):
                online_note = Text("Highway trains from step 0; attention & FFWD branches come online smoothly", font=FONT_SANS, font_size=18, color=C_GREEN)
                online_note.move_to([0.0, -2.35, 0])

                self.play(
                    FadeOut(dist_note),
                    FadeIn(online_note, shift=UP * 0.08),
                    branch1.animate.set_opacity(1.0),
                    branch2.animate.set_opacity(1.0),
                    delta1.animate.set_opacity(1.0),
                    delta2.animate.set_opacity(1.0),
                    Indicate(sa_sub.main, color=C_YELLOW, scale_factor=1.08),
                    Indicate(ff_sub.main, color=C_YELLOW, scale_factor=1.08),
                    run_time=self.cue_time(0.92, lo=1.40, hi=3.00, leave=0.35),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
