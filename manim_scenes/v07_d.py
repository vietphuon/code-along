"""Video 7 (Let's build GPT) Part D — Head & Scaling 3b1b Manim CE 0.22.1 scenes.

Matches the exact craft bar of Step7C4 and Step7D1:
  - Step7D2 (7:d2): BeatMovingCameraScene — 14 one-sentence cues in 4 chapters:
    wrapping single-head self-attention into nn.Module Head(head_size), three parallel
    nn.Linear(n_embd, head_size, bias=False) projections (K=Teal, Q=Yellow, V=Red)
    compressing (B, T, 32) -> (B, T, 16), geometric proof of why bias=False avoids
    spurious dot-product shifts, register_buffer('tril', ...) 8x8 causal mask, and
    parameters() vs buffers() (.to(device) & optimizer updates).
  - Step7D3 (7:d3): BeatMovingCameraScene — 15 one-sentence cues in 4 chapters:
    Head.forward(x) pipeline, live variance-explosion proof Var(q . k) = d_k with
    spreading Gaussian & collapsing one-hot softmax, dividing by sqrt(d_k)
    (k.shape[-1]**-0.5) snapping variance back to 1.0 and restoring smooth softmax,
    dynamic slicing self.tril[:T, :T] == 0 for T=5 <= block_size=8, masked_fill(-inf),
    row-wise softmax with largest_remainder_round, and final wei @ v -> (B, T, head_size).
"""
from __future__ import annotations

import math
import numpy as np
from manim import (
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
    Text,
    VGroup,
    ValueTracker,
    always_redraw,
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
    C_GREY,
    C_PURPLE,
    C_RED,
    C_RED_D,
    C_SILVER,
    C_TEAL,
    C_WHITE,
    C_YELLOW,
    FONT_MONO,
    FONT_SANS,
    heatmap_color,
    largest_remainder_round,
    lerp_hex,
    make_gate_box,
    make_vector_column,
)


# ===========================================================================
# 7:d2 — Head: key, query, value and the tril buffer
# ===========================================================================
class Step7D2(BeatMovingCameraScene):
    step_id = "7:d2"
    step_title = "Head: key, query, value and the tril buffer"

    NARRATION = [
        # Chapter 1: Module Blueprint
        {
            "id": "b1a_wrap_head",
            "narration": "Now that self-attention works in isolation, we package it into a reusable PyTorch module called Head.",
            "pause": 0.25,
        },
        {
            "id": "b1b_three_lines",
            "narration": "Inside init, we create three parallel linear layers: one for keys, one for queries, and one for values.",
            "pause": 0.30,
        },
        {
            "id": "b1c_compress",
            "narration": "Each layer projects a thirty-two dimensional embedding down to a compact sixteen dimensional head size.",
            "pause": 0.35,
        },
        # Chapter 2: Why No Bias
        {
            "id": "b2a_bias_false",
            "narration": "Notice that every one of these three linear layers sets bias equal to False.",
            "pause": 0.25,
        },
        {
            "id": "b2b_pure_linear",
            "narration": "Without a bias term, each projection is a pure matrix multiplication that rotates and scales vectors around the origin.",
            "pause": 0.30,
        },
        {
            "id": "b2c_shift_distort",
            "narration": "Adding a constant bias vector would shove every token in the same direction, adding fake alignment to every dot product.",
            "pause": 0.35,
        },
        {
            "id": "b2d_strip_bias",
            "narration": "Dropping the bias keeps attention focused purely on how token vectors relate to one another, and saves unneeded parameters.",
            "pause": 0.35,
        },
        # Chapter 3: The tril Buffer
        {
            "id": "b3a_causal_mask",
            "narration": "Next, the head needs its lower-triangular causal mask, an eight by eight grid of ones and zeros.",
            "pause": 0.25,
        },
        {
            "id": "b3b_not_param",
            "narration": "Unlike the projection weights, this triangular pattern is fixed by causality and must never be updated by gradient descent.",
            "pause": 0.30,
        },
        {
            "id": "b3c_register_buf",
            "narration": "So we attach it with self dot register buffer, naming it tril inside the module.",
            "pause": 0.35,
        },
        # Chapter 4: Parameters vs Buffers
        {
            "id": "b4a_two_buckets",
            "narration": "This cleanly splits a PyTorch module's state into two distinct buckets.",
            "pause": 0.22,
        },
        {
            "id": "b4b_optimizer_only",
            "narration": "The optimizer only sees the three projection weight matrices, so only those weights receive gradient updates.",
            "pause": 0.30,
        },
        {
            "id": "b4c_device_move",
            "narration": "Yet whenever you call dot to device or save a state dict, PyTorch moves the tril buffer right alongside the weights.",
            "pause": 0.30,
        },
        {
            "id": "b4d_head_ready",
            "narration": "With its three projections and causal buffer in place, our Head module is ready for its forward pass.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Module Blueprint
        # -------------------------------------------------------------------
        with self.chapter(
            "Module Blueprint",
            "Wrapping single-head self-attention into Head(head_size) with three parallel Linear projections.",
            slug="ch1_module",
        ):
            with self.microbeat("b1a_wrap_head"):
                hdr1 = MathTex(
                    r"\text{class }", r"\text{Head}", r"(\text{nn.Module})",
                    font_size=34,
                )
                hdr1[0].set_color(C_GREY)
                hdr1[1].set_color(C_BLUE)
                hdr1[2].set_color(C_SILVER)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.24, lo=0.32, hi=0.55))
                self.set_shape_badge(
                    r"x:\;(B,\,T,\,32)",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.38),
                )

                # Blueprint frame around Head(head_size)
                head_frame = DashedVMobject(
                    Rectangle(width=10.6, height=4.9, stroke_color=C_DIM, stroke_width=1.8),
                    num_dashes=64,
                ).move_to([0.0, -0.05, 0.0])
                frame_tag = MathTex(
                    r"\text{Head}(\text{head\_size}=16)",
                    font_size=23,
                    color=C_SILVER,
                )
                frame_tag.next_to(head_frame, UP, buff=0.10).align_to(head_frame, LEFT)

                # Input embedding column x (representing C = 32 dims with 10 crisp cells)
                x_vals = [0.82, -0.45, 0.31, 0.94, -0.68, 0.22, -0.53, 0.77, -0.19, 0.61]
                x_col = make_vector_column(
                    x_vals,
                    color=C_BLUE,
                    cell_w=0.46,
                    cell_h=0.25,
                    gap=0.04,
                    label_tex=r"x\;(C=32)",
                    label_dir=DOWN,
                    label_color=C_BLUE,
                )
                x_col.move_to([0.0, -0.10, 0.0])

                self.play(
                    Create(head_frame),
                    FadeIn(frame_tag, shift=DOWN * 0.08),
                    FadeIn(x_col, scale=0.92),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_three_lines"):
                # Shift x left to make room for the three parallel Linear layers
                y_lanes = [1.40, -0.05, -1.50]
                gate_k = make_gate_box(r"W_K", r"\text{Linear}(32, 16)", color=C_TEAL, width=2.30, height=0.92)
                gate_q = make_gate_box(r"W_Q", r"\text{Linear}(32, 16)", color=C_YELLOW, width=2.30, height=0.92)
                gate_v = make_gate_box(r"W_V", r"\text{Linear}(32, 16)", color=C_RED, width=2.30, height=0.92)
                gates = VGroup(gate_k, gate_q, gate_v)
                for g, yl in zip(gates, y_lanes):
                    g.move_to([0.05, yl, 0.0])

                self.play(
                    x_col.animate.move_to([-3.65, -0.05, 0.0]),
                    run_time=self.cue_time(0.34, lo=0.55, hi=1.10, leave=0.30),
                    rate_func=smooth,
                )

                in_arrows = VGroup()
                for g, col in zip(gates, [C_TEAL, C_YELLOW, C_RED]):
                    arr = Arrow(
                        x_col.get_right() + RIGHT * 0.14,
                        g.get_left() + LEFT * 0.10,
                        buff=0.04,
                        color=col,
                        stroke_width=2.4,
                        max_tip_length_to_length_ratio=0.14,
                    )
                    in_arrows.add(arr)

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in in_arrows], lag_ratio=0.18),
                    LaggedStart(*[FadeIn(g, shift=RIGHT * 0.14) for g in gates], lag_ratio=0.18),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_compress"):
                self.set_shape_badge(
                    r"(B,\,T,\,32) \to (B,\,T,\,16)",
                    color=C_GOLD,
                    run_time=self.cue_time(0.18, lo=0.22, hi=0.40),
                )

                k_col = make_vector_column(
                    [0.64, -0.38, 0.85, -0.22, 0.51],
                    color=C_TEAL,
                    cell_w=0.36,
                    cell_h=0.18,
                    gap=0.03,
                    label_tex=r"k",
                    label_dir=RIGHT,
                    label_color=C_TEAL,
                )
                q_col = make_vector_column(
                    [-0.41, 0.79, 0.34, -0.66, 0.18],
                    color=C_YELLOW,
                    cell_w=0.36,
                    cell_h=0.18,
                    gap=0.03,
                    label_tex=r"q",
                    label_dir=RIGHT,
                    label_color=C_YELLOW,
                )
                v_col = make_vector_column(
                    [0.53, -0.71, 0.27, 0.88, -0.35],
                    color=C_RED,
                    cell_w=0.36,
                    cell_h=0.18,
                    gap=0.03,
                    label_tex=r"v",
                    label_dir=RIGHT,
                    label_color=C_RED,
                )
                out_cols = VGroup(k_col, q_col, v_col)
                out_arrows = VGroup()
                dim_tags = VGroup()
                for col_mob, g, yl, col_hex in zip(
                    out_cols, gates, y_lanes, [C_TEAL, C_YELLOW, C_RED]
                ):
                    col_mob.move_to([3.35, yl, 0.0])
                    oa = Arrow(
                        g.get_right() + RIGHT * 0.08,
                        col_mob.get_left() + LEFT * 0.10,
                        buff=0.04,
                        color=col_hex,
                        stroke_width=2.2,
                        max_tip_length_to_length_ratio=0.18,
                    )
                    out_arrows.add(oa)
                    dt = MathTex(r"H=16", font_size=19, color=C_SILVER)
                    dt.next_to(col_mob, RIGHT, buff=0.22)
                    dim_tags.add(dt)

                self.play(
                    LaggedStart(*[ShowPassingFlash(a.copy().set_color(C_WHITE), time_width=0.45) for a in in_arrows], lag_ratio=0.15),
                    LaggedStart(*[GrowArrow(a) for a in out_arrows], lag_ratio=0.18),
                    LaggedStart(*[FadeIn(c, shift=RIGHT * 0.14) for c in out_cols], lag_ratio=0.18),
                    LaggedStart(*[FadeIn(d, shift=RIGHT * 0.08) for d in dim_tags], lag_ratio=0.18),
                    run_time=self.cue_time(0.92, lo=1.30, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Why No Bias
        # -------------------------------------------------------------------
        with self.chapter(
            "Why No Bias",
            "Setting bias=False keeps projections purely linear so constant shifts never distort dot products.",
            slug="ch2_no_bias",
        ):
            with self.microbeat("b2a_bias_false"):
                hdr2 = MathTex(
                    r"\text{nn.Linear}(32,\,16,\;",
                    r"\text{bias}=\text{False}",
                    r")",
                    font_size=34,
                )
                hdr2[0].set_color(C_SILVER)
                hdr2[1].set_color(C_GOLD)
                hdr2[2].set_color(C_SILVER)

                bias_badges = VGroup()
                for g in gates:
                    bb = MathTex(r"\text{bias}=\text{False}", font_size=18, color=C_GOLD)
                    bb.next_to(g, DOWN, buff=0.08)
                    bias_badges.add(bb)

                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.26, lo=0.32, hi=0.55))
                self.play(
                    LaggedStart(
                        *[
                            ShowPassingFlash(
                                SurroundingRectangle(g, color=C_GOLD, buff=0.04, stroke_width=3.0),
                                time_width=0.6,
                            )
                            for g in gates
                        ],
                        lag_ratio=0.18,
                    ),
                    LaggedStart(*[FadeIn(bb, shift=UP * 0.06) for bb in bias_badges], lag_ratio=0.18),
                    run_time=self.cue_time(0.90, lo=1.10, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_pure_linear"):
                # Clear blueprint cleanly into a 2D geometric origin-plane proof
                ch1_all = VGroup(
                    head_frame, frame_tag, x_col, gates, in_arrows,
                    out_arrows, out_cols, dim_tags, bias_badges,
                )
                self.set_shape_badge(
                    r"y = W x\;\;(\text{no }+b)",
                    color=C_TEAL,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )

                plane = Axes(
                    x_range=[-2.6, 3.2, 1],
                    y_range=[-2.2, 2.8, 1],
                    x_length=5.4,
                    y_length=4.6,
                    axis_config={"color": C_DIM, "stroke_width": 1.6, "include_tip": True, "tip_length": 0.14},
                ).move_to([-2.75, -0.20, 0.0])
                origin_dot = Dot(plane.c2p(0, 0), radius=0.07, color=C_WHITE)
                origin_lbl = MathTex(r"\mathbf{0}", font_size=22, color=C_SILVER).next_to(origin_dot, DOWN + LEFT, buff=0.10)

                # Two nearly orthogonal vectors q and k anchored at origin
                q_base = np.array([-0.55, 1.45])
                k_base = np.array([1.40, 0.40])
                b_vec = np.array([1.15, 0.72])
                bias_t = ValueTracker(0.0)
                rot_t = ValueTracker(0.0)

                def _cur_qk():
                    ang = rot_t.get_value()
                    ca, sa = math.cos(ang), math.sin(ang)
                    R = np.array([[ca, -sa], [sa, ca]])
                    qb = R @ q_base
                    kb = R @ k_base
                    bt = bias_t.get_value()
                    return qb, kb, qb + bt * b_vec, kb + bt * b_vec

                q_arr = always_redraw(
                    lambda: Arrow(
                        plane.c2p(0, 0),
                        plane.c2p(*_cur_qk()[2]),
                        buff=0.0,
                        color=C_YELLOW,
                        stroke_width=3.2,
                        max_tip_length_to_length_ratio=0.16,
                    )
                )
                k_arr = always_redraw(
                    lambda: Arrow(
                        plane.c2p(0, 0),
                        plane.c2p(*_cur_qk()[3]),
                        buff=0.0,
                        color=C_TEAL,
                        stroke_width=3.2,
                        max_tip_length_to_length_ratio=0.16,
                    )
                )
                q_lbl = always_redraw(
                    lambda: MathTex(
                        r"q + b" if bias_t.get_value() > 0.15 else r"q",
                        font_size=24,
                        color=C_YELLOW,
                    ).next_to(
                        plane.c2p(*_cur_qk()[2]),
                        (UP + RIGHT) if bias_t.get_value() > 0.15 else (UP + LEFT),
                        buff=0.10,
                    )
                )
                k_lbl = always_redraw(
                    lambda: MathTex(
                        r"k + b" if bias_t.get_value() > 0.15 else r"k",
                        font_size=24,
                        color=C_TEAL,
                    ).next_to(plane.c2p(*_cur_qk()[3]), DOWN + RIGHT, buff=0.10)
                )

                # Right side: dot product meter
                meter_title = MathTex(r"\text{Dot Product } q \cdot k", font_size=26, color=C_WHITE)
                meter_title.move_to([3.35, 1.55, 0.0])

                def _dot_val() -> float:
                    _, _, qv, kv = _cur_qk()
                    return float(np.dot(qv, kv))

                bar_base_y = -0.80
                bar_axis = Line([1.55, bar_base_y, 0.0], [5.15, bar_base_y, 0.0], color=C_DIM, stroke_width=1.6)
                dot_bar = always_redraw(
                    lambda: Rectangle(
                        width=1.15,
                        height=max(0.08, min(2.10, abs(_dot_val()) * 0.34)),
                        fill_color=C_RED if bias_t.get_value() > 0.25 else C_GREEN,
                        fill_opacity=0.88,
                        stroke_color=C_RED if bias_t.get_value() > 0.25 else C_GREEN,
                        stroke_width=1.6,
                    ).move_to(
                        [
                            3.35,
                            bar_base_y + max(0.08, min(2.10, abs(_dot_val()) * 0.34)) / 2.0
                            if _dot_val() >= 0
                            else bar_base_y - max(0.08, min(2.10, abs(_dot_val()) * 0.34)) / 2.0,
                            0.0,
                        ]
                    )
                )
                dot_readout = always_redraw(
                    lambda: MathTex(
                        rf"q \cdot k = {_dot_val():+.2f}",
                        font_size=28,
                        color=C_RED if bias_t.get_value() > 0.25 else C_GREEN,
                    ).move_to([3.35, -1.55, 0.0])
                )

                self.play(
                    FadeOut(ch1_all),
                    Create(plane),
                    FadeIn(origin_dot, origin_lbl),
                    FadeIn(meter_title, bar_axis),
                    run_time=self.cue_time(0.45, lo=0.70, hi=1.40, leave=0.30),
                    rate_func=smooth,
                )
                self.play(
                    FadeIn(q_arr, k_arr, q_lbl, k_lbl, dot_bar, dot_readout),
                    rot_t.animate.set_value(0.22),
                    run_time=self.cue_time(0.90, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_shift_distort"):
                # Show dashed bias shift arrows pushing both q and k in the same direction
                b_arr_q = always_redraw(
                    lambda: DashedLine(
                        plane.c2p(*_cur_qk()[0]),
                        plane.c2p(*_cur_qk()[2]),
                        color=C_RED,
                        stroke_width=2.4,
                    )
                    if bias_t.get_value() > 0.04
                    else VGroup()
                )
                b_arr_k = always_redraw(
                    lambda: DashedLine(
                        plane.c2p(*_cur_qk()[1]),
                        plane.c2p(*_cur_qk()[3]),
                        color=C_RED,
                        stroke_width=2.4,
                    )
                    if bias_t.get_value() > 0.04
                    else VGroup()
                )
                spurious_eq = MathTex(
                    r"(q+b)\cdot(k+b) = q\cdot k + \underbrace{b\cdot(q+k) + \|b\|^2}_{\text{fake alignment}}",
                    font_size=23,
                    color=C_RED,
                )
                spurious_eq.move_to([2.95, -2.55, 0.0])
                self.add(b_arr_q, b_arr_k)

                self.play(
                    bias_t.animate.set_value(1.0),
                    FadeIn(spurious_eq, shift=UP * 0.10),
                    run_time=self.cue_time(0.92, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2d_strip_bias"):
                clean_eq = MathTex(
                    r"b = \mathbf{0} \;\Rightarrow\; (W_Q x)\cdot(W_K x)",
                    font_size=26,
                    color=C_GREEN,
                )
                clean_eq.move_to([3.15, -2.55, 0.0])

                self.play(
                    bias_t.animate.set_value(0.0),
                    FadeOut(spurious_eq, shift=DOWN * 0.08),
                    FadeIn(clean_eq, shift=UP * 0.08),
                    run_time=self.cue_time(0.90, lo=1.30, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )
                self.remove(b_arr_q, b_arr_k)

        # -------------------------------------------------------------------
        # CHAPTER 3: The tril Buffer
        # -------------------------------------------------------------------
        with self.chapter(
            "The tril Buffer",
            "Registering the 8x8 lower-triangular causal mask as a non-trainable PyTorch buffer.",
            slug="ch3_tril_buffer",
        ):
            with self.microbeat("b3a_causal_mask"):
                ch2_all = VGroup(
                    plane, origin_dot, origin_lbl, q_arr, k_arr, q_lbl, k_lbl,
                    meter_title, bar_axis, dot_bar, dot_readout, clean_eq,
                )
                hdr3 = MathTex(
                    r"\text{tril}",
                    r"=",
                    r"\text{torch.tril}(\mathbf{1}_{8 \times 8})",
                    font_size=34,
                )
                hdr3[0].set_color(C_BLUE)
                hdr3[1].set_color(C_GREY)
                hdr3[2].set_color(C_WHITE)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.28, hi=0.50))
                self.set_shape_badge(
                    r"\text{tril}:\;(8,\,8)",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )

                tril_grid = AttentionGrid(8, cell_w=0.46, cell_h=0.40, gap=0.03)
                tril_grid.move_to([-2.25, -0.15, 0.0])

                cell_lbls = VGroup()
                lower_anims = []
                upper_anims = []
                for r in range(8):
                    for c in range(8):
                        if c <= r:
                            lbl = tril_grid.make_cell_label(r, c, "1", color=C_WHITE, font_size=18)
                            lower_anims.append(
                                tril_grid.rects[r][c].animate.set_fill(
                                    lerp_hex("#06101B", C_BLUE, 0.44), opacity=1.0
                                )
                            )
                        else:
                            lbl = tril_grid.make_cell_label(r, c, "0", color=C_GREY, font_size=17)
                            upper_anims.append(
                                tril_grid.rects[r][c].animate.set_fill("#090C11", opacity=1.0)
                            )
                        cell_lbls.add(lbl)

                tril_dim_top = MathTex(r"\text{block\_size} = 8", font_size=22, color=C_SILVER)
                tril_dim_top.next_to(tril_grid, UP, buff=0.24)

                self.play(
                    FadeOut(ch2_all),
                    Create(tril_grid),
                    FadeIn(tril_dim_top),
                    run_time=self.cue_time(0.42, lo=0.65, hi=1.30, leave=0.30),
                    rate_func=smooth,
                )
                self.play(
                    *lower_anims,
                    *upper_anims,
                    LaggedStart(*[FadeIn(m, scale=0.85) for m in cell_lbls], lag_ratio=0.012),
                    run_time=self.cue_time(0.90, lo=1.00, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_not_param"):
                # Right panel: Contrast fixed causal structure vs learned weights
                grad_title = MathTex(r"\text{Gradient Descent}", font_size=27, color=C_WHITE)
                grad_title.move_to([3.35, 1.50, 0.0])

                w_box = make_gate_box(r"W_K, W_Q, W_V", r"\text{requires\_grad}=\text{True}", color=C_GREEN, width=3.45, height=1.02)
                w_box.move_to([3.35, 0.35, 0.0])

                t_box = make_gate_box(r"\text{tril}", r"\text{fixed causal mask}", color=C_BLUE, width=3.45, height=1.02)
                t_box.move_to([3.35, -1.20, 0.0])

                no_grad_tag = MathTex(r"\nabla\,\text{tril} = \text{None}", font_size=23, color=C_RED)
                no_grad_tag.next_to(t_box, DOWN, buff=0.18)

                self.play(
                    FadeIn(grad_title, shift=DOWN * 0.08),
                    FadeIn(w_box, shift=LEFT * 0.14),
                    FadeIn(t_box, shift=LEFT * 0.14),
                    run_time=self.cue_time(0.45, lo=0.70, hi=1.50, leave=0.30),
                    rate_func=smooth,
                )
                self.play(
                    ShowPassingFlash(
                        SurroundingRectangle(w_box, color=C_GREEN, buff=0.04, stroke_width=3.0),
                        time_width=0.6,
                    ),
                    FadeIn(no_grad_tag, shift=UP * 0.08),
                    ShowPassingFlash(
                        SurroundingRectangle(t_box, color=C_RED, buff=0.04, stroke_width=3.0),
                        time_width=0.6,
                    ),
                    run_time=self.cue_time(0.88, lo=1.00, hi=2.30, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3c_register_buf"):
                hdr3c = MathTex(
                    r"\text{self.register\_buffer}(",
                    r"\text{'tril'}",
                    r",\;\text{tril})",
                    font_size=33,
                )
                hdr3c[0].set_color(C_WHITE)
                hdr3c[1].set_color(C_GOLD)
                hdr3c[2].set_color(C_BLUE)
                self.set_header(hdr3c, y=3.36, run_time=self.cue_time(0.28, lo=0.35, hi=0.60))

                buf_frame = SurroundingRectangle(tril_grid, color=C_GOLD, buff=0.10, stroke_width=2.2)
                buf_tag = MathTex(r"\text{buffer: 'tril'}", font_size=23, color=C_GOLD)
                buf_tag.next_to(buf_frame, DOWN, buff=0.12)

                self.play(
                    Create(buf_frame),
                    FadeIn(buf_tag, shift=UP * 0.08),
                    run_time=self.cue_time(0.90, lo=1.00, hi=2.30, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Parameters vs Buffers
        # -------------------------------------------------------------------
        with self.chapter(
            "Parameters vs Buffers",
            "Optimizer updates only the 3 weight parameters, while .to(device) moves the tril buffer alongside them.",
            slug="ch4_params_buffers",
        ):
            with self.microbeat("b4a_two_buckets"):
                ch3_all = VGroup(
                    tril_grid, cell_lbls, tril_dim_top,
                    grad_title, w_box, t_box, no_grad_tag, buf_frame, buf_tag,
                )
                hdr4 = MathTex(
                    r"\text{Head.state\_dict()}",
                    r"=",
                    r"\text{parameters()}",
                    r"\cup",
                    r"\text{buffers()}",
                    font_size=33,
                )
                hdr4[0].set_color(C_WHITE)
                hdr4[1].set_color(C_GREY)
                hdr4[2].set_color(C_GREEN)
                hdr4[3].set_color(C_GREY)
                hdr4[4].set_color(C_BLUE)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.55))
                self.set_shape_badge(
                    r"3\text{ params} + 1\text{ buffer}",
                    color=C_SILVER,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )

                # Left bucket: parameters()
                p_frame = Rectangle(
                    width=4.8, height=3.85,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.06),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.8,
                ).move_to([-2.95, 0.15, 0.0])
                p_title = MathTex(r"\text{parameters()}\;\;(3)", font_size=26, color=C_GREEN)
                p_title.next_to(p_frame, UP, buff=0.14)

                p_rows = VGroup(
                    make_gate_box(r"\text{key.weight}", r"(16 \times 32)", color=C_TEAL, width=3.9, height=0.88),
                    make_gate_box(r"\text{query.weight}", r"(16 \times 32)", color=C_YELLOW, width=3.9, height=0.88),
                    make_gate_box(r"\text{value.weight}", r"(16 \times 32)", color=C_RED, width=3.9, height=0.88),
                ).arrange(DOWN, buff=0.24).move_to(p_frame.get_center())

                # Right bucket: buffers()
                b_frame = Rectangle(
                    width=4.8, height=3.85,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.06),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.8,
                ).move_to([2.95, 0.15, 0.0])
                b_title = MathTex(r"\text{buffers()}\;\;(1)", font_size=26, color=C_BLUE)
                b_title.next_to(b_frame, UP, buff=0.14)

                b_row = make_gate_box(r"\text{tril}", r"(8 \times 8)\;\text{lower tri}", color=C_BLUE, width=3.9, height=1.10)
                b_row.move_to(b_frame.get_center() + UP * 0.45)
                b_note = Text("not trainable, saved in state_dict", font=FONT_SANS, font_size=17, color=C_SILVER)
                b_note.next_to(b_row, DOWN, buff=0.40)

                self.play(
                    FadeOut(ch3_all),
                    Create(p_frame), FadeIn(p_title),
                    Create(b_frame), FadeIn(b_title),
                    LaggedStart(*[FadeIn(r, shift=UP * 0.10) for r in p_rows], lag_ratio=0.15),
                    FadeIn(b_row, shift=UP * 0.10),
                    FadeIn(b_note),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_optimizer_only"):
                opt_lbl = MathTex(r"\text{optimizer.step()}", font_size=24, color=C_GREEN)
                opt_lbl.next_to(p_frame, DOWN, buff=0.28)
                opt_arr = Arrow(
                    opt_lbl.get_top() + UP * 0.02,
                    p_frame.get_bottom() + DOWN * 0.02,
                    buff=0.04,
                    color=C_GREEN,
                    stroke_width=2.6,
                )
                skip_lbl = MathTex(r"\text{untouched by optimizer}", font_size=21, color=C_GREY)
                skip_lbl.next_to(b_frame, DOWN, buff=0.34)

                self.play(
                    FadeIn(opt_lbl, shift=UP * 0.08),
                    GrowArrow(opt_arr),
                    FadeIn(skip_lbl),
                    LaggedStart(
                        *[
                            ShowPassingFlash(
                                SurroundingRectangle(r, color=C_GREEN, buff=0.04, stroke_width=3.0),
                                time_width=0.6,
                            )
                            for r in p_rows
                        ],
                        lag_ratio=0.20,
                    ),
                    b_frame.animate.set_stroke(opacity=0.45),
                    run_time=self.cue_time(0.90, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_device_move"):
                # Both buckets move together under .to(device)
                buckets = VGroup(p_frame, p_title, p_rows, b_frame, b_title, b_row, b_note)
                dev_box = SurroundingRectangle(buckets, color=C_GOLD, buff=0.22, stroke_width=2.2)
                dev_tag = MathTex(
                    r"\text{head.to(device)} \;\;(\text{CPU} \to \text{GPU / MPS})",
                    font_size=24,
                    color=C_GOLD,
                )
                dev_tag.next_to(dev_box, DOWN, buff=0.18)

                self.play(
                    FadeOut(opt_lbl, opt_arr, skip_lbl),
                    b_frame.animate.set_stroke(opacity=1.0),
                    Create(dev_box),
                    FadeIn(dev_tag, shift=UP * 0.08),
                    run_time=self.cue_time(0.55, lo=0.90, hi=1.80, leave=0.30),
                    rate_func=smooth,
                )
                # Subtle unified glide right-then-center simulating device transfer
                self.play(
                    VGroup(buckets, dev_box).animate.shift(RIGHT * 0.25),
                    run_time=self.cue_time(0.45, lo=0.45, hi=0.90, leave=0.30),
                    rate_func=smooth,
                )
                self.play(
                    VGroup(buckets, dev_box).animate.shift(LEFT * 0.25),
                    run_time=self.cue_time(0.85, lo=0.45, hi=0.95, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4d_head_ready"):
                self.play(
                    ShowPassingFlash(dev_box.copy().set_stroke(C_WHITE, width=3.4), time_width=0.65),
                    LaggedStart(
                        ShowPassingFlash(SurroundingRectangle(p_rows[0], color=C_TEAL, buff=0.04, stroke_width=3.0), time_width=0.6),
                        ShowPassingFlash(SurroundingRectangle(p_rows[1], color=C_YELLOW, buff=0.04, stroke_width=3.0), time_width=0.6),
                        ShowPassingFlash(SurroundingRectangle(p_rows[2], color=C_RED, buff=0.04, stroke_width=3.0), time_width=0.6),
                        ShowPassingFlash(SurroundingRectangle(b_row, color=C_BLUE, buff=0.04, stroke_width=3.0), time_width=0.6),
                        lag_ratio=0.14,
                    ),
                    run_time=self.cue_time(0.90, lo=1.20, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 7:d3 — Head forward: scaled scores, mask, softmax
# ===========================================================================
class Step7D3(BeatMovingCameraScene):
    step_id = "7:d3"
    step_title = "Head forward: scaled scores, mask, softmax"

    NARRATION = [
        # Chapter 1: Raw Scores & Variance
        {
            "id": "b1a_project_kq",
            "narration": "In Head forward, we unpack batch, time, and channels, then project the input into keys and queries.",
            "pause": 0.25,
        },
        {
            "id": "b1b_dot_scores",
            "narration": "Multiplying queries by transposed keys gives a T by T grid of raw attention scores.",
            "pause": 0.25,
        },
        {
            "id": "b1c_unit_inputs",
            "narration": "Now suppose the entries of q and k start as unit Gaussians, with mean zero and variance one.",
            "pause": 0.30,
        },
        {
            "id": "b1d_var_grows",
            "narration": "Because a dot product sums d sub k independent products, its variance scales linearly with head size d sub k.",
            "pause": 0.35,
        },
        # Chapter 2: Softmax Collapse & Scaling
        {
            "id": "b2a_one_hot",
            "narration": "Feed those extreme scores into softmax, and the largest entry swallows nearly all the probability mass.",
            "pause": 0.28,
        },
        {
            "id": "b2b_dead_grad",
            "narration": "At initialization, every token would attend to just one random neighbor, starving the rest of gradient signal.",
            "pause": 0.30,
        },
        {
            "id": "b2c_div_sqrt",
            "narration": "The fix is beautifully simple: multiply the raw scores by head size to the minus one half.",
            "pause": 0.28,
        },
        {
            "id": "b2d_var_restored",
            "narration": "Dividing by the square root of d sub k snaps the variance cleanly back to one, keeping softmax smooth and diffuse.",
            "pause": 0.40,
        },
        # Chapter 3: Dynamic Mask Slicing
        {
            "id": "b3a_shorter_seq",
            "narration": "Next comes causal masking, with one practical detail: an input sequence can be shorter than block size.",
            "pause": 0.25,
        },
        {
            "id": "b3b_slice_t",
            "narration": "When T equals five, we slice only the top left five by five corner of self dot tril.",
            "pause": 0.30,
        },
        {
            "id": "b3c_mask_inf",
            "narration": "Every zero in that upper triangle marks a future position, which masked fill replaces with minus infinity.",
            "pause": 0.35,
        },
        {
            "id": "b3d_row_softmax",
            "narration": "Then softmax along the last dimension turns minus infinity into zero and normalizes each row to sum to one.",
            "pause": 0.35,
        },
        # Chapter 4: Value Aggregation
        {
            "id": "b4a_project_v",
            "narration": "Finally, we project x through self dot value to get the information each token is willing to share.",
            "pause": 0.25,
        },
        {
            "id": "b4b_wei_v",
            "narration": "Multiplying the T by T weight matrix by the T by head size values blends each token's past according to its weights.",
            "pause": 0.30,
        },
        {
            "id": "b4c_out_shape",
            "narration": "The head returns a tensor of shape B by T by head size, ready to combine across multiple heads.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # Deterministic realistic scaled scores for T=5 (d_k = 16 -> scale = 0.25)
        raw_5x5 = np.array(
            [
                [0.42, -0.85, 0.31, 0.64, -0.52],
                [-0.36, 0.78, -0.44, 0.29, 0.91],
                [0.65, -0.22, 0.54, -0.71, 0.38],
                [-0.48, 0.84, 0.19, 0.61, -0.33],
                [0.72, -0.31, 0.95, -0.18, 0.44],
            ],
            dtype=float,
        )
        # Compute exact causal softmax per row + largest_remainder_round
        probs_5x5 = np.zeros_like(raw_5x5)
        disp_5x5: list[list[float]] = []
        for r in range(5):
            valid = raw_5x5[r, : r + 1]
            ex = np.exp(valid - np.max(valid))
            rp = ex / ex.sum()
            probs_5x5[r, : r + 1] = rp
            disp_5x5.append(largest_remainder_round(rp.tolist(), decimals=2, target_sum=1.0))

        # -------------------------------------------------------------------
        # CHAPTER 1: Raw Scores & Variance
        # -------------------------------------------------------------------
        with self.chapter(
            "Raw Scores & Variance",
            "Projecting Q and K and proving why Var(q . k) scales linearly with head size d_k.",
            slug="ch1_raw_var",
        ):
            with self.microbeat("b1a_project_kq"):
                hdr1a = MathTex(
                    r"k = \text{self.key}(x),\qquad q = \text{self.query}(x)",
                    font_size=33,
                )
                hdr1a[0][0].set_color(C_TEAL)
                self.set_header(hdr1a, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.52))
                self.set_shape_badge(
                    r"x:\;(B,\,T,\,32) \to k,q:\;(B,\,T,\,16)",
                    color=C_SILVER,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )

                x_box = make_gate_box(r"x", r"(B,\,T,\,32)", color=C_BLUE, width=1.95, height=1.20)
                x_box.move_to([-4.65, -0.10, 0.0])

                wk_box = make_gate_box(r"\text{key}", r"32 \to 16", color=C_TEAL, width=1.80, height=0.88)
                wq_box = make_gate_box(r"\text{query}", r"32 \to 16", color=C_YELLOW, width=1.80, height=0.88)
                wk_box.move_to([-1.85, 0.95, 0.0])
                wq_box.move_to([-1.85, -1.15, 0.0])

                k_mat = make_gate_box(r"K", r"(B,\,T,\,16)", color=C_TEAL, width=1.85, height=0.92)
                q_mat = make_gate_box(r"Q", r"(B,\,T,\,16)", color=C_YELLOW, width=1.85, height=0.92)
                k_mat.move_to([0.95, 0.95, 0.0])
                q_mat.move_to([0.95, -1.15, 0.0])

                arr_xk = Arrow(x_box.get_right(), wk_box.get_left(), buff=0.10, color=C_TEAL, stroke_width=2.3)
                arr_xq = Arrow(x_box.get_right(), wq_box.get_left(), buff=0.10, color=C_YELLOW, stroke_width=2.3)
                arr_kk = Arrow(wk_box.get_right(), k_mat.get_left(), buff=0.10, color=C_TEAL, stroke_width=2.3)
                arr_qq = Arrow(wq_box.get_right(), q_mat.get_left(), buff=0.10, color=C_YELLOW, stroke_width=2.3)

                self.play(
                    FadeIn(x_box, shift=RIGHT * 0.12),
                    GrowArrow(arr_xk), GrowArrow(arr_xq),
                    FadeIn(wk_box, shift=RIGHT * 0.12), FadeIn(wq_box, shift=RIGHT * 0.12),
                    run_time=self.cue_time(0.45, lo=0.65, hi=1.35, leave=0.30),
                    rate_func=smooth,
                )
                self.play(
                    GrowArrow(arr_kk), GrowArrow(arr_qq),
                    FadeIn(k_mat, shift=RIGHT * 0.14), FadeIn(q_mat, shift=RIGHT * 0.14),
                    run_time=self.cue_time(0.90, lo=0.85, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_dot_scores"):
                hdr1b = MathTex(
                    r"\text{wei}_{\text{raw}}",
                    r"=",
                    r"Q",
                    r"K^\top",
                    font_size=35,
                )
                hdr1b[0].set_color(C_WHITE)
                hdr1b[1].set_color(C_GREY)
                hdr1b[2].set_color(C_YELLOW)
                hdr1b[3].set_color(C_TEAL)
                self.set_header(hdr1b, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.52))
                self.set_shape_badge(
                    r"\text{wei}:\;(B,\,T,\,T)",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )

                # Compact 4x4 preview grid on the right
                mini_grid = AttentionGrid(4, cell_w=0.62, cell_h=0.50, gap=0.04)
                mini_grid.move_to([4.55, -0.10, 0.0])
                mini_lbl = MathTex(r"T \times T", font_size=22, color=C_BLUE)
                mini_lbl.next_to(mini_grid, DOWN, buff=0.14)
                arr_km = Arrow(k_mat.get_right(), mini_grid.get_left() + UP * 0.35, buff=0.12, color=C_TEAL, stroke_width=2.2)
                arr_qm = Arrow(q_mat.get_right(), mini_grid.get_left() + DOWN * 0.35, buff=0.12, color=C_YELLOW, stroke_width=2.2)

                fill_anims = []
                for r in range(4):
                    for c in range(4):
                        v = raw_5x5[r, c]
                        fill_anims.append(
                            mini_grid.rects[r][c].animate.set_fill(
                                heatmap_color(v, vmin=-1.0, vmax=1.0, low="#151E2E", high=C_BLUE),
                                opacity=1.0,
                            )
                        )

                self.play(
                    VGroup(x_box, wk_box, wq_box, arr_xk, arr_xq).animate.set_opacity(0.28),
                    GrowArrow(arr_km), GrowArrow(arr_qm),
                    Create(mini_grid), FadeIn(mini_lbl),
                    run_time=self.cue_time(0.55, lo=0.75, hi=1.55, leave=0.30),
                    rate_func=smooth,
                )
                self.play(
                    *fill_anims,
                    run_time=self.cue_time(0.85, lo=0.60, hi=1.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_unit_inputs"):
                # Transition to the Variance-Explosion proof stage!
                ch1a_all = VGroup(
                    x_box, wk_box, wq_box, k_mat, q_mat,
                    arr_xk, arr_xq, arr_kk, arr_qq, arr_km, arr_qm,
                    mini_grid, mini_lbl,
                )
                hdr1c = MathTex(
                    r"q_i,\, k_i \sim \mathcal{N}(0,\,1)",
                    font_size=35,
                    color=C_WHITE,
                )
                self.set_header(hdr1c, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.52))
                self.set_shape_badge(
                    r"\mathrm{Var}(q_i)=\mathrm{Var}(k_i)=1",
                    color=C_TEAL,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )

                # Left panel: live Gaussian distribution curve of dot-product scores
                dist_axes = Axes(
                    x_range=[-12, 12, 4],
                    y_range=[0, 0.48, 0.2],
                    x_length=6.0,
                    y_length=3.3,
                    axis_config={"color": C_DIM, "stroke_width": 1.6, "include_tip": False},
                ).move_to([-2.95, -0.35, 0.0])
                x_zero_lbl = MathTex("0", font_size=20, color=C_GREY).next_to(dist_axes.c2p(0, 0), DOWN, buff=0.10)
                x_neg_lbl = MathTex("-8", font_size=19, color=C_GREY).next_to(dist_axes.c2p(-8, 0), DOWN, buff=0.10)
                x_pos_lbl = MathTex("+8", font_size=19, color=C_GREY).next_to(dist_axes.c2p(8, 0), DOWN, buff=0.10)
                dist_title = MathTex(r"\text{Score Distribution } q \cdot k", font_size=24, color=C_WHITE)
                dist_title.next_to(dist_axes, UP, buff=0.22)

                # Trackers: dk_val (1 -> 16) and scale_mix (0=unscaled, 1=scaled by 1/sqrt(d_k))
                dk_val = ValueTracker(1.0)
                scale_mix = ValueTracker(0.0)

                def _eff_var() -> float:
                    dk = dk_val.get_value()
                    sm = scale_mix.get_value()
                    # Interpolate variance smoothly from dk down to 1.0
                    return dk * (1.0 - sm) + 1.0 * sm

                def _curve_color() -> str:
                    v = _eff_var()
                    if v <= 1.35:
                        return C_GREEN
                    if v <= 5.0:
                        return C_GOLD
                    return C_RED

                bell_curve = always_redraw(
                    lambda: dist_axes.plot(
                        lambda x: (1.0 / math.sqrt(2.0 * math.pi * _eff_var()))
                        * math.exp(-0.5 * (x * x) / _eff_var()),
                        x_range=[-11.8, 11.8, 0.15],
                        color=_curve_color(),
                        stroke_width=3.2,
                    )
                )
                bell_area = always_redraw(
                    lambda: dist_axes.get_area(
                        dist_axes.plot(
                            lambda x: (1.0 / math.sqrt(2.0 * math.pi * _eff_var()))
                            * math.exp(-0.5 * (x * x) / _eff_var()),
                            x_range=[-11.8, 11.8, 0.2],
                        ),
                        x_range=[-11.8, 11.8],
                        color=_curve_color(),
                        opacity=0.22,
                    )
                )

                var_readout = always_redraw(
                    lambda: MathTex(
                        rf"d_k = {int(round(dk_val.get_value()))},\quad \mathrm{{Var}} = {_eff_var():.2f}",
                        font_size=26,
                        color=_curve_color(),
                    ).next_to(dist_axes, DOWN, buff=0.42)
                )

                self.play(
                    FadeOut(ch1a_all),
                    Create(dist_axes),
                    FadeIn(x_zero_lbl, x_neg_lbl, x_pos_lbl, dist_title),
                    FadeIn(bell_area, bell_curve, var_readout),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1d_var_grows"):
                hdr1d = MathTex(
                    r"\mathrm{Var}(q \cdot k)",
                    r"=",
                    r"\sum_{i=1}^{d_k} \mathrm{Var}(q_i k_i)",
                    r"=",
                    r"d_k",
                    font_size=34,
                )
                hdr1d[0].set_color(C_WHITE)
                hdr1d[1].set_color(C_GREY)
                hdr1d[2].set_color(C_SILVER)
                hdr1d[3].set_color(C_GREY)
                hdr1d[4].set_color(C_RED)
                self.set_header(hdr1d, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.52))

                # Sweep d_k from 1 -> 16 so the Gaussian flattens and spreads dramatically
                self.play(
                    dk_val.animate.set_value(16.0),
                    run_time=self.cue_time(0.92, lo=1.60, hi=3.40, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Softmax Collapse & Scaling
        # -------------------------------------------------------------------
        with self.chapter(
            "Softmax Collapse & Scaling",
            "Large score variance collapses softmax to a one-hot spike; dividing by sqrt(d_k) restores unit variance.",
            slug="ch2_scale_fix",
        ):
            # Base unit-variance logits for 5 tokens (scaled by sqrt(eff_var))
            unit_logits = np.array([-0.55, 0.25, 1.35, -0.90, 0.10], dtype=float)
            bar_xs = [1.40, 2.35, 3.30, 4.25, 5.20]
            bar_base_y = -1.75
            bar_max_h = 2.65

            def _cur_softmax() -> list[float]:
                sig = math.sqrt(_eff_var())
                sc = unit_logits * sig
                ex = np.exp(sc - np.max(sc))
                p = ex / ex.sum()
                return largest_remainder_round(p.tolist(), decimals=2, target_sum=1.0)

            with self.microbeat("b2a_one_hot"):
                sm_title = MathTex(r"\text{softmax}(q \cdot K^\top)", font_size=25, color=C_WHITE)
                sm_title.move_to([3.30, 1.55, 0.0])
                sm_base = Line([0.85, bar_base_y, 0.0], [5.75, bar_base_y, 0.0], color=C_DIM, stroke_width=1.6)
                tok_lbls = VGroup(
                    *[
                        MathTex(rf"t_{i}", font_size=20, color=C_SILVER).move_to([bar_xs[i], bar_base_y - 0.28, 0.0])
                        for i in range(5)
                    ]
                )

                sm_bars = always_redraw(
                    lambda: VGroup(
                        *[
                            Rectangle(
                                width=0.66,
                                height=max(0.05, p * bar_max_h),
                                fill_color=C_RED if (p > 0.80 and _eff_var() > 3.0) else (C_GREEN if _eff_var() <= 1.35 else C_BLUE),
                                fill_opacity=0.92,
                                stroke_color=C_WHITE if p > 0.80 else C_SILVER,
                                stroke_width=1.4 if p > 0.80 else 0.9,
                            ).move_to([bar_xs[i], bar_base_y + max(0.05, p * bar_max_h) / 2.0, 0.0])
                            for i, p in enumerate(_cur_softmax())
                        ]
                    )
                )
                sm_vals = always_redraw(
                    lambda: VGroup(
                        *[
                            MathTex(
                                f"{p:.2f}",
                                font_size=19,
                                color=C_RED if (p > 0.80 and _eff_var() > 3.0) else (C_WHITE if p >= 0.05 else C_GREY),
                            ).move_to([bar_xs[i], bar_base_y + max(0.05, p * bar_max_h) + 0.22, 0.0])
                            for i, p in enumerate(_cur_softmax())
                        ]
                    )
                )

                spike_tag = Text("one-hot spike", font=FONT_SANS, font_size=18, color=C_RED)
                spike_tag.move_to([3.30, -2.55, 0.0])

                self.play(
                    FadeIn(sm_title, sm_base, tok_lbls),
                    FadeIn(sm_bars, sm_vals),
                    FadeIn(spike_tag, shift=UP * 0.08),
                    run_time=self.cue_time(0.90, lo=1.20, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_dead_grad"):
                dead_box_l = SurroundingRectangle(
                    VGroup(tok_lbls[0], tok_lbls[1]), color=C_RED_D, buff=0.12, stroke_width=1.6
                )
                dead_box_r = SurroundingRectangle(
                    VGroup(tok_lbls[3], tok_lbls[4]), color=C_RED_D, buff=0.12, stroke_width=1.6
                )
                dead_note = MathTex(r"\text{near-zero gradients on other tokens}", font_size=21, color=C_RED)
                dead_note.move_to([3.30, -2.55, 0.0])

                self.play(
                    FadeOut(spike_tag),
                    FadeIn(dead_note, shift=UP * 0.06),
                    Create(dead_box_l), Create(dead_box_r),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_div_sqrt"):
                hdr2c = MathTex(
                    r"\text{wei}",
                    r"=",
                    r"Q K^\top",
                    r"\cdot",
                    r"d_k^{-0.5}",
                    font_size=36,
                )
                hdr2c[0].set_color(C_WHITE)
                hdr2c[1].set_color(C_GREY)
                hdr2c[2].set_color(C_SILVER)
                hdr2c[3].set_color(C_GREY)
                hdr2c[4].set_color(C_GOLD)
                self.set_header(hdr2c, y=3.36, run_time=self.cue_time(0.28, lo=0.35, hi=0.60))
                self.set_shape_badge(
                    r"k.\text{shape}[-1]^{-0.5} = \tfrac{1}{\sqrt{16}} = 0.25",
                    color=C_GOLD,
                    run_time=self.cue_time(0.20, lo=0.24, hi=0.45),
                )

                scale_callout = MathTex(
                    r"\times\,\frac{1}{\sqrt{d_k}}",
                    font_size=34,
                    color=C_GOLD,
                ).move_to([0.25, 0.55, 0.0])

                self.play(
                    FadeIn(scale_callout, scale=0.82),
                    run_time=self.cue_time(0.88, lo=0.95, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2d_var_restored"):
                smooth_note = MathTex(
                    r"\mathrm{Var} = 1.00 \;\Rightarrow\; \text{diffuse, healthy softmax}",
                    font_size=21,
                    color=C_GREEN,
                ).move_to([3.30, -2.55, 0.0])

                self.play(
                    FadeOut(dead_box_l, dead_box_r, dead_note),
                    scale_mix.animate.set_value(1.0),
                    FadeIn(smooth_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.92, lo=1.50, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Dynamic Mask Slicing
        # -------------------------------------------------------------------
        with self.chapter(
            "Dynamic Mask Slicing",
            "Slicing self.tril[:T, :T] handles shorter sequences T <= block_size before masking and softmax.",
            slug="ch3_dynamic_mask",
        ):
            with self.microbeat("b3a_shorter_seq"):
                ch2_all = VGroup(
                    dist_axes, x_zero_lbl, x_neg_lbl, x_pos_lbl, dist_title,
                    bell_area, bell_curve, var_readout,
                    sm_title, sm_base, tok_lbls, sm_bars, sm_vals,
                    scale_callout, smooth_note,
                )
                hdr3 = MathTex(
                    r"\text{wei.masked\_fill}(",
                    r"\text{self.tril}[:T,\,:T] == 0",
                    r",\,-\infty)",
                    font_size=32,
                )
                hdr3[0].set_color(C_WHITE)
                hdr3[1].set_color(C_YELLOW)
                hdr3[2].set_color(C_RED)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.52))
                self.set_shape_badge(
                    r"T = 5 \le \text{block\_size} = 8",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )

                # Left: full 8x8 tril buffer
                tril8 = AttentionGrid(8, cell_w=0.40, cell_h=0.36, gap=0.025)
                tril8.move_to([-3.35, -0.15, 0.0])
                tril8_lbls = VGroup()
                for r in range(8):
                    for c in range(8):
                        if c <= r:
                            tril8.rects[r][c].set_fill(lerp_hex("#06101B", C_BLUE, 0.42), opacity=1.0)
                            tril8_lbls.add(tril8.make_cell_label(r, c, "1", color=C_WHITE, font_size=15))
                        else:
                            tril8.rects[r][c].set_fill("#090C11", opacity=1.0)
                            tril8_lbls.add(tril8.make_cell_label(r, c, "0", color=C_GREY, font_size=14))
                tril8_title = MathTex(r"\text{self.tril}\;\;(8 \times 8)", font_size=23, color=C_BLUE)
                tril8_title.next_to(tril8, UP, buff=0.16)

                self.play(
                    FadeOut(ch2_all),
                    Create(tril8),
                    FadeIn(tril8_lbls, tril8_title),
                    run_time=self.cue_time(0.90, lo=1.10, hi=2.30, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_slice_t"):
                # Highlight top-left 5x5 subgrid and dim rows/cols >= 5
                sub_cells = VGroup(*[tril8.rects[r][c] for r in range(5) for c in range(5)])
                slice_box = SurroundingRectangle(sub_cells, color=C_YELLOW, buff=0.05, stroke_width=2.6)
                slice_tag = MathTex(r"\text{slice } [:5,\,:5]", font_size=22, color=C_YELLOW)
                slice_tag.next_to(tril8, DOWN, buff=0.18)

                dim_anims = []
                for r in range(8):
                    for c in range(8):
                        if r >= 5 or c >= 5:
                            dim_anims.append(tril8.rects[r][c].animate.set_opacity(0.22))
                            dim_anims.append(tril8_lbls[r * 8 + c].animate.set_opacity(0.18))

                # Right: 5x5 scaled score grid
                wei5 = AttentionGrid(5, cell_w=0.86, cell_h=0.56, gap=0.04)
                wei5.move_to([2.60, -0.15, 0.0])
                wei5_title = MathTex(r"\text{scaled scores}\;\;(5 \times 5)", font_size=23, color=C_WHITE)
                wei5_title.next_to(wei5, UP, buff=0.16)

                score_lbls: list[list[MathTex]] = []
                score_lbl_grp = VGroup()
                for r in range(5):
                    row_m: list[MathTex] = []
                    for c in range(5):
                        v = raw_5x5[r, c]
                        wei5.rects[r][c].set_fill(
                            heatmap_color(v, vmin=-1.0, vmax=1.0, low="#131D2D", high=C_BLUE_D),
                            opacity=1.0,
                        )
                        m = wei5.make_cell_label(r, c, f"{v:+.2f}", color=C_WHITE, font_size=19)
                        row_m.append(m)
                        score_lbl_grp.add(m)
                    score_lbls.append(row_m)

                self.play(
                    Create(slice_box),
                    FadeIn(slice_tag, shift=UP * 0.06),
                    *dim_anims,
                    Create(wei5),
                    FadeIn(wei5_title, score_lbl_grp),
                    run_time=self.cue_time(0.92, lo=1.30, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3c_mask_inf"):
                # Replace upper-triangle (c > r) cells in wei5 with -inf in C_RED
                old_upper = VGroup()
                new_inf = VGroup()
                inf_map: dict[tuple[int, int], MathTex] = {}
                rect_anims = []
                for r in range(5):
                    for c in range(r + 1, 5):
                        old_upper.add(score_lbls[r][c])
                        inf_m = wei5.make_cell_label(r, c, r"-\infty", color=C_RED, font_size=20)
                        new_inf.add(inf_m)
                        inf_map[(r, c)] = inf_m
                        rect_anims.append(
                            wei5.rects[r][c].animate.set_fill(lerp_hex("#000000", C_RED_D, 0.55), opacity=1.0)
                        )

                self.play(
                    *rect_anims,
                    FadeOut(old_upper),
                    LaggedStart(*[FadeIn(m, scale=0.85) for m in new_inf], lag_ratio=0.06),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3d_row_softmax"):
                hdr3d = MathTex(
                    r"\text{wei}",
                    r"=",
                    r"\text{F.softmax}(\text{wei},\;\text{dim}=-1)",
                    font_size=33,
                )
                hdr3d[0].set_color(C_TEAL)
                hdr3d[1].set_color(C_GREY)
                hdr3d[2].set_color(C_WHITE)
                self.set_header(hdr3d, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.52))

                old_lower = VGroup(*[score_lbls[r][c] for r in range(5) for c in range(r + 1)])
                prob_lbls = VGroup()
                zero_lbls = VGroup()
                p_rect_anims = []
                row_sums = VGroup()

                for r in range(5):
                    for c in range(5):
                        if c <= r:
                            p = disp_5x5[r][c]
                            p_rect_anims.append(
                                wei5.rects[r][c].animate.set_fill(
                                    heatmap_color(p, vmin=0.0, vmax=1.0, low="#0D1926", high=C_TEAL),
                                    opacity=1.0,
                                )
                            )
                            pm = wei5.make_cell_label(r, c, f"{p:.2f}", color=C_WHITE, font_size=19)
                            prob_lbls.add(pm)
                        else:
                            p_rect_anims.append(
                                wei5.rects[r][c].animate.set_fill("#080B10", opacity=1.0)
                            )
                            zm = wei5.make_cell_label(r, c, "0.00", color=C_DIM, font_size=18)
                            zero_lbls.add(zm)
                    rs = MathTex(r"\sum=1.00", font_size=18, color=C_GREEN)
                    rs.next_to(wei5.rects[r][4], RIGHT, buff=0.24)
                    row_sums.add(rs)

                new_wei_title = MathTex(r"W\;\;(5 \times 5)", font_size=23, color=C_TEAL)
                new_wei_title.next_to(wei5, UP, buff=0.16)

                self.play(
                    *p_rect_anims,
                    FadeOut(old_lower, new_inf, wei5_title),
                    FadeIn(new_wei_title),
                    LaggedStart(*[FadeIn(m, scale=0.88) for m in prob_lbls], lag_ratio=0.04),
                    FadeIn(zero_lbls),
                    LaggedStart(*[FadeIn(rs, shift=RIGHT * 0.08) for rs in row_sums], lag_ratio=0.10),
                    run_time=self.cue_time(0.92, lo=1.30, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Value Aggregation
        # -------------------------------------------------------------------
        with self.chapter(
            "Value Aggregation",
            "Multiplying the (B, T, T) attention weights by (B, T, head_size) values yields the head output.",
            slug="ch4_value_out",
        ):
            with self.microbeat("b4a_project_v"):
                hdr4a = MathTex(
                    r"v = \text{self.value}(x),\qquad \text{out} = \text{wei}\;@\;\text{v}",
                    font_size=33,
                )
                self.set_header(hdr4a, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.52))
                self.set_shape_badge(
                    r"(B,\,T,\,T) \times (B,\,T,\,16) \to (B,\,T,\,16)",
                    color=C_RED,
                    run_time=self.cue_time(0.18, lo=0.22, hi=0.40),
                )

                # Clear left tril8 + row_sums; slide W to the left
                tril_pack = VGroup(tril8, tril8_lbls, tril8_title, slice_box, slice_tag, row_sums)
                w_pack = VGroup(wei5, prob_lbls, zero_lbls, new_wei_title)

                # Build V matrix (5 rows x 4 cols visual representation of T x head_size)
                v_grid = AttentionGrid(5, n_cols=4, cell_w=0.44, cell_h=0.56, gap=0.03)
                v_vals = np.array(
                    [
                        [0.72, -0.41, 0.33, 0.85],
                        [-0.54, 0.68, -0.22, 0.49],
                        [0.88, -0.35, 0.61, -0.44],
                        [-0.29, 0.77, 0.45, -0.63],
                        [0.51, -0.58, 0.79, 0.34],
                    ]
                )
                for r in range(5):
                    for c in range(4):
                        mag = abs(v_vals[r, c])
                        v_grid.rects[r][c].set_fill(
                            lerp_hex("#0E0808", C_RED, 0.22 + 0.58 * mag),
                            opacity=1.0,
                        )
                v_grid.move_to([1.35, -0.15, 0.0])
                v_title = MathTex(r"V\;\;(5 \times 16)", font_size=23, color=C_RED)
                v_title.next_to(v_grid, UP, buff=0.16)

                times_sym = MathTex(r"\times", font_size=34, color=C_SILVER)
                times_sym.move_to([-0.25, -0.15, 0.0])

                self.play(
                    FadeOut(tril_pack),
                    w_pack.animate.move_to([-3.20, -0.03, 0.0]),
                    run_time=self.cue_time(0.45, lo=0.65, hi=1.35, leave=0.30),
                    rate_func=smooth,
                )
                self.play(
                    FadeIn(times_sym),
                    FadeIn(v_grid, shift=LEFT * 0.12),
                    FadeIn(v_title, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.88, lo=0.85, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_wei_v"):
                eq_sym = MathTex(r"=", font_size=34, color=C_SILVER)
                eq_sym.move_to([2.95, -0.15, 0.0])

                out_grid = AttentionGrid(5, n_cols=4, cell_w=0.44, cell_h=0.56, gap=0.03)
                out_grid.move_to([4.55, -0.15, 0.0])
                out_title = MathTex(r"\text{out}\;\;(5 \times 16)", font_size=23, color=C_GREEN)
                out_title.next_to(out_grid, UP, buff=0.16)

                # Highlight row 4 of W feeding weighted blend into row 4 of out
                w_row4 = SurroundingRectangle(
                    VGroup(*[wei5.rects[4][c] for c in range(5)]),
                    color=C_YELLOW,
                    buff=0.04,
                    stroke_width=2.2,
                )
                out_row4 = SurroundingRectangle(
                    VGroup(*[out_grid.rects[4][c] for c in range(4)]),
                    color=C_GREEN,
                    buff=0.04,
                    stroke_width=2.2,
                )

                out_vals = probs_5x5 @ v_vals
                out_fills = []
                for r in range(5):
                    for c in range(4):
                        mag = min(1.0, abs(out_vals[r, c]) * 1.35)
                        out_fills.append(
                            out_grid.rects[r][c].animate.set_fill(
                                lerp_hex("#08140C", C_GREEN, 0.24 + 0.62 * mag),
                                opacity=1.0,
                            )
                        )

                self.play(
                    FadeIn(eq_sym),
                    Create(out_grid),
                    FadeIn(out_title, shift=DOWN * 0.08),
                    Create(w_row4),
                    run_time=self.cue_time(0.45, lo=0.65, hi=1.35, leave=0.30),
                    rate_func=smooth,
                )
                self.play(
                    *out_fills,
                    Create(out_row4),
                    ShowPassingFlash(
                        SurroundingRectangle(v_grid, color=C_RED, buff=0.06, stroke_width=2.8),
                        time_width=0.6,
                    ),
                    run_time=self.cue_time(0.90, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_out_shape"):
                hdr4c = MathTex(
                    r"\text{out}",
                    r"=",
                    r"\text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M_{:T,:T}\right) V",
                    font_size=33,
                )
                hdr4c[0].set_color(C_GREEN)
                hdr4c[1].set_color(C_GREY)
                hdr4c[2].set_color(C_WHITE)
                self.set_header(hdr4c, y=3.36, run_time=self.cue_time(0.28, lo=0.35, hi=0.60))
                self.set_shape_badge(
                    r"\text{out}:\;(B,\,T,\,\text{head\_size})",
                    color=C_GREEN,
                    run_time=self.cue_time(0.18, lo=0.22, hi=0.40),
                )

                out_frame = SurroundingRectangle(out_grid, color=C_GREEN, buff=0.14, stroke_width=2.4)
                final_caption = MathTex(
                    r"(4,\,5,\,32) \;\xrightarrow{\;\text{Head}(16)\;}\; (4,\,5,\,16)",
                    font_size=26,
                    color=C_GREEN,
                ).move_to([0.0, -2.55, 0.0])

                self.play(
                    FadeOut(w_row4, out_row4),
                    Create(out_frame),
                    FadeIn(final_caption, shift=UP * 0.10),
                    ShowPassingFlash(out_frame.copy().set_stroke(C_WHITE, width=3.4), time_width=0.65),
                    run_time=self.cue_time(0.90, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
