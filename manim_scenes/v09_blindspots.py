"""Video 9 Queue B Blindspots — Grant Sanderson x Karpathy 3b1b Manim CE 0.22.1 scenes.

Three scenes illustrating the core GPT-2 engineering blindspots:
  - Step9A6B (9:a6b): Parallel 4D batched MHA vs ModuleList loop on M1 MPS
  - Step9D4B (9:d4b): Residual projection init scaling 1 / sqrt(2 * n_layer) (NANOGPT_SCALE_INIT)
  - Step9F5B (9:f5b): Gradient accumulation / K bug and clip_grad_norm_(1.0)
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
    DashedLine,
    DashedVMobject,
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
)


def _bar_row(
    label_tex: str,
    val_tex: str,
    bar_w: float,
    color: str,
    bar_h: float = 0.44,
    label_w: float = 3.1,
) -> VGroup:
    """Sharp-corner horizontal benchmark bar with unified MathTex label and value."""
    lbl = MathTex(label_tex, font_size=24, color=C_SILVER)
    bar = Rectangle(
        width=max(0.18, bar_w),
        height=bar_h,
        fill_color=lerp_hex("#000000", color, 0.72),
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


# ===========================================================================
# 9:a6b — Parallel 4D batched MHA vs ModuleList loop on M1 MPS
# ===========================================================================
class Step9A6B(BeatMovingCameraScene):
    step_id = "9:a6b"
    step_title = "Parallel 4D batched MHA vs ModuleList loop on M1 MPS"

    NARRATION = [
        # Chapter 1: The ModuleList Loop
        {
            "id": "a6b_1a_serial",
            "narration": "In video seven, multi head attention lived inside a Python ModuleList that ran one head at a time.",
            "pause": 0.25,
        },
        {
            "id": "a6b_1b_launches",
            "narration": "Each head launches separate query, key, value, score, softmax, and value multiply kernels on the GPU.",
            "pause": 0.25,
        },
        {
            "id": "a6b_1c_overhead",
            "narration": "With eight heads, that is nearly fifty tiny sequential Metal launches taking seven point three five milliseconds.",
            "pause": 0.35,
        },
        # Chapter 2: Fusing Into One 4D Tensor
        {
            "id": "a6b_2a_cattn",
            "narration": "GPT two replaces all eight head loops with one wide linear layer c_attn that computes Q, K, and V together.",
            "pause": 0.25,
        },
        {
            "id": "a6b_2b_reshape",
            "narration": "Next we split along the channel axis and view each tensor with an explicit head dimension of size eight.",
            "pause": 0.25,
        },
        {
            "id": "a6b_2c_transpose",
            "narration": "Transposing dimensions one and two promotes the heads into a batch axis of shape B by n_h by T by h_s.",
            "pause": 0.35,
        },
        # Chapter 3: One Batched Matmul
        {
            "id": "a6b_3a_scores",
            "narration": "Now a single batched matrix multiply computes attention scores for every head and every sequence simultaneously.",
            "pause": 0.25,
        },
        {
            "id": "a6b_3b_causal",
            "narration": "One causal mask and one softmax run in parallel across all eight head slices without any Python loop.",
            "pause": 0.25,
        },
        {
            "id": "a6b_3c_recombine",
            "narration": "Transposing back and calling contiguous view stitches all heads side by side before c_proj mixes them.",
            "pause": 0.35,
        },
        # Chapter 4: Identical Math, Faster Execution
        {
            "id": "a6b_4a_bars",
            "narration": "Benchmarking both implementations on Apple M1 MPS reveals the dramatic cost of kernel launch overhead.",
            "pause": 0.25,
        },
        {
            "id": "a6b_4b_speedup",
            "narration": "Collapsing forty eight serial launches into one fused 4D pass drops latency from seven point three five to two point six one milliseconds.",
            "pause": 0.30,
        },
        {
            "id": "a6b_4c_equiv",
            "narration": "Best of all, the outputs match to within ten to the minus four, giving nearly a three times speedup for identical math.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The ModuleList Loop
        # -------------------------------------------------------------------
        with self.chapter(
            "The ModuleList Loop",
            "Looping over nn.ModuleList heads triggers ~6*nh sequential GPU kernel launches.",
            slug="ch1_loop",
        ):
            with self.microbeat("a6b_1a_serial"):
                hdr = MathTex(r"\text{ModuleList MHA: } 8 \text{ Sequential Heads}", font_size=34, color=C_RED)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.28, lo=0.25, hi=0.55))
                self.set_shape_badge(
                    r"B=8,\; T=64,\; C=256,\; n_h=8",
                    color=C_GREY,
                    run_time=self.cue_time(0.20, lo=0.20, hi=0.35),
                )

                x_box = make_gate_box(r"x", r"(B, T, C)", color=C_BLUE, width=1.55, height=0.92)
                x_box.move_to([-5.15, 0.15, 0.0])

                head_boxes = VGroup()
                for i in range(8):
                    hb = Rectangle(
                        width=1.42,
                        height=0.44,
                        fill_color=lerp_hex("#000000", C_RED, 0.14),
                        fill_opacity=1.0,
                        stroke_color=C_RED,
                        stroke_width=1.3,
                    )
                    hl = MathTex(rf"\text{{Head}}_{{{i}}}", font_size=21, color=C_WHITE).move_to(hb)
                    head_boxes.add(VGroup(hb, hl))
                head_boxes.arrange(DOWN, buff=0.10).move_to([-2.35, 0.15, 0.0])

                in_arrows = VGroup(
                    *[
                        Line(
                            x_box.get_right() + RIGHT * 0.04,
                            hb.get_left() + LEFT * 0.04,
                            color=C_DIM,
                            stroke_width=1.2,
                        )
                        for hb in head_boxes
                    ]
                )
                self.play(
                    FadeIn(x_box, shift=RIGHT * 0.15),
                    LaggedStart(*[FadeIn(hb, shift=RIGHT * 0.12) for hb in head_boxes], lag_ratio=0.08),
                    Create(in_arrows),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a6b_1b_launches"):
                track_title = MathTex(r"\text{GPU Kernel Queue (Sequential)}", font_size=23, color=C_SILVER)
                track_title.move_to([2.60, 2.62, 0.0])
                track_line = Line([-0.55, 2.34, 0.0], [5.85, 2.34, 0.0], color=C_DIM, stroke_width=1.4)

                # 8 rows of 6 tiny kernel blocks (Q, K, V, QK, sm, AV), aligned to each Head_r y_pos
                kernel_rows = VGroup()
                k_colors = [C_BLUE, C_TEAL, C_GOLD, C_RED, C_PURPLE, C_RED]
                for r in range(8):
                    row = VGroup()
                    y_pos = head_boxes[r].get_center()[1]
                    x_start = -0.35 + r * 0.68
                    for k in range(6):
                        blk = Rectangle(
                            width=0.18,
                            height=0.28,
                            fill_color=k_colors[k],
                            fill_opacity=0.88,
                            stroke_width=0.0,
                        )
                        blk.move_to([x_start + k * 0.22, y_pos, 0.0])
                        row.add(blk)
                    kernel_rows.add(row)

                self.play(
                    FadeIn(track_title),
                    Create(track_line),
                    LaggedStart(
                        *[FadeIn(row, shift=RIGHT * 0.06) for row in kernel_rows],
                        lag_ratio=0.14,
                    ),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.20),
                    rate_func=smooth,
                )

            with self.microbeat("a6b_1c_overhead"):
                overhead_box = Rectangle(
                    width=5.60,
                    height=0.62,
                    fill_color=lerp_hex("#000000", C_RED, 0.18),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.6,
                ).move_to([2.60, -2.72, 0.0])
                overhead_lbl = MathTex(
                    r"\approx 6 \times 8 = 48 \text{ launches} \;\longrightarrow\; 7.35\,\text{ms}",
                    font_size=24,
                    color=C_RED,
                ).move_to(overhead_box)
                hi_ring = SurroundingRectangle(head_boxes, color=C_RED, buff=0.10, stroke_width=1.6)
                self.play(
                    Create(hi_ring),
                    FadeIn(overhead_box, shift=UP * 0.10),
                    Write(overhead_lbl),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
                ch1_group = VGroup(
                    x_box, head_boxes, in_arrows, track_title, track_line,
                    kernel_rows, overhead_box, overhead_lbl, hi_ring,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Fusing Into One 4D Tensor
        # -------------------------------------------------------------------
        with self.chapter(
            "Fusing Into One 4D Tensor",
            "One fused c_attn projection splits and transposes into (B, nh, T, hs).",
            slug="ch2_fuse",
        ):
            with self.microbeat("a6b_2a_cattn"):
                hdr2 = MathTex(r"q, k, v \in \mathbb{R}^{B \times n_h \times T \times h_s}", font_size=34, color=C_BLUE)
                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.45))

                x2 = make_gate_box(r"x", r"(B, T, 256)", color=C_BLUE, width=1.65, height=0.88)
                x2.move_to([-5.05, 0.35, 0.0])
                c_attn = make_gate_box(r"\text{c\_attn}", r"256 \to 768", color=C_TEAL, width=2.05, height=1.08)
                c_attn.move_to([-2.35, 0.35, 0.0])
                arr_xc = Arrow(x2.get_right(), c_attn.get_left(), buff=0.10, color=C_SILVER, stroke_width=2.0)

                q_slab = make_gate_box(r"q", r"(B, T, 256)", color=C_BLUE, width=1.70, height=0.72)
                k_slab = make_gate_box(r"k", r"(B, T, 256)", color=C_TEAL, width=1.70, height=0.72)
                v_slab = make_gate_box(r"v", r"(B, T, 256)", color=C_GOLD, width=1.70, height=0.72)
                qkv_slabs = VGroup(q_slab, k_slab, v_slab).arrange(DOWN, buff=0.26).move_to([0.45, 0.35, 0.0])
                split_arrows = VGroup(
                    *[
                        Arrow(c_attn.get_right(), sl.get_left(), buff=0.10, color=C_SILVER, stroke_width=1.8)
                        for sl in qkv_slabs
                    ]
                )

                self.play(
                    FadeIn(x2, shift=RIGHT * 0.12),
                    GrowArrow(arr_xc),
                    FadeIn(c_attn, shift=RIGHT * 0.12),
                    LaggedStart(*[GrowArrow(a) for a in split_arrows], lag_ratio=0.12),
                    LaggedStart(*[FadeIn(s, shift=RIGHT * 0.12) for s in qkv_slabs], lag_ratio=0.12),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a6b_2b_reshape"):
                # Show slicing each 256-dim slab into 8 head chunks of hs=32
                slice_lbl = MathTex(r"\text{.view}(B, T, 8, 32)", font_size=24, color=C_YELLOW)
                slice_lbl.move_to([3.70, 2.25, 0.0])

                stacks = VGroup()
                for idx, (col, name) in enumerate([(C_BLUE, "q"), (C_TEAL, "k"), (C_GOLD, "v")]):
                    row_slices = VGroup()
                    for h in range(8):
                        cell = Rectangle(
                            width=0.32,
                            height=0.46,
                            fill_color=lerp_hex("#000000", col, 0.25 + 0.06 * h),
                            fill_opacity=1.0,
                            stroke_color=col,
                            stroke_width=1.1,
                        )
                        row_slices.add(cell)
                    row_slices.arrange(RIGHT, buff=0.04)
                    t_lbl = MathTex(rf"{name}_{{0..7}}", font_size=20, color=col).next_to(row_slices, RIGHT, buff=0.14)
                    stacks.add(VGroup(row_slices, t_lbl))
                stacks.arrange(DOWN, buff=0.48).move_to([3.85, 0.35, 0.0])

                view_arrows = VGroup(
                    *[
                        Arrow(qkv_slabs[i].get_right(), stacks[i][0].get_left(), buff=0.12, color=C_YELLOW, stroke_width=1.8)
                        for i in range(3)
                    ]
                )
                self.play(
                    FadeIn(slice_lbl, shift=DOWN * 0.08),
                    LaggedStart(*[GrowArrow(a) for a in view_arrows], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(st, shift=RIGHT * 0.12) for st in stacks], lag_ratio=0.12),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a6b_2c_transpose"):
                tr_badge = Rectangle(
                    width=6.60,
                    height=0.68,
                    fill_color=C_YELLOW,
                    fill_opacity=1.0,
                    stroke_color=C_YELLOW,
                    stroke_width=1.2,
                ).move_to([0.20, -2.35, 0.0])
                tr_txt = MathTex(
                    r"\text{.transpose}(1, 2) \;\Rightarrow\; (B, n_h, T, h_s),\;\; n_h \text{ becomes a batch axis}",
                    font_size=23,
                    color=BLACK,
                ).move_to(tr_badge)
                if tr_txt.width > tr_badge.width - 0.30:
                    tr_txt.scale_to_fit_width(tr_badge.width - 0.30)
                self.play(
                    FadeIn(tr_badge, shift=UP * 0.10),
                    FadeIn(tr_txt),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.60),
                    rate_func=smooth,
                )
                ch2_group = VGroup(x2, c_attn, arr_xc, qkv_slabs, split_arrows, slice_lbl, stacks, view_arrows, tr_badge, tr_txt)

        # -------------------------------------------------------------------
        # CHAPTER 3: One Batched Matmul
        # -------------------------------------------------------------------
        with self.chapter(
            "One Batched Matmul",
            "All 8 heads run QK^T, causal mask, softmax, and @ V in one parallel GPU pass.",
            slug="ch3_matmul",
        ):
            with self.microbeat("a6b_3a_scores"):
                hdr3 = MathTex(
                    r"\text{att} = \operatorname{softmax}\!\left(\frac{q k^\top}{\sqrt{h_s}}\right) v",
                    font_size=34,
                    color=C_TEAL,
                )
                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                # Show 8 parallel head slices stacked in depth (2.5D isometric offset)
                head_cards = VGroup()
                for h in range(8):
                    card = Rectangle(
                        width=2.10,
                        height=1.50,
                        fill_color=lerp_hex("#050A10", C_BLUE, 0.14 + 0.05 * h),
                        fill_opacity=0.92,
                        stroke_color=C_BLUE,
                        stroke_width=1.4,
                    )
                    card.move_to([-3.70 + h * 0.14, 0.85 - h * 0.12, 0.0])
                    head_cards.add(card)
                top_lbl = MathTex(r"q k^\top \; (8 \text{ heads})", font_size=22, color=C_WHITE).move_to(head_cards[-1])
                stack_4d = VGroup(head_cards, top_lbl)

                # Causal 4x4 grid representing the lower-triangular scores
                att_grid = AttentionGrid(n=4, cell_w=0.66, cell_h=0.46, gap=0.04)
                att_grid.move_to([0.35, 0.45, 0.0])
                arr_to_grid = Arrow(head_cards[-1].get_right(), att_grid.get_left(), buff=0.18, color=C_TEAL, stroke_width=2.2)

                self.play(
                    LaggedStart(*[FadeIn(c, shift=RIGHT * 0.08) for c in head_cards], lag_ratio=0.06),
                    FadeIn(top_lbl),
                    GrowArrow(arr_to_grid),
                    FadeIn(att_grid),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("a6b_3b_causal"):
                # Fill lower triangle with teal weights, upper triangle with -inf
                cell_anims = []
                cell_lbls = VGroup()
                for r in range(4):
                    for c in range(4):
                        if c <= r:
                            cell_anims.append(
                                att_grid.rects[r][c].animate.set_fill(lerp_hex("#0A1A18", C_TEAL, 0.45), opacity=1.0)
                            )
                            m = att_grid.make_cell_label(r, c, r"\bullet", color=C_YELLOW, font_size=22)
                        else:
                            cell_anims.append(
                                att_grid.rects[r][c].animate.set_fill(lerp_hex("#000000", C_RED_D, 0.45), opacity=1.0)
                            )
                            m = att_grid.make_cell_label(r, c, r"-\infty", color=C_RED, font_size=18)
                        cell_lbls.add(m)

                # Single fused green GPU bar at bottom
                gpu_lbl = MathTex(r"\text{Fused 4D GPU Pass:}", font_size=22, color=C_GREEN)
                gpu_bar = Rectangle(
                    width=5.20,
                    height=0.36,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.78),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.6,
                )
                gpu_lbl.move_to([-2.40, -2.25, 0.0])
                gpu_bar.next_to(gpu_lbl, RIGHT, buff=0.22)
                gpu_txt = MathTex(r"\text{1 Batched Matmul (all 8 heads in parallel)}", font_size=20, color=C_WHITE).move_to(gpu_bar)

                self.play(
                    *cell_anims,
                    FadeIn(cell_lbls),
                    FadeIn(gpu_lbl),
                    GrowFromEdge(gpu_bar, LEFT),
                    FadeIn(gpu_txt),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a6b_3c_recombine"):
                recomb = make_gate_box(r"\text{view}(B,T,C)", r"\to \text{c\_proj}", color=C_GREEN, width=2.25, height=1.10)
                recomb.move_to([4.25, 0.45, 0.0])
                arr_out = Arrow(att_grid.get_right(), recomb.get_left(), buff=0.18, color=C_GREEN, stroke_width=2.2)
                self.play(
                    GrowArrow(arr_out),
                    FadeIn(recomb, shift=RIGHT * 0.14),
                    ShowPassingFlash(
                        Line(gpu_bar.get_left(), gpu_bar.get_right(), color=C_YELLOW, stroke_width=5.0),
                        time_width=0.45,
                    ),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )
                ch3_group = VGroup(stack_4d, att_grid, cell_lbls, arr_to_grid, gpu_lbl, gpu_bar, gpu_txt, recomb, arr_out)

        # -------------------------------------------------------------------
        # CHAPTER 4: Identical Math, 2.82x Faster
        # -------------------------------------------------------------------
        with self.chapter(
            "Identical Math, 2.82x Faster",
            "Live Apple M1 MPS benchmark: 7.35 ms drops to 2.61 ms with exact numerical match.",
            slug="ch4_bench",
        ):
            with self.microbeat("a6b_4a_bars"):
                hdr4 = MathTex(r"\text{M1 MPS Benchmark } (B=8,\; T=64,\; C=256,\; n_h=8)", font_size=31, color=C_WHITE)
                self.play(FadeOut(ch3_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                row_loop = _bar_row(r"\text{ModuleList loop}", r"7.35\,\text{ms}", bar_w=6.20, color=C_RED)
                row_loop.move_to([0.35, 1.15, 0.0])
                row_batch = _bar_row(r"\text{Batched 4D MHA}", r"2.61\,\text{ms}", bar_w=6.20 * (2.61 / 7.35), color=C_GREEN)
                row_batch.move_to([0.35, -0.05, 0.0])
                row_batch.bar.align_to(row_loop.bar, LEFT)
                row_batch.lbl.align_to(row_loop.lbl, RIGHT)
                row_batch.val.next_to(row_batch.bar, RIGHT, buff=0.22)

                self.play(
                    FadeIn(row_loop.lbl),
                    GrowFromEdge(row_loop.bar, LEFT),
                    FadeIn(row_loop.val),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("a6b_4b_speedup"):
                speed_pill = Rectangle(
                    width=2.65,
                    height=0.68,
                    fill_color=C_YELLOW,
                    fill_opacity=1.0,
                    stroke_color=C_YELLOW,
                    stroke_width=1.4,
                ).move_to([3.85, -0.05, 0.0])
                speed_txt = MathTex(r"2.82\times \text{ faster}", font_size=26, color=BLACK).move_to(speed_pill)
                self.play(
                    FadeIn(row_batch.lbl),
                    GrowFromEdge(row_batch.bar, LEFT),
                    FadeIn(row_batch.val),
                    FadeIn(speed_pill, shift=LEFT * 0.15),
                    FadeIn(speed_txt),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a6b_4c_equiv"):
                eq_box = Rectangle(
                    width=8.60,
                    height=0.82,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.6,
                ).move_to([0.0, -1.85, 0.0])
                eq_txt = MathTex(
                    r"\|\text{out}_{\text{batched}} - \text{out}_{\text{loop}}\|_{\infty} < 10^{-4} \quad \text{(identical math)}",
                    font_size=26,
                    color=C_TEAL,
                ).move_to(eq_box)
                self.play(
                    FadeIn(eq_box, shift=UP * 0.10),
                    Write(eq_txt),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 9:d4b — Residual projection init scaling 1 / sqrt(2 * n_layer)
# ===========================================================================
class Step9D4B(BeatMovingCameraScene):
    step_id = "9:d4b"
    step_title = "Residual projection init scaling 1 / sqrt(2 * n_layer)"

    NARRATION = [
        # Chapter 1: The Residual Highway
        {
            "id": "d4b_1a_stream",
            "narration": "In GPT two, a clean residual highway carries activations straight through every transformer block.",
            "pause": 0.25,
        },
        {
            "id": "d4b_1b_branches",
            "narration": "Each block taps into that highway twice, adding the output of attention and the output of the MLP.",
            "pause": 0.25,
        },
        {
            "id": "d4b_1c_var_add",
            "narration": "When two independent random signals are added together, their variances add up directly.",
            "pause": 0.35,
        },
        # Chapter 2: Unscaled Variance Explosion
        {
            "id": "d4b_2a_axes",
            "narration": "Let us measure the activation standard deviation across twenty four stacked blocks with unit variance projections.",
            "pause": 0.25,
        },
        {
            "id": "d4b_2b_curve",
            "narration": "Without scaling, every block adds two units of variance, so the standard deviation climbs rapidly with depth.",
            "pause": 0.25,
        },
        {
            "id": "d4b_2c_sqrt",
            "narration": "By block twenty four, standard deviation explodes from one point zero to seven point zero four, matching the square root of forty nine.",
            "pause": 0.35,
        },
        # Chapter 3: The 1 / sqrt(2L) Fix
        {
            "id": "d4b_3a_tag",
            "narration": "GPT two fixes this by tagging only the residual output projections c_proj with the NANOGPT_SCALE_INIT flag.",
            "pause": 0.25,
        },
        {
            "id": "d4b_3b_math",
            "narration": "Dividing those projection weights by the square root of two L shrinks each branch variance to one over two L.",
            "pause": 0.25,
        },
        {
            "id": "d4b_3c_bounded",
            "narration": "Summing all two L branches then contributes exactly one unit of variance, keeping total variance bounded at two.",
            "pause": 0.35,
        },
        # Chapter 4: Controlled Activations at Depth 24
        {
            "id": "d4b_4a_green_curve",
            "narration": "Plotting the scaled network on the same axes shows standard deviation staying calm all the way to layer twenty four.",
            "pause": 0.25,
        },
        {
            "id": "d4b_4b_gap",
            "narration": "Instead of shooting up to seven point zero four, the final activation std lands cleanly at one point four two, right on root two.",
            "pause": 0.30,
        },
        {
            "id": "d4b_4c_takeaway",
            "narration": "This single scaling factor guarantees that deep transformers start training at the same well behaved scale regardless of depth.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # Measured values from live M1 benchmark (n_layer=24, C=128)
        xs = [0, 4, 8, 12, 16, 20, 24]
        u_ys = [1.004, 2.987, 4.151, 5.048, 5.846, 6.435, 7.036]
        s_ys = [1.004, 1.079, 1.157, 1.229, 1.298, 1.364, 1.424]

        # -------------------------------------------------------------------
        # CHAPTER 1: The Residual Highway
        # -------------------------------------------------------------------
        with self.chapter(
            "The Residual Highway",
            "Each Transformer block adds two branches (Attn and MLP) onto the residual stream.",
            slug="ch1_highway",
        ):
            with self.microbeat("d4b_1a_stream"):
                hdr = MathTex(
                    r"x_{l+1} = x_l + \text{Attn}(\text{LN}(x_l)) + \text{MLP}(\text{LN}(x_l))",
                    font_size=31,
                    color=C_BLUE,
                )
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.28, lo=0.25, hi=0.50))
                self.set_shape_badge(
                    r"L=24,\; C=128,\; 2L=48\text{ branches}",
                    color=C_GREY,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.35),
                )

                spine = Arrow([-5.70, -0.35, 0.0], [5.70, -0.35, 0.0], buff=0.0, color=C_WHITE, stroke_width=3.2)
                x0_lbl = MathTex(r"x_0", font_size=28, color=C_BLUE).next_to(spine.get_start(), LEFT, buff=0.15)
                xl_lbl = MathTex(r"x_{24}", font_size=28, color=C_RED).next_to(spine.get_end(), RIGHT, buff=0.15)
                self.play(
                    FadeIn(x0_lbl),
                    GrowArrow(spine),
                    FadeIn(xl_lbl),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("d4b_1b_branches"):
                # Show 3 representative blocks along the spine with Attn + MLP branches
                branch_mobs = VGroup()
                plus_nodes = VGroup()
                block_xs = [-3.60, -0.20, 3.20]
                for b_idx, bx in enumerate(block_xs):
                    attn_b = make_gate_box(r"\text{Attn}", r"\text{c\_proj}", color=C_BLUE, width=1.18, height=0.72)
                    attn_b.move_to([bx - 0.65, 1.15, 0.0])
                    mlp_b = make_gate_box(r"\text{MLP}", r"\text{c\_proj}", color=C_TEAL, width=1.18, height=0.72)
                    mlp_b.move_to([bx + 0.72, 1.15, 0.0])
                    p1 = VGroup(
                        Circle(radius=0.20, fill_color="#000000", fill_opacity=1.0, stroke_color=C_YELLOW, stroke_width=1.8),
                        MathTex("+", font_size=24, color=C_YELLOW),
                    ).move_to([bx - 0.65, -0.35, 0.0])
                    p2 = VGroup(
                        Circle(radius=0.20, fill_color="#000000", fill_opacity=1.0, stroke_color=C_YELLOW, stroke_width=1.8),
                        MathTex("+", font_size=24, color=C_YELLOW),
                    ).move_to([bx + 0.72, -0.35, 0.0])
                    a1 = Arrow(attn_b.get_bottom(), p1.get_top(), buff=0.06, color=C_BLUE, stroke_width=1.8)
                    a2 = Arrow(mlp_b.get_bottom(), p2.get_top(), buff=0.06, color=C_TEAL, stroke_width=1.8)
                    blk_tag = MathTex(
                        rf"\text{{Block }}{b_idx + 1}" if b_idx < 2 else r"\text{Block } 24",
                        font_size=20,
                        color=C_GREY,
                    ).move_to([bx + 0.04, 1.88, 0.0])
                    branch_mobs.add(attn_b, mlp_b, a1, a2, blk_tag)
                    plus_nodes.add(p1, p2)

                dots_mid = MathTex(r"\cdots", font_size=34, color=C_GREY).move_to([1.50, 1.15, 0.0])
                self.play(
                    LaggedStart(*[FadeIn(m, shift=DOWN * 0.12) for m in branch_mobs], lag_ratio=0.05),
                    FadeIn(plus_nodes),
                    FadeIn(dots_mid),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d4b_1c_var_add"):
                var_tags = VGroup()
                for pn in plus_nodes:
                    vt = MathTex(r"+1", font_size=22, color=C_RED).next_to(pn, DOWN, buff=0.20)
                    var_tags.add(vt)
                var_eq = MathTex(
                    r"\operatorname{Var}(x_l) = 1 + 2l \quad\Longrightarrow\quad \operatorname{std}(x_{24}) = \sqrt{49} = 7.0",
                    font_size=27,
                    color=C_RED,
                ).move_to([0.0, -2.05, 0.0])
                self.play(
                    LaggedStart(*[FadeIn(vt, shift=UP * 0.08) for vt in var_tags], lag_ratio=0.10),
                    Write(var_eq),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
                ch1_group = VGroup(spine, x0_lbl, xl_lbl, branch_mobs, plus_nodes, dots_mid, var_tags, var_eq)

        # -------------------------------------------------------------------
        # CHAPTER 2: Unscaled Variance Explosion
        # -------------------------------------------------------------------
        with self.chapter(
            "Unscaled Variance Explosion",
            "Without 1/sqrt(2L) scaling, activation std grows as sqrt(1 + 2L) to 7.04 at block 24.",
            slug="ch2_explode",
        ):
            with self.microbeat("d4b_2a_axes"):
                hdr2 = MathTex(
                    r"\text{Unscaled: } \operatorname{std}(x_l) \approx \sqrt{1 + 2l}",
                    font_size=33,
                    color=C_RED,
                )
                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                axes = Axes(
                    x_range=[0, 24, 4],
                    y_range=[0, 8, 2],
                    x_length=8.40,
                    y_length=4.55,
                    axis_config={"color": C_SILVER, "stroke_width": 1.8, "include_tip": True},
                    x_axis_config={"numbers_to_include": [0, 4, 8, 12, 16, 20, 24], "font_size": 22},
                    y_axis_config={"numbers_to_include": [0, 2, 4, 6, 8], "font_size": 22},
                ).move_to([-0.55, -0.20, 0.0])
                x_lbl = MathTex(r"\text{Block } l", font_size=24, color=C_SILVER).next_to(axes.x_axis, DOWN, buff=0.32)
                y_lbl = MathTex(r"\operatorname{std}(x_l)", font_size=24, color=C_SILVER).next_to(axes.y_axis, UP, buff=0.16)
                self.play(
                    Create(axes),
                    FadeIn(x_lbl),
                    FadeIn(y_lbl),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("d4b_2b_curve"):
                u_pts = [axes.c2p(x, y) for x, y in zip(xs, u_ys)]
                u_segs = VGroup(
                    *[Line(u_pts[i], u_pts[i + 1], color=C_RED, stroke_width=3.6) for i in range(len(u_pts) - 1)]
                )
                u_dots = VGroup(*[Dot(p, radius=0.065, color=C_RED) for p in u_pts])
                u_tag = MathTex(r"\text{Unscaled}", font_size=24, color=C_RED)
                u_tag.next_to(u_pts[4], UL, buff=0.18)
                self.play(
                    Create(u_segs),
                    LaggedStart(*[FadeIn(d) for d in u_dots], lag_ratio=0.08),
                    FadeIn(u_tag),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("d4b_2c_sqrt"):
                end_ring = Circle(radius=0.16, stroke_color=C_YELLOW, stroke_width=2.2).move_to(u_pts[-1])
                end_val = MathTex(r"7.04 \approx \sqrt{49}", font_size=26, color=C_RED)
                end_val.next_to(u_pts[-1], RIGHT, buff=0.22)
                self.play(
                    Create(end_ring),
                    Write(end_val),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: The 1 / sqrt(2L) Fix
        # -------------------------------------------------------------------
        with self.chapter(
            "The 1 / sqrt(2L) Fix",
            "Scaling NANOGPT_SCALE_INIT layers by 1/sqrt(2L) keeps total variance bounded at 2.",
            slug="ch3_scale",
        ):
            with self.microbeat("d4b_3a_tag"):
                hdr3 = MathTex(
                    r"\sigma_{\text{proj}} = \frac{1}{\sqrt{C}} \cdot \frac{1}{\sqrt{2L}}",
                    font_size=34,
                    color=C_YELLOW,
                )
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.28, lo=0.22, hi=0.45))

                tag_box = Rectangle(
                    width=3.65,
                    height=1.08,
                    fill_color=lerp_hex("#000000", C_YELLOW, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_YELLOW,
                    stroke_width=1.6,
                ).move_to([0.95, -0.15, 0.0])
                tag_t1 = MathTex(r"\text{NANOGPT\_SCALE\_INIT} = 1", font_size=18, color=C_YELLOW)
                tag_t2 = MathTex(r"\text{attn.c\_proj, \; mlp.c\_proj}", font_size=18, color=C_WHITE)
                VGroup(tag_t1, tag_t2).arrange(DOWN, buff=0.12).move_to(tag_box)
                tag_grp = VGroup(tag_box, tag_t1, tag_t2)
                self.play(
                    FadeIn(tag_grp, shift=UP * 0.12),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("d4b_3b_math"):
                math_box = Rectangle(
                    width=3.65,
                    height=1.22,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.5,
                ).move_to([4.80, -0.15, 0.0])
                m1 = MathTex(r"\Delta\operatorname{Var} = \frac{1}{2L} = \frac{1}{48}", font_size=22, color=C_GREEN)
                m2 = MathTex(r"\operatorname{Var}(x_{24}) = 1 + \frac{48}{48} = 2", font_size=21, color=C_WHITE)
                VGroup(m1, m2).arrange(DOWN, buff=0.14).move_to(math_box)
                math_grp = VGroup(math_box, m1, m2)
                self.play(
                    FadeIn(math_box, shift=UP * 0.10),
                    Write(m1),
                    FadeIn(m2),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d4b_3c_bounded"):
                sqrt2_line = DashedLine(
                    axes.c2p(0, math.sqrt(2)),
                    axes.c2p(24, math.sqrt(2)),
                    color=C_TEAL,
                    stroke_width=1.8,
                    dash_length=0.12,
                )
                sqrt2_lbl = MathTex(r"\sqrt{2} \approx 1.41", font_size=21, color=C_TEAL)
                sqrt2_lbl.next_to(axes.c2p(24, math.sqrt(2)), RIGHT, buff=0.16)
                self.play(
                    Create(sqrt2_line),
                    FadeIn(sqrt2_lbl),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Controlled Activations at Depth 24
        # -------------------------------------------------------------------
        with self.chapter(
            "Controlled Activations at Depth 24",
            "Scaled residual init holds final activation std at 1.42 instead of 7.04.",
            slug="ch4_compare",
        ):
            with self.microbeat("d4b_4a_green_curve"):
                hdr4 = MathTex(r"\operatorname{std}(x_{24}):\; 7.04 \;\longrightarrow\; 1.42", font_size=34, color=C_GREEN)
                self.play(FadeOut(tag_grp), FadeOut(math_grp), run_time=self.cue_time(0.20, lo=0.18, hi=0.38))
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                s_pts = [axes.c2p(x, y) for x, y in zip(xs, s_ys)]
                s_segs = VGroup(
                    *[Line(s_pts[i], s_pts[i + 1], color=C_GREEN, stroke_width=3.8) for i in range(len(s_pts) - 1)]
                )
                s_dots = VGroup(*[Dot(p, radius=0.065, color=C_GREEN) for p in s_pts])
                s_tag = MathTex(r"\text{Scaled } 1/\sqrt{2L}", font_size=23, color=C_GREEN)
                s_tag.next_to(s_pts[3], DOWN, buff=0.22)
                self.play(
                    Create(s_segs),
                    LaggedStart(*[FadeIn(d) for d in s_dots], lag_ratio=0.08),
                    FadeIn(s_tag),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d4b_4b_gap"):
                gap_arrow = Arrow(
                    axes.c2p(24, u_ys[-1] - 0.18),
                    axes.c2p(24, s_ys[-1] + 0.18),
                    buff=0.0,
                    color=C_YELLOW,
                    stroke_width=3.0,
                )
                gap_pill = Rectangle(
                    width=2.35,
                    height=0.58,
                    fill_color=C_YELLOW,
                    fill_opacity=1.0,
                    stroke_color=C_YELLOW,
                    stroke_width=1.2,
                )
                gap_pill.next_to(gap_arrow, RIGHT, buff=0.22)
                gap_txt = MathTex(r"5.0\times \text{ tighter}", font_size=23, color=BLACK).move_to(gap_pill)
                self.play(
                    GrowArrow(gap_arrow),
                    FadeIn(gap_pill, shift=LEFT * 0.12),
                    FadeIn(gap_txt),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("d4b_4c_takeaway"):
                s_ring = Circle(radius=0.16, stroke_color=C_GREEN, stroke_width=2.4).move_to(s_pts[-1])
                self.play(
                    Create(s_ring),
                    ShowPassingFlash(
                        VGroup(*[Line(s_pts[i], s_pts[i + 1], color=C_YELLOW, stroke_width=5.0) for i in range(len(s_pts) - 1)]),
                        time_width=0.50,
                    ),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 9:f5b — Gradient accumulation / K bug and clip_grad_norm_(1.0)
# ===========================================================================
class Step9F5B(BeatMovingCameraScene):
    step_id = "9:f5b"
    step_title = "Gradient accumulation / K bug and clip_grad_norm_(1.0)"

    NARRATION = [
        # Chapter 1: Splitting Into K Micro-Batches
        {
            "id": "f5b_1a_batch",
            "narration": "GPT three trains with huge batches that do not fit in memory all at once.",
            "pause": 0.25,
        },
        {
            "id": "f5b_1b_split",
            "narration": "Gradient accumulation splits one full batch into K smaller micro batches and runs backward on each one.",
            "pause": 0.25,
        },
        {
            "id": "f5b_1c_mean",
            "narration": "Because PyTorch adds gradients together across backward calls, each micro batch mean loss is summed instead of averaged.",
            "pause": 0.35,
        },
        # Chapter 2: The Missing / K Bug
        {
            "id": "f5b_2a_sum",
            "narration": "If you forget to divide each micro loss by K, eight gradient vectors stack tip to tail into one giant step.",
            "pause": 0.25,
        },
        {
            "id": "f5b_2b_inflate",
            "narration": "On our live model, omitting the division inflates the gradient norm by exactly eight times, from zero point five nine to four point six nine.",
            "pause": 0.30,
        },
        {
            "id": "f5b_2c_divide",
            "narration": "Dividing each loss by K before backward recovers the exact single full batch gradient to floating point precision.",
            "pause": 0.35,
        },
        # Chapter 3: Outlier Spike and the Unit Sphere
        {
            "id": "f5b_3a_plane",
            "narration": "Even with exact accumulation, a noisy or corrupted batch can still trigger a massive gradient shock.",
            "pause": 0.25,
        },
        {
            "id": "f5b_3b_spike",
            "narration": "Here an outlier batch shoots the global gradient vector far outside the unit sphere to norm eight point seven five.",
            "pause": 0.25,
        },
        {
            "id": "f5b_3c_rescale",
            "narration": "Global norm clipping rescales every parameter gradient by one over its norm, pulling the vector cleanly onto the unit circle.",
            "pause": 0.35,
        },
        # Chapter 4: Direction Preserved, Training Safe
        {
            "id": "f5b_4a_cos",
            "narration": "Because every coordinate shares the same scalar factor, the update direction is preserved with cosine similarity one point zero.",
            "pause": 0.25,
        },
        {
            "id": "f5b_4b_summary",
            "narration": "Together, dividing micro losses by K keeps batch math exact while clipping at one point zero shields weights from outlier spikes.",
            "pause": 0.30,
        },
        {
            "id": "f5b_4c_takeaway",
            "narration": "Both safeguards take just a few lines of PyTorch and prevent silent divergence in long GPT training runs.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Splitting Into K Micro-Batches
        # -------------------------------------------------------------------
        with self.chapter(
            "Splitting Into K Micro-Batches",
            "Full batch of 32 splits into K=8 micro-batches of 4; backward() sums their gradients.",
            slug="ch1_micro",
        ):
            with self.microbeat("f5b_1a_batch"):
                hdr = MathTex(r"\text{Full Batch } (32) = 8 \times \text{Micro-Batch } (4)", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.28, lo=0.25, hi=0.50))
                self.set_shape_badge(
                    r"K=8,\; B_{\text{micro}}=4",
                    color=C_GREY,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.35),
                )

                full_box = Rectangle(
                    width=9.60,
                    height=0.86,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.18),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=2.0,
                ).move_to([0.0, 1.35, 0.0])
                full_lbl = MathTex(r"\text{Full Batch } X_{\text{full}} \;\;(32 \text{ examples})", font_size=26, color=C_WHITE).move_to(full_box)
                self.play(
                    FadeIn(full_box, shift=DOWN * 0.12),
                    Write(full_lbl),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("f5b_1b_split"):
                micro_tiles = VGroup()
                for k in range(8):
                    tile = Rectangle(
                        width=1.06,
                        height=0.72,
                        fill_color=lerp_hex("#000000", C_TEAL, 0.18),
                        fill_opacity=1.0,
                        stroke_color=C_TEAL,
                        stroke_width=1.5,
                    )
                    tl = MathTex(rf"m_{{{k}}}", font_size=24, color=C_TEAL).move_to(tile)
                    micro_tiles.add(VGroup(tile, tl))
                micro_tiles.arrange(RIGHT, buff=0.16).move_to([0.0, -0.25, 0.0])

                split_arrows = VGroup(
                    *[
                        Arrow(
                            [micro_tiles[k].get_center()[0], full_box.get_bottom()[1] - 0.04, 0.0],
                            micro_tiles[k].get_top() + UP * 0.04,
                            buff=0.04,
                            color=C_SILVER,
                            stroke_width=1.5,
                        )
                        for k in range(8)
                    ]
                )
                self.play(
                    LaggedStart(*[GrowArrow(a) for a in split_arrows], lag_ratio=0.06),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.10) for t in micro_tiles], lag_ratio=0.06),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("f5b_1c_mean"):
                note_eq = MathTex(
                    r"\text{Each } L_k = \text{mean}(m_k), \quad \text{but } \texttt{loss.backward()} \text{ sums } \sum_{k=0}^{7} \nabla L_k",
                    font_size=25,
                    color=C_YELLOW,
                ).move_to([0.0, -1.75, 0.0])
                self.play(
                    Write(note_eq),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
                ch1_group = VGroup(full_box, full_lbl, micro_tiles, split_arrows, note_eq)

        # -------------------------------------------------------------------
        # CHAPTER 2: The Missing / K Bug
        # -------------------------------------------------------------------
        with self.chapter(
            "The Missing / K Bug",
            "Omitting / K inflates the accumulated gradient 8x; dividing by K matches full-batch exactly.",
            slug="ch2_bug",
        ):
            with self.microbeat("f5b_2a_sum"):
                hdr2 = MathTex(r"\sum_{k=1}^{K} \nabla L_k = K \cdot \nabla L_{\text{full}}", font_size=34, color=C_RED)
                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                # Top track: 8 unscaled gradient arrows stacking tip-to-tail (Red)
                red_lbl = MathTex(r"\text{Broken (no } / K \text{):}", font_size=24, color=C_RED).move_to([-4.65, 1.45, 0.0])
                red_arrows = VGroup()
                seg_w = 0.92
                x0 = -2.80
                for k in range(8):
                    a = Arrow(
                        [x0 + k * seg_w, 1.45, 0.0],
                        [x0 + (k + 1) * seg_w, 1.45, 0.0],
                        buff=0.02,
                        color=C_RED,
                        stroke_width=3.6,
                        max_tip_length_to_length_ratio=0.22,
                    )
                    red_arrows.add(a)

                self.play(
                    FadeIn(red_lbl),
                    LaggedStart(*[GrowArrow(a) for a in red_arrows], lag_ratio=0.10),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("f5b_2b_inflate"):
                brace_red = Line([x0, 0.90, 0.0], [x0 + 8 * seg_w, 0.90, 0.0], color=C_RED, stroke_width=2.0)
                red_stat = MathTex(
                    r"\|g_{\text{broken}}\|_2 = 4.69 \quad (8.0\times \text{ inflated!})",
                    font_size=26,
                    color=C_RED,
                ).next_to(brace_red, DOWN, buff=0.16)
                self.play(
                    Create(brace_red),
                    Write(red_stat),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("f5b_2c_divide"):
                # Bottom track: 8 scaled gradient arrows (1/8 length each) summing to 1 true vector (Green)
                grn_lbl = MathTex(r"\text{Fixed (with } / K \text{):}", font_size=24, color=C_GREEN).move_to([-4.65, -0.85, 0.0])
                grn_arrows = VGroup()
                g_seg = seg_w / 8.0
                for k in range(8):
                    a = Line(
                        [x0 + k * g_seg, -0.85, 0.0],
                        [x0 + (k + 1) * g_seg - 0.015, -0.85, 0.0],
                        color=C_GREEN,
                        stroke_width=4.5,
                    )
                    grn_arrows.add(a)
                true_arrow = Arrow(
                    [x0, -1.35, 0.0],
                    [x0 + seg_w, -1.35, 0.0],
                    buff=0.0,
                    color=C_TEAL,
                    stroke_width=3.6,
                )
                grn_stat = MathTex(
                    r"\|g_{\text{fixed}}\|_2 = 0.59, \quad \|g_{\text{fixed}} - g_{\text{full}}\|_\infty = 3\times 10^{-8}",
                    font_size=25,
                    color=C_GREEN,
                ).move_to([1.25, -1.35, 0.0])

                self.play(
                    FadeIn(grn_lbl),
                    LaggedStart(*[Create(a) for a in grn_arrows], lag_ratio=0.08),
                    GrowArrow(true_arrow),
                    Write(grn_stat),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )
                ch2_group = VGroup(red_lbl, red_arrows, brace_red, red_stat, grn_lbl, grn_arrows, true_arrow, grn_stat)

        # -------------------------------------------------------------------
        # CHAPTER 3: Outlier Spike and the Unit Sphere
        # -------------------------------------------------------------------
        with self.chapter(
            "Outlier Spike and the Unit Sphere",
            "clip_grad_norm_(1.0) radially pulls outlier spikes onto the unit sphere ||g|| <= 1.0.",
            slug="ch3_spike",
        ):
            with self.microbeat("f5b_3a_plane"):
                hdr3 = MathTex(
                    r"g \;\leftarrow\; g \cdot \min\!\left(1,\; \frac{1.0}{\|g\|_2}\right)",
                    font_size=34,
                    color=C_TEAL,
                )
                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                origin = np.array([-2.30, -0.35, 0.0])
                radius = 1.45
                ax_h = Line(origin + LEFT * 2.4, origin + RIGHT * 4.8, color=C_DIM, stroke_width=1.4)
                ax_v = Line(origin + DOWN * 2.1, origin + UP * 2.5, color=C_DIM, stroke_width=1.4)
                unit_circle = DashedVMobject(
                    Circle(radius=radius, stroke_color=C_TEAL, stroke_width=2.2).move_to(origin),
                    num_dashes=36,
                )
                circ_lbl = MathTex(r"\|g\|_2 = 1.0", font_size=22, color=C_TEAL)
                circ_lbl.move_to(origin + np.array([-1.75, 1.35, 0.0]))
                orig_dot = Dot(origin, radius=0.055, color=C_WHITE)

                self.play(
                    Create(ax_h),
                    Create(ax_v),
                    Create(unit_circle),
                    FadeIn(circ_lbl),
                    FadeIn(orig_dot),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("f5b_3b_spike"):
                angle = math.radians(31.0)
                dir_vec = np.array([math.cos(angle), math.sin(angle), 0.0])
                spike_end = origin + dir_vec * 4.35
                clip_end = origin + dir_vec * radius

                spike_arrow = Arrow(origin, spike_end, buff=0.0, color=C_RED, stroke_width=4.0)
                spike_lbl = MathTex(r"g_{\text{spike}}\;\;(\|g\| = 8.75)", font_size=24, color=C_RED)
                spike_lbl.next_to(spike_end, UP + RIGHT * 0.2, buff=0.14)
                self.play(
                    GrowArrow(spike_arrow),
                    Write(spike_lbl),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("f5b_3c_rescale"):
                ghost_ray = DashedLine(origin, spike_end, color=C_RED_D, stroke_width=2.0, dash_length=0.10)
                clipped_arrow = Arrow(origin, clip_end, buff=0.0, color=C_GREEN, stroke_width=4.4)
                clip_dot = Dot(clip_end, radius=0.075, color=C_YELLOW)
                clip_lbl = MathTex(r"g_{\text{clip}}\;\;(\|g\| = 1.00)", font_size=23, color=C_GREEN)
                clip_lbl.next_to(clip_end, DOWN + RIGHT * 0.4, buff=0.16)

                self.add(ghost_ray)
                self.play(
                    FadeOut(spike_arrow),
                    GrowArrow(clipped_arrow),
                    FadeIn(clip_dot),
                    Write(clip_lbl),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Direction Preserved, Training Safe
        # -------------------------------------------------------------------
        with self.chapter(
            "Direction Preserved, Training Safe",
            "Cosine similarity stays 1.0000 while global norm stays bounded at 1.0.",
            slug="ch4_safe",
        ):
            with self.microbeat("f5b_4a_cos"):
                hdr4 = MathTex(r"\cos(\theta) = 1.0000,\quad \|g_{\text{clip}}\|_2 \le 1.0", font_size=33, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.28, lo=0.22, hi=0.45))

                cos_pill = Rectangle(
                    width=3.60,
                    height=0.66,
                    fill_color=C_YELLOW,
                    fill_opacity=1.0,
                    stroke_color=C_YELLOW,
                    stroke_width=1.2,
                ).move_to([4.10, 1.50, 0.0])
                cos_txt = MathTex(r"\text{Direction kept: } \cos = 1.0000", font_size=21, color=BLACK).move_to(cos_pill)
                self.play(
                    FadeIn(cos_pill, shift=LEFT * 0.12),
                    FadeIn(cos_txt),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("f5b_4b_summary"):
                sum_box = Rectangle(
                    width=4.35,
                    height=2.25,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.5,
                ).move_to([4.10, -0.45, 0.0])
                s1 = MathTex(r"\text{1. Divide micro-loss by } K=8", font_size=21, color=C_TEAL)
                s2 = MathTex(r"4.69 \;\longrightarrow\; 0.59 \text{ (exact)}", font_size=21, color=C_WHITE)
                s3 = MathTex(r"\text{2. Clip global norm at } 1.0", font_size=21, color=C_GREEN)
                s4 = MathTex(r"8.75 \;\longrightarrow\; 1.00 \text{ (safe)}", font_size=21, color=C_WHITE)
                VGroup(s1, s2, s3, s4).arrange(DOWN, buff=0.16).move_to(sum_box)
                self.play(
                    FadeIn(sum_box, shift=UP * 0.10),
                    LaggedStart(*[FadeIn(x, shift=RIGHT * 0.08) for x in [s1, s2, s3, s4]], lag_ratio=0.14),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("f5b_4c_takeaway"):
                hi_ring = SurroundingRectangle(sum_box, color=C_GREEN, buff=0.08, stroke_width=1.8)
                self.play(
                    Create(hi_ring),
                    ShowPassingFlash(
                        Line(origin, clip_end, color=C_YELLOW, stroke_width=5.5),
                        time_width=0.50,
                    ),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)
