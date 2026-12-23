"""Track 1 (v11) Part A: Era 1 Modern Architecture and Muon (Grant Sanderson 3b1b Manim CE 0.22.1).

Six scenes matching Track 1 (v11) Part A (#1-#11, 45.0m -> 7.2m) in steps/v11.py:
  - Step11A1 (11:a1): Rotary Position Embeddings (RoPE 2D pair rotation on q, k)
  - Step11A2 (11:a2): RMSNorm, ReLU^2, QK-Norm & Zero-Init c_proj
  - Step11A3 (11:a3): Logit Softcapping (15 * tanh(logits / 15))
  - Step11A4 (11:a4): Muon Optimizer (5-Step Newton-Schulz Orthogonalization)
  - Step11A5 (11:a5): Untied Embeddings & Dual Muon / AdamW Parameter Split
  - Step11A6 (11:a6): U-Net Residual Skip Connections
"""
from __future__ import annotations

import math
import numpy as np
from manim import (
    BLACK,
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UL,
    UP,
    UR,
    Arc,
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
    Polygon,
    Rectangle,
    ShowPassingFlash,
    VGroup,
    ValueTracker,
    Write,
    always_redraw,
    smooth,
)

from style_3b1b import (
    BeatMovingCameraScene,
    BeatScene,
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
    lerp_hex,
    make_gate_box,
    make_numeric_vector,
)


def _code_box(
    tex: str,
    color: str = C_TEAL,
    font_size: int = 23,
    pad_x: float = 0.40,
    pad_y: float = 0.24,
    fill_mix: float = 0.12,
    text_color: str | None = None,
) -> VGroup:
    """Sharp-corner 3b1b formula/code callout frame with unified MathTex typography."""
    label = MathTex(tex, font_size=font_size, color=text_color or color)
    box = Rectangle(
        width=label.width + pad_x,
        height=label.height + pad_y,
        fill_color=lerp_hex("#000000", color, fill_mix),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    label.move_to(box.get_center())
    g = VGroup(box, label)
    g.box = box
    g.label = label
    return g


def _yellow_pill(tex: str, font_size: int = 20, pad_x: float = 0.28, pad_y: float = 0.16) -> VGroup:
    """High-contrast black MathTex on sharp-corner yellow fill."""
    label = MathTex(tex, font_size=font_size, color=BLACK)
    box = Rectangle(
        width=label.width + pad_x,
        height=label.height + pad_y,
        fill_color=C_YELLOW,
        fill_opacity=1.0,
        stroke_color=C_YELLOW,
        stroke_width=1.2,
    )
    label.move_to(box.get_center())
    g = VGroup(box, label)
    g.box = box
    g.label = label
    return g


def _speed_bar(
    title_tex: str,
    old_label: str,
    new_label: str,
    old_val: float,
    new_val: float,
    old_color: str = C_RED,
    new_color: str = C_TEAL,
    max_w: float = 5.4,
) -> VGroup:
    """Compact sharp-corner before/after wallclock comparison bars."""
    hdr = MathTex(title_tex, font_size=24, color=C_WHITE)
    w_old = max_w
    w_new = max(0.55, max_w * (new_val / max(old_val, 1e-6)))

    r_old = Rectangle(
        width=w_old,
        height=0.40,
        fill_color=lerp_hex("#000000", old_color, 0.35),
        fill_opacity=1.0,
        stroke_color=old_color,
        stroke_width=1.5,
    )
    r_new = Rectangle(
        width=w_new,
        height=0.40,
        fill_color=lerp_hex("#000000", new_color, 0.42),
        fill_opacity=1.0,
        stroke_color=new_color,
        stroke_width=1.7,
    )
    r_new.next_to(r_old, DOWN, buff=0.18).align_to(r_old, LEFT)

    t_old = MathTex(old_label, font_size=20, color=C_WHITE).next_to(r_old, RIGHT, buff=0.22)
    t_new = MathTex(new_label, font_size=20, color=new_color).next_to(r_new, RIGHT, buff=0.22)

    bars = VGroup(r_old, t_old, r_new, t_new)
    hdr.next_to(bars, UP, buff=0.20).align_to(r_old, LEFT)
    grp = VGroup(hdr, bars)
    grp.r_old = r_old
    grp.r_new = r_new
    return grp


# ===========================================================================
# 11:a1 — Rotary Position Embeddings (RoPE)
# ===========================================================================
class Step11A1(BeatMovingCameraScene):
    step_id = "13:a1"
    step_title = "Rotary Position Embeddings (RoPE)"

    NARRATION = [
        # Chapter 1: Goodbye Absolute Position Tables
        {
            "id": "a1_1a_abs",
            "narration": "Record two cut GPT two training time from forty five minutes to thirty one point four by replacing learned position tables with RoPE.",
            "pause": 0.25,
        },
        {
            "id": "a1_1b_split",
            "narration": "Instead of adding position vectors at the input, RoPE splits each head vector into two halves and pairs matching coordinates into 2D planes.",
            "pause": 0.25,
        },
        {
            "id": "a1_1c_freqs",
            "narration": "Each 2D pair rotates at its own geometric frequency, spinning fast on early coordinates and slowly on later ones like hands of a clock.",
            "pause": 0.35,
        },
        # Chapter 2: Rotating Each 2D Pair
        {
            "id": "a1_2a_plane",
            "narration": "Focus on one 2D coordinate pair from a query vector at token position m, drawn as a blue arrow in the plane.",
            "pause": 0.25,
        },
        {
            "id": "a1_2b_rotate",
            "narration": "Applying cosine and sine rotates that pair smoothly by angle m times theta, producing the rotated coordinates y one and y two.",
            "pause": 0.25,
        },
        {
            "id": "a1_2c_norm",
            "narration": "Notice the arrow tip glides strictly along the dashed circle, so rotary embeddings preserve the exact L2 norm of every query and key.",
            "pause": 0.35,
        },
        # Chapter 3: Relative-Distance Invariance
        {
            "id": "a1_3a_pair",
            "narration": "Now rotate a query at position three and a key at position one so the angle separating them equals two times theta.",
            "pause": 0.25,
        },
        {
            "id": "a1_3b_shift",
            "narration": "Shift both tokens forward together by seven slots to positions ten and eight, and both arrows spin together while keeping the exact same gap.",
            "pause": 0.25,
        },
        {
            "id": "a1_3c_identity",
            "narration": "Because rotation matrices are orthogonal, the dot product depends purely on relative distance m minus n, giving attention exact shift invariance.",
            "pause": 0.35,
        },
        # Chapter 4: Half-Split Implementation and Speedup
        {
            "id": "a1_4a_code",
            "narration": "In PyTorch, apply rotary emb slices x along its last axis into halves x one and x two and mixes them with precomputed cosine and sine.",
            "pause": 0.25,
        },
        {
            "id": "a1_4b_concat",
            "narration": "Concatenating y one and y two along the last dimension restores the exact shape B by T by H by D with zero learned parameters.",
            "pause": 0.25,
        },
        {
            "id": "a1_4c_impact",
            "narration": "That clean relative geometry alone dropped wallclock time by thirty percent, launching Era one of the NanoGPT speedrun.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Goodbye Absolute Position Tables
        # -------------------------------------------------------------------
        with self.chapter(
            "Goodbye Absolute Position Tables",
            "RoPE removes learned wpe and pairs head dimensions into multi-frequency 2D planes.",
            slug="ch1_rope_pairs",
        ):
            with self.microbeat("a1_1a_abs"):
                hdr = MathTex(r"\text{Rotary Position Embeddings (RoPE)}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.28, lo=0.22, hi=0.50))
                self.set_shape_badge(r"x \in \mathbb{R}^{B \times T \times H \times D}", color=C_GREY, run_time=0.22)

                wte_box = make_gate_box(r"\texttt{wte}(t)", r"\text{token}", color=C_BLUE, width=1.85, height=0.82)
                plus_lbl = MathTex(r"+", font_size=30, color=C_SILVER)
                wpe_box = make_gate_box(r"\texttt{wpe}(m)", r"\text{learned pos}", color=C_RED, width=2.05, height=0.82)
                old_row = VGroup(wte_box, plus_lbl, wpe_box).arrange(RIGHT, buff=0.26).move_to([-2.4, 1.55, 0.0])

                strike1 = Line(
                    wpe_box.get_corner(UL) + RIGHT * 0.08 + DOWN * 0.08,
                    wpe_box.get_corner(DOWN + RIGHT) + LEFT * 0.08 + UP * 0.08,
                    color=C_RED,
                    stroke_width=3.2,
                )
                strike2 = Line(
                    wpe_box.get_corner(UR) + LEFT * 0.08 + DOWN * 0.08,
                    wpe_box.get_corner(DOWN + LEFT) + RIGHT * 0.08 + UP * 0.08,
                    color=C_RED,
                    stroke_width=3.2,
                )

                arr_rep = Arrow([-0.05, 1.55, 0.0], [1.15, 1.55, 0.0], buff=0.05, color=C_TEAL, stroke_width=2.4)
                rope_box = make_gate_box(r"R_m q,\; R_n k", r"\text{rotate inside attn}", color=C_TEAL, width=2.85, height=0.82)
                rope_box.next_to(arr_rep, RIGHT, buff=0.18)

                self.play(
                    FadeIn(old_row, shift=UP * 0.10),
                    run_time=self.cue_time(0.40, lo=0.25, hi=1.00),
                    rate_func=smooth,
                )
                self.play(
                    Create(strike1),
                    Create(strike2),
                    GrowArrow(arr_rep),
                    FadeIn(rope_box, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("a1_1b_split"):
                x1_cells = VGroup()
                x2_cells = VGroup()
                for i in range(4):
                    r1 = Rectangle(
                        width=0.92,
                        height=0.46,
                        fill_color=lerp_hex("#000000", C_BLUE, 0.24),
                        fill_opacity=1.0,
                        stroke_color=C_BLUE,
                        stroke_width=1.4,
                    )
                    t1 = MathTex(rf"x_{{1,{i}}}", font_size=21, color=C_WHITE).move_to(r1)
                    x1_cells.add(VGroup(r1, t1))

                    r2 = Rectangle(
                        width=0.92,
                        height=0.46,
                        fill_color=lerp_hex("#000000", C_TEAL, 0.24),
                        fill_opacity=1.0,
                        stroke_color=C_TEAL,
                        stroke_width=1.4,
                    )
                    t2 = MathTex(rf"x_{{2,{i}}}", font_size=21, color=C_WHITE).move_to(r2)
                    x2_cells.add(VGroup(r2, t2))

                x1_cells.arrange(RIGHT, buff=0.06)
                x2_cells.arrange(RIGHT, buff=0.06)
                halves = VGroup(x1_cells, x2_cells).arrange(RIGHT, buff=0.52).move_to([0.0, -0.15, 0.0])

                lbl_x1 = MathTex(r"x_1 = x[\dots, :D/2]", font_size=21, color=C_BLUE).next_to(x1_cells, UP, buff=0.16)
                lbl_x2 = MathTex(r"x_2 = x[\dots, D/2:]", font_size=21, color=C_TEAL).next_to(x2_cells, UP, buff=0.16)

                pair_arcs = VGroup()
                for i in range(4):
                    arc = CurvedArrow(
                        x1_cells[i].get_bottom() + DOWN * 0.04,
                        x2_cells[i].get_bottom() + DOWN * 0.04,
                        angle=0.52 - 0.04 * i,
                        color=lerp_hex(C_YELLOW, C_GOLD, i / 3.0),
                        stroke_width=1.6,
                        tip_length=0.12,
                    )
                    pair_arcs.add(arc)

                self.play(
                    FadeIn(halves, shift=UP * 0.12),
                    FadeIn(lbl_x1),
                    FadeIn(lbl_x2),
                    LaggedStart(*[Create(a) for a in pair_arcs], lag_ratio=0.14),
                    run_time=self.cue_time(0.78, lo=0.40, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("a1_1c_freqs"):
                clocks = VGroup()
                freq_specs = [
                    (r"\theta_0 = 1.00", 1.25, C_YELLOW, r"\text{fast}"),
                    (r"\theta_1 = 0.10", 0.55, C_TEAL, r"\text{medium}"),
                    (r"\theta_2 = 0.01", 0.18, C_BLUE, r"\text{slow}"),
                ]
                for f_tex, ang, col, spd_tex in freq_specs:
                    circ = Circle(radius=0.46, color=C_DIM, stroke_width=1.5)
                    hand = Arrow(
                        ORIGIN,
                        np.array([0.40 * math.cos(ang), 0.40 * math.sin(ang), 0.0]),
                        buff=0.0,
                        color=col,
                        stroke_width=2.6,
                        max_tip_length_to_length_ratio=0.25,
                    )
                    dot_c = Dot(ORIGIN, color=C_WHITE, radius=0.04)
                    t_f = MathTex(f_tex, font_size=19, color=col).next_to(circ, DOWN, buff=0.12)
                    t_s = MathTex(spd_tex, font_size=17, color=C_GREY).next_to(t_f, DOWN, buff=0.06)
                    clocks.add(VGroup(circ, hand, dot_c, t_f, t_s))
                clocks.arrange(RIGHT, buff=1.15).move_to([-1.25, -2.35, 0.0])

                freq_eq = _code_box(
                    r"\theta_i = 10000^{-2i/D}",
                    color=C_GOLD,
                    font_size=22,
                ).move_to([4.15, -2.18, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(c, scale=0.88) for c in clocks], lag_ratio=0.16),
                    FadeIn(freq_eq, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            ch1_all = VGroup(
                old_row, strike1, strike2, arr_rep, rope_box,
                halves, lbl_x1, lbl_x2, pair_arcs, clocks, freq_eq,
            )

        # -------------------------------------------------------------------
        # CHAPTER 2: Rotating Each 2D Pair
        # -------------------------------------------------------------------
        with self.chapter(
            "Rotating Each 2D Pair",
            "2D rotation by m*theta transforms (x1, x2) -> (y1, y2) while preserving exact L2 norm.",
            slug="ch2_2d_rotation",
        ):
            with self.microbeat("a1_2a_plane"):
                hdr2 = MathTex(r"\text{2D Pair Rotation: } R_m \text{ Preserves Norm}", font_size=33, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                center = np.array([-2.65, -0.35, 0.0])
                radius = 2.05
                ax_x = Line(center + LEFT * 2.55, center + RIGHT * 2.65, color=C_DIM, stroke_width=1.5)
                ax_y = Line(center + DOWN * 2.45, center + UP * 2.55, color=C_DIM, stroke_width=1.5)
                lx = MathTex(r"x_1", font_size=22, color=C_BLUE).next_to(ax_x, RIGHT, buff=0.10)
                ly = MathTex(r"x_2", font_size=22, color=C_TEAL).next_to(ax_y, UP, buff=0.08)

                base_ang = 0.35
                q_pt = center + radius * np.array([math.cos(base_ang), math.sin(base_ang), 0.0])
                q_ghost = Arrow(center, q_pt, buff=0.0, color=C_BLUE_D, stroke_width=2.4, stroke_opacity=0.65)
                q_orig_lbl = MathTex(r"q", font_size=24, color=C_BLUE).next_to(q_pt, RIGHT, buff=0.12)

                rot_ang = ValueTracker(0.0)
                q_live = always_redraw(
                    lambda: Arrow(
                        center,
                        center + radius * np.array([
                            math.cos(base_ang + rot_ang.get_value()),
                            math.sin(base_ang + rot_ang.get_value()),
                            0.0,
                        ]),
                        buff=0.0,
                        color=C_BLUE,
                        stroke_width=3.6,
                        max_tip_length_to_length_ratio=0.14,
                    )
                )

                mat_eq = _code_box(
                    r"\begin{bmatrix} y_1 \\ y_2 \end{bmatrix} = "
                    r"\begin{bmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{bmatrix}"
                    r"\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}",
                    color=C_TEAL,
                    font_size=23,
                    pad_x=0.42,
                    pad_y=0.30,
                ).move_to([3.10, 1.30, 0.0])

                self.play(
                    FadeOut(ch1_all),
                    Create(ax_x),
                    Create(ax_y),
                    FadeIn(lx, ly),
                    GrowArrow(q_ghost),
                    FadeIn(q_orig_lbl, q_live),
                    FadeIn(mat_eq, shift=LEFT * 0.14),
                    run_time=self.cue_time(0.75, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a1_2b_rotate"):
                target_rot = 1.05
                arc_live = always_redraw(
                    lambda: Arc(
                        radius=0.82,
                        start_angle=base_ang,
                        angle=max(0.02, rot_ang.get_value()),
                        arc_center=center,
                        color=C_YELLOW,
                        stroke_width=2.4,
                    )
                )
                self.add(arc_live)

                eq_lines = VGroup(
                    MathTex(r"y_1 = x_1 \cos(m\theta) - x_2 \sin(m\theta)", font_size=24, color=C_BLUE),
                    MathTex(r"y_2 = x_1 \sin(m\theta) + x_2 \cos(m\theta)", font_size=24, color=C_TEAL),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([3.10, -0.45, 0.0])

                self.play(
                    rot_ang.animate.set_value(target_rot),
                    FadeIn(eq_lines, shift=UP * 0.10),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )
                ang_lbl = MathTex(r"m\theta", font_size=22, color=C_YELLOW).move_to(
                    center + 1.16 * np.array([math.cos(base_ang + target_rot / 2.0), math.sin(base_ang + target_rot / 2.0), 0.0])
                )
                q_rot_lbl = MathTex(r"R_m q", font_size=24, color=C_YELLOW).next_to(
                    center + radius * np.array([math.cos(base_ang + target_rot), math.sin(base_ang + target_rot), 0.0]),
                    UP + RIGHT,
                    buff=0.10,
                )
                self.play(FadeIn(ang_lbl, q_rot_lbl), run_time=self.cue_time(0.45, lo=0.20, hi=0.55), rate_func=smooth)

            with self.microbeat("a1_2c_norm"):
                norm_circ = DashedLine(ORIGIN, ORIGIN)  # placeholder replaced by Circle
                circ_path = Circle(radius=radius, color=C_GOLD, stroke_width=1.8, stroke_opacity=0.75).move_to(center)
                norm_box = _code_box(
                    r"\|R_m q\|_2 = \sqrt{y_1^2 + y_2^2} = \|q\|_2",
                    color=C_GREEN,
                    font_size=23,
                ).move_to([3.10, -1.95, 0.0])

                self.play(
                    Create(circ_path),
                    FadeIn(norm_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            ch2_all = VGroup(
                ax_x, ax_y, lx, ly, q_ghost, q_orig_lbl, q_live, arc_live,
                ang_lbl, q_rot_lbl, circ_path, mat_eq, eq_lines, norm_box,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: Relative-Distance Invariance
        # -------------------------------------------------------------------
        with self.chapter(
            "Relative-Distance Invariance",
            "Shifting both m and n by +s spins both vectors together and leaves <R_m q, R_n k> unchanged.",
            slug="ch3_relative_inv",
        ):
            with self.microbeat("a1_3a_pair"):
                hdr3 = MathTex(r"\text{Dot Product Depends Strictly on } m - n", font_size=33, color=C_YELLOW)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                c3 = np.array([-2.85, -0.35, 0.0])
                r3 = 2.05
                ax3_x = Line(c3 + LEFT * 2.45, c3 + RIGHT * 2.55, color=C_DIM, stroke_width=1.4)
                ax3_y = Line(c3 + DOWN * 2.45, c3 + UP * 2.45, color=C_DIM, stroke_width=1.4)
                ring3 = Circle(radius=r3, color=C_DIM, stroke_width=1.3).move_to(c3)

                theta_step = 0.24
                shift_t = ValueTracker(0.0)
                m0, n0 = 3.0, 1.0

                q_vec3 = always_redraw(
                    lambda: Arrow(
                        c3,
                        c3 + r3 * np.array([
                            math.cos(0.45 + (m0 + shift_t.get_value()) * theta_step),
                            math.sin(0.45 + (m0 + shift_t.get_value()) * theta_step),
                            0.0,
                        ]),
                        buff=0.0,
                        color=C_BLUE,
                        stroke_width=3.6,
                        max_tip_length_to_length_ratio=0.14,
                    )
                )
                k_vec3 = always_redraw(
                    lambda: Arrow(
                        c3,
                        c3 + r3 * np.array([
                            math.cos(0.20 + (n0 + shift_t.get_value()) * theta_step),
                            math.sin(0.20 + (n0 + shift_t.get_value()) * theta_step),
                            0.0,
                        ]),
                        buff=0.0,
                        color=C_TEAL,
                        stroke_width=3.6,
                        max_tip_length_to_length_ratio=0.14,
                    )
                )
                gap_arc = always_redraw(
                    lambda: Arc(
                        radius=0.95,
                        start_angle=0.20 + (n0 + shift_t.get_value()) * theta_step,
                        angle=(0.45 + m0 * theta_step) - (0.20 + n0 * theta_step),
                        arc_center=c3,
                        color=C_YELLOW,
                        stroke_width=3.0,
                    )
                )

                pos_card = _code_box(
                    r"(m, n) = (3, 1) \;\;\Rightarrow\;\; m - n = 2",
                    color=C_BLUE,
                    font_size=24,
                ).move_to([3.05, 1.55, 0.0])

                leg = VGroup(
                    MathTex(r"R_m q", font_size=23, color=C_BLUE),
                    MathTex(r"R_n k", font_size=23, color=C_TEAL),
                    MathTex(r"\Delta \phi = (m-n)\theta", font_size=23, color=C_YELLOW),
                ).arrange(RIGHT, buff=0.45).move_to([3.05, 0.45, 0.0])

                self.play(
                    FadeOut(ch2_all),
                    Create(ax3_x),
                    Create(ax3_y),
                    Create(ring3),
                    FadeIn(q_vec3, k_vec3, gap_arc),
                    FadeIn(pos_card, leg, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.75, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a1_3b_shift"):
                pos_card_shifted = _code_box(
                    r"(m+7,\, n+7) = (10, 8) \;\;\Rightarrow\;\; m - n = 2",
                    color=C_YELLOW,
                    font_size=23,
                ).move_to([3.05, 1.55, 0.0])

                shift_tag = _yellow_pill(r"\text{Shift } +7:\; \Delta\phi \text{ locked!}", font_size=20)
                shift_tag.move_to([3.05, -0.45, 0.0])

                self.play(
                    shift_t.animate.set_value(7.0),
                    FadeOut(pos_card),
                    FadeIn(pos_card_shifted),
                    FadeIn(shift_tag, shift=UP * 0.10),
                    run_time=self.cue_time(0.82, lo=0.50, hi=2.20),
                    rate_func=smooth,
                )

            with self.microbeat("a1_3c_identity"):
                proof_box = _code_box(
                    r"\langle R_m q,\, R_n k \rangle = q^{\top} R_m^{\top} R_n k = q^{\top} R_{n-m} k",
                    color=C_GREEN,
                    font_size=23,
                    pad_x=0.38,
                    pad_y=0.28,
                ).move_to([3.05, -1.75, 0.0])

                err_lbl = MathTex(
                    r"|\text{dot}(3,1) - \text{dot}(10,8)| = 0.000000",
                    font_size=20,
                    color=C_SILVER,
                ).next_to(proof_box, DOWN, buff=0.22)

                self.play(
                    FadeIn(proof_box, shift=UP * 0.10),
                    FadeIn(err_lbl),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            ch3_all = VGroup(
                ax3_x, ax3_y, ring3, q_vec3, k_vec3, gap_arc,
                pos_card_shifted, leg, shift_tag, proof_box, err_lbl,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Half-Split Implementation and Speedup
        # -------------------------------------------------------------------
        with self.chapter(
            "Half-Split Implementation and Speedup",
            "Five lines of elementwise PyTorch deliver exact relative geometry and Record #2.",
            slug="ch4_code_speedup",
        ):
            with self.microbeat("a1_4a_code"):
                hdr4 = MathTex(r"\texttt{apply\_rotary\_emb(x, cos, sin)}", font_size=32, color=C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                code_lines = VGroup(
                    MathTex(r"\texttt{x1 = x[..., :D // 2]}", font_size=23, color=C_BLUE),
                    MathTex(r"\texttt{x2 = x[..., D // 2:]}", font_size=23, color=C_TEAL),
                    MathTex(r"\texttt{y1 = x1 * cos - x2 * sin}", font_size=23, color=C_YELLOW),
                    MathTex(r"\texttt{y2 = x1 * sin + x2 * cos}", font_size=23, color=C_YELLOW),
                    MathTex(r"\texttt{return torch.cat([y1, y2], dim=-1)}", font_size=23, color=C_GREEN),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([0.0, 1.35, 0.0])

                code_frame = Rectangle(
                    width=code_lines.width + 0.65,
                    height=code_lines.height + 0.45,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.09),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.5,
                ).move_to(code_lines)

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(code_frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.10) for ln in code_lines[:4]], lag_ratio=0.16),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a1_4b_concat"):
                b_y1 = make_gate_box(r"y_1", r"(B,T,H,D/2)", color=C_BLUE, width=2.25, height=0.76)
                b_y2 = make_gate_box(r"y_2", r"(B,T,H,D/2)", color=C_TEAL, width=2.25, height=0.76)
                cat_arr = Arrow(ORIGIN, RIGHT * 0.95, buff=0.05, color=C_GREEN, stroke_width=2.4)
                b_out = make_gate_box(r"\text{cat}([y_1, y_2])", r"(B,T,H,D)", color=C_GREEN, width=2.75, height=0.76)

                cat_row = VGroup(b_y1, b_y2, cat_arr, b_out).arrange(RIGHT, buff=0.22).move_to([0.0, -0.65, 0.0])

                self.play(
                    FadeIn(code_lines[4], shift=RIGHT * 0.10),
                    FadeIn(b_y1, b_y2, shift=UP * 0.10),
                    GrowArrow(cat_arr),
                    FadeIn(b_out, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a1_4c_impact"):
                speed = _speed_bar(
                    r"\text{Record \#2 Wallclock (8}\times\text{H100)}",
                    r"45.0\text{m (GPT-2 wpe)}",
                    r"31.4\text{m (RoPE, }-30\%\text{)}",
                    45.0,
                    31.4,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=5.0,
                ).move_to([-0.55, -2.30, 0.0])

                self.play(
                    FadeIn(speed, shift=UP * 0.12),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:a2 — RMSNorm, ReLU², QK-Norm & Zero-Init c_proj
# ===========================================================================
class Step11A2(BeatScene):
    step_id = "13:a2"
    step_title = "RMSNorm, ReLU squared, QK-Norm and Zero-Init c_proj"

    NARRATION = [
        # Chapter 1: Parameter-Free RMSNorm
        {
            "id": "a2_1a_sweep",
            "narration": "Record five modernized the entire Transformer block in one sweep, cutting training time from twenty two point three minutes to fifteen point two.",
            "pause": 0.25,
        },
        {
            "id": "a2_1b_rms_eq",
            "narration": "First, parameter free RMS Norm drops mean subtraction and learned affine weights, dividing each vector straight by its root mean square.",
            "pause": 0.25,
        },
        {
            "id": "a2_1c_rms_scale",
            "narration": "A noisy five x activation vector rescales cleanly back to unit root mean square in one fast reciprocal square root operation.",
            "pause": 0.35,
        },
        # Chapter 2: Sharper ReLU Squared Activations
        {
            "id": "a2_2a_axes",
            "narration": "Second, the MLP replaces smooth GELU with ReLU squared, simply zeroing negatives and squaring every positive pre activation.",
            "pause": 0.25,
        },
        {
            "id": "a2_2b_compare",
            "narration": "Negative inputs vanish to exact zero while strong positives shoot upward quadratically, turning three into nine.",
            "pause": 0.25,
        },
        {
            "id": "a2_2c_sparse",
            "narration": "That sharper parabola produces sparse, high contrast MLP features that train noticeably faster per step.",
            "pause": 0.35,
        },
        # Chapter 3: QK-Norm Stops Attention Blowup
        {
            "id": "a2_3a_blowup",
            "narration": "Third, under aggressive learning rates, large queries and keys can push raw attention logits past fifty and collapse softmax into a single spike.",
            "pause": 0.25,
        },
        {
            "id": "a2_3b_qknorm",
            "narration": "Applying QK Norm runs RMS Norm on both q and k right before the dot product, pulling extreme scores right back into a safe band.",
            "pause": 0.25,
        },
        {
            "id": "a2_3c_entropy",
            "narration": "Healthy attention entropy returns immediately, keeping gradients alive and letting you push learning rates much higher without instability.",
            "pause": 0.35,
        },
        # Chapter 4: Zero-Init c_proj Identity Start
        {
            "id": "a2_4a_block",
            "narration": "Fourth, look at each residual block where the attention or MLP branch writes back into the main residual stream through c proj.",
            "pause": 0.25,
        },
        {
            "id": "a2_4b_zero",
            "narration": "Initializing c proj weights to exact zeros makes every branch output zero at step zero, so the entire deep network starts as a clean identity map.",
            "pause": 0.25,
        },
        {
            "id": "a2_4c_summary",
            "narration": "Together, these four surgical lines give Record five its clean stability and cut nearly a third off wallclock time.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Parameter-Free RMSNorm
        # -------------------------------------------------------------------
        with self.chapter(
            "Parameter-Free RMSNorm",
            "Drop mean centering and affine weights: RMSNorm(x) = x * rsqrt(mean(x^2) + eps).",
            slug="ch1_rmsnorm",
        ):
            with self.microbeat("a2_1a_sweep"):
                hdr = MathTex(r"\text{Record \#5: Four Block Upgrades}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"22.3\text{m} \to 15.2\text{m}", color=C_TEAL, run_time=0.22)

                p1 = make_gate_box(r"\text{1. RMSNorm}", r"\text{param-free}", color=C_BLUE, width=2.75, height=0.92)
                p2 = make_gate_box(r"\text{2. ReLU}^2", r"\text{sharp MLP}", color=C_TEAL, width=2.75, height=0.92)
                p3 = make_gate_box(r"\text{3. QK-Norm}", r"\text{stable attn}", color=C_GOLD, width=2.75, height=0.92)
                p4 = make_gate_box(r"\text{4. Zero }\texttt{c\_proj}", r"\text{identity start}", color=C_PURPLE, width=2.75, height=0.92)
                pillars = VGroup(p1, p2, p3, p4).arrange(RIGHT, buff=0.26).move_to([0.0, 2.02, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(p, shift=UP * 0.12) for p in pillars], lag_ratio=0.14),
                    run_time=self.cue_time(0.75, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a2_1b_rms_eq"):
                ln_box = _code_box(
                    r"\text{LayerNorm: } \gamma \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta",
                    color=C_RED,
                    font_size=23,
                ).move_to([-3.35, 0.30, 0.0])
                ln_strike = Line(ln_box.get_left() + RIGHT * 0.10, ln_box.get_right() + LEFT * 0.10, color=C_RED, stroke_width=2.6)

                rms_box = _code_box(
                    r"\text{RMSNorm: } x \cdot \operatorname{rsqrt}\!\left(\operatorname{mean}(x^2) + \varepsilon\right)",
                    color=C_BLUE,
                    font_size=23,
                ).move_to([2.65, 0.30, 0.0])

                self.play(
                    p2.animate.set_opacity(0.35),
                    p3.animate.set_opacity(0.35),
                    p4.animate.set_opacity(0.35),
                    FadeIn(ln_box, shift=UP * 0.08),
                    Create(ln_strike),
                    FadeIn(rms_box, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a2_1c_rms_scale"):
                v_raw = make_numeric_vector(
                    [6.10, -4.40, 5.20, -3.90],
                    color=C_RED,
                    cell_w=0.84,
                    cell_h=0.36,
                    font_size=19,
                    label_tex=r"x \;(\text{RMS}=5.00)",
                    label_dir=DOWN,
                    horizontal=True,
                ).move_to([-3.25, -1.55, 0.0])

                arr_rms = Arrow([-0.90, -1.35, 0.0], [0.45, -1.35, 0.0], buff=0.05, color=C_BLUE, stroke_width=2.6)
                arr_lbl = MathTex(r"\div 5.00", font_size=21, color=C_YELLOW).next_to(arr_rms, UP, buff=0.10)

                v_norm = make_numeric_vector(
                    [1.22, -0.88, 1.04, -0.78],
                    color=C_TEAL,
                    cell_w=0.84,
                    cell_h=0.36,
                    font_size=19,
                    label_tex=r"\hat{x} \;(\text{RMS}=1.00)",
                    label_dir=DOWN,
                    horizontal=True,
                ).move_to([3.05, -1.55, 0.0])

                self.play(
                    FadeIn(v_raw, shift=UP * 0.10),
                    GrowArrow(arr_rms),
                    FadeIn(arr_lbl),
                    FadeIn(v_norm, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            ch1_all = VGroup(pillars, ln_box, ln_strike, rms_box, v_raw, arr_rms, arr_lbl, v_norm)

        # -------------------------------------------------------------------
        # CHAPTER 2: Sharper ReLU Squared Activations
        # -------------------------------------------------------------------
        with self.chapter(
            "Sharper ReLU Squared Activations",
            "ReLU^2(x) = max(0, x)^2 zeros negatives and quadratically sharpens positive MLP spikes.",
            slug="ch2_relu_sq",
        ):
            with self.microbeat("a2_2a_axes"):
                hdr2 = MathTex(r"\text{MLP Activation: } \operatorname{ReLU}^2(x) = \max(0, x)^2", font_size=33, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                axes = Axes(
                    x_range=[-3.0, 3.4, 1.0],
                    y_range=[-1.0, 9.5, 2.0],
                    x_length=6.4,
                    y_length=4.7,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                ).move_to([-2.45, -0.35, 0.0])
                xl = MathTex(r"x", font_size=22, color=C_GREY).next_to(axes.x_axis, RIGHT, buff=0.10)
                yl = MathTex(r"f(x)", font_size=22, color=C_SILVER).next_to(axes.y_axis, UP, buff=0.10)

                def _gelu(t: float) -> float:
                    return 0.5 * t * (1.0 + math.erf(t / math.sqrt(2.0)))

                gelu_curve = axes.plot(_gelu, x_range=[-2.8, 3.1], color=C_SILVER, stroke_width=2.2)
                relu_curve = axes.plot(lambda t: max(0.0, t), x_range=[-2.8, 3.1], color=C_BLUE, stroke_width=2.2)
                r2_curve = axes.plot(lambda t: max(0.0, t) ** 2, x_range=[-2.8, 3.05], color=C_TEAL, stroke_width=3.6)

                leg2 = VGroup(
                    MathTex(r"\text{GELU (silver)}", font_size=21, color=C_SILVER),
                    MathTex(r"\text{ReLU (blue)}", font_size=21, color=C_BLUE),
                    MathTex(r"\text{ReLU}^2\text{ (teal)}", font_size=21, color=C_TEAL),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([-4.35, 1.55, 0.0])

                self.play(
                    FadeOut(ch1_all),
                    Create(axes),
                    FadeIn(xl, yl),
                    Create(gelu_curve),
                    Create(relu_curve),
                    Create(r2_curve),
                    FadeIn(leg2),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a2_2b_compare"):
                pt_neg = Dot(axes.c2p(-2.0, 0.0), color=C_RED, radius=0.08)
                pt_pos = Dot(axes.c2p(3.0, 9.0), color=C_YELLOW, radius=0.09)
                lbl_neg = MathTex(r"(-2,\, 0)", font_size=20, color=C_RED).next_to(pt_neg, UP, buff=0.14)
                lbl_pos = MathTex(r"(3,\, 9)", font_size=21, color=C_YELLOW).next_to(pt_pos, LEFT, buff=0.16)

                code_r2 = _code_box(
                    r"\texttt{F.relu(x).square()}",
                    color=C_TEAL,
                    font_size=24,
                ).move_to([3.65, 1.65, 0.0])

                self.play(
                    FadeIn(pt_neg, pt_pos, scale=1.3),
                    FadeIn(lbl_neg, lbl_pos),
                    FadeIn(code_r2, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.75, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a2_2c_sparse"):
                bar_base_y = -1.95
                xs_b = [1.85 + i * 0.72 for i in range(6)]
                gelu_vals = [0.22, 0.45, 0.18, 1.15, 0.30, 1.65]
                r2_vals = [0.00, 0.20, 0.00, 1.32, 0.00, 2.35]

                baseline_s = Line([1.45, bar_base_y, 0.0], [5.85, bar_base_y, 0.0], color=C_DIM, stroke_width=1.4)
                bars_g = VGroup()
                bars_r2 = VGroup()
                for xb, vg, vr in zip(xs_b, gelu_vals, r2_vals):
                    bg = Rectangle(
                        width=0.44,
                        height=max(0.06, vg * 0.95),
                        fill_color=lerp_hex("#000000", C_SILVER, 0.35),
                        fill_opacity=1.0,
                        stroke_color=C_SILVER,
                        stroke_width=1.2,
                    )
                    bg.move_to([xb, bar_base_y + bg.height / 2.0, 0.0])
                    bars_g.add(bg)

                    col_r = C_TEAL if vr > 0.05 else C_DIM
                    br = Rectangle(
                        width=0.44,
                        height=max(0.05, vr * 0.95),
                        fill_color=lerp_hex("#000000", col_r, 0.50 if vr > 0.05 else 0.15),
                        fill_opacity=1.0,
                        stroke_color=col_r,
                        stroke_width=1.5,
                    )
                    br.move_to([xb, bar_base_y + br.height / 2.0, 0.0])
                    bars_r2.add(br)

                sp_title = MathTex(r"\text{Sparse, sharp MLP spikes}", font_size=21, color=C_TEAL).move_to([3.65, 0.60, 0.0])
                self.play(FadeIn(baseline_s, bars_g, sp_title), run_time=self.cue_time(0.35, lo=0.22, hi=0.70), rate_func=smooth)
                self.play(
                    *[FadeOut(bg) for bg in bars_g],
                    *[FadeIn(br) for br in bars_r2],
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            ch2_all = VGroup(
                axes, xl, yl, gelu_curve, relu_curve, r2_curve, leg2,
                pt_neg, pt_pos, lbl_neg, lbl_pos, code_r2, baseline_s, bars_r2, sp_title,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: QK-Norm Stops Attention Blowup
        # -------------------------------------------------------------------
        with self.chapter(
            "QK-Norm Stops Attention Blowup",
            "Normalizing Q and K before the dot product keeps softmax out of saturation.",
            slug="ch3_qknorm",
        ):
            with self.microbeat("a2_3a_blowup"):
                hdr3 = MathTex(r"\text{QK-Norm: Preventing Attention Logit Blowup}", font_size=33, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                left_title = MathTex(r"\text{Unnormed } Q, K \; (12\times\text{ scale})", font_size=23, color=C_RED).move_to([-3.35, 2.20, 0.0])
                base_l = Line([-5.55, -0.50, 0.0], [-1.15, -0.50, 0.0], color=C_DIM, stroke_width=1.5)
                raw_heights = [0.25, 0.18, 2.25, 0.22, 0.15, 0.20]
                raw_bars = VGroup()
                for idx, h in enumerate(raw_heights):
                    col = C_RED if idx == 2 else C_DIM
                    r = Rectangle(
                        width=0.52,
                        height=h,
                        fill_color=lerp_hex("#000000", col, 0.55 if idx == 2 else 0.25),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.5,
                    )
                    r.move_to([-5.10 + idx * 0.70, -0.50 + h / 2.0, 0.0])
                    raw_bars.add(r)

                spike_lbl = MathTex(r"\max |s| > 50!", font_size=22, color=C_RED).next_to(raw_bars[2], UP, buff=0.12)
                sm_bad = _code_box(r"\text{softmax} \to [0,\, 0,\, 1.00,\, 0,\, 0,\, 0]", color=C_RED, font_size=20).move_to([-3.35, -1.55, 0.0])
                ent_bad = MathTex(r"\text{Entropy} \approx 0.00 \text{ nats (collapsed)}", font_size=20, color=C_RED).next_to(sm_bad, DOWN, buff=0.18)

                self.play(
                    FadeOut(ch2_all),
                    FadeIn(left_title, base_l),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in raw_bars], lag_ratio=0.08),
                    FadeIn(spike_lbl, sm_bad, ent_bad),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a2_3b_qknorm"):
                mid_arr = Arrow([-0.85, 0.65, 0.0], [0.75, 0.65, 0.0], buff=0.05, color=C_GOLD, stroke_width=2.6)
                qk_gate = _code_box(r"\texttt{q, k = rmsnorm(q), rmsnorm(k)}", color=C_GOLD, font_size=21).move_to([3.35, 2.20, 0.0])

                base_r = Line([1.15, -0.50, 0.0], [5.55, -0.50, 0.0], color=C_DIM, stroke_width=1.5)
                ok_heights = [0.78, 0.62, 1.12, 0.85, 0.54, 0.72]
                ok_bars = VGroup()
                for idx, h in enumerate(ok_heights):
                    r = Rectangle(
                        width=0.52,
                        height=h,
                        fill_color=lerp_hex("#000000", C_TEAL, 0.45),
                        fill_opacity=1.0,
                        stroke_color=C_TEAL,
                        stroke_width=1.5,
                    )
                    r.move_to([1.60 + idx * 0.70, -0.50 + h / 2.0, 0.0])
                    ok_bars.add(r)

                ok_lbl = MathTex(r"\max |s| < 3.0", font_size=22, color=C_TEAL).next_to(ok_bars[2], UP, buff=0.16)

                self.play(
                    GrowArrow(mid_arr),
                    FadeIn(qk_gate, base_r),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in ok_bars], lag_ratio=0.08),
                    FadeIn(ok_lbl),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a2_3c_entropy"):
                sm_ok = _code_box(r"\text{softmax} \to [0.16,\, 0.13,\, 0.25,\, 0.18,\, 0.12,\, 0.16]", color=C_TEAL, font_size=19).move_to([3.35, -1.55, 0.0])
                ent_ok = MathTex(r"\text{Healthy entropy \& gradients}", font_size=20, color=C_GREEN).next_to(sm_ok, DOWN, buff=0.18)

                self.play(
                    FadeIn(sm_ok, shift=UP * 0.10),
                    FadeIn(ent_ok, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            ch3_all = VGroup(
                left_title, base_l, raw_bars, spike_lbl, sm_bad, ent_bad,
                mid_arr, qk_gate, base_r, ok_bars, ok_lbl, sm_ok, ent_ok,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Zero-Init c_proj Identity Start
        # -------------------------------------------------------------------
        with self.chapter(
            "Zero-Init c_proj Identity Start",
            "Setting c_proj.weight = 0 makes every residual block start as the exact identity map.",
            slug="ch4_zero_cproj",
        ):
            with self.microbeat("a2_4a_block"):
                hdr4 = MathTex(r"\text{Zero-Init } \texttt{c\_proj}: \; y = x + 0 = x", font_size=33, color=C_PURPLE)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                x_in = MathTex(r"x", font_size=30, color=C_BLUE).move_to([-5.35, 1.45, 0.0])
                main_line1 = Arrow([-4.95, 1.45, 0.0], [2.45, 1.45, 0.0], buff=0.05, color=C_BLUE, stroke_width=3.2)
                plus_circ = Circle(radius=0.30, color=C_WHITE, stroke_width=2.0).move_to([2.85, 1.45, 0.0])
                plus_sym = MathTex(r"+", font_size=28, color=C_WHITE).move_to(plus_circ)
                out_arr = Arrow([3.20, 1.45, 0.0], [4.65, 1.45, 0.0], buff=0.05, color=C_TEAL, stroke_width=3.2)
                y_out = MathTex(r"y", font_size=30, color=C_TEAL).next_to(out_arr, RIGHT, buff=0.14)

                split_dot = Dot([-3.65, 1.45, 0.0], color=C_BLUE, radius=0.07)
                down_seg = Line([-3.65, 1.45, 0.0], [-3.65, -0.15, 0.0], color=C_SILVER, stroke_width=2.0)
                to_sub = Arrow([-3.65, -0.15, 0.0], [-2.55, -0.15, 0.0], buff=0.04, color=C_SILVER, stroke_width=2.0)
                sub_box = make_gate_box(r"\text{Attn / MLP}", r"\text{RMSNorm + ReLU}^2", color=C_TEAL, width=2.45, height=0.88).move_to([-1.25, -0.15, 0.0])
                to_proj = Arrow([0.00, -0.15, 0.0], [0.75, -0.15, 0.0], buff=0.04, color=C_SILVER, stroke_width=2.0)
                proj_box = make_gate_box(r"\texttt{c\_proj}", r"W = 0", color=C_PURPLE, width=1.95, height=0.88).move_to([1.78, -0.15, 0.0])
                up_arr = Arrow([2.85, -0.15, 0.0], [2.85, 1.12, 0.0], buff=0.04, color=C_PURPLE, stroke_width=2.2)
                hor_join = Line([2.76, -0.15, 0.0], [2.85, -0.15, 0.0], color=C_PURPLE, stroke_width=2.2)

                block_diag = VGroup(
                    x_in, main_line1, plus_circ, plus_sym, out_arr, y_out,
                    split_dot, down_seg, to_sub, sub_box, to_proj, proj_box, hor_join, up_arr,
                )

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(block_diag, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a2_4b_zero"):
                zero_tag = _yellow_pill(r"\texttt{nn.init.zeros\_(c\_proj.weight)}", font_size=20)
                zero_tag.next_to(proj_box, DOWN, buff=0.24)
                zero_flow = MathTex(r"0", font_size=26, color=C_YELLOW).next_to(up_arr, RIGHT, buff=0.14)
                id_eq = MathTex(r"y = x + 0 = x \text{ at step } 0", font_size=24, color=C_GREEN).move_to([-3.25, -1.65, 0.0])

                pulse = Line([-4.95, 1.45, 0.0], [4.65, 1.45, 0.0], color=C_YELLOW, stroke_width=5.0)
                self.play(
                    FadeIn(zero_tag, zero_flow, id_eq),
                    ShowPassingFlash(pulse, time_width=0.35),
                    run_time=self.cue_time(0.80, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a2_4c_summary"):
                speed5 = _speed_bar(
                    r"\text{Record \#5 Wallclock}",
                    r"22.3\text{m (pre-modern)}",
                    r"15.2\text{m (ModernArch, }-32\%\text{)}",
                    22.3,
                    15.2,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=4.6,
                ).move_to([0.25, -2.55, 0.0])

                self.play(
                    FadeOut(id_eq),
                    FadeIn(speed5, shift=UP * 0.12),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:a3 — Logit Softcapping (15 * tanh(logits / 15))
# ===========================================================================
class Step11A3(BeatScene):
    step_id = "13:a3"
    step_title = "Logit Softcapping (15 * tanh(logits / 15))"

    NARRATION = [
        # Chapter 1: The Runaway Logit Problem
        {
            "id": "a3_1a_unbounded",
            "narration": "At the top of the network, the language model head projects hidden states into raw unbounded vocabulary logits.",
            "pause": 0.25,
        },
        {
            "id": "a3_1b_outlier",
            "narration": "Under high speedrun learning rates, one wrong token logit can suddenly shoot up to sixty while the true target sits near zero.",
            "pause": 0.25,
        },
        {
            "id": "a3_1c_shock",
            "narration": "That single outlier creates a sixty nat cross entropy loss and slams a full unit gradient straight back into the output weights.",
            "pause": 0.35,
        },
        # Chapter 2: Geometry of 15 * tanh(z / 15)
        {
            "id": "a3_2a_axes",
            "narration": "Logit softcapping wraps raw logits in fifteen times hyperbolic tangent of z divided by fifteen, placing smooth ceilings at plus and minus fifteen.",
            "pause": 0.25,
        },
        {
            "id": "a3_2b_identity",
            "narration": "Near the origin where normal logits live, the curve hugs the dashed identity line with slope virtually equal to one.",
            "pause": 0.25,
        },
        {
            "id": "a3_2c_asymptote",
            "narration": "Watch a runaway logit slide out to sixty: instead of exploding, the capped output bends gently and saturates just below fifteen.",
            "pause": 0.35,
        },
        # Chapter 3: Smooth Gradient Damping (sech^2)
        {
            "id": "a3_3a_deriv",
            "narration": "By the chain rule, softcapping multiplies every backward gradient by the hyperbolic secant squared of z over fifteen.",
            "pause": 0.25,
        },
        {
            "id": "a3_3b_damp",
            "narration": "Normal logits near zero pass ninety nine percent of their gradient untouched, while an extreme spike at sixty gets muted below one percent.",
            "pause": 0.25,
        },
        {
            "id": "a3_3c_ablation",
            "narration": "On that sixty logit outlier, peak cross entropy drops four fold and peak gradient shock plunges from one down to zero point zero zero one.",
            "pause": 0.35,
        },
        # Chapter 4: Tightening Cap 30 to 15
        {
            "id": "a3_4a_tighten",
            "narration": "Record nine first added Gemma two softcapping at thirty, and Record eighteen tightened the ceiling to fifteen to curb late logit drift.",
            "pause": 0.25,
        },
        {
            "id": "a3_4b_code",
            "narration": "The entire safeguard is one clean PyTorch line: cap times torch dot tanh of logits divided by cap.",
            "pause": 0.25,
        },
        {
            "id": "a3_4c_summary",
            "narration": "Tightening the cap from thirty to fifteen trimmed one hundred training steps and delivered a seven percent wallclock win.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The Runaway Logit Problem
        # -------------------------------------------------------------------
        with self.chapter(
            "The Runaway Logit Problem",
            "Unbounded wrong-token logits cause massive cross-entropy loss and gradient shocks.",
            slug="ch1_runaway_logits",
        ):
            with self.microbeat("a3_1a_unbounded"):
                hdr = MathTex(r"\text{Logit Softcapping: } 15 \tanh(z / 15)", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"z \in \mathbb{R}^{B \times T \times V}", color=C_GREY, run_time=0.22)

                base_y = -1.65
                base = Line([-5.45, base_y, 0.0], [0.85, base_y, 0.0], color=C_DIM, stroke_width=1.6)
                tok_labels = [r"\text{the}", r"\text{cat}", r"\text{sat}", r"\text{on}", r"\text{a}", r"\text{mat}"]
                init_vals = [1.6, 2.4, 1.2, 0.9, 1.8, 1.1]
                bars = VGroup()
                lbls = VGroup()
                for idx, (tk, val) in enumerate(zip(tok_labels, init_vals)):
                    col = C_GREEN if idx == 1 else C_BLUE
                    h = val * 0.42
                    b = Rectangle(
                        width=0.68,
                        height=h,
                        fill_color=lerp_hex("#000000", col, 0.40),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.5,
                    )
                    b.move_to([-4.80 + idx * 1.02, base_y + h / 2.0, 0.0])
                    bars.add(b)
                    t = MathTex(tk, font_size=20, color=C_GREEN if idx == 1 else C_SILVER).next_to(b, DOWN, buff=0.16)
                    lbls.add(t)

                tgt_note = MathTex(r"\text{target token}", font_size=18, color=C_GREEN).next_to(lbls[1], DOWN, buff=0.10)
                self.play(
                    FadeIn(base),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.10),
                    FadeIn(lbls, tgt_note),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a3_1b_outlier"):
                spike_bar = Rectangle(
                    width=0.68,
                    height=4.05,
                    fill_color=lerp_hex("#000000", C_RED, 0.55),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=2.0,
                )
                spike_bar.move_to([bars[0].get_center()[0], base_y + spike_bar.height / 2.0, 0.0])
                spike_val = MathTex(r"z = +60.0!", font_size=24, color=C_RED).next_to(spike_bar, UP, buff=0.12)

                self.play(
                    FadeOut(bars[0]),
                    GrowFromEdge(spike_bar, DOWN),
                    FadeIn(spike_val, shift=UP * 0.10),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("a3_1c_shock"):
                shock_card = _code_box(
                    r"\mathcal{L}_{\text{CE}} = 60.0\text{ nats} \quad\big|\quad \left|\frac{\partial \mathcal{L}}{\partial z_0}\right| = 1.000",
                    color=C_RED,
                    font_size=22,
                    pad_x=0.36,
                    pad_y=0.28,
                ).move_to([3.55, 0.45, 0.0])

                warn_sub = MathTex(r"\text{Wrong peak slams } \texttt{lm\_head}!", font_size=20, color=C_GOLD).next_to(shock_card, DOWN, buff=0.24)
                self.play(
                    FadeIn(shock_card, shift=LEFT * 0.12),
                    FadeIn(warn_sub),
                    run_time=self.cue_time(0.75, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            ch1_all = VGroup(base, bars[1:], spike_bar, lbls, tgt_note, spike_val, shock_card, warn_sub)

        # -------------------------------------------------------------------
        # CHAPTER 2: Geometry of 15 * tanh(z / 15)
        # -------------------------------------------------------------------
        with self.chapter(
            "Geometry of 15 * tanh(z / 15)",
            "Near-identity for small logits and smooth saturation inside (-15, +15).",
            slug="ch2_tanh_curve",
        ):
            with self.microbeat("a3_2a_axes"):
                hdr2 = MathTex(r"\text{Smooth Saturation Inside } (-15, +15)", font_size=33, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                axes = Axes(
                    x_range=[-60, 65, 15],
                    y_range=[-22, 24, 15],
                    x_length=9.6,
                    y_length=4.7,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                ).move_to([-0.25, -0.35, 0.0])
                xl = MathTex(r"z", font_size=23, color=C_GREY).next_to(axes.x_axis, RIGHT, buff=0.10)
                yl = MathTex(r"\tilde{z}", font_size=23, color=C_TEAL).next_to(axes.y_axis, UP, buff=0.10)

                top_cap = DashedLine(axes.c2p(-60, 15), axes.c2p(62, 15), color=C_YELLOW, stroke_width=1.7)
                bot_cap = DashedLine(axes.c2p(-60, -15), axes.c2p(62, -15), color=C_YELLOW, stroke_width=1.7)
                lbl_p15 = MathTex(r"+15", font_size=20, color=C_YELLOW).next_to(top_cap, LEFT, buff=0.12)
                lbl_m15 = MathTex(r"-15", font_size=20, color=C_YELLOW).next_to(bot_cap, LEFT, buff=0.12)

                id_line = DashedLine(axes.c2p(-21, -21), axes.c2p(21, 21), color=C_SILVER, stroke_width=1.5)
                curve15 = axes.plot(lambda t: 15.0 * math.tanh(t / 15.0), x_range=[-60, 62], color=C_TEAL, stroke_width=3.6)

                self.play(
                    FadeOut(ch1_all),
                    Create(axes),
                    FadeIn(xl, yl),
                    Create(top_cap),
                    Create(bot_cap),
                    FadeIn(lbl_p15, lbl_m15),
                    Create(id_line),
                    Create(curve15),
                    run_time=self.cue_time(0.80, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("a3_2b_identity"):
                lin_zone = Rectangle(
                    width=axes.c2p(6, 0)[0] - axes.c2p(-6, 0)[0],
                    height=axes.c2p(0, 6)[1] - axes.c2p(0, -6)[1],
                    fill_color=C_BLUE,
                    fill_opacity=0.16,
                    stroke_color=C_BLUE,
                    stroke_width=1.4,
                ).move_to(axes.c2p(0, 0))
                lin_lbl = MathTex(r"\text{Small } |z|:\; \tilde{z} \approx z", font_size=22, color=C_BLUE).move_to(axes.c2p(-28, 8))

                self.play(
                    FadeIn(lin_zone),
                    FadeIn(lin_lbl, shift=RIGHT * 0.10),
                    run_time=self.cue_time(0.75, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("a3_2c_asymptote"):
                z_trk = ValueTracker(0.0)
                dot_live = always_redraw(
                    lambda: Dot(axes.c2p(z_trk.get_value(), 15.0 * math.tanh(z_trk.get_value() / 15.0)), color=C_YELLOW, radius=0.09)
                )
                readout = always_redraw(
                    lambda: _yellow_pill(
                        rf"z = {z_trk.get_value():.1f} \;\to\; \tilde{{z}} = {15.0 * math.tanh(z_trk.get_value() / 15.0):.2f}",
                        font_size=20,
                    ).move_to([3.35, -2.35, 0.0])
                )
                self.add(dot_live, readout)

                self.play(
                    z_trk.animate.set_value(60.0),
                    run_time=self.cue_time(0.82, lo=0.50, hi=2.20),
                    rate_func=smooth,
                )

            ch2_all = VGroup(
                axes, xl, yl, top_cap, bot_cap, lbl_p15, lbl_m15,
                id_line, curve15, lin_zone, lin_lbl, dot_live, readout,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: Smooth Gradient Damping (sech^2)
        # -------------------------------------------------------------------
        with self.chapter(
            "Smooth Gradient Damping",
            "Chain rule scales gradients by sech^2(z/15): 1.0 near zero, vanishing for huge outliers.",
            slug="ch3_grad_damping",
        ):
            with self.microbeat("a3_3a_deriv"):
                hdr3 = MathTex(r"\text{Gradient Factor: } \frac{d\tilde{z}}{dz} = \operatorname{sech}^2\!\left(\frac{z}{15}\right)", font_size=32, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                d_axes = Axes(
                    x_range=[-60, 65, 15],
                    y_range=[0.0, 1.25, 0.5],
                    x_length=6.6,
                    y_length=3.6,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                ).move_to([-2.75, -0.35, 0.0])
                d_xl = MathTex(r"z", font_size=22, color=C_GREY).next_to(d_axes.x_axis, RIGHT, buff=0.10)
                d_yl = MathTex(r"\operatorname{sech}^2(z/15)", font_size=21, color=C_GOLD).next_to(d_axes.y_axis, UP, buff=0.10)

                sech_curve = d_axes.plot(
                    lambda t: (1.0 / math.cosh(t / 15.0)) ** 2,
                    x_range=[-60, 62],
                    color=C_GOLD,
                    stroke_width=3.5,
                )

                self.play(
                    FadeOut(ch2_all),
                    Create(d_axes),
                    FadeIn(d_xl, d_yl),
                    Create(sech_curve),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a3_3b_damp"):
                dot_ok = Dot(d_axes.c2p(0.5, (1.0 / math.cosh(0.5 / 15.0)) ** 2), color=C_TEAL, radius=0.09)
                lbl_ok = MathTex(r"z=0.5:\; 0.999", font_size=19, color=C_TEAL).next_to(dot_ok, UP + RIGHT, buff=0.10)

                dot_hi = Dot(d_axes.c2p(60.0, (1.0 / math.cosh(4.0)) ** 2), color=C_RED, radius=0.09)
                lbl_hi = MathTex(r"z=60:\; 0.0013", font_size=19, color=C_RED).next_to(dot_hi, UP + LEFT, buff=0.12)

                self.play(
                    FadeIn(dot_ok, dot_hi, scale=1.4),
                    FadeIn(lbl_ok, lbl_hi),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a3_3c_ablation"):
                cmp1 = _speed_bar(
                    r"\text{Wrong-Class Loss (nats)}",
                    r"60.0\text{ (uncapped)}",
                    r"15.0\text{ (cap 15)}",
                    60.0,
                    15.0,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=2.8,
                ).move_to([3.55, 1.05, 0.0])

                cmp2 = _speed_bar(
                    r"\text{Peak } |\partial \mathcal{L} / \partial z|",
                    r"1.000\text{ (uncapped)}",
                    r"0.0013\text{ (cap 15)}",
                    1.0,
                    0.06,
                    old_color=C_RED,
                    new_color=C_GREEN,
                    max_w=2.8,
                ).move_to([3.55, -1.35, 0.0])

                self.play(
                    FadeIn(cmp1, shift=LEFT * 0.12),
                    FadeIn(cmp2, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            ch3_all = VGroup(d_axes, d_xl, d_yl, sech_curve, dot_ok, lbl_ok, dot_hi, lbl_hi, cmp1, cmp2)

        # -------------------------------------------------------------------
        # CHAPTER 4: Tightening Cap 30 to 15
        # -------------------------------------------------------------------
        with self.chapter(
            "Tightening Cap 30 to 15",
            "Lowering the ceiling from 30 to 15 cuts 100 steps and speeds up training by 7%.",
            slug="ch4_cap30_to_15",
        ):
            with self.microbeat("a3_4a_tighten"):
                hdr4 = MathTex(r"\text{Records \#9 \& \#18: Tightening Cap } 30 \to 15", font_size=33, color=C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                ax4 = Axes(
                    x_range=[-50, 55, 15],
                    y_range=[-34, 36, 15],
                    x_length=6.4,
                    y_length=4.4,
                    axis_config={"color": C_GREY, "stroke_width": 1.5, "include_tip": False},
                ).move_to([-2.75, -0.35, 0.0])
                c30 = ax4.plot(lambda t: 30.0 * math.tanh(t / 30.0), x_range=[-50, 52], color=C_GOLD, stroke_width=2.6)
                c15 = ax4.plot(lambda t: 15.0 * math.tanh(t / 15.0), x_range=[-50, 52], color=C_TEAL, stroke_width=3.6)

                l30 = MathTex(r"30\tanh(z/30)\;\text{(Rec \#9)}", font_size=19, color=C_GOLD).move_to(ax4.c2p(24, 30))
                l15 = MathTex(r"15\tanh(z/15)\;\text{(Rec \#18)}", font_size=19, color=C_TEAL).move_to(ax4.c2p(24, 9))

                self.play(
                    FadeOut(ch3_all),
                    Create(ax4),
                    Create(c30),
                    Create(c15),
                    FadeIn(l30, l15),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a3_4b_code"):
                code_cap = _code_box(
                    r"\texttt{return cap * torch.tanh(logits / cap)}",
                    color=C_TEAL,
                    font_size=21,
                    pad_x=0.34,
                    pad_y=0.26,
                ).move_to([3.45, 1.35, 0.0])

                self.set_shape_badge(r"\tilde{z} \in (-15, +15)", color=C_TEAL, run_time=0.22)
                self.play(
                    FadeIn(code_cap, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.70, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("a3_4c_summary"):
                sp18 = _speed_bar(
                    r"\text{Record \#18 Step Count}",
                    r"1490\text{ steps (cap 30)}",
                    r"1390\text{ steps (cap 15, }-7\%\text{)}",
                    1490.0,
                    1390.0,
                    old_color=C_GOLD,
                    new_color=C_TEAL,
                    max_w=2.9,
                ).move_to([3.30, -0.95, 0.0])

                rec9_note = MathTex(r"\text{Record \#9: } 10.8\text{m} \to 8.2\text{m}", font_size=21, color=C_GREEN).move_to([3.45, -2.55, 0.0])

                self.play(
                    FadeIn(sp18, shift=UP * 0.10),
                    FadeIn(rec9_note),
                    run_time=self.cue_time(0.74, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:a4 — Muon Optimizer (Newton-Schulz5 Orthogonalization)
# ===========================================================================
class Step11A4(BeatScene):
    step_id = "13:a4"
    step_title = "Muon Optimizer (Newton-Schulz5 Orthogonalization)"

    NARRATION = [
        # Chapter 1: Ill-Conditioned Gradient Matrices
        {
            "id": "a4_1a_svd",
            "narration": "Records three and four introduced Muon, an optimizer built specifically for 2D hidden weight matrices by thinking in terms of singular values.",
            "pause": 0.25,
        },
        {
            "id": "a4_1b_skew",
            "narration": "A raw momentum matrix is heavily ill conditioned: one dominant singular value towers above tiny directions that barely move at all.",
            "pause": 0.25,
        },
        {
            "id": "a4_1c_polar",
            "narration": "Muon replaces the matrix with its polar factor U times V transpose, snapping every singular value to one so all orthogonal directions advance equally.",
            "pause": 0.35,
        },
        # Chapter 2: The Quintic Newton-Schulz Polynomial
        {
            "id": "a4_2a_why_poly",
            "narration": "Running an exact SVD on GPUs every step is too slow, so Muon approximates U V transpose with an odd quintic matrix polynomial.",
            "pause": 0.25,
        },
        {
            "id": "a4_2b_poly_plot",
            "narration": "Applying a X plus b A X plus c A squared X acts directly on every singular value using coefficients three point four four, minus four point seven eight, and two point zero three.",
            "pause": 0.25,
        },
        {
            "id": "a4_2c_iter",
            "narration": "Because the slope near zero is a steep three point four four, just five iterations lift tiny singular values straight into the target band between zero point five five and one point three five.",
            "pause": 0.35,
        },
        # Chapter 3: Exact 5-Step Matrix Loop in bfloat16
        {
            "id": "a4_3a_norm",
            "narration": "In code, we first cast the gradient to b float sixteen and divide by its Frobenius norm so every singular value starts safely at or below one.",
            "pause": 0.25,
        },
        {
            "id": "a4_3b_transpose",
            "narration": "If the matrix is tall, we transpose it first so the Gram matrix X times X transpose stays compact and four times cheaper to compute.",
            "pause": 0.25,
        },
        {
            "id": "a4_3c_loop",
            "narration": "Five pure Tensor Core matmul iterations later, we transpose back and achieve over zero point nine six cosine alignment with the exact polar factor.",
            "pause": 0.35,
        },
        # Chapter 4: Muon vs AdamW Speedup
        {
            "id": "a4_4a_curves",
            "narration": "On an ill conditioned multi class benchmark, Muon plunges down the loss curve much faster than AdamW over twenty five steps.",
            "pause": 0.25,
        },
        {
            "id": "a4_4b_equalize",
            "narration": "Equalizing singular values in b float sixteen gives Muon roughly one point five times better sample efficiency on 2D hidden weights.",
            "pause": 0.25,
        },
        {
            "id": "a4_4c_record",
            "narration": "In Records three and four, Muon slashed NanoGPT speedrun time from thirty one point four minutes down to twenty two point three.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Ill-Conditioned Gradient Matrices
        # -------------------------------------------------------------------
        with self.chapter(
            "Ill-Conditioned Gradient Matrices",
            "Raw gradients are dominated by a few singular values; polar factor U V^T equalizes all of them.",
            slug="ch1_polar_factor",
        ):
            with self.microbeat("a4_1a_svd"):
                hdr = MathTex(r"\text{Muon: Steepest Descent in Spectral Norm}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"G = U \Sigma V^{\top} \in \mathbb{R}^{m \times n}", color=C_GREY, run_time=0.22)

                svd_eq = _code_box(
                    r"G = U \, \Sigma \, V^{\top}",
                    color=C_BLUE,
                    font_size=30,
                ).move_to([0.0, 2.15, 0.0])

                self.play(
                    FadeIn(svd_eq, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.70, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("a4_1b_skew"):
                base_y = -1.75
                base_l = Line([-5.65, base_y, 0.0], [-0.95, base_y, 0.0], color=C_DIM, stroke_width=1.5)
                sig_raw = [1.00, 0.42, 0.22, 0.14, 0.09, 0.06]
                bars_raw = VGroup()
                for idx, val in enumerate(sig_raw):
                    col = C_RED if idx == 0 else C_BLUE_D
                    h = val * 2.45
                    r = Rectangle(
                        width=0.54,
                        height=h,
                        fill_color=lerp_hex("#000000", col, 0.52 if idx == 0 else 0.40),
                        fill_opacity=1.0,
                        stroke_color=C_RED if idx == 0 else C_BLUE,
                        stroke_width=1.5,
                    )
                    r.move_to([-5.15 + idx * 0.72, base_y + h / 2.0, 0.0])
                    bars_raw.add(r)

                lbl_raw = MathTex(r"\text{Raw } \Sigma \text{ (ill-conditioned)}", font_size=21, color=C_RED).move_to([-3.30, -2.25, 0.0])
                top_s = MathTex(r"\sigma_1 = 1.0", font_size=19, color=C_RED).next_to(bars_raw[0], UP, buff=0.10)
                tiny_s = MathTex(r"\sigma_6 = 0.06", font_size=19, color=C_BLUE).next_to(bars_raw[5], UP, buff=0.16)

                self.play(
                    FadeIn(base_l, lbl_raw),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars_raw], lag_ratio=0.08),
                    FadeIn(top_s, tiny_s),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("a4_1c_polar"):
                arr_pol = Arrow([-0.65, -0.55, 0.0], [0.70, -0.55, 0.0], buff=0.05, color=C_TEAL, stroke_width=2.6)
                arr_plbl = MathTex(r"\Sigma \to I", font_size=22, color=C_YELLOW).next_to(arr_pol, UP, buff=0.10)

                base_r = Line([1.00, base_y, 0.0], [5.70, base_y, 0.0], color=C_DIM, stroke_width=1.5)
                bars_pol = VGroup()
                for idx in range(6):
                    h = 2.45
                    r = Rectangle(
                        width=0.54,
                        height=h,
                        fill_color=lerp_hex("#000000", C_TEAL, 0.45),
                        fill_opacity=1.0,
                        stroke_color=C_TEAL,
                        stroke_width=1.5,
                    )
                    r.move_to([1.50 + idx * 0.72, base_y + h / 2.0, 0.0])
                    bars_pol.add(r)

                lbl_pol = MathTex(r"\text{Polar } O^* = U V^{\top} \; (\sigma_i = 1)", font_size=21, color=C_TEAL).move_to([3.35, -2.25, 0.0])

                self.play(
                    GrowArrow(arr_pol),
                    FadeIn(arr_plbl, base_r, lbl_pol),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars_pol], lag_ratio=0.08),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            ch1_all = VGroup(svd_eq, base_l, bars_raw, lbl_raw, top_s, tiny_s, arr_pol, arr_plbl, base_r, bars_pol, lbl_pol)

        # -------------------------------------------------------------------
        # CHAPTER 2: The Quintic Newton-Schulz Polynomial
        # -------------------------------------------------------------------
        with self.chapter(
            "The Quintic Newton-Schulz Polynomial",
            "Five iterations of p(s) = 3.4445s - 4.7750s^3 + 2.0315s^5 push singular values into [0.55, 1.35].",
            slug="ch2_ns5_poly",
        ):
            with self.microbeat("a4_2a_why_poly"):
                hdr2 = MathTex(r"\text{Quintic Newton-Schulz Polynomial } p(X)", font_size=33, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                poly_box = _code_box(
                    r"p(X) = a X + b (X X^{\top}) X + c (X X^{\top})^2 X = U \, p(\Sigma) \, V^{\top}",
                    color=C_TEAL,
                    font_size=23,
                    pad_x=0.36,
                    pad_y=0.26,
                ).move_to([0.0, 2.25, 0.0])

                self.play(
                    FadeOut(ch1_all),
                    FadeIn(poly_box, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.72, lo=0.35, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("a4_2b_poly_plot"):
                a_c, b_c, c_c = 3.4445, -4.7750, 2.0315

                def _ns_poly(s: float) -> float:
                    return a_c * s + b_c * (s ** 3) + c_c * (s ** 5)

                axes = Axes(
                    x_range=[0.0, 1.15, 0.25],
                    y_range=[0.0, 1.55, 0.5],
                    x_length=6.4,
                    y_length=4.1,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                ).move_to([-2.45, -0.75, 0.0])
                xl = MathTex(r"\sigma", font_size=23, color=C_GREY).next_to(axes.x_axis, RIGHT, buff=0.10)
                yl = MathTex(r"p(\sigma)", font_size=22, color=C_TEAL).next_to(axes.y_axis, UP, buff=0.10)

                # Target band [0.55, 1.35]
                band_y0 = axes.c2p(0.0, 0.55)[1]
                band_y1 = axes.c2p(0.0, 1.35)[1]
                band_x0 = axes.c2p(0.0, 0.0)[0]
                band_x1 = axes.c2p(1.12, 0.0)[0]
                band = Rectangle(
                    width=band_x1 - band_x0,
                    height=band_y1 - band_y0,
                    fill_color=C_GREEN,
                    fill_opacity=0.14,
                    stroke_width=0,
                ).move_to([(band_x0 + band_x1) / 2.0, (band_y0 + band_y1) / 2.0, 0.0])
                one_line = DashedLine(axes.c2p(0.0, 1.0), axes.c2p(1.12, 1.0), color=C_GOLD, stroke_width=1.4)
                diag = DashedLine(axes.c2p(0.0, 0.0), axes.c2p(1.12, 1.12), color=C_DIM, stroke_width=1.4)
                p_curve = axes.plot(_ns_poly, x_range=[0.0, 1.08], color=C_TEAL, stroke_width=3.6)

                coeff_card = _code_box(
                    r"(a, b, c) = (3.4445,\; -4.7750,\; 2.0315)",
                    color=C_GOLD,
                    font_size=20,
                ).move_to([3.65, 0.85, 0.0])
                band_lbl = MathTex(r"\text{Target band } [0.55,\, 1.35]", font_size=20, color=C_GREEN).next_to(coeff_card, DOWN, buff=0.22)

                self.play(
                    Create(axes),
                    FadeIn(xl, yl, band),
                    Create(one_line),
                    Create(diag),
                    Create(p_curve),
                    FadeIn(coeff_card, band_lbl, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.80, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("a4_2c_iter"):
                # Animate 4 sample singular values over 5 Newton-Schulz steps on the right
                s_init = [0.06, 0.22, 0.55, 0.95]
                s_hist = [list(s_init)]
                cur = list(s_init)
                for _ in range(5):
                    cur = [_ns_poly(v) for v in cur]
                    s_hist.append(cur)

                step_trk = ValueTracker(0.0)
                bar_base_y = -2.45
                dot_colors = [C_RED, C_GOLD, C_BLUE, C_TEAL]

                def _interp_s(idx: int) -> float:
                    t = step_trk.get_value()
                    k = min(4, int(math.floor(t)))
                    frac = t - k
                    return s_hist[k][idx] * (1.0 - frac) + s_hist[k + 1][idx] * frac

                live_bars = always_redraw(
                    lambda: VGroup(*[
                        Rectangle(
                            width=0.62,
                            height=max(0.08, _interp_s(i) * 1.55),
                            fill_color=lerp_hex("#000000", dot_colors[i], 0.48),
                            fill_opacity=1.0,
                            stroke_color=dot_colors[i],
                            stroke_width=1.5,
                        ).move_to([2.25 + i * 0.92, bar_base_y + max(0.08, _interp_s(i) * 1.55) / 2.0, 0.0])
                        for i in range(4)
                    ])
                )
                bar_floor = Line([1.70, bar_base_y, 0.0], [5.55, bar_base_y, 0.0], color=C_DIM, stroke_width=1.5)
                band_lo = DashedLine([1.70, bar_base_y + 0.55 * 1.55, 0.0], [5.55, bar_base_y + 0.55 * 1.55, 0.0], color=C_GREEN, stroke_width=1.3)
                band_hi = DashedLine([1.70, bar_base_y + 1.35 * 1.55, 0.0], [5.55, bar_base_y + 1.35 * 1.55, 0.0], color=C_GREEN, stroke_width=1.3)
                step_tag = always_redraw(
                    lambda: _yellow_pill(rf"\text{{NS Step }} {int(round(step_trk.get_value()))} / 5", font_size=19).move_to([3.65, -0.20, 0.0])
                )

                self.add(bar_floor, band_lo, band_hi, live_bars, step_tag)
                self.play(
                    step_trk.animate.set_value(5.0),
                    run_time=self.cue_time(0.84, lo=0.55, hi=2.40),
                    rate_func=smooth,
                )

            ch2_all = VGroup(
                poly_box, axes, xl, yl, band, one_line, diag, p_curve,
                coeff_card, band_lbl, bar_floor, band_lo, band_hi, live_bars, step_tag,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: Exact 5-Step Matrix Loop in bfloat16
        # -------------------------------------------------------------------
        with self.chapter(
            "Exact 5-Step Matrix Loop in bfloat16",
            "Normalize in bf16, transpose tall matrices so A = X @ X.T stays small, and run 5 steps.",
            slug="ch3_bf16_loop",
        ):
            with self.microbeat("a4_3a_norm"):
                hdr3 = MathTex(r"\texttt{zeropower\_via\_newtonschulz5(G, steps=5)}", font_size=31, color=C_BLUE)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                prep_box = _code_box(
                    r"\texttt{X = G.bfloat16(); \; X = X / (X.norm() + 1e-7)}",
                    color=C_BLUE,
                    font_size=22,
                    pad_x=0.38,
                    pad_y=0.24,
                ).move_to([0.0, 2.25, 0.0])
                prep_note = MathTex(r"\text{Guarantees } \sigma_{\max}(X) \le \|X\|_F \le 1.0", font_size=20, color=C_SILVER).next_to(prep_box, DOWN, buff=0.18)

                self.play(
                    FadeOut(ch2_all),
                    FadeIn(prep_box, shift=DOWN * 0.10),
                    FadeIn(prep_note),
                    run_time=self.cue_time(0.75, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("a4_3b_transpose"):
                tall_rect = Rectangle(
                    width=1.05,
                    height=2.00,
                    fill_color=lerp_hex("#000000", C_RED, 0.25),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.6,
                ).move_to([-4.65, -0.35, 0.0])
                tall_lbl = MathTex(r"32 \times 16", font_size=20, color=C_WHITE).move_to(tall_rect)

                tr_arr = Arrow([-3.95, -0.35, 0.0], [-2.85, -0.35, 0.0], buff=0.05, color=C_YELLOW, stroke_width=2.4)
                tr_lbl = MathTex(r"X^{\top}", font_size=22, color=C_YELLOW).next_to(tr_arr, UP, buff=0.08)

                wide_rect = Rectangle(
                    width=2.00,
                    height=1.05,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.28),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.6,
                ).move_to([-1.65, -0.35, 0.0])
                wide_lbl = MathTex(r"16 \times 32", font_size=20, color=C_WHITE).move_to(wide_rect)

                gram_note = MathTex(
                    r"A = X X^{\top} \text{ is } 16 \times 16 \;\text{(4}\times\text{ cheaper!)}",
                    font_size=20,
                    color=C_TEAL,
                ).move_to([-3.15, -1.85, 0.0])

                self.play(
                    FadeIn(tall_rect, tall_lbl),
                    GrowArrow(tr_arr),
                    FadeIn(tr_lbl, wide_rect, wide_lbl, gram_note),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("a4_3c_loop"):
                loop_lines = VGroup(
                    MathTex(r"\texttt{for \_ in range(5):}", font_size=21, color=C_GOLD),
                    MathTex(r"\texttt{    A = X @ X.T}", font_size=21, color=C_BLUE),
                    MathTex(r"\texttt{    B = b * A + c * (A @ A)}", font_size=21, color=C_TEAL),
                    MathTex(r"\texttt{    X = a * X + B @ X}", font_size=21, color=C_YELLOW),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([3.35, -0.15, 0.0])
                loop_frame = Rectangle(
                    width=loop_lines.width + 0.55,
                    height=loop_lines.height + 0.42,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.6,
                ).move_to(loop_lines)

                align_pill = _yellow_pill(r"\cos(O,\, U V^{\top}) > 0.96", font_size=20).move_to([3.35, -1.95, 0.0])

                self.play(
                    FadeIn(loop_frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.08) for ln in loop_lines], lag_ratio=0.14),
                    FadeIn(align_pill, shift=UP * 0.10),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            ch3_all = VGroup(
                prep_box, prep_note, tall_rect, tall_lbl, tr_arr, tr_lbl,
                wide_rect, wide_lbl, gram_note, loop_frame, loop_lines, align_pill,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Muon vs AdamW Speedup
        # -------------------------------------------------------------------
        with self.chapter(
            "Muon vs AdamW Speedup",
            "Orthogonalized bf16 updates deliver ~1.5x better sample efficiency and Records #3-#4.",
            slug="ch4_muon_vs_adamw",
        ):
            with self.microbeat("a4_4a_curves"):
                hdr4 = MathTex(r"\text{Muon vs AdamW on Ill-Conditioned Weights}", font_size=33, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                ax4 = Axes(
                    x_range=[0, 26, 5],
                    y_range=[0.0, 3.5, 1.0],
                    x_length=6.6,
                    y_length=4.1,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                ).move_to([-2.65, -0.45, 0.0])
                x4 = MathTex(r"\text{Step}", font_size=21, color=C_GREY).next_to(ax4.x_axis, DOWN, buff=0.16)
                y4 = MathTex(r"\text{Loss}", font_size=21, color=C_SILVER).next_to(ax4.y_axis, UP, buff=0.10)

                adam_curve = ax4.plot(lambda t: 0.75 + 2.45 * math.exp(-0.085 * t), x_range=[0, 25], color=C_GOLD, stroke_width=3.2)
                muon_curve = ax4.plot(lambda t: 0.14 + 3.06 * math.exp(-0.19 * t), x_range=[0, 25], color=C_TEAL, stroke_width=3.6)

                lbl_adam = MathTex(r"\text{AdamW}", font_size=21, color=C_GOLD).move_to(ax4.c2p(19.5, 1.55))
                lbl_muon = MathTex(r"\text{Muon (NS5)}", font_size=21, color=C_TEAL).move_to(ax4.c2p(16.5, 0.48))

                self.play(
                    FadeOut(ch3_all),
                    Create(ax4),
                    FadeIn(x4, y4),
                    Create(adam_curve),
                    Create(muon_curve),
                    FadeIn(lbl_adam, lbl_muon),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a4_4b_equalize"):
                eff_box = _code_box(
                    r"\sim 1.5\times \text{ sample efficiency in }\texttt{bf16}",
                    color=C_TEAL,
                    font_size=21,
                ).move_to([3.55, 1.35, 0.0])

                sub_e = MathTex(r"\text{Pure Tensor Core matmuls, no SVD}", font_size=19, color=C_SILVER).next_to(eff_box, DOWN, buff=0.20)
                self.play(
                    FadeIn(eff_box, shift=LEFT * 0.12),
                    FadeIn(sub_e),
                    run_time=self.cue_time(0.72, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("a4_4c_record"):
                sp_muon = _speed_bar(
                    r"\text{Records \#3--\#4 Wallclock}",
                    r"31.4\text{m (AdamW)}",
                    r"22.3\text{m (Muon, }-29\%\text{)}",
                    31.4,
                    22.3,
                    old_color=C_GOLD,
                    new_color=C_TEAL,
                    max_w=2.8,
                ).move_to([3.30, -1.15, 0.0])

                self.play(
                    FadeIn(sp_muon, shift=UP * 0.12),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:a5 — Untied Embeddings & Dual Muon / AdamW Parameter Split
# ===========================================================================
class Step11A5(BeatScene):
    step_id = "13:a5"
    step_title = "Untied Embeddings and Dual Muon / AdamW Parameter Split"

    NARRATION = [
        # Chapter 1: Untying wte and lm_head
        {
            "id": "a5_1a_tied",
            "narration": "Classic GPT two ties its input embedding matrix w t e directly to its output language model head so both share one tensor.",
            "pause": 0.25,
        },
        {
            "id": "a5_1b_untie",
            "narration": "Record eight snipped that tie wire, giving w t e and l m head separate parameter tensors so each can specialize freely.",
            "pause": 0.25,
        },
        {
            "id": "a5_1c_roles",
            "narration": "Input token representations and output next token classifier rows stop pulling against each other, letting validation loss drop faster.",
            "pause": 0.35,
        },
        # Chapter 2: Why Muon Fits Only 2D Hidden Matrices
        {
            "id": "a5_2a_hidden",
            "narration": "With Muon in the stack, we now face a routing choice: Muon shines on dense 2D hidden attention and MLP linear layers.",
            "pause": 0.25,
        },
        {
            "id": "a5_2b_sparse",
            "narration": "Embedding tables and the vocabulary head receive sparse per token gradients, where AdamW adaptive row scaling beats matrix orthogonalization.",
            "pause": 0.25,
        },
        {
            "id": "a5_2c_1d",
            "narration": "Likewise, one dimensional parameters like skip scales cannot enter Newton Schulz at all and belong cleanly in AdamW.",
            "pause": 0.35,
        },
        # Chapter 3: Routing TinySpeedrunGPT Parameters
        {
            "id": "a5_3a_model",
            "narration": "Inspect all seven parameter tensors in Tiny Speedrun GPT lined up on the left with their shapes and dimensions.",
            "pause": 0.25,
        },
        {
            "id": "a5_3b_muon_bucket",
            "narration": "The four hidden 2D matrices, attention QKV, attention proj, MLP fc, and MLP proj, route straight into the Muon optimizer bucket.",
            "pause": 0.25,
        },
        {
            "id": "a5_3c_adam_bucket",
            "narration": "Meanwhile w t e, l m head, and the one dimensional skip scale route into AdamW, forming an exact disjoint partition of all seven tensors.",
            "pause": 0.35,
        },
        # Chapter 4: The Split Rule and Record #8 Gain
        {
            "id": "a5_4a_filter",
            "narration": "In PyTorch, one clean condition performs the split: p dot ndim at least two, with neither w t e nor l m head in the parameter name.",
            "pause": 0.25,
        },
        {
            "id": "a5_4b_dual_step",
            "narration": "Every training iteration steps both optimizers together, pairing orthogonal updates in the trunk with adaptive updates on the edges.",
            "pause": 0.25,
        },
        {
            "id": "a5_4c_record",
            "narration": "Untying embeddings with this dual optimizer split carried Record eight from twelve minutes down to ten point eight.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Untying wte and lm_head
        # -------------------------------------------------------------------
        with self.chapter(
            "Untying wte and lm_head",
            "Decoupling input token lookup from output logits stops conflicting gradient pressure.",
            slug="ch1_untie_embed",
        ):
            with self.microbeat("a5_1a_tied"):
                hdr = MathTex(r"\text{Untied Embeddings \& Dual Optimizer Split}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\text{Record \#8: } 12.0\text{m} \to 10.8\text{m}", color=C_TEAL, run_time=0.22)

                wte = make_gate_box(r"\texttt{wte}", r"(V \times D)", color=C_BLUE, width=2.45, height=0.88).move_to([0.0, -1.85, 0.0])
                trunk = make_gate_box(r"\text{Transformer Blocks}", r"L \text{ hidden layers}", color=C_TEAL, width=3.55, height=1.12).move_to([0.0, 0.05, 0.0])
                lmh = make_gate_box(r"\texttt{lm\_head}", r"(D \times V)", color=C_PURPLE, width=2.45, height=0.88).move_to([0.0, 1.95, 0.0])

                a_up1 = Arrow(wte.get_top(), trunk.get_bottom(), buff=0.10, color=C_SILVER, stroke_width=2.2)
                a_up2 = Arrow(trunk.get_top(), lmh.get_bottom(), buff=0.10, color=C_SILVER, stroke_width=2.2)

                tie_wire = VGroup(
                    Line(wte.get_left(), [-3.20, -1.85, 0.0], color=C_RED, stroke_width=2.6),
                    Line([-3.20, -1.85, 0.0], [-3.20, 1.95, 0.0], color=C_RED, stroke_width=2.6),
                    Line([-3.20, 1.95, 0.0], lmh.get_left(), color=C_RED, stroke_width=2.6),
                )
                tie_lbl = MathTex(r"\text{GPT-2 weight tying}", font_size=21, color=C_RED).next_to(tie_wire, LEFT, buff=0.18)

                self.play(
                    FadeIn(wte, trunk, lmh),
                    GrowArrow(a_up1),
                    GrowArrow(a_up2),
                    Create(tie_wire),
                    FadeIn(tie_lbl),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("a5_1b_untie"):
                cut_x1 = Line([-3.45, -0.25, 0.0], [-2.95, 0.35, 0.0], color=C_YELLOW, stroke_width=3.6)
                cut_x2 = Line([-2.95, -0.25, 0.0], [-3.45, 0.35, 0.0], color=C_YELLOW, stroke_width=3.6)
                untie_tag = _yellow_pill(r"\texttt{wte.weight is not lm\_head.weight}", font_size=19).move_to([3.85, 0.05, 0.0])

                self.play(
                    Create(cut_x1),
                    Create(cut_x2),
                    tie_wire.animate.set_opacity(0.22),
                    FadeOut(tie_lbl),
                    FadeIn(untie_tag, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a5_1c_roles"):
                role_in = MathTex(r"\text{Input semantic lookup}", font_size=20, color=C_BLUE).next_to(wte, RIGHT, buff=0.32)
                role_out = MathTex(r"\text{Output softmax classifier}", font_size=20, color=C_PURPLE).next_to(lmh, RIGHT, buff=0.32)
                self.play(
                    FadeIn(role_in, shift=LEFT * 0.10),
                    FadeIn(role_out, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.72, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            ch1_all = VGroup(wte, trunk, lmh, a_up1, a_up2, tie_wire, cut_x1, cut_x2, untie_tag, role_in, role_out)

        # -------------------------------------------------------------------
        # CHAPTER 2: Why Muon Fits Only 2D Hidden Matrices
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Muon Fits Only 2D Hidden Matrices",
            "Dense hidden 2D matrices want spectral orthogonalization; embeddings and 1D params want AdamW.",
            slug="ch2_why_split",
        ):
            with self.microbeat("a5_2a_hidden"):
                hdr2 = MathTex(r"\text{Matching Each Parameter Family to Its Optimizer}", font_size=32, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                c_hid = Rectangle(
                    width=3.85,
                    height=3.65,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.7,
                ).move_to([-4.25, -0.25, 0.0])
                h_t = MathTex(r"\text{2D Hidden Linear}", font_size=23, color=C_TEAL).move_to([-4.25, 1.15, 0.0])
                h_b = VGroup(
                    MathTex(r"\texttt{attn\_qkv,\; attn\_proj}", font_size=19, color=C_WHITE),
                    MathTex(r"\texttt{mlp\_fc,\; mlp\_proj}", font_size=19, color=C_WHITE),
                    MathTex(r"\text{Dense spectral maps}", font_size=19, color=C_SILVER),
                ).arrange(DOWN, buff=0.18).move_to([-4.25, -0.15, 0.0])
                h_opt = _yellow_pill(r"\Rightarrow\;\text{Muon (NS5)}", font_size=20).move_to([-4.25, -1.55, 0.0])

                self.play(
                    FadeOut(ch1_all),
                    FadeIn(c_hid, h_t, h_b, h_opt, shift=UP * 0.12),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a5_2b_sparse"):
                c_emb = Rectangle(
                    width=3.85,
                    height=3.65,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.7,
                ).move_to([0.0, -0.25, 0.0])
                e_t = MathTex(r"\text{Token Embed \& Head}", font_size=23, color=C_GOLD).move_to([0.0, 1.15, 0.0])
                e_b = VGroup(
                    MathTex(r"\texttt{wte,\; lm\_head}", font_size=19, color=C_WHITE),
                    MathTex(r"\text{Sparse per-token rows}", font_size=19, color=C_SILVER),
                    MathTex(r"\text{Needs adaptive } v_t", font_size=19, color=C_SILVER),
                ).arrange(DOWN, buff=0.18).move_to([0.0, -0.15, 0.0])
                e_opt = _code_box(r"\Rightarrow\;\text{AdamW}", color=C_GOLD, font_size=20).move_to([0.0, -1.55, 0.0])

                self.play(
                    FadeIn(c_emb, e_t, e_b, e_opt, shift=UP * 0.12),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a5_2c_1d"):
                c_1d = Rectangle(
                    width=3.85,
                    height=3.65,
                    fill_color=lerp_hex("#000000", C_PURPLE, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_PURPLE,
                    stroke_width=1.7,
                ).move_to([4.25, -0.25, 0.0])
                d_t = MathTex(r"\text{1D \& Scalar Params}", font_size=23, color=C_PURPLE).move_to([4.25, 1.15, 0.0])
                d_b = VGroup(
                    MathTex(r"\texttt{skip\_scale,\; lambdas}", font_size=19, color=C_WHITE),
                    MathTex(r"\texttt{p.ndim < 2}", font_size=19, color=C_SILVER),
                    MathTex(r"\text{No 2D matrix SVD}", font_size=19, color=C_SILVER),
                ).arrange(DOWN, buff=0.18).move_to([4.25, -0.15, 0.0])
                d_opt = _code_box(r"\Rightarrow\;\text{AdamW}", color=C_GOLD, font_size=20).move_to([4.25, -1.55, 0.0])

                self.play(
                    FadeIn(c_1d, d_t, d_b, d_opt, shift=UP * 0.12),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            ch2_all = VGroup(c_hid, h_t, h_b, h_opt, c_emb, e_t, e_b, e_opt, c_1d, d_t, d_b, d_opt)

        # -------------------------------------------------------------------
        # CHAPTER 3: Routing TinySpeedrunGPT Parameters
        # -------------------------------------------------------------------
        with self.chapter(
            "Routing TinySpeedrunGPT Parameters",
            "4 hidden 2D matrices go to Muon; wte, lm_head, and 1D skip_scale go to AdamW.",
            slug="ch3_routing_table",
        ):
            with self.microbeat("a5_3a_model"):
                hdr3 = MathTex(r"\text{Partitioning } \texttt{TinySpeedrunGPT} \text{ (7 Tensors)}", font_size=32, color=C_YELLOW)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                specs = [
                    (r"\texttt{wte.weight}", r"(64,32)", C_GOLD, "adam"),
                    (r"\texttt{attn\_qkv.weight}", r"(96,32)", C_TEAL, "muon"),
                    (r"\texttt{attn\_proj.weight}", r"(32,32)", C_TEAL, "muon"),
                    (r"\texttt{mlp\_fc.weight}", r"(128,32)", C_TEAL, "muon"),
                    (r"\texttt{mlp\_proj.weight}", r"(32,128)", C_TEAL, "muon"),
                    (r"\texttt{skip\_scale}", r"(2,)", C_PURPLE, "adam"),
                    (r"\texttt{lm\_head.weight}", r"(64,32)", C_GOLD, "adam"),
                ]
                param_rows = VGroup()
                for name_t, sh_t, col, _ in specs:
                    box = Rectangle(
                        width=4.35,
                        height=0.56,
                        fill_color=lerp_hex("#000000", col, 0.16),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.4,
                    )
                    nm = MathTex(name_t, font_size=19, color=C_WHITE).align_to(box.get_left() + RIGHT * 0.16, LEFT)
                    nm.set_y(box.get_y())
                    sh = MathTex(sh_t, font_size=18, color=col).align_to(box.get_right() + LEFT * 0.16, RIGHT)
                    sh.set_y(box.get_y())
                    param_rows.add(VGroup(box, nm, sh))
                param_rows.arrange(DOWN, buff=0.14).move_to([-3.70, -0.20, 0.0])

                muon_box = Rectangle(
                    width=4.45,
                    height=2.25,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.8,
                ).move_to([3.35, 1.15, 0.0])
                muon_hdr = MathTex(r"\texttt{muon\_params} \text{ (4)}", font_size=22, color=C_TEAL).next_to(muon_box, UP, buff=0.12)

                adam_box = Rectangle(
                    width=4.45,
                    height=1.95,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.8,
                ).move_to([3.35, -1.65, 0.0])
                adam_hdr = MathTex(r"\texttt{adam\_params} \text{ (3)}", font_size=22, color=C_GOLD).next_to(adam_box, UP, buff=0.12)

                self.play(
                    FadeOut(ch2_all),
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.10) for r in param_rows], lag_ratio=0.08),
                    FadeIn(muon_box, muon_hdr, adam_box, adam_hdr),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a5_3b_muon_bucket"):
                muon_arrows = VGroup()
                muon_items = VGroup()
                for k, idx in enumerate([1, 2, 3, 4]):
                    arr = Arrow(
                        param_rows[idx].get_right() + RIGHT * 0.06,
                        muon_box.get_left() + UP * (0.66 - k * 0.44) + LEFT * 0.06,
                        buff=0.04,
                        color=C_TEAL,
                        stroke_width=2.0,
                        max_tip_length_to_length_ratio=0.14,
                    )
                    muon_arrows.add(arr)
                    it = MathTex(specs[idx][0], font_size=19, color=C_WHITE).move_to(
                        [muon_box.get_center()[0], muon_box.get_center()[1] + 0.66 - k * 0.44, 0.0]
                    )
                    muon_items.add(it)

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in muon_arrows], lag_ratio=0.12),
                    LaggedStart(*[FadeIn(it, shift=RIGHT * 0.10) for it in muon_items], lag_ratio=0.12),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("a5_3c_adam_bucket"):
                adam_arrows = VGroup()
                adam_items = VGroup()
                for k, idx in enumerate([0, 5, 6]):
                    arr = Arrow(
                        param_rows[idx].get_right() + RIGHT * 0.06,
                        adam_box.get_left() + UP * (0.48 - k * 0.48) + LEFT * 0.06,
                        buff=0.04,
                        color=C_GOLD,
                        stroke_width=2.0,
                        max_tip_length_to_length_ratio=0.14,
                    )
                    adam_arrows.add(arr)
                    it = MathTex(specs[idx][0], font_size=19, color=C_WHITE).move_to(
                        [adam_box.get_center()[0], adam_box.get_center()[1] + 0.48 - k * 0.48, 0.0]
                    )
                    adam_items.add(it)

                part_ok = _yellow_pill(r"4 + 3 = 7 \;|\; \text{disjoint \& } 100\%", font_size=18).move_to([3.35, -3.05, 0.0])

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in adam_arrows], lag_ratio=0.14),
                    LaggedStart(*[FadeIn(it, shift=RIGHT * 0.10) for it in adam_items], lag_ratio=0.14),
                    FadeIn(part_ok, shift=UP * 0.08),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            ch3_all = VGroup(
                param_rows, muon_box, muon_hdr, adam_box, adam_hdr,
                muon_arrows, muon_items, adam_arrows, adam_items, part_ok,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: The Split Rule and Record #8 Gain
        # -------------------------------------------------------------------
        with self.chapter(
            "The Split Rule and Record #8 Gain",
            "One clean predicate splits parameters and pairs Muon + AdamW in lockstep.",
            slug="ch4_split_code",
        ):
            with self.microbeat("a5_4a_filter"):
                hdr4 = MathTex(r"\texttt{split\_muon\_adam\_params(model)}", font_size=32, color=C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                rule_box = _code_box(
                    r"\texttt{if p.ndim >= 2 and 'wte' not in name and 'lm\_head' not in name:}",
                    color=C_TEAL,
                    font_size=21,
                    pad_x=0.38,
                    pad_y=0.28,
                ).move_to([0.0, 1.85, 0.0])

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(rule_box, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.74, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("a5_4b_dual_step"):
                b_m = make_gate_box(r"\texttt{opt\_muon.step()}", r"\text{NS5 on 2D trunk}", color=C_TEAL, width=3.95, height=1.05)
                b_a = make_gate_box(r"\texttt{opt\_adam.step()}", r"\text{AdamW on wte / head / 1D}", color=C_GOLD, width=3.95, height=1.05)
                step_row = VGroup(b_m, b_a).arrange(RIGHT, buff=0.65).move_to([0.0, 0.10, 0.0])

                self.play(
                    FadeIn(b_m, shift=RIGHT * 0.12),
                    FadeIn(b_a, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.75, lo=0.40, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("a5_4c_record"):
                sp8 = _speed_bar(
                    r"\text{Record \#8 Wallclock}",
                    r"12.0\text{m (tied)}",
                    r"10.8\text{m (untied + dual opt, }-10\%\text{)}",
                    12.0,
                    10.8,
                    old_color=C_GOLD,
                    new_color=C_TEAL,
                    max_w=4.4,
                ).move_to([-0.65, -2.05, 0.0])

                self.play(
                    FadeIn(sp8, shift=UP * 0.12),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:a6 — U-Net Residual Skip Connections
# ===========================================================================
class Step11A6(BeatScene):
    step_id = "13:a6"
    step_title = "U-Net Residual Skip Connections"

    NARRATION = [
        # Chapter 1: From Plain Stack to Symmetric U-Net
        {
            "id": "a6_1a_plain",
            "narration": "In a standard six layer Transformer, activations march straight through blocks zero to five, forcing early features to survive every middle layer.",
            "pause": 0.25,
        },
        {
            "id": "a6_1b_fold",
            "narration": "Record eleven folded that sequential chain into a symmetric U Net, pairing three encoder blocks on the left with three decoder blocks on the right.",
            "pause": 0.25,
        },
        {
            "id": "a6_1c_arch",
            "narration": "Each encoder layer now sits directly across from its mirror image decoder: block two faces three, block one faces four, and block zero faces five.",
            "pause": 0.35,
        },
        # Chapter 2: Pushing onto the LIFO skips Stack
        {
            "id": "a6_2a_enc0",
            "narration": "On the downward encoder pass, block zero transforms x and pushes its post block activation h zero onto a central stack named skips.",
            "pause": 0.25,
        },
        {
            "id": "a6_2b_enc12",
            "narration": "Blocks one and two follow suit, pushing h one and then h two onto the top of the stack so the deepest feature sits ready first.",
            "pause": 0.25,
        },
        {
            "id": "a6_2c_stack",
            "narration": "Using a simple last in first out Python list guarantees exact mirror pairing without manual index bookkeeping.",
            "pause": 0.35,
        },
        # Chapter 3: Weighted Pop and Merge in the Decoder
        {
            "id": "a6_3a_pop2",
            "narration": "Entering decoder block three, we pop h two off the top of skips, scale it by skip weight zero, and add it to x before running the block.",
            "pause": 0.25,
        },
        {
            "id": "a6_3b_pop10",
            "narration": "Climbing upward, block four pops h one and block five pops h zero, wiring all three nested long range skip bridges across the U.",
            "pause": 0.25,
        },
        {
            "id": "a6_3c_zero_case",
            "narration": "Whenever all skip weights equal zero, every bridge turns off cleanly and the forward pass matches a plain sequential stack identically.",
            "pause": 0.35,
        },
        # Chapter 4: The Gradient Highway and Record #11 Speedup
        {
            "id": "a6_4a_backprop",
            "narration": "During backpropagation, those outer bridges become direct gradient highways, delivering loss signals straight from block five into encoder block zero.",
            "pause": 0.25,
        },
        {
            "id": "a6_4b_ablation",
            "narration": "Early layer gradient magnitude jumps by more than one point five x, letting the trunk learn richer representations right from the start.",
            "pause": 0.25,
        },
        {
            "id": "a6_4c_summary",
            "narration": "That clean gradient highway let Record eleven safely double the learning rate and finish Era one at seven point two minutes.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: From Plain Stack to Symmetric U-Net
        # -------------------------------------------------------------------
        with self.chapter(
            "From Plain Stack to Symmetric U-Net",
            "Folding 6 sequential blocks into 3 encoder + 3 decoder layers aligns mirror-image pairs.",
            slug="ch1_unet_fold",
        ):
            with self.microbeat("a6_1a_plain"):
                hdr = MathTex(r"\text{U-Net Residual Skip Connections}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"n_{\text{enc}} = L / 2 = 3", color=C_GREY, run_time=0.22)

                blocks = VGroup()
                for i in range(6):
                    col = C_BLUE if i < 3 else C_TEAL
                    b = make_gate_box(rf"B_{i}", "", color=col, width=1.28, height=0.76)
                    blocks.add(b)
                blocks.arrange(RIGHT, buff=0.55).move_to([0.0, 0.25, 0.0])

                seq_arrows = VGroup(*[
                    Arrow(blocks[i].get_right(), blocks[i + 1].get_left(), buff=0.06, color=C_SILVER, stroke_width=2.0)
                    for i in range(5)
                ])
                plain_lbl = MathTex(r"\text{Plain 6-layer sequential stack}", font_size=22, color=C_SILVER).next_to(blocks, UP, buff=0.35)

                self.play(
                    LaggedStart(*[FadeIn(b, shift=UP * 0.10) for b in blocks], lag_ratio=0.09),
                    LaggedStart(*[GrowArrow(a) for a in seq_arrows], lag_ratio=0.09),
                    FadeIn(plain_lbl),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("a6_1b_fold"):
                # Target U-Net coordinates
                u_pos = [
                    np.array([-4.15, 1.55, 0.0]),   # B0
                    np.array([-4.15, -0.15, 0.0]),  # B1
                    np.array([-4.15, -1.85, 0.0]),  # B2
                    np.array([4.15, -1.85, 0.0]),   # B3
                    np.array([4.15, -0.15, 0.0]),   # B4
                    np.array([4.15, 1.55, 0.0]),    # B5
                ]

                enc_hdr = MathTex(r"\text{Encoder } (i < 3)", font_size=22, color=C_BLUE).move_to([-4.15, 2.42, 0.0])
                dec_hdr = MathTex(r"\text{Decoder } (i \ge 3)", font_size=22, color=C_TEAL).move_to([4.15, 2.42, 0.0])

                self.play(
                    FadeOut(seq_arrows, plain_lbl),
                    *[blocks[i].animate.move_to(u_pos[i]) for i in range(6)],
                    FadeIn(enc_hdr, dec_hdr),
                    run_time=self.cue_time(0.80, lo=0.50, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("a6_1c_arch"):
                u_edges = VGroup(
                    Arrow(u_pos[0] + DOWN * 0.42, u_pos[1] + UP * 0.42, buff=0.04, color=C_BLUE, stroke_width=2.2),
                    Arrow(u_pos[1] + DOWN * 0.42, u_pos[2] + UP * 0.42, buff=0.04, color=C_BLUE, stroke_width=2.2),
                    Arrow(u_pos[2] + RIGHT * 0.70, u_pos[3] + LEFT * 0.70, buff=0.06, color=C_SILVER, stroke_width=2.2),
                    Arrow(u_pos[3] + UP * 0.42, u_pos[4] + DOWN * 0.42, buff=0.04, color=C_TEAL, stroke_width=2.2),
                    Arrow(u_pos[4] + UP * 0.42, u_pos[5] + DOWN * 0.42, buff=0.04, color=C_TEAL, stroke_width=2.2),
                )
                dash_pairs = VGroup(
                    DashedLine(u_pos[0] + RIGHT * 0.72, u_pos[5] + LEFT * 0.72, color=C_DIM, stroke_width=1.4),
                    DashedLine(u_pos[1] + RIGHT * 0.72, u_pos[4] + LEFT * 0.72, color=C_DIM, stroke_width=1.4),
                    DashedLine(u_pos[2] + RIGHT * 0.72, u_pos[3] + LEFT * 0.72, color=C_DIM, stroke_width=1.4),
                )

                self.play(
                    LaggedStart(*[GrowArrow(e) for e in u_edges], lag_ratio=0.12),
                    Create(dash_pairs),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Pushing onto the LIFO skips Stack
        # -------------------------------------------------------------------
        with self.chapter(
            "Pushing onto the LIFO skips Stack",
            "Encoder blocks 0, 1, 2 append post-block outputs onto stack skips = [h0, h1, h2].",
            slug="ch2_push_skips",
        ):
            with self.microbeat("a6_2a_enc0"):
                hdr2 = MathTex(r"\text{Encoder Pass: } \texttt{skips.append(x)}", font_size=33, color=C_BLUE)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                stack_frame = Rectangle(
                    width=2.30,
                    height=2.45,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.08),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.7,
                ).move_to([0.0, 0.25, 0.0])
                stack_title = MathTex(r"\texttt{skips} \text{ (LIFO)}", font_size=21, color=C_GOLD).next_to(stack_frame, UP, buff=0.12)

                h0_slot = make_gate_box(r"h_0", r"\text{from } B_0", color=C_BLUE, width=1.85, height=0.62).move_to([0.0, -0.52, 0.0])
                p0_arr = Arrow(u_pos[0] + RIGHT * 0.68, h0_slot.get_left() + LEFT * 0.06, buff=0.05, color=C_YELLOW, stroke_width=2.2)

                self.play(
                    FadeOut(dash_pairs),
                    FadeIn(stack_frame, stack_title),
                    GrowArrow(p0_arr),
                    FadeIn(h0_slot, shift=RIGHT * 0.20),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("a6_2b_enc12"):
                h1_slot = make_gate_box(r"h_1", r"\text{from } B_1", color=C_BLUE, width=1.85, height=0.62).move_to([0.0, 0.22, 0.0])
                h2_slot = make_gate_box(r"h_2", r"\text{from } B_2", color=C_BLUE, width=1.85, height=0.62).move_to([0.0, 0.96, 0.0])

                p1_arr = Arrow(u_pos[1] + RIGHT * 0.68, h1_slot.get_left() + LEFT * 0.06, buff=0.05, color=C_YELLOW, stroke_width=2.2)
                p2_arr = Arrow(u_pos[2] + RIGHT * 0.68, h2_slot.get_left() + LEFT * 0.06, buff=0.05, color=C_YELLOW, stroke_width=2.2)

                self.play(
                    GrowArrow(p1_arr),
                    FadeIn(h1_slot, shift=RIGHT * 0.20),
                    GrowArrow(p2_arr),
                    FadeIn(h2_slot, shift=RIGHT * 0.20),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("a6_2c_stack"):
                top_tag = _yellow_pill(r"\text{TOP} \to h_2 \text{ pops first}", font_size=18).next_to(stack_frame, DOWN, buff=0.18)
                self.play(
                    FadeIn(top_tag, shift=UP * 0.10),
                    run_time=self.cue_time(0.68, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Weighted Pop and Merge in the Decoder
        # -------------------------------------------------------------------
        with self.chapter(
            "Weighted Pop and Merge in the Decoder",
            "Decoder layers pop in reverse order and add skip_weights[i - n_enc] * skips.pop() before blk(x).",
            slug="ch3_pop_merge",
        ):
            with self.microbeat("a6_3a_pop2"):
                hdr3 = MathTex(r"\text{Decoder Merge: } x \leftarrow x + w_{i-n_{\text{enc}}} \cdot \texttt{skips.pop()}", font_size=30, color=C_TEAL)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                pop2_arr = Arrow(h2_slot.get_right() + RIGHT * 0.06, u_pos[3] + LEFT * 0.68, buff=0.05, color=C_TEAL, stroke_width=2.5)
                w0_lbl = MathTex(r"w_0 h_2", font_size=20, color=C_YELLOW).move_to([2.35, -0.85, 0.0])

                self.play(
                    FadeOut(top_tag),
                    GrowArrow(pop2_arr),
                    FadeIn(w0_lbl),
                    h2_slot.animate.set_opacity(0.35),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a6_3b_pop10"):
                pop1_arr = Arrow(h1_slot.get_right() + RIGHT * 0.06, u_pos[4] + LEFT * 0.68, buff=0.05, color=C_TEAL, stroke_width=2.5)
                pop0_arr = Arrow(h0_slot.get_right() + RIGHT * 0.06, u_pos[5] + LEFT * 0.68, buff=0.05, color=C_TEAL, stroke_width=2.5)
                w1_lbl = MathTex(r"w_1 h_1", font_size=20, color=C_YELLOW).move_to([2.25, 0.25, 0.0])
                w2_lbl = MathTex(r"w_2 h_0", font_size=20, color=C_YELLOW).move_to([2.35, 1.15, 0.0])

                self.play(
                    GrowArrow(pop1_arr),
                    FadeIn(w1_lbl),
                    h1_slot.animate.set_opacity(0.35),
                    GrowArrow(pop0_arr),
                    FadeIn(w2_lbl),
                    h0_slot.animate.set_opacity(0.35),
                    run_time=self.cue_time(0.80, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a6_3c_zero_case"):
                zero_box = _code_box(
                    r"w = [0, 0, 0] \;\Rightarrow\; \text{exact plain sequential stack}",
                    color=C_SILVER,
                    font_size=20,
                ).move_to([0.0, -2.92, 0.0])

                self.play(
                    FadeIn(zero_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            ch123_all = VGroup(
                blocks, enc_hdr, dec_hdr, u_edges, stack_frame, stack_title,
                h0_slot, h1_slot, h2_slot, p0_arr, p1_arr, p2_arr,
                pop2_arr, pop1_arr, pop0_arr, w0_lbl, w1_lbl, w2_lbl, zero_box,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: The Gradient Highway and Record #11 Speedup
        # -------------------------------------------------------------------
        with self.chapter(
            "The Gradient Highway and Record #11",
            "Outer skip bridges route gradients directly to layer 0, allowing 2x learning rate.",
            slug="ch4_grad_highway",
        ):
            with self.microbeat("a6_4a_backprop"):
                hdr4 = MathTex(r"\text{Outer Skip Gradient Highway } (B_5 \to B_0)", font_size=33, color=C_YELLOW)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                b0_s = make_gate_box(r"B_0", r"\text{early}", color=C_BLUE, width=1.40, height=0.82).move_to([-4.65, 1.55, 0.0])
                mid_s = make_gate_box(r"B_1 \dots B_4", r"\text{middle stack}", color=C_DIM, width=2.45, height=0.82).move_to([-1.25, 1.55, 0.0])
                b5_s = make_gate_box(r"B_5", r"\text{loss}", color=C_TEAL, width=1.40, height=0.82).move_to([2.15, 1.55, 0.0])

                fwd1 = Arrow(b0_s.get_right(), mid_s.get_left(), buff=0.06, color=C_DIM, stroke_width=1.8)
                fwd2 = Arrow(mid_s.get_right(), b5_s.get_left(), buff=0.06, color=C_DIM, stroke_width=1.8)

                grad_arc = CurvedArrow(
                    b5_s.get_top() + UP * 0.05,
                    b0_s.get_top() + UP * 0.05,
                    angle=0.42,
                    color=C_YELLOW,
                    stroke_width=3.6,
                )
                grad_lbl = MathTex(r"\nabla_{B_0} \mathcal{L} \text{ shortcut!}", font_size=21, color=C_YELLOW).next_to(grad_arc, UP, buff=0.08)

                self.play(
                    FadeOut(ch123_all),
                    FadeIn(b0_s, mid_s, b5_s, fwd1, fwd2),
                    Create(grad_arc),
                    FadeIn(grad_lbl),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("a6_4b_ablation"):
                g_cmp = _speed_bar(
                    r"\text{Layer-0 Weight } \|\nabla\|",
                    r"1.0\times\text{ (plain stack)}",
                    r"> 1.5\times\text{ (U-Net skips)}",
                    1.0,
                    1.75,
                    old_color=C_GREY,
                    new_color=C_GREEN,
                    max_w=2.4,
                ).move_to([-2.45, -1.35, 0.0])

                code_u = VGroup(
                    MathTex(r"\texttt{if i >= n\_enc:}", font_size=19, color=C_TEAL),
                    MathTex(r"\texttt{  x = x + w[i-n\_enc] * skips.pop()}", font_size=19, color=C_YELLOW),
                    MathTex(r"\texttt{x = blk(x)}", font_size=19, color=C_WHITE),
                    MathTex(r"\texttt{if i < n\_enc: skips.append(x)}", font_size=19, color=C_BLUE),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([3.35, -0.35, 0.0])
                code_u_box = Rectangle(
                    width=code_u.width + 0.45,
                    height=code_u.height + 0.36,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.5,
                ).move_to(code_u)

                self.play(
                    FadeIn(g_cmp, shift=UP * 0.10),
                    FadeIn(code_u_box, code_u, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("a6_4c_summary"):
                rec11 = _yellow_pill(r"\text{Record \#11: } 2\times \text{LR} \;\;|\;\; 7.8\text{m} \to 7.2\text{m}", font_size=20)
                rec11.move_to([3.25, -2.45, 0.0])
                self.play(
                    FadeIn(rec11, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)
