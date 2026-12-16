"""Video 9 Part F — GPT-3 Training Settings (Grant Sanderson 3b1b Manim CE 0.22.1).

Five scenes matching Andrej Karpathy's GPT-2/GPT-3 training settings in steps/v09.py:
  - Step9F1 (9:f1): Clip the global gradient norm at 1.0
  - Step9F2 (9:f2): get_lr: linear warmup, and a floor at the end
  - Step9F3 (9:f3): get_lr: cosine decay from max_lr to min_lr
  - Step9F4 (9:f4): Weight decay only on the 2D parameters
  - Step9F5 (9:f5): Gradient accumulation: divide the loss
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


def _code_box(tex: str, color: str = C_TEAL, font_size: int = 24, pad_x: float = 0.42, pad_y: float = 0.24) -> VGroup:
    """Sharp-corner 3b1b formula/code callout frame with unified MathTex typography."""
    label = MathTex(tex, font_size=font_size, color=color)
    box = Rectangle(
        width=label.width + pad_x,
        height=label.height + pad_y,
        fill_color=lerp_hex("#000000", color, 0.12),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    label.move_to(box.get_center())
    g = VGroup(box, label)
    g.box = box
    g.label = label
    return g


# ===========================================================================
# 9:f1 — Clip the global gradient norm at 1.0
# ===========================================================================
class Step9F1(BeatMovingCameraScene):
    step_id = "9:f1"
    step_title = "Clip the global gradient norm at 1.0"

    NARRATION = [
        # Chapter 1: The Global Gradient Vector
        {
            "id": "f1_1a_grads",
            "narration": "After loss backward finishes, every parameter tensor in GPT two holds its own gradient tensor.",
            "pause": 0.25,
        },
        {
            "id": "f1_1b_concat",
            "narration": "Global gradient norm clipping treats all of those tensors as one single giant vector across the entire model.",
            "pause": 0.25,
        },
        {
            "id": "f1_1c_l2norm",
            "narration": "We square every gradient entry across every parameter, sum them all together, and take one square root to get the global L2 norm.",
            "pause": 0.35,
        },
        # Chapter 2: An Unlucky Batch Spikes
        {
            "id": "f1_2a_normal",
            "narration": "Picture that global gradient as an arrow in parameter space next to a target circle of radius one point zero.",
            "pause": 0.25,
        },
        {
            "id": "f1_2b_spike",
            "narration": "On normal batches the arrow stays inside the circle, so its norm is below one and nothing changes.",
            "pause": 0.25,
        },
        {
            "id": "f1_2c_shock",
            "narration": "Every so often an unlucky batch triggers a steep loss spike, shooting the gradient norm far past one to three point two.",
            "pause": 0.35,
        },
        # Chapter 3: Uniform Rescaling Preserves Direction
        {
            "id": "f1_3a_coord_trap",
            "narration": "Clipping each coordinate independently into a square box would bend the arrow toward a corner and corrupt the descent direction.",
            "pause": 0.25,
        },
        {
            "id": "f1_3b_uniform",
            "narration": "Instead, we compute one shared scale factor equal to one divided by the global norm and multiply every gradient by it.",
            "pause": 0.25,
        },
        {
            "id": "f1_3c_circle",
            "narration": "The giant arrow shrinks straight back onto the unit circle, capping the step size at one while preserving the exact direction.",
            "pause": 0.35,
        },
        # Chapter 4: One In-Place Call and Diagnostics
        {
            "id": "f1_4a_call",
            "narration": "In PyTorch, torch nn utils clip grad norm underscore performs this global rescaling in place across all model parameters.",
            "pause": 0.25,
        },
        {
            "id": "f1_4b_return",
            "narration": "Crucially, the function returns the pre clip norm before scaling, so we can log it at every training step.",
            "pause": 0.25,
        },
        {
            "id": "f1_4c_summary",
            "narration": "Watching that norm stay smooth and low tells you optimization is healthy, while sudden spikes warn of bad batches or instability.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The Global Gradient Vector
        # -------------------------------------------------------------------
        with self.chapter(
            "The Global Gradient Vector",
            "All parameter gradients combine into one global L2 norm: ||g||_2 = sqrt(sum_p ||g_p||^2).",
            slug="ch1_global_norm",
        ):
            with self.microbeat("f1_1a_grads"):
                hdr = MathTex(r"\text{Global Gradient Norm: } \|g\|_2", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.28, lo=0.25, hi=0.55))
                self.set_shape_badge(r"\text{all } p \in \text{model.parameters()}", color=C_GREY, run_time=0.25)

                v_wte = make_numeric_vector(
                    [0.42, -0.31, 0.55],
                    color=C_BLUE,
                    cell_w=0.72,
                    cell_h=0.34,
                    font_size=20,
                    label_tex=r"g_{\text{wte}}",
                    label_dir=UP,
                )
                v_attn = make_numeric_vector(
                    [1.24, -0.88, 0.96],
                    color=C_TEAL,
                    cell_w=0.72,
                    cell_h=0.34,
                    font_size=20,
                    label_tex=r"g_{\text{attn}}",
                    label_dir=UP,
                )
                v_mlp = make_numeric_vector(
                    [-1.65, 1.42, -1.30],
                    color=C_GOLD,
                    cell_w=0.72,
                    cell_h=0.34,
                    font_size=20,
                    label_tex=r"g_{\text{mlp}}",
                    label_dir=UP,
                )
                grad_vecs = VGroup(v_wte, v_attn, v_mlp).arrange(RIGHT, buff=0.82).move_to([-3.25, 0.45, 0.0])

                sq_labels = VGroup(
                    MathTex(r"\|g_{\text{wte}}\|^2 = 0.57", font_size=18, color=C_BLUE).next_to(v_wte, DOWN, buff=0.34),
                    MathTex(r"\|g_{\text{attn}}\|^2 = 3.23", font_size=18, color=C_TEAL).next_to(v_attn, DOWN, buff=0.34),
                    MathTex(r"\|g_{\text{mlp}}\|^2 = 6.44", font_size=18, color=C_GOLD).next_to(v_mlp, DOWN, buff=0.34),
                )

                self.play(
                    LaggedStart(*[FadeIn(v, shift=UP * 0.15) for v in grad_vecs], lag_ratio=0.18),
                    run_time=self.cue_time(0.75, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("f1_1b_concat"):
                brace_box = Rectangle(
                    width=grad_vecs.width + 0.45,
                    height=grad_vecs.height + 0.42,
                    fill_opacity=0.0,
                    stroke_color=C_SILVER,
                    stroke_width=1.4,
                ).move_to(grad_vecs.get_center())
                global_tag = MathTex(r"\text{One global vector } g", font_size=23, color=C_WHITE)
                global_tag.next_to(brace_box, UP, buff=0.18)

                self.play(
                    Create(brace_box),
                    FadeIn(global_tag, shift=DOWN * 0.10),
                    LaggedStart(*[FadeIn(lbl, shift=UP * 0.08) for lbl in sq_labels], lag_ratio=0.15),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("f1_1c_l2norm"):
                arr_sum = Arrow(
                    brace_box.get_right() + RIGHT * 0.12,
                    [0.75, 0.45, 0.0],
                    buff=0.06,
                    color=C_SILVER,
                    stroke_width=2.2,
                    max_tip_length_to_length_ratio=0.18,
                )
                norm_eq = MathTex(
                    r"\|g\|_2 = \sqrt{\sum_{p} \|g_p\|_2^2}",
                    font_size=30,
                    color=C_WHITE,
                ).move_to([3.45, 1.05, 0.0])
                norm_val = MathTex(
                    r"= \sqrt{0.57 + 3.23 + 6.44} = 3.20",
                    font_size=26,
                    color=C_RED,
                ).next_to(norm_eq, DOWN, buff=0.32)
                norm_frame = Rectangle(
                    width=max(norm_eq.width, norm_val.width) + 0.48,
                    height=norm_eq.height + norm_val.height + 0.68,
                    fill_color=lerp_hex("#000000", C_RED, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.5,
                ).move_to(VGroup(norm_eq, norm_val).get_center())

                self.play(
                    GrowArrow(arr_sum),
                    FadeIn(norm_frame),
                    Write(norm_eq),
                    run_time=self.cue_time(0.45, lo=0.35, hi=1.30),
                    rate_func=smooth,
                )
                self.play(
                    Write(norm_val),
                    run_time=self.cue_time(0.42, lo=0.35, hi=1.20),
                    rate_func=smooth,
                )

            ch1_group = VGroup(grad_vecs, sq_labels, brace_box, global_tag, arr_sum, norm_frame, norm_eq, norm_val)

        # -------------------------------------------------------------------
        # CHAPTER 2: An Unlucky Batch Spikes
        # -------------------------------------------------------------------
        with self.chapter(
            "An Unlucky Batch Spikes",
            "Normal batches stay inside ||g|| <= 1.0, while outlier batches shoot far outside.",
            slug="ch2_spike",
        ):
            with self.microbeat("f1_2a_normal"):
                hdr2 = MathTex(r"\text{Geometry of Global Norm Clipping}", font_size=34, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.25, lo=0.22, hi=0.45))

                origin_pt = np.array([-2.35, -0.55, 0.0])
                scale_unit = 1.05  # 1.0 norm = 1.05 Manim units

                plane_x = Line(origin_pt + LEFT * 2.2, origin_pt + RIGHT * 3.7, color=C_DIM, stroke_width=1.5)
                plane_y = Line(origin_pt + DOWN * 1.9, origin_pt + UP * 3.1, color=C_DIM, stroke_width=1.5)
                lbl_x = MathTex(r"g_1", font_size=22, color=C_GREY).next_to(plane_x, RIGHT, buff=0.12)
                lbl_y = MathTex(r"g_2", font_size=22, color=C_GREY).next_to(plane_y, UP, buff=0.10)

                unit_circle = DashedVMobject(
                    Circle(radius=scale_unit, color=C_TEAL, stroke_width=2.0).move_to(origin_pt),
                    num_dashes=36,
                )
                rad_lbl = MathTex(r"\|g\|_2 = 1.0", font_size=22, color=C_TEAL)
                rad_lbl.move_to(origin_pt + np.array([-1.35, 1.08, 0.0]))

                # Right-side norm gauge
                gauge_x = 3.55
                gauge_bot = -2.35
                gauge_max_h = 3.55
                gauge_bg = Rectangle(
                    width=0.95,
                    height=gauge_max_h,
                    fill_color=C_CELL_BG,
                    fill_opacity=1.0,
                    stroke_color=C_DIM,
                    stroke_width=1.3,
                ).move_to([gauge_x, gauge_bot + gauge_max_h / 2.0, 0.0])
                ceil_y = gauge_bot + (1.0 / 3.5) * gauge_max_h
                ceil_line = DashedLine(
                    [gauge_x - 0.85, ceil_y, 0.0],
                    [gauge_x + 0.85, ceil_y, 0.0],
                    color=C_TEAL,
                    stroke_width=1.8,
                )
                ceil_lbl = MathTex(r"1.0", font_size=22, color=C_TEAL).next_to(ceil_line, RIGHT, buff=0.12)
                gauge_title = MathTex(r"\|g\|_2", font_size=26, color=C_SILVER).next_to(gauge_bg, UP, buff=0.16)

                self.play(
                    FadeOut(ch1_group),
                    Create(plane_x),
                    Create(plane_y),
                    FadeIn(lbl_x, lbl_y),
                    Create(unit_circle),
                    FadeIn(rad_lbl),
                    FadeIn(gauge_bg, gauge_title),
                    Create(ceil_line),
                    FadeIn(ceil_lbl),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("f1_2b_spike"):
                # Normal gradient arrow (norm = 0.65, angle = 34 deg)
                theta = math.radians(34.0)
                dir_vec = np.array([math.cos(theta), math.sin(theta), 0.0])

                norm_tr = ValueTracker(0.65)

                grad_arrow = always_redraw(
                    lambda: Arrow(
                        origin_pt,
                        origin_pt + dir_vec * (norm_tr.get_value() * scale_unit),
                        buff=0.0,
                        color=C_RED if norm_tr.get_value() > 1.05 else C_GREEN,
                        stroke_width=4.0,
                        max_tip_length_to_length_ratio=0.14,
                    )
                )
                gauge_bar = always_redraw(
                    lambda: Rectangle(
                        width=0.91,
                        height=max(0.06, (norm_tr.get_value() / 3.5) * gauge_max_h),
                        fill_color=C_RED if norm_tr.get_value() > 1.05 else C_GREEN,
                        fill_opacity=0.88,
                        stroke_width=0.0,
                    ).move_to(
                        [
                            gauge_x,
                            gauge_bot + max(0.06, (norm_tr.get_value() / 3.5) * gauge_max_h) / 2.0,
                            0.0,
                        ]
                    )
                )
                norm_readout = always_redraw(
                    lambda: MathTex(
                        rf"{norm_tr.get_value():.2f}",
                        font_size=24,
                        color=C_RED if norm_tr.get_value() > 1.05 else C_GREEN,
                    ).move_to([gauge_x, gauge_bot - 0.34, 0.0])
                )

                safe_note = MathTex(r"\text{Safe batch: } \|g\|_2 \le 1.0", font_size=23, color=C_GREEN)
                safe_note.move_to([3.55, 2.52, 0.0])

                self.play(
                    FadeIn(grad_arrow),
                    FadeIn(gauge_bar),
                    FadeIn(norm_readout),
                    FadeIn(safe_note),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("f1_2c_shock"):
                spike_note = MathTex(r"\text{Spike! } \|g\|_2 = 3.20 > 1.0", font_size=23, color=C_RED)
                spike_note.move_to([3.55, 2.52, 0.0])
                self.play(
                    norm_tr.animate.set_value(3.20),
                    FadeOut(safe_note),
                    FadeIn(spike_note),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.00),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Uniform Rescaling Preserves Direction
        # -------------------------------------------------------------------
        with self.chapter(
            "Uniform Rescaling Preserves Direction",
            "Global scaling by 1.0 / ||g|| shrinks length onto the unit circle without rotating direction.",
            slug="ch3_rescale",
        ):
            with self.microbeat("f1_3a_coord_trap"):
                # Show naive coordinate box [-1, 1]^2 and bent arrow
                coord_box = DashedVMobject(
                    Rectangle(
                        width=2 * scale_unit,
                        height=2 * scale_unit,
                        color=C_GOLD,
                        stroke_width=1.6,
                    ).move_to(origin_pt),
                    num_dashes=32,
                )
                bent_arrow = Arrow(
                    origin_pt,
                    origin_pt + np.array([1.0, 1.0, 0.0]) * scale_unit,
                    buff=0.0,
                    color=C_GOLD,
                    stroke_width=3.0,
                    max_tip_length_to_length_ratio=0.16,
                )
                trap_lbl = MathTex(r"\text{Coord clip bends } \theta!", font_size=21, color=C_GOLD)
                trap_lbl.move_to(origin_pt + np.array([1.05, 1.98, 0.0]))

                self.play(
                    Create(coord_box),
                    GrowArrow(bent_arrow),
                    FadeIn(trap_lbl),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("f1_3b_uniform"):
                scale_eq = _code_box(
                    r"s = \frac{1.0}{\|g\|_2} = \frac{1.0}{3.20} = 0.3125",
                    color=C_YELLOW,
                    font_size=23,
                ).move_to([3.55, 2.50, 0.0])
                # Keep red ghost of unclipped arrow
                ghost_arrow = Arrow(
                    origin_pt,
                    origin_pt + dir_vec * (3.20 * scale_unit),
                    buff=0.0,
                    color=C_RED_D,
                    stroke_width=2.2,
                    stroke_opacity=0.65,
                    max_tip_length_to_length_ratio=0.10,
                )
                self.add(ghost_arrow)

                self.play(
                    FadeOut(coord_box, bent_arrow, trap_lbl),
                    FadeOut(spike_note),
                    FadeIn(scale_eq),
                    run_time=self.cue_time(0.75, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("f1_3c_circle"):
                angle_arc = Arc(
                    radius=0.52,
                    start_angle=0.0,
                    angle=theta,
                    arc_center=origin_pt,
                    color=C_YELLOW,
                    stroke_width=2.0,
                )
                angle_lbl = MathTex(r"\theta\text{ intact}", font_size=20, color=C_YELLOW)
                angle_lbl.move_to(origin_pt + np.array([1.72, 0.28, 0.0]))

                self.play(
                    norm_tr.animate.set_value(1.0),
                    Create(angle_arc),
                    FadeIn(angle_lbl),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.00),
                    rate_func=smooth,
                )

            ch23_group = VGroup(
                plane_x,
                plane_y,
                lbl_x,
                lbl_y,
                unit_circle,
                rad_lbl,
                gauge_bg,
                gauge_title,
                ceil_line,
                ceil_lbl,
                grad_arrow,
                gauge_bar,
                norm_readout,
                scale_eq,
                ghost_arrow,
                angle_arc,
                angle_lbl,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: One In-Place Call and Diagnostics
        # -------------------------------------------------------------------
        with self.chapter(
            "One In-Place Call and Diagnostics",
            "clip_grad_norm_(model.parameters(), 1.0) rescales in place and returns the pre-clip norm.",
            slug="ch4_diagnostics",
        ):
            with self.microbeat("f1_4a_call"):
                hdr4 = MathTex(r"\text{PyTorch In-Place Call \& Norm Logging}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.25, lo=0.22, hi=0.45))

                # Clear dynamic redraws cleanly
                grad_arrow.clear_updaters()
                gauge_bar.clear_updaters()
                norm_readout.clear_updaters()

                code_card = _code_box(
                    r"\texttt{norm = torch.nn.utils.clip\_grad\_norm\_(model.parameters(), 1.0)}",
                    color=C_TEAL,
                    font_size=23,
                    pad_x=0.55,
                    pad_y=0.30,
                ).move_to([0.0, 2.25, 0.0])

                self.play(
                    FadeOut(ch23_group),
                    FadeIn(code_card, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("f1_4b_return"):
                axes = Axes(
                    x_range=[0, 12, 2],
                    y_range=[0, 3.6, 1.0],
                    x_length=9.2,
                    y_length=3.3,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                ).move_to([0.0, -0.65, 0.0])

                x_lbl = MathTex(r"\text{Training Step}", font_size=21, color=C_GREY).next_to(axes.x_axis, DOWN, buff=0.22)
                y_lbl = MathTex(r"\texttt{norm}", font_size=22, color=C_SILVER).next_to(axes.y_axis, UP, buff=0.14)

                clip_line = DashedLine(
                    axes.c2p(0, 1.0),
                    axes.c2p(12, 1.0),
                    color=C_TEAL,
                    stroke_width=1.8,
                )
                clip_lbl = MathTex(r"\text{clip ceiling } 1.0", font_size=20, color=C_TEAL)
                clip_lbl.next_to(clip_line, RIGHT, buff=0.12)

                steps_x = list(range(1, 12))
                pre_norms = [0.82, 0.74, 0.91, 2.85, 0.68, 0.79, 0.85, 3.20, 0.72, 0.66, 0.61]

                pre_bars = VGroup()
                for sx, val in zip(steps_x, pre_norms):
                    p0 = axes.c2p(sx, 0)
                    p1 = axes.c2p(sx, val)
                    h = max(0.05, p1[1] - p0[1])
                    col = C_RED if val > 1.0 else C_BLUE
                    b = Rectangle(
                        width=0.38,
                        height=h,
                        fill_color=lerp_hex("#000000", col, 0.72),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.3,
                    ).move_to([p0[0], p0[1] + h / 2.0, 0.0])
                    pre_bars.add(b)

                self.play(
                    Create(axes),
                    FadeIn(x_lbl, y_lbl),
                    Create(clip_line),
                    FadeIn(clip_lbl),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in pre_bars], lag_ratio=0.06),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("f1_4c_summary"):
                # Highlight the two clipped spike caps with crisp green markers
                cap_dots = VGroup(
                    Dot(axes.c2p(4, 1.0), color=C_GREEN, radius=0.08),
                    Dot(axes.c2p(8, 1.0), color=C_GREEN, radius=0.08),
                )
                spike_call = MathTex(r"\text{logged pre-clip } \texttt{norm}", font_size=20, color=C_RED)
                spike_call.next_to(pre_bars[7], RIGHT, buff=0.18).align_to(pre_bars[7], UP)

                foot = MathTex(
                    r"\text{Protects weights from shock} \;\;|\;\; \text{Logs pre-clip health}",
                    font_size=23,
                    color=C_GREEN,
                ).move_to([0.0, -3.05, 0.0])

                self.play(
                    FadeIn(cap_dots, scale=1.4),
                    FadeIn(spike_call, shift=LEFT * 0.10),
                    FadeIn(foot, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.80),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 9:f2 — get_lr: linear warmup, and a floor at the end
# ===========================================================================
class Step9F2(BeatScene):
    step_id = "9:f2"
    step_title = "get_lr: linear warmup, and a floor at the end"

    NARRATION = [
        # Chapter 1: Why Not Constant Learning Rate?
        {
            "id": "f2_1a_axes",
            "narration": "GPT three does not train with a fixed learning rate; instead, get lr shapes the step size across training iterations.",
            "pause": 0.25,
        },
        {
            "id": "f2_1b_step0",
            "narration": "Starting at full peak rate on step zero would hit random weights with noisy gradients and destabilize Adam's variance estimates.",
            "pause": 0.25,
        },
        {
            "id": "f2_1c_goal",
            "narration": "So we divide training into three regions: a linear warmup up to step ten, a decay window to step fifty, and a floor after that.",
            "pause": 0.35,
        },
        # Chapter 2: The Linear Warmup Ramp
        {
            "id": "f2_2a_formula",
            "narration": "Whenever iteration it is strictly less than warmup steps, we return max lr times it plus one divided by warmup steps.",
            "pause": 0.25,
        },
        {
            "id": "f2_2b_plus1",
            "narration": "That plus one term matters: at iteration zero the learning rate starts at one tenth of max lr instead of wasting step zero at zero.",
            "pause": 0.25,
        },
        {
            "id": "f2_2c_ramp",
            "narration": "As it climbs from zero through four to nine, the rate rises linearly from six e minus five to three e minus four and hits peak max lr at ten.",
            "pause": 0.35,
        },
        # Chapter 3: The Flat Floor After max_steps
        {
            "id": "f2_3a_floor_branch",
            "narration": "Next we handle the far right end of the schedule: whenever it is greater than max steps, we return min lr.",
            "pause": 0.25,
        },
        {
            "id": "f2_3b_ten_pct",
            "narration": "Following the GPT three paper, min lr is set to ten percent of max lr, which is six e minus five.",
            "pause": 0.25,
        },
        {
            "id": "f2_3c_flat",
            "narration": "Past step fifty, such as at iteration sixty, the schedule holds steady on this flat floor rather than dropping all the way to zero.",
            "pause": 0.35,
        },
        # Chapter 4: The Middle Gap Ready for Cosine
        {
            "id": "f2_4a_gap",
            "narration": "With both bookends locked in place, we have defined the exact boundaries of the middle decay region from step ten to step fifty.",
            "pause": 0.25,
        },
        {
            "id": "f2_4b_endpoints",
            "narration": "At the left boundary the rate sits at max lr six e minus four, and at the right boundary it lands at min lr six e minus five.",
            "pause": 0.25,
        },
        {
            "id": "f2_4c_ready",
            "narration": "All that remains is connecting those two endpoints smoothly with a cosine decay curve in the very next step.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # Shared coordinate axes: x = it in [0, 65], y = lr in [0, 7] (in units of 1e-4)
        axes = Axes(
            x_range=[0, 65, 10],
            y_range=[0, 7.2, 2],
            x_length=9.6,
            y_length=4.1,
            axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
        ).move_to([-0.25, -0.55, 0.0])

        x_lbl = MathTex(r"\texttt{it}", font_size=24, color=C_SILVER).next_to(axes.x_axis, RIGHT, buff=0.16)
        y_lbl = MathTex(r"\texttt{lr}\;(\times 10^{-4})", font_size=22, color=C_SILVER).next_to(axes.y_axis, UP, buff=0.14)

        max_line = DashedLine(axes.c2p(0, 6.0), axes.c2p(65, 6.0), color=C_GOLD, stroke_width=1.4)
        max_lbl = MathTex(r"\texttt{max\_lr} = 6\times 10^{-4}", font_size=20, color=C_GOLD).next_to(max_line, LEFT, buff=0.12)
        min_line = DashedLine(axes.c2p(0, 0.6), axes.c2p(65, 0.6), color=C_TEAL, stroke_width=1.4)
        min_lbl = MathTex(r"\texttt{min\_lr} = 6\times 10^{-5}", font_size=20, color=C_TEAL).next_to(min_line, LEFT, buff=0.12)

        v_warm = DashedLine(axes.c2p(10, 0), axes.c2p(10, 6.8), color=C_BLUE, stroke_width=1.5)
        v_warm_lbl = MathTex(r"10", font_size=21, color=C_BLUE).next_to(axes.c2p(10, 0), DOWN, buff=0.14)
        v_max = DashedLine(axes.c2p(50, 0), axes.c2p(50, 6.8), color=C_TEAL, stroke_width=1.5)
        v_max_lbl = MathTex(r"50", font_size=21, color=C_TEAL).next_to(axes.c2p(50, 0), DOWN, buff=0.14)

        # -------------------------------------------------------------------
        # CHAPTER 1: Why Not Constant Learning Rate?
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Not Constant Learning Rate?",
            "Three piecewise regions protect early Adam steps and maintain a 10% floor.",
            slug="ch1_axes",
        ):
            with self.microbeat("f2_1a_axes"):
                hdr = MathTex(r"\texttt{get\_lr(it)}: \text{ Warmup \& Floor}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.28, lo=0.25, hi=0.50))
                self.set_shape_badge(r"\texttt{warmup}=10,\; \texttt{max\_steps}=50", color=C_GREY, run_time=0.25)

                self.play(
                    Create(axes),
                    FadeIn(x_lbl, y_lbl),
                    Create(max_line),
                    FadeIn(max_lbl),
                    Create(min_line),
                    FadeIn(min_lbl),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("f2_1b_step0"):
                const_line = Line(axes.c2p(0, 6.0), axes.c2p(14, 6.0), color=C_RED, stroke_width=3.2)
                spike_dot = Dot(axes.c2p(0, 6.0), color=C_RED, radius=0.09)
                warn_lbl = MathTex(r"\text{Step 0 shock at full } \texttt{max\_lr}!", font_size=21, color=C_RED)
                warn_lbl.next_to(axes.c2p(7, 6.0), UP, buff=0.16)

                self.play(
                    Create(const_line),
                    FadeIn(spike_dot, scale=1.3),
                    FadeIn(warn_lbl, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.74, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("f2_1c_goal"):
                reg1_lbl = MathTex(r"\text{1. Warmup}", font_size=21, color=C_BLUE).move_to(axes.c2p(5, 6.65))
                reg2_lbl = MathTex(r"\text{2. Decay Region}", font_size=21, color=C_GREY).move_to(axes.c2p(30, 6.65))
                reg3_lbl = MathTex(r"\text{3. Floor}", font_size=21, color=C_TEAL).move_to(axes.c2p(57.5, 6.65))

                self.play(
                    FadeOut(const_line, spike_dot, warn_lbl),
                    Create(v_warm),
                    Create(v_max),
                    FadeIn(v_warm_lbl, v_max_lbl),
                    LaggedStart(FadeIn(reg1_lbl), FadeIn(reg2_lbl), FadeIn(reg3_lbl), lag_ratio=0.18),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: The Linear Warmup Ramp
        # -------------------------------------------------------------------
        with self.chapter(
            "The Linear Warmup Ramp",
            "if it < warmup_steps: return max_lr * (it + 1) / warmup_steps",
            slug="ch2_warmup",
        ):
            with self.microbeat("f2_2a_formula"):
                warm_box = _code_box(
                    r"\texttt{if it < 10: return max\_lr * (it + 1) / 10}",
                    color=C_BLUE,
                    font_size=23,
                ).move_to([0.2, 2.38, 0.0])
                self.play(
                    FadeIn(warm_box, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.70, lo=0.40, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("f2_2b_plus1"):
                d0 = Dot(axes.c2p(0, 0.6), color=C_YELLOW, radius=0.085)
                d0_zero = Dot(axes.c2p(0, 0.0), color=C_RED_D, radius=0.065)
                d0_lbl = MathTex(r"\texttt{it}=0 \Rightarrow 6\times 10^{-5}\;(\neq 0)", font_size=20, color=C_YELLOW)
                d0_lbl.next_to(d0, RIGHT + UP * 0.25, buff=0.18)

                self.play(
                    FadeIn(d0_zero),
                    FadeIn(d0, scale=1.4),
                    FadeIn(d0_lbl, shift=RIGHT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.40, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("f2_2c_ramp"):
                # Warmup line from (0, 0.6) to (9, 6.0) and meeting (10, 6.0)
                ramp_line = Line(axes.c2p(0, 0.6), axes.c2p(9, 6.0), color=C_BLUE, stroke_width=3.8)
                ramp_top = Line(axes.c2p(9, 6.0), axes.c2p(10, 6.0), color=C_BLUE, stroke_width=3.8)
                d4 = Dot(axes.c2p(4, 3.0), color=C_BLUE, radius=0.075)
                d4_lbl = MathTex(r"\texttt{it}=4:\; 3\times 10^{-4}", font_size=19, color=C_BLUE).next_to(d4, RIGHT, buff=0.14)
                d10 = Dot(axes.c2p(10, 6.0), color=C_GOLD, radius=0.085)

                self.play(
                    FadeOut(d0_zero),
                    Create(ramp_line),
                    Create(ramp_top),
                    FadeIn(d4, d4_lbl, d10),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: The Flat Floor After max_steps
        # -------------------------------------------------------------------
        with self.chapter(
            "The Flat Floor After max_steps",
            "if it > max_steps: return min_lr (10% of max_lr).",
            slug="ch3_floor",
        ):
            with self.microbeat("f2_3a_floor_branch"):
                floor_box = _code_box(
                    r"\texttt{if it > 50: return min\_lr}",
                    color=C_TEAL,
                    font_size=23,
                ).move_to([0.2, 2.38, 0.0])
                self.play(
                    FadeOut(warm_box, d0_lbl, d4_lbl),
                    FadeIn(floor_box, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.70, lo=0.40, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("f2_3b_ten_pct"):
                pct_note = MathTex(r"\texttt{min\_lr} = 0.1 \times \texttt{max\_lr} = 6\times 10^{-5}", font_size=21, color=C_TEAL)
                pct_note.move_to(axes.c2p(30, 1.85))
                self.play(
                    FadeIn(pct_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("f2_3c_flat"):
                floor_seg = Line(axes.c2p(50, 0.6), axes.c2p(65, 0.6), color=C_TEAL, stroke_width=3.8)
                d50 = Dot(axes.c2p(50, 0.6), color=C_TEAL, radius=0.085)
                d60 = Dot(axes.c2p(60, 0.6), color=C_YELLOW, radius=0.085)
                d60_lbl = MathTex(r"\texttt{it}=60:\; 6\times 10^{-5}", font_size=19, color=C_YELLOW)
                d60_lbl.next_to(d60, UP, buff=0.16)

                self.play(
                    Create(floor_seg),
                    FadeIn(d50, d60, d60_lbl),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: The Middle Gap Ready for Cosine
        # -------------------------------------------------------------------
        with self.chapter(
            "The Middle Gap Ready for Cosine",
            "Endpoints (10, max_lr) and (50, min_lr) frame the cosine decay window.",
            slug="ch4_gap",
        ):
            with self.microbeat("f2_4a_gap"):
                p_bl = axes.c2p(10, 0.0)
                p_tr = axes.c2p(50, 6.2)
                mid_shade = Rectangle(
                    width=p_tr[0] - p_bl[0],
                    height=p_tr[1] - p_bl[1],
                    fill_color=C_PURPLE,
                    fill_opacity=0.10,
                    stroke_color=C_PURPLE,
                    stroke_width=1.2,
                ).move_to([(p_bl[0] + p_tr[0]) / 2.0, (p_bl[1] + p_tr[1]) / 2.0, 0.0])

                self.play(
                    FadeOut(floor_box, pct_note, d60_lbl),
                    FadeIn(mid_shade),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("f2_4b_endpoints"):
                ep_left = MathTex(r"(10,\; 6\times 10^{-4})", font_size=20, color=C_GOLD).next_to(d10, UR, buff=0.12)
                ep_right = MathTex(r"(50,\; 6\times 10^{-5})", font_size=20, color=C_TEAL).next_to(d50, UP, buff=0.22).shift(RIGHT * 0.65)
                self.play(
                    FadeIn(ep_left, shift=DOWN * 0.08),
                    FadeIn(ep_right, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("f2_4c_ready"):
                cos_preview = DashedVMobject(
                    axes.plot(
                        lambda x: 0.6 + 0.5 * (1.0 + math.cos(math.pi * (x - 10.0) / 40.0)) * (6.0 - 0.6),
                        x_range=[10, 50],
                        color=C_PURPLE,
                        stroke_width=3.0,
                    ),
                    num_dashes=28,
                )
                next_lbl = MathTex(r"\text{Next: Cosine Decay (Step 9:f3)}", font_size=23, color=C_PURPLE)
                next_lbl.move_to(axes.c2p(35, 5.15))

                self.play(
                    Create(cos_preview),
                    FadeIn(next_lbl, shift=UP * 0.10),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 9:f3 — get_lr: cosine decay from max_lr to min_lr
# ===========================================================================
class Step9F3(BeatScene):
    step_id = "9:f3"
    step_title = "get_lr: cosine decay from max_lr to min_lr"

    NARRATION = [
        # Chapter 1: Normalizing Progress to [0, 1]
        {
            "id": "f3_1a_window",
            "narration": "Between warmup steps and max steps, we want the learning rate to glide smoothly from max lr down to min lr.",
            "pause": 0.25,
        },
        {
            "id": "f3_1b_ratio",
            "narration": "First we map the iteration index onto a normalized decay ratio from zero to one by subtracting warmup steps and dividing by the span.",
            "pause": 0.25,
        },
        {
            "id": "f3_1c_bounds",
            "narration": "Iteration ten maps to zero, halfway at iteration thirty maps to zero point five, and iteration fifty lands cleanly at one.",
            "pause": 0.35,
        },
        # Chapter 2: Unit Circle Projection to Cosine
        {
            "id": "f3_2a_circle",
            "narration": "Now multiply decay ratio by pi to sweep an angle across the upper half of a unit circle from zero to pi radians.",
            "pause": 0.25,
        },
        {
            "id": "f3_2b_sweep",
            "narration": "Projecting that point onto the horizontal axis gives cosine of pi times r, moving smoothly from plus one down to minus one.",
            "pause": 0.25,
        },
        {
            "id": "f3_2c_shift",
            "narration": "Adding one and multiplying by zero point five rescales that horizontal projection into coeff, an S shaped curve from one down to zero.",
            "pause": 0.35,
        },
        # Chapter 3: Blending Between max_lr and min_lr
        {
            "id": "f3_3a_lerp",
            "narration": "Finally we interpolate between the two bounds: min lr plus coeff times max lr minus min lr.",
            "pause": 0.25,
        },
        {
            "id": "f3_3b_mid",
            "narration": "At step ten coeff is one giving max lr, at step thirty coeff is one half giving three point three e minus four, and at step fifty we hit min lr.",
            "pause": 0.25,
        },
        {
            "id": "f3_3c_shape",
            "narration": "Notice the derivative of cosine: it starts gently near the peak, descends fastest in the middle, and lands softly at the floor.",
            "pause": 0.35,
        },
        # Chapter 4: Complete GPT-3 Schedule
        {
            "id": "f3_4a_complete",
            "narration": "Joining the linear warmup, the cosine decay, and the flat floor completes the exact GPT three learning rate schedule.",
            "pause": 0.25,
        },
        {
            "id": "f3_4b_compare",
            "narration": "Compared to a straight linear drop, cosine decay spends more budget near high learning rates early and settles gently at the end.",
            "pause": 0.25,
        },
        {
            "id": "f3_4c_summary",
            "narration": "Four clean lines of math turn a single integer iteration counter into a smooth, battle tested training schedule.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Normalizing Progress to [0, 1]
        # -------------------------------------------------------------------
        with self.chapter(
            "Normalizing Progress to [0, 1]",
            "decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps) in [0, 1].",
            slug="ch1_ratio",
        ):
            with self.microbeat("f3_1a_window"):
                hdr = MathTex(r"\text{Cosine Decay: } \texttt{decay\_ratio} \in [0, 1]", font_size=34, color=C_PURPLE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.28, lo=0.25, hi=0.50))
                self.set_shape_badge(r"\texttt{warmup}=10,\; \texttt{max}=50", color=C_GREY, run_time=0.25)

                it_bar = Line([-4.6, 1.35, 0.0], [4.6, 1.35, 0.0], color=C_BLUE, stroke_width=3.5)
                it_ticks = VGroup(
                    Line([-4.6, 1.18, 0.0], [-4.6, 1.52, 0.0], color=C_BLUE, stroke_width=2.2),
                    Line([0.0, 1.18, 0.0], [0.0, 1.52, 0.0], color=C_BLUE, stroke_width=2.2),
                    Line([4.6, 1.18, 0.0], [4.6, 1.52, 0.0], color=C_BLUE, stroke_width=2.2),
                )
                it_lbls = VGroup(
                    MathTex(r"\texttt{it}=10", font_size=22, color=C_BLUE).next_to(it_ticks[0], UP, buff=0.14),
                    MathTex(r"\texttt{it}=30", font_size=22, color=C_BLUE).next_to(it_ticks[1], UP, buff=0.14),
                    MathTex(r"\texttt{it}=50", font_size=22, color=C_BLUE).next_to(it_ticks[2], UP, buff=0.14),
                )
                self.play(
                    Create(it_bar),
                    Create(it_ticks),
                    FadeIn(it_lbls),
                    run_time=self.cue_time(0.75, lo=0.40, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("f3_1b_ratio"):
                ratio_eq = _code_box(
                    r"\texttt{decay\_ratio} = \frac{\texttt{it} - 10}{50 - 10}",
                    color=C_GOLD,
                    font_size=25,
                ).move_to([0.0, 0.05, 0.0])

                r_bar = Line([-4.6, -1.35, 0.0], [4.6, -1.35, 0.0], color=C_PURPLE, stroke_width=3.5)
                r_ticks = VGroup(
                    Line([-4.6, -1.52, 0.0], [-4.6, -1.18, 0.0], color=C_PURPLE, stroke_width=2.2),
                    Line([0.0, -1.52, 0.0], [0.0, -1.18, 0.0], color=C_PURPLE, stroke_width=2.2),
                    Line([4.6, -1.52, 0.0], [4.6, -1.18, 0.0], color=C_PURPLE, stroke_width=2.2),
                )
                r_lbls = VGroup(
                    MathTex(r"r = 0.0", font_size=22, color=C_PURPLE).next_to(r_ticks[0], DOWN, buff=0.14),
                    MathTex(r"r = 0.5", font_size=22, color=C_PURPLE).next_to(r_ticks[1], DOWN, buff=0.14),
                    MathTex(r"r = 1.0", font_size=22, color=C_PURPLE).next_to(r_ticks[2], DOWN, buff=0.14),
                )
                self.play(
                    FadeIn(ratio_eq, shift=DOWN * 0.10),
                    Create(r_bar),
                    Create(r_ticks),
                    FadeIn(r_lbls),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("f3_1c_bounds"):
                r_tr = ValueTracker(0.0)
                dot_it = always_redraw(lambda: Dot([-4.6 + 9.2 * r_tr.get_value(), 1.35, 0.0], color=C_YELLOW, radius=0.095))
                dot_r = always_redraw(lambda: Dot([-4.6 + 9.2 * r_tr.get_value(), -1.35, 0.0], color=C_YELLOW, radius=0.095))
                assert_lbl = MathTex(r"\texttt{assert } 0 \le r \le 1", font_size=22, color=C_GREEN).move_to([0.0, -2.55, 0.0])

                self.add(dot_it, dot_r)
                self.play(
                    r_tr.animate.set_value(1.0),
                    FadeIn(assert_lbl),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.00),
                    rate_func=smooth,
                )
                dot_it.clear_updaters()
                dot_r.clear_updaters()

            ch1_grp = VGroup(it_bar, it_ticks, it_lbls, ratio_eq, r_bar, r_ticks, r_lbls, dot_it, dot_r, assert_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: Unit Circle Projection to Cosine
        # -------------------------------------------------------------------
        with self.chapter(
            "Unit Circle Projection to Cosine",
            "Sweeping angle pi * r along the upper unit circle projects cos(pi * r) into coeff in [1, 0].",
            slug="ch2_unit_circle",
        ):
            with self.microbeat("f3_2a_circle"):
                hdr2 = MathTex(r"\texttt{coeff} = \tfrac{1}{2}\bigl(1 + \cos(\pi r)\bigr)", font_size=34, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.48))

                c_center = np.array([-3.35, -0.35, 0.0])
                rad = 1.65
                circle = Circle(radius=rad, color=C_DIM, stroke_width=1.8).move_to(c_center)
                upper_arc = Arc(radius=rad, start_angle=0.0, angle=math.pi, arc_center=c_center, color=C_BLUE, stroke_width=2.8)
                c_x = Line(c_center + LEFT * (rad + 0.35), c_center + RIGHT * (rad + 0.35), color=C_GREY, stroke_width=1.4)
                c_y = Line(c_center + DOWN * (rad + 0.25), c_center + UP * (rad + 0.35), color=C_GREY, stroke_width=1.4)
                lbl_p1 = MathTex(r"+1", font_size=20, color=C_TEAL).next_to(c_center + RIGHT * rad, DOWN + RIGHT * 0.2, buff=0.10)
                lbl_m1 = MathTex(r"-1", font_size=20, color=C_RED).next_to(c_center + LEFT * rad, DOWN + LEFT * 0.2, buff=0.10)
                circle_title = MathTex(r"\theta = \pi r \in [0, \pi]", font_size=22, color=C_BLUE).move_to(c_center + UP * (rad + 0.58))

                coeff_axes = Axes(
                    x_range=[0, 1.05, 0.5],
                    y_range=[0, 1.15, 0.5],
                    x_length=5.1,
                    y_length=3.3,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                ).move_to([2.65, -0.35, 0.0])
                cx_lbl = MathTex(r"r", font_size=23, color=C_PURPLE).next_to(coeff_axes.x_axis, RIGHT, buff=0.14)
                cy_lbl = MathTex(r"\texttt{coeff}", font_size=23, color=C_TEAL).next_to(coeff_axes.y_axis, UP, buff=0.12)
                c1_lbl = MathTex(r"1.0", font_size=19, color=C_SILVER).next_to(coeff_axes.c2p(0, 1.0), LEFT, buff=0.12)
                c0_lbl = MathTex(r"0.0", font_size=19, color=C_SILVER).next_to(coeff_axes.c2p(0, 0.0), LEFT, buff=0.12)

                self.play(
                    FadeOut(ch1_grp),
                    Create(circle),
                    Create(upper_arc),
                    Create(c_x),
                    Create(c_y),
                    FadeIn(lbl_p1, lbl_m1, circle_title),
                    Create(coeff_axes),
                    FadeIn(cx_lbl, cy_lbl, c1_lbl, c0_lbl),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("f3_2b_sweep"):
                sweep = ValueTracker(0.0)

                rad_vec = always_redraw(
                    lambda: Line(
                        c_center,
                        c_center + np.array([math.cos(math.pi * sweep.get_value()), math.sin(math.pi * sweep.get_value()), 0.0]) * rad,
                        color=C_YELLOW,
                        stroke_width=3.0,
                    )
                )
                proj_line = always_redraw(
                    lambda: DashedLine(
                        c_center + np.array([math.cos(math.pi * sweep.get_value()), math.sin(math.pi * sweep.get_value()), 0.0]) * rad,
                        c_center + np.array([math.cos(math.pi * sweep.get_value()), 0.0, 0.0]) * rad,
                        color=C_GOLD,
                        stroke_width=1.8,
                    )
                )
                circ_dot = always_redraw(
                    lambda: Dot(
                        c_center + np.array([math.cos(math.pi * sweep.get_value()), math.sin(math.pi * sweep.get_value()), 0.0]) * rad,
                        color=C_YELLOW,
                        radius=0.085,
                    )
                )
                x_proj_dot = always_redraw(
                    lambda: Dot(
                        c_center + np.array([math.cos(math.pi * sweep.get_value()), 0.0, 0.0]) * rad,
                        color=C_GOLD,
                        radius=0.08,
                    )
                )
                cos_trace = always_redraw(
                    lambda: coeff_axes.plot(
                        lambda x: 0.5 * (1.0 + math.cos(math.pi * x)),
                        x_range=[0.0, max(0.005, sweep.get_value())],
                        color=C_TEAL,
                        stroke_width=3.6,
                    )
                )
                curve_dot = always_redraw(
                    lambda: Dot(
                        coeff_axes.c2p(sweep.get_value(), 0.5 * (1.0 + math.cos(math.pi * sweep.get_value()))),
                        color=C_YELLOW,
                        radius=0.085,
                    )
                )

                self.add(rad_vec, proj_line, circ_dot, x_proj_dot, cos_trace, curve_dot)
                self.play(
                    sweep.animate.set_value(0.5),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("f3_2c_shift"):
                shift_note = MathTex(
                    r"\cos(\pi r) \in [+1, -1] \;\longrightarrow\; \tfrac{1}{2}(1 + \cos(\pi r)) \in [1, 0]",
                    font_size=22,
                    color=C_GOLD,
                ).move_to([0.0, -2.85, 0.0])

                self.play(
                    sweep.animate.set_value(1.0),
                    FadeIn(shift_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.00),
                    rate_func=smooth,
                )
                for m in (rad_vec, proj_line, circ_dot, x_proj_dot, cos_trace, curve_dot):
                    m.clear_updaters()

            ch2_grp = VGroup(
                circle,
                upper_arc,
                c_x,
                c_y,
                lbl_p1,
                lbl_m1,
                circle_title,
                coeff_axes,
                cx_lbl,
                cy_lbl,
                c1_lbl,
                c0_lbl,
                rad_vec,
                proj_line,
                circ_dot,
                x_proj_dot,
                cos_trace,
                curve_dot,
                shift_note,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: Blending Between max_lr and min_lr
        # -------------------------------------------------------------------
        with self.chapter(
            "Blending Between max_lr and min_lr",
            "return min_lr + coeff * (max_lr - min_lr) maps [1, 0] smoothly to [6e-4, 6e-5].",
            slug="ch3_blend",
        ):
            full_axes = Axes(
                x_range=[0, 65, 10],
                y_range=[0, 7.2, 2],
                x_length=9.6,
                y_length=4.0,
                axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
            ).move_to([-0.20, -0.58, 0.0])

            fx_lbl = MathTex(r"\texttt{it}", font_size=23, color=C_SILVER).next_to(full_axes.x_axis, RIGHT, buff=0.14)
            fy_lbl = MathTex(r"\texttt{lr}\;(\times 10^{-4})", font_size=22, color=C_SILVER).next_to(full_axes.y_axis, UP, buff=0.12)

            warm_curve = VGroup(
                Line(full_axes.c2p(0, 0.6), full_axes.c2p(9, 6.0), color=C_BLUE, stroke_width=3.6),
                Line(full_axes.c2p(9, 6.0), full_axes.c2p(10, 6.0), color=C_BLUE, stroke_width=3.6),
            )
            cos_curve = full_axes.plot(
                lambda x: 0.6 + 0.5 * (1.0 + math.cos(math.pi * (x - 10.0) / 40.0)) * (6.0 - 0.6),
                x_range=[10, 50],
                color=C_PURPLE,
                stroke_width=4.0,
            )
            floor_curve = Line(full_axes.c2p(50, 0.6), full_axes.c2p(65, 0.6), color=C_TEAL, stroke_width=3.6)

            with self.microbeat("f3_3a_lerp"):
                hdr3 = MathTex(r"\texttt{lr} = \texttt{min\_lr} + \texttt{coeff}\cdot(\texttt{max\_lr} - \texttt{min\_lr})", font_size=31, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.48))

                self.play(
                    FadeOut(ch2_grp),
                    Create(full_axes),
                    FadeIn(fx_lbl, fy_lbl),
                    Create(cos_curve),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("f3_3b_mid"):
                p10 = Dot(full_axes.c2p(10, 6.0), color=C_GOLD, radius=0.085)
                p30 = Dot(full_axes.c2p(30, 3.3), color=C_YELLOW, radius=0.085)
                p50 = Dot(full_axes.c2p(50, 0.6), color=C_TEAL, radius=0.085)

                l10 = MathTex(r"\texttt{it}=10:\; 6.0\times 10^{-4}", font_size=19, color=C_GOLD).next_to(p10, UR, buff=0.12)
                l30 = MathTex(r"\texttt{it}=30:\; 3.3\times 10^{-4}", font_size=19, color=C_YELLOW).next_to(p30, UR, buff=0.14)
                l50 = MathTex(r"\texttt{it}=50:\; 6.0\times 10^{-5}", font_size=19, color=C_TEAL).next_to(p50, UP + RIGHT * 0.25, buff=0.14)

                self.play(
                    LaggedStart(
                        FadeIn(p10, l10),
                        FadeIn(p30, l30),
                        FadeIn(p50, l50),
                        lag_ratio=0.22,
                    ),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("f3_3c_shape"):
                # Short tangent slope segments illustrating gentle start, fast middle, soft landing
                t_start = Line(full_axes.c2p(10, 6.0), full_axes.c2p(16, 6.0), color=C_GREEN, stroke_width=2.6)
                t_mid = Line(full_axes.c2p(26, 4.15), full_axes.c2p(34, 2.45), color=C_RED, stroke_width=2.6)
                t_end = Line(full_axes.c2p(44, 0.6), full_axes.c2p(50, 0.6), color=C_GREEN, stroke_width=2.6)

                self.play(
                    Create(t_start),
                    Create(t_mid),
                    Create(t_end),
                    run_time=self.cue_time(0.74, lo=0.40, hi=1.75),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Complete GPT-3 Schedule
        # -------------------------------------------------------------------
        with self.chapter(
            "Complete GPT-3 Schedule",
            "Warmup + cosine decay + 10% floor delivers smooth, stable convergence.",
            slug="ch4_complete",
        ):
            with self.microbeat("f3_4a_complete"):
                hdr4 = MathTex(r"\text{Complete GPT-3 Learning Rate Schedule}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.25, lo=0.22, hi=0.45))

                self.play(
                    FadeOut(t_start, t_mid, t_end),
                    Create(warm_curve),
                    Create(floor_curve),
                    run_time=self.cue_time(0.74, lo=0.40, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("f3_4b_compare"):
                lin_ref = DashedLine(
                    full_axes.c2p(10, 6.0),
                    full_axes.c2p(50, 0.6),
                    color=C_GREY,
                    stroke_width=1.8,
                )
                lin_lbl = MathTex(r"\text{linear decay}", font_size=19, color=C_GREY).move_to(full_axes.c2p(21, 3.3))

                self.play(
                    Create(lin_ref),
                    FadeIn(lin_lbl),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("f3_4c_summary"):
                summary = MathTex(
                    r"\text{Warmup }(0..10) \;\to\; \text{Cosine }(10..50) \;\to\; \text{Floor }(>50)",
                    font_size=23,
                    color=C_TEAL,
                ).move_to([0.0, -3.05, 0.0])
                self.play(
                    ShowPassingFlash(cos_curve.copy().set_color(C_YELLOW), time_width=0.45),
                    FadeIn(summary, shift=UP * 0.10),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 9:f4 — Weight decay only on the 2D parameters
# ===========================================================================
class Step9F4(BeatScene):
    step_id = "9:f4"
    step_title = "Weight decay only on the 2D parameters"

    NARRATION = [
        # Chapter 1: Scanning Every Named Parameter
        {
            "id": "f4_1a_list",
            "narration": "Inside configure optimizers, we gather every trainable tensor from model named parameters.",
            "pause": 0.25,
        },
        {
            "id": "f4_1b_shapes",
            "narration": "Some tensors are two dimensional matrices like embeddings and linear weights, while others are one dimensional biases and LayerNorm gains.",
            "pause": 0.25,
        },
        {
            "id": "f4_1c_filter",
            "narration": "Karpathy separates them with one crisp dimension check: p dot dim greater than or equal to two versus strictly less than two.",
            "pause": 0.35,
        },
        # Chapter 2: Splitting Into Two Optimizer Groups
        {
            "id": "f4_2a_buckets",
            "narration": "Two dimensional weights go into decay params with weight decay zero point one, while one dimensional tensors go into nodecay params with zero.",
            "pause": 0.25,
        },
        {
            "id": "f4_2b_sort",
            "narration": "Every matmul matrix and embedding table routes to the decay group, while every bias vector and LayerNorm scale stays decay free.",
            "pause": 0.25,
        },
        {
            "id": "f4_2c_counts",
            "narration": "In our tiny model that is ten weight matrices versus eighteen bias and LayerNorm tensors, yet matrices hold over ninety nine percent of parameters.",
            "pause": 0.35,
        },
        # Chapter 3: Why Decay 2D Matrices But Not 1D Biases or LayerNorm?
        {
            "id": "f4_3a_l2_2d",
            "narration": "On two dimensional matrices, gentle L2 decay pulls large entries toward zero, forcing features to distribute work across many neurons.",
            "pause": 0.25,
        },
        {
            "id": "f4_3b_ln_danger",
            "narration": "By contrast, LayerNorm scales start at one point zero; decaying them toward zero would crush activations and fight normalization.",
            "pause": 0.25,
        },
        {
            "id": "f4_3c_contrast",
            "narration": "Similarly, one dimensional biases simply shift activations, so regularizing only two dimensional matrices gives clean generalization without harm.",
            "pause": 0.35,
        },
        # Chapter 4: AdamW Hyperparameters and Fused Kernels
        {
            "id": "f4_4a_adamw",
            "narration": "We pass both parameter groups into AdamW with GPT three's exact betas zero point nine and zero point nine five plus eps ten to the minus eight.",
            "pause": 0.25,
        },
        {
            "id": "f4_4b_fused",
            "narration": "On CUDA GPUs, setting fused equal to true replaces a Python loop of separate per tensor updates with a single fused kernel launch.",
            "pause": 0.25,
        },
        {
            "id": "f4_4c_summary",
            "narration": "Selective two dimensional weight decay paired with fused AdamW gives better regularization and faster optimizer steps at the same time.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Scanning Every Named Parameter
        # -------------------------------------------------------------------
        with self.chapter(
            "Scanning Every Named Parameter",
            "Partition named_parameters() by p.dim() >= 2 (matrices) vs p.dim() < 2 (1D vectors).",
            slug="ch1_scan",
        ):
            param_specs = [
                (r"\texttt{wte.weight}", r"(50257, 768)", True),
                (r"\texttt{wpe.weight}", r"(1024, 768)", True),
                (r"\texttt{c\_attn.weight}", r"(2304, 768)", True),
                (r"\texttt{c\_attn.bias}", r"(2304,)", False),
                (r"\texttt{ln\_1.weight}", r"(768,)", False),
                (r"\texttt{c\_fc.weight}", r"(3072, 768)", True),
                (r"\texttt{ln\_f.weight}", r"(768,)", False),
                (r"\texttt{ln\_f.bias}", r"(768,)", False),
            ]

            rows = VGroup()
            for name_tex, shape_tex, is_2d in param_specs:
                col = C_BLUE if is_2d else C_TEAL
                box = Rectangle(
                    width=4.4,
                    height=0.44,
                    fill_color=lerp_hex("#000000", col, 0.14),
                    fill_opacity=1.0,
                    stroke_color=col,
                    stroke_width=1.3,
                )
                nm = MathTex(name_tex, font_size=20, color=C_WHITE).align_to(box.get_left() + RIGHT * 0.18, LEFT)
                sh = MathTex(shape_tex, font_size=19, color=C_SILVER).move_to(box.get_center() + RIGHT * 0.55)
                dm = MathTex(r"\text{2D}" if is_2d else r"\text{1D}", font_size=19, color=col).align_to(box.get_right() + LEFT * 0.16, RIGHT)
                nm.set_y(box.get_y())
                sh.set_y(box.get_y())
                dm.set_y(box.get_y())
                row = VGroup(box, nm, sh, dm)
                row.is_2d = is_2d
                rows.add(row)
            rows.arrange(DOWN, buff=0.10).move_to([0.0, -0.15, 0.0])

            with self.microbeat("f4_1a_list"):
                hdr = MathTex(r"\texttt{configure\_optimizers}: \text{ 2D Weight Decay}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.28, lo=0.25, hi=0.50))
                self.set_shape_badge(r"\texttt{model.named\_parameters()}", color=C_GREY, run_time=0.25)

                self.play(
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.15) for r in rows], lag_ratio=0.07),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("f4_1b_shapes"):
                hi_2d = VGroup(*[SurroundingRectangle(r, color=C_BLUE, buff=0.02, stroke_width=1.8) for r in rows if r.is_2d])
                self.play(
                    LaggedStart(*[Create(h) for h in hi_2d], lag_ratio=0.10),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("f4_1c_filter"):
                rule_box = _code_box(
                    r"\texttt{p.dim() >= 2} \;\Rightarrow\; \text{decay} \quad|\quad \texttt{p.dim() < 2} \;\Rightarrow\; \text{no decay}",
                    color=C_YELLOW,
                    font_size=22,
                ).move_to([0.0, 2.52, 0.0])
                self.play(
                    FadeOut(hi_2d),
                    FadeIn(rule_box, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Splitting Into Two Optimizer Groups
        # -------------------------------------------------------------------
        with self.chapter(
            "Splitting Into Two Optimizer Groups",
            "2D tensors get weight_decay=0.1; 1D biases and LayerNorm tensors get weight_decay=0.0.",
            slug="ch2_buckets",
        ):
            with self.microbeat("f4_2a_buckets"):
                left_frame = Rectangle(
                    width=5.1,
                    height=3.65,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.08),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.8,
                ).move_to([-3.25, -0.45, 0.0])
                left_hdr = MathTex(r"\texttt{decay\_params}\;\;(\lambda = 0.1)", font_size=24, color=C_BLUE)
                left_hdr.next_to(left_frame, UP, buff=0.14)

                right_frame = Rectangle(
                    width=5.1,
                    height=3.65,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.08),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.8,
                ).move_to([3.25, -0.45, 0.0])
                right_hdr = MathTex(r"\texttt{nodecay\_params}\;\;(\lambda = 0.0)", font_size=24, color=C_TEAL)
                right_hdr.next_to(right_frame, UP, buff=0.14)

                self.play(
                    FadeOut(rule_box),
                    FadeIn(left_frame, left_hdr, right_frame, right_hdr),
                    run_time=self.cue_time(0.70, lo=0.40, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("f4_2b_sort"):
                rows_2d = [r for r in rows if r.is_2d]
                rows_1d = [r for r in rows if not r.is_2d]

                anims = []
                for idx, r in enumerate(rows_2d):
                    target_y = 0.72 - idx * 0.68
                    anims.append(r.animate.move_to([-3.25, target_y, 0.0]))
                for idx, r in enumerate(rows_1d):
                    target_y = 0.72 - idx * 0.68
                    anims.append(r.animate.move_to([3.25, target_y, 0.0]))

                self.play(
                    LaggedStart(*anims, lag_ratio=0.08),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("f4_2c_counts"):
                cnt_left = MathTex(r"\text{10 tensors (tiny) / }>99.9\%\text{ of params}", font_size=19, color=C_BLUE)
                cnt_left.next_to(left_frame, DOWN, buff=0.18)
                cnt_right = MathTex(r"\text{18 tensors (biases \& LayerNorm)}", font_size=19, color=C_TEAL)
                cnt_right.next_to(right_frame, DOWN, buff=0.18)

                self.play(
                    FadeIn(cnt_left, shift=UP * 0.08),
                    FadeIn(cnt_right, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            ch12_grp = VGroup(rows, left_frame, left_hdr, right_frame, right_hdr, cnt_left, cnt_right)

        # -------------------------------------------------------------------
        # CHAPTER 3: Why Decay 2D Matrices But Not 1D Biases / LayerNorm?
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Decay 2D But Not 1D?",
            "L2 decay regularizes 2D weight matrices without crushing 1D LayerNorm scales or biases.",
            slug="ch3_why",
        ):
            with self.microbeat("f4_3a_l2_2d"):
                hdr3 = MathTex(r"\text{Why Regularize 2D Matrices Only?}", font_size=34, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.46))

                # Left: 2D matrix 3x3
                mat_title = MathTex(r"\text{2D Weight Matrix } W", font_size=24, color=C_BLUE).move_to([-3.25, 2.15, 0.0])
                w_vals = [
                    [0.85, -0.40, 0.62],
                    [-0.92, 0.51, -0.35],
                    [0.44, 0.78, -0.66],
                ]
                mat_cells = VGroup()
                for r_i in range(3):
                    for c_i in range(3):
                        v = w_vals[r_i][c_i]
                        col = C_BLUE if v >= 0 else C_PURPLE
                        cell = Rectangle(
                            width=0.92,
                            height=0.52,
                            fill_color=lerp_hex("#000000", col, 0.25 + 0.45 * abs(v)),
                            fill_opacity=1.0,
                            stroke_color=col,
                            stroke_width=1.2,
                        ).move_to([-3.25 + (c_i - 1) * 0.98, 0.85 - r_i * 0.58, 0.0])
                        t = MathTex(f"{v:+.2f}", font_size=19, color=C_WHITE).move_to(cell)
                        mat_cells.add(VGroup(cell, t))

                l2_eq = MathTex(r"W \leftarrow (1 - \eta \lambda)\,W", font_size=24, color=C_GREEN).move_to([-3.25, -1.35, 0.0])
                l2_note = MathTex(r"\text{Spreads features, prevents overfitting}", font_size=20, color=C_SILVER).move_to([-3.25, -2.05, 0.0])

                self.play(
                    FadeOut(ch12_grp),
                    FadeIn(mat_title),
                    LaggedStart(*[FadeIn(c, scale=0.92) for c in mat_cells], lag_ratio=0.05),
                    FadeIn(l2_eq, l2_note),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("f4_3b_ln_danger"):
                ln_title = MathTex(r"\text{1D LayerNorm Scale } \gamma", font_size=24, color=C_TEAL).move_to([3.15, 2.15, 0.0])
                gamma_vec = make_numeric_vector(
                    [1.00, 1.00, 1.00, 1.00],
                    color=C_TEAL,
                    cell_w=0.82,
                    cell_h=0.46,
                    font_size=21,
                    horizontal=True,
                    fmt=".2f",
                ).move_to([3.15, 0.95, 0.0])

                crushed_vec = make_numeric_vector(
                    [0.32, 0.28, 0.35, 0.24],
                    color=C_RED,
                    cell_w=0.82,
                    cell_h=0.46,
                    font_size=21,
                    horizontal=True,
                    fmt=".2f",
                ).move_to([3.15, -0.35, 0.0])
                crush_arr = Arrow([3.15, 0.58, 0.0], [3.15, 0.02, 0.0], buff=0.04, color=C_RED, stroke_width=2.4)
                crush_lbl = MathTex(r"\text{if decayed } \to 0!", font_size=19, color=C_RED).next_to(crush_arr, RIGHT, buff=0.14)

                self.play(
                    FadeIn(ln_title, gamma_vec),
                    GrowArrow(crush_arr),
                    FadeIn(crush_lbl, crushed_vec),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("f4_3c_contrast"):
                cross_l1 = Line(crushed_vec.get_corner(UL), crushed_vec.get_corner(DOWN + RIGHT), color=C_RED, stroke_width=3.0)
                cross_l2 = Line(crushed_vec.get_corner(UR), crushed_vec.get_corner(DOWN + LEFT), color=C_RED, stroke_width=3.0)
                safe_1d = MathTex(r"\lambda = 0.0 \;\text{ keeps } \gamma \text{ \& biases intact}", font_size=21, color=C_TEAL)
                safe_1d.move_to([3.15, -1.65, 0.0])

                self.play(
                    Create(cross_l1),
                    Create(cross_l2),
                    FadeIn(safe_1d, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.40, hi=1.75),
                    rate_func=smooth,
                )

            ch3_grp = VGroup(
                mat_title,
                mat_cells,
                l2_eq,
                l2_note,
                ln_title,
                gamma_vec,
                crushed_vec,
                crush_arr,
                crush_lbl,
                cross_l1,
                cross_l2,
                safe_1d,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: AdamW Hyperparameters and Fused Kernels
        # -------------------------------------------------------------------
        with self.chapter(
            "AdamW Hyperparameters & Fused Kernel",
            "betas=(0.9, 0.95), eps=1e-8, and fused=True merge all updates into one fast GPU kernel.",
            slug="ch4_fused",
        ):
            with self.microbeat("f4_4a_adamw"):
                hdr4 = MathTex(r"\text{AdamW Settings \& } \texttt{fused=True}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.25, lo=0.22, hi=0.45))

                adam_box = _code_box(
                    r"\texttt{AdamW(optim\_groups, lr=6e-4, betas=(0.9, 0.95), eps=1e-8, fused=True)}",
                    color=C_TEAL,
                    font_size=21,
                    pad_x=0.48,
                    pad_y=0.28,
                ).move_to([0.0, 2.22, 0.0])

                self.play(
                    FadeOut(ch3_grp),
                    FadeIn(adam_box, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("f4_4b_fused"):
                # Unfused row of many small kernels vs Fused single wide kernel
                unfused_lbl = MathTex(r"\texttt{fused=False}:", font_size=22, color=C_RED).move_to([-4.55, 0.45, 0.0])
                unfused_blks = VGroup()
                for i in range(10):
                    b = Rectangle(
                        width=0.58,
                        height=0.54,
                        fill_color=lerp_hex("#000000", C_RED, 0.45),
                        fill_opacity=1.0,
                        stroke_color=C_RED,
                        stroke_width=1.2,
                    ).move_to([-2.75 + i * 0.80, 0.45, 0.0])
                    unfused_blks.add(b)

                fused_lbl = MathTex(r"\texttt{fused=True}:", font_size=22, color=C_GREEN).move_to([-4.55, -0.95, 0.0])
                fused_blk = Rectangle(
                    width=3.6,
                    height=0.62,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.55),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.8,
                ).move_to([-1.24, -0.95, 0.0])
                fused_txt = MathTex(r"\text{1 Fused CUDA Kernel}", font_size=22, color=C_WHITE).move_to(fused_blk)

                self.play(
                    FadeIn(unfused_lbl),
                    LaggedStart(*[FadeIn(b, shift=RIGHT * 0.08) for b in unfused_blks], lag_ratio=0.05),
                    FadeIn(fused_lbl),
                    GrowFromEdge(fused_blk, LEFT),
                    FadeIn(fused_txt),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.95),
                    rate_func=smooth,
                )

            with self.microbeat("f4_4c_summary"):
                foot = MathTex(
                    r"\text{2D decay }(\lambda=0.1) \;\;+\;\; \text{1D no-decay }(\lambda=0.0) \;\;+\;\; \text{Fused AdamW}",
                    font_size=23,
                    color=C_GOLD,
                ).move_to([0.0, -2.65, 0.0])
                self.play(
                    FadeIn(foot, shift=UP * 0.10),
                    run_time=self.cue_time(0.70, lo=0.40, hi=1.60),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 9:f5 — Gradient accumulation: divide the loss
# ===========================================================================
class Step9F5(BeatScene):
    step_id = "9:f5"
    step_title = "Gradient accumulation: divide the loss"

    NARRATION = [
        # Chapter 1: The Batch Size Memory Wall
        {
            "id": "f5_1a_gpt3",
            "narration": "GPT three trains with a massive batch size of roughly half a million tokens per optimization step.",
            "pause": 0.25,
        },
        {
            "id": "f5_1b_oom",
            "narration": "On a single small GPU, feeding that entire batch at once overflows video memory immediately.",
            "pause": 0.25,
        },
        {
            "id": "f5_1c_slice",
            "narration": "Gradient accumulation solves this by slicing one big batch into K sequential micro batches that each fit comfortably in RAM.",
            "pause": 0.35,
        },
        # Chapter 2: Backward Sums Gradients
        {
            "id": "f5_2a_loop",
            "narration": "Inside the inner loop we run forward and backward K times without calling zero grad, so PyTorch adds each micro gradient onto the last.",
            "pause": 0.25,
        },
        {
            "id": "f5_2b_sum_bug",
            "narration": "Here is the subtle trap: cross entropy already takes a mean over each micro batch, so summing K backward passes adds K separate means.",
            "pause": 0.25,
        },
        {
            "id": "f5_2c_fourx",
            "narration": "Without scaling, four micro batches accumulate a gradient that is four times larger than the true full batch gradient.",
            "pause": 0.35,
        },
        # Chapter 3: Dividing the Loss Recovers the Exact Mean
        {
            "id": "f5_3a_divide",
            "narration": "The fix is one crucial line right before backward: divide each micro loss by grad accum steps.",
            "pause": 0.25,
        },
        {
            "id": "f5_3b_algebra",
            "narration": "Factoring out one over K turns the sum of K micro means into the exact mathematical average across all K times B times T tokens.",
            "pause": 0.25,
        },
        {
            "id": "f5_3c_match",
            "narration": "Each micro gradient now contributes one quarter of the total, matching a single giant batch gradient to machine precision.",
            "pause": 0.35,
        },
        # Chapter 4: Detached Logging and One Optimizer Step
        {
            "id": "f5_4a_detach",
            "narration": "We also track the full batch loss by adding loss dot detach into loss accum, keeping the running counter out of the autograd graph.",
            "pause": 0.25,
        },
        {
            "id": "f5_4b_step",
            "narration": "Only after all K micro steps finish do we run optimizer step once and clear gradients with zero grad for the next iteration.",
            "pause": 0.25,
        },
        {
            "id": "f5_4c_summary",
            "narration": "Dividing the loss by K lets any small GPU reproduce GPT three's exact mega batch math without running out of memory.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The Batch Size Memory Wall
        # -------------------------------------------------------------------
        with self.chapter(
            "The Batch Size Memory Wall",
            "Slice an oversized mega-batch into K=4 sequential micro-batches that fit in GPU RAM.",
            slug="ch1_memory",
        ):
            with self.microbeat("f5_1a_gpt3"):
                hdr = MathTex(r"\text{Gradient Accumulation: } K \text{ Micro-Batches}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.28, lo=0.25, hi=0.50))
                self.set_shape_badge(r"K = \texttt{grad\_accum\_steps} = 4", color=C_GREY, run_time=0.25)

                mega_box = Rectangle(
                    width=8.6,
                    height=1.15,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.22),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=2.0,
                ).move_to([0.0, 1.15, 0.0])
                mega_lbl = MathTex(r"\text{Target Mega-Batch: } 0.5\text{M tokens } (K \times B \times T)", font_size=24, color=C_WHITE)
                mega_lbl.move_to(mega_box)

                self.play(
                    FadeIn(mega_box, shift=DOWN * 0.12),
                    Write(mega_lbl),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("f5_1b_oom"):
                vram_box = Rectangle(
                    width=2.6,
                    height=1.55,
                    fill_color=lerp_hex("#000000", C_RED, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=2.0,
                ).move_to([0.0, -1.15, 0.0])
                vram_lbl = MathTex(r"\text{GPU VRAM}", font_size=22, color=C_RED).next_to(vram_box, DOWN, buff=0.16)
                oom_lbl = MathTex(r"\text{OOM!}", font_size=28, color=C_RED).move_to(vram_box)

                self.play(
                    FadeIn(vram_box, vram_lbl),
                    FadeIn(oom_lbl, scale=1.25),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("f5_1c_slice"):
                micro_boxes = VGroup()
                micro_colors = [C_BLUE, C_TEAL, C_PURPLE, C_GOLD]
                for k in range(4):
                    mb = Rectangle(
                        width=1.95,
                        height=0.95,
                        fill_color=lerp_hex("#000000", micro_colors[k], 0.22),
                        fill_opacity=1.0,
                        stroke_color=micro_colors[k],
                        stroke_width=1.8,
                    )
                    ml = MathTex(rf"\text{{Micro }} {k}", font_size=21, color=C_WHITE).move_to(mb)
                    micro_boxes.add(VGroup(mb, ml))
                micro_boxes.arrange(RIGHT, buff=0.25).move_to([0.0, 1.15, 0.0])

                fits_lbl = MathTex(r"\text{Fits! } (B \times T)", font_size=23, color=C_GREEN).move_to(vram_box)
                self.play(
                    FadeOut(mega_box, mega_lbl, oom_lbl),
                    LaggedStart(*[FadeIn(mb, shift=DOWN * 0.12) for mb in micro_boxes], lag_ratio=0.10),
                    vram_box.animate.set_stroke(C_GREEN).set_fill(lerp_hex("#000000", C_GREEN, 0.14)),
                    FadeIn(fits_lbl),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.95),
                    rate_func=smooth,
                )

            ch1_grp = VGroup(micro_boxes, vram_box, vram_lbl, fits_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: Backward Sums Gradients
        # -------------------------------------------------------------------
        with self.chapter(
            "Backward Sums Gradients",
            "Summing K unscaled micro-batch means inflates p.grad by K = 4x.",
            slug="ch2_sum_bug",
        ):
            with self.microbeat("f5_2a_loop"):
                hdr2 = MathTex(r"\text{The Missing } /K \text{ Bug: } \texttt{.backward()} \text{ Sums!}", font_size=33, color=C_RED)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.46))

                # Left: 4 micro-batch cards; Right: stacking gradient bar
                left_micros = VGroup()
                for k in range(4):
                    b = Rectangle(
                        width=2.35,
                        height=0.62,
                        fill_color=lerp_hex("#000000", micro_colors[k], 0.18),
                        fill_opacity=1.0,
                        stroke_color=micro_colors[k],
                        stroke_width=1.5,
                    )
                    t = MathTex(rf"L_{{{k}}} = \text{{mean}}(\text{{micro }}_{{{k}}})", font_size=20, color=C_WHITE).move_to(b)
                    left_micros.add(VGroup(b, t))
                left_micros.arrange(DOWN, buff=0.22).move_to([-3.65, -0.15, 0.0])

                base_y = -2.25
                stack_x = 1.65
                ref_x = 4.35
                bar_h_unit = 0.85

                # True full-batch reference bar (height = 1 unit)
                ref_bar = Rectangle(
                    width=1.15,
                    height=bar_h_unit,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.72),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.8,
                ).move_to([ref_x, base_y + bar_h_unit / 2.0, 0.0])
                ref_lbl = MathTex(r"g_{\text{full}}", font_size=23, color=C_GREEN).next_to(ref_bar, DOWN, buff=0.18)
                ref_val = MathTex(r"1.0\times", font_size=22, color=C_GREEN).next_to(ref_bar, UP, buff=0.14)

                base_line = Line([-0.2, base_y, 0.0], [5.5, base_y, 0.0], color=C_DIM, stroke_width=1.4)

                self.play(
                    FadeOut(ch1_grp),
                    LaggedStart(*[FadeIn(m, shift=RIGHT * 0.12) for m in left_micros], lag_ratio=0.10),
                    Create(base_line),
                    GrowFromEdge(ref_bar, DOWN),
                    FadeIn(ref_lbl, ref_val),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("f5_2b_sum_bug"):
                stack_segs = VGroup()
                for k in range(4):
                    seg = Rectangle(
                        width=1.15,
                        height=bar_h_unit,
                        fill_color=lerp_hex("#000000", micro_colors[k], 0.70),
                        fill_opacity=1.0,
                        stroke_color=C_RED,
                        stroke_width=1.4,
                    ).move_to([stack_x, base_y + (k + 0.5) * bar_h_unit, 0.0])
                    s_lbl = MathTex(rf"+g_{{{k}}}", font_size=20, color=C_WHITE).move_to(seg)
                    stack_segs.add(VGroup(seg, s_lbl))

                stack_cap = MathTex(r"\sum_{k=0}^{3} g_k", font_size=22, color=C_RED).next_to(
                    [stack_x, base_y, 0.0], DOWN, buff=0.18
                )

                self.play(
                    LaggedStart(*[GrowFromEdge(s, DOWN) for s in stack_segs], lag_ratio=0.22),
                    FadeIn(stack_cap),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.95),
                    rate_func=smooth,
                )

            with self.microbeat("f5_2c_fourx"):
                fourx_lbl = MathTex(r"4.0\times \text{ TOO LARGE!}", font_size=23, color=C_RED)
                fourx_lbl.next_to(stack_segs, UP, buff=0.18)
                self.play(
                    FadeIn(fourx_lbl, scale=1.15),
                    run_time=self.cue_time(0.70, lo=0.40, hi=1.60),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Dividing the Loss Recovers the Exact Mean
        # -------------------------------------------------------------------
        with self.chapter(
            "Dividing the Loss Recovers the Exact Mean",
            "loss = loss / grad_accum_steps turns a sum of K means into the exact full-batch mean.",
            slug="ch3_divide",
        ):
            with self.microbeat("f5_3a_divide"):
                hdr3 = MathTex(r"\text{The Fix: } \texttt{loss = loss / grad\_accum\_steps}", font_size=33, color=C_TEAL)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.46))

                fix_box = _code_box(
                    r"\texttt{loss = loss / 4}",
                    color=C_YELLOW,
                    font_size=25,
                ).move_to([-3.65, 2.15, 0.0])

                self.play(
                    FadeIn(fix_box, shift=DOWN * 0.12),
                    FadeOut(fourx_lbl),
                    run_time=self.cue_time(0.70, lo=0.40, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("f5_3b_algebra"):
                alg_eq = MathTex(
                    r"\frac{1}{K}\sum_{k=1}^{K}\left(\frac{1}{BT}\sum_{i=1}^{BT} \ell_{k,i}\right)"
                    r"= \frac{1}{KBT}\sum_{\text{all}} \ell",
                    font_size=24,
                    color=C_WHITE,
                ).move_to([-1.25, -2.98, 0.0])

                self.play(
                    Write(alg_eq),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("f5_3c_match"):
                # Replace the 4 tall segments with 4 quarter-height segments summing to exact 1.0x!
                fixed_segs = VGroup()
                q_h = bar_h_unit / 4.0
                for k in range(4):
                    seg = Rectangle(
                        width=1.15,
                        height=q_h,
                        fill_color=lerp_hex("#000000", micro_colors[k], 0.78),
                        fill_opacity=1.0,
                        stroke_color=C_GREEN,
                        stroke_width=1.0,
                    ).move_to([stack_x, base_y + (k + 0.5) * q_h, 0.0])
                    fixed_segs.add(seg)

                match_line = DashedLine(
                    [stack_x - 0.65, base_y + bar_h_unit, 0.0],
                    [ref_x + 0.65, base_y + bar_h_unit, 0.0],
                    color=C_GREEN,
                    stroke_width=1.8,
                )
                exact_lbl = MathTex(r"1.0\times \text{ EXACT MATCH!}", font_size=22, color=C_GREEN)
                exact_lbl.next_to(fixed_segs, UP, buff=0.22)
                fixed_cap = MathTex(r"\frac{1}{4}\sum_{k=0}^{3} g_k", font_size=22, color=C_GREEN).next_to(
                    [stack_x, base_y, 0.0], DOWN, buff=0.18
                )

                self.play(
                    FadeOut(stack_segs, stack_cap),
                    FadeIn(fixed_segs, fixed_cap),
                    Create(match_line),
                    FadeIn(exact_lbl, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.95),
                    rate_func=smooth,
                )

            ch23_grp = VGroup(
                left_micros,
                base_line,
                ref_bar,
                ref_lbl,
                ref_val,
                fixed_cap,
                fix_box,
                alg_eq,
                fixed_segs,
                match_line,
                exact_lbl,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Detached Logging and One Optimizer Step
        # -------------------------------------------------------------------
        with self.chapter(
            "Detached Logging & One Optimizer Step",
            "loss_accum += loss.detach() logs the true mean safely before one optimizer.step().",
            slug="ch4_loop",
        ):
            with self.microbeat("f5_4a_detach"):
                hdr4 = MathTex(r"\text{Full Gradient Accumulation Loop}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.25, lo=0.22, hi=0.45))

                b1 = make_gate_box(r"\texttt{loss /= K}", r"\text{scale mean}", color=C_TEAL, width=2.7, height=1.05).move_to([-4.2, 0.55, 0.0])
                b2 = make_gate_box(r"\texttt{loss\_accum +=}", r"\texttt{loss.detach()}", color=C_GOLD, width=2.9, height=1.05).move_to([0.0, 0.55, 0.0])
                b3 = make_gate_box(r"\texttt{loss.backward()}", r"\text{sum into } p.\text{grad}", color=C_BLUE, width=2.9, height=1.05).move_to([4.25, 0.55, 0.0])

                a12 = Arrow(b1.get_right() + RIGHT * 0.06, b2.get_left() + LEFT * 0.06, buff=0.04, color=C_SILVER, stroke_width=2.2)
                a23 = Arrow(b2.get_right() + RIGHT * 0.06, b3.get_left() + LEFT * 0.06, buff=0.04, color=C_SILVER, stroke_width=2.2)
                detach_note = MathTex(r"\text{no autograd graph retained}", font_size=20, color=C_GOLD).next_to(b2, UP, buff=0.16)

                self.play(
                    FadeOut(ch23_grp),
                    FadeIn(b1, b2, b3),
                    GrowArrow(a12),
                    GrowArrow(a23),
                    FadeIn(detach_note),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("f5_4b_step"):
                loop_frame = Rectangle(
                    width=11.65,
                    height=1.95,
                    fill_opacity=0.0,
                    stroke_color=C_PURPLE,
                    stroke_width=1.6,
                ).move_to([0.02, 0.72, 0.0])
                loop_lbl = MathTex(r"\texttt{for micro\_step in range(grad\_accum\_steps):}", font_size=22, color=C_PURPLE)
                loop_lbl.next_to(loop_frame, UP, buff=0.18).align_to(loop_frame, LEFT)

                step_box = _code_box(
                    r"\texttt{optimizer.step()} \;\;\to\;\; \texttt{optimizer.zero\_grad()}",
                    color=C_GREEN,
                    font_size=24,
                    pad_x=0.52,
                    pad_y=0.26,
                ).move_to([0.0, -1.45, 0.0])
                down_arr = Arrow([0.0, -0.30, 0.0], [0.0, -1.02, 0.0], buff=0.04, color=C_GREEN, stroke_width=2.6)

                self.play(
                    Create(loop_frame),
                    FadeIn(loop_lbl),
                    GrowArrow(down_arr),
                    FadeIn(step_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("f5_4c_summary"):
                foot = MathTex(
                    r"\text{Small GPU VRAM} \;\;+\;\; \text{Exact } 0.5\text{M-Token Batch Math}",
                    font_size=24,
                    color=C_TEAL,
                ).move_to([0.0, -2.85, 0.0])
                self.play(
                    FadeIn(foot, shift=UP * 0.10),
                    run_time=self.cue_time(0.70, lo=0.40, hi=1.60),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)
