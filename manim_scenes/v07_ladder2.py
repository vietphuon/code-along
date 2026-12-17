"""Video 7 (Let's build GPT) Training Ladder Part 2 (Parts H-I): 3b1b Manim CE 0.22.1 scenes.

Three scenes matching the full Grant Sanderson 3b1b craft bar:
  - Step7H3 (7:h3): BeatMovingCameraScene, 12 one-sentence cues in 4 chapters:
    Train Pre-Norm LayerNorm Blocks and compare (why applying LayerNorm BEFORE
    attention and FFN keeps the residual highway clean and gradient variance stable,
    plus final ln_f before lm_head, reaching 2.06 val loss).
  - Step7I5 (7:i5): BeatMovingCameraScene, 12 one-sentence cues in 4 chapters:
    Train the scaled GPT on M1 (n_embd=256, n_head=4, n_layer=4, block_size=128,
    dropout=0.2) and compare the full 7-rung M1 ladder from Bigram (2.49) down to 1.69.
  - Step7I6 (7:i6): BeatMovingCameraScene, 12 one-sentence cues in 4 chapters:
    Train Karpathy's exact 10.7M GPT on Colab GPU (n_embd=384, n_head=6, n_layer=6,
    block_size=256, batch_size=64, max_iters=5000, dropout=0.2), dropping val loss
    to 1.48 with coherent Shakespearean dialogue.
"""
from __future__ import annotations

import numpy as np
from manim import (
    BLACK,
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Create,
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
    VMobject,
    smooth,
)

from style_3b1b import (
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
    lerp_hex,
    make_gate_box,
)


def _sharp_bar(width: float, height: float, color: str, stroke_width: float = 1.6) -> Rectangle:
    return Rectangle(
        width=width,
        height=max(0.06, height),
        fill_color=lerp_hex("#080C12", color, 0.72),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=stroke_width,
    )


def _gold_badge_box(label_tex: str, width: float = 1.65, height: float = 0.56, font_size: int = 23) -> VGroup:
    """High-contrast gold/yellow filled box with crisp BLACK text."""
    box = Rectangle(
        width=width,
        height=height,
        fill_color=C_GOLD,
        fill_opacity=1.0,
        stroke_color=C_YELLOW,
        stroke_width=1.8,
    )
    txt = MathTex(label_tex, font_size=font_size, color=BLACK).move_to(box.get_center())
    g = VGroup(box, txt)
    g.box = box
    g.txt = txt
    return g


def _make_loss_axes(
    origin: tuple[float, float] = (-4.5, -2.05),
    width: float = 9.0,
    height: float = 4.0,
    x_max: float = 5000.0,
    x_ticks: tuple[int, ...] = (0, 1000, 2000, 3000, 4000, 5000),
    y_min: float = 1.9,
    y_max: float = 4.3,
    y_ticks: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0),
) -> tuple[VGroup, callable]:
    """Sharp-corner 3b1b coordinate frame for training loss curves."""
    ox, oy = origin

    def to_pt(step: float, loss: float) -> np.ndarray:
        tx = max(0.0, min(1.0, step / x_max))
        ty = max(0.0, min(1.0, (loss - y_min) / (y_max - y_min)))
        return np.array([ox + tx * width, oy + ty * height, 0.0])

    x_axis = Line([ox, oy, 0.0], [ox + width, oy, 0.0], color=C_SILVER, stroke_width=1.6)
    y_axis = Line([ox, oy, 0.0], [ox, oy + height, 0.0], color=C_SILVER, stroke_width=1.6)
    ticks = VGroup()
    for xv in x_ticks:
        p = to_pt(xv, y_min)
        ticks.add(Line(p + DOWN * 0.06, p + UP * 0.06, color=C_GREY, stroke_width=1.2))
        lbl_str = f"{xv // 1000}k" if xv >= 1000 and xv % 1000 == 0 else str(xv)
        lbl = MathTex(lbl_str, font_size=18, color=C_GREY)
        lbl.next_to(p, DOWN, buff=0.14)
        ticks.add(lbl)
    for yv in y_ticks:
        p = to_pt(0.0, yv)
        ticks.add(Line(p + LEFT * 0.06, p + RIGHT * 0.06, color=C_GREY, stroke_width=1.2))
        grid_l = Line(p, to_pt(x_max, yv), color=C_DIM, stroke_width=0.6, stroke_opacity=0.45)
        ticks.add(grid_l)
        lbl = MathTex(f"{yv:.1f}", font_size=18, color=C_GREY)
        lbl.next_to(p, LEFT, buff=0.14)
        ticks.add(lbl)

    x_lbl = MathTex(r"\text{Training Step}", font_size=20, color=C_SILVER)
    x_lbl.next_to(x_axis, DOWN, buff=0.44)
    y_lbl = MathTex(r"\text{Val Loss}", font_size=20, color=C_SILVER)
    y_lbl.next_to(y_axis, UP, buff=0.16)
    axes_grp = VGroup(ticks, x_axis, y_axis, x_lbl, y_lbl)
    return axes_grp, to_pt


def _make_polyline(points: list[np.ndarray], color: str, stroke_width: float = 2.8) -> VMobject:
    path = VMobject(color=color, stroke_width=stroke_width)
    path.set_points_as_corners(points)
    return path


def _make_ladder_chart(
    items: list[tuple[str, float, str]],
    y_base: float = -1.75,
    max_bar_h: float = 3.25,
    y_floor: float = 1.25,
    y_ceil: float = 2.65,
    total_width: float = 10.6,
    highlight_idx: int = -1,
) -> VGroup:
    """Build a clean sharp-corner progression ladder bar chart."""
    n = len(items)
    gap = 0.26 if n <= 7 else 0.20
    bar_w = min(1.22, (total_width - gap * (n - 1)) / n)
    xs = np.linspace(-(n - 1) * (bar_w + gap) / 2.0, (n - 1) * (bar_w + gap) / 2.0, n)
    base_line = Line(
        [xs[0] - bar_w * 0.72, y_base, 0.0],
        [xs[-1] + bar_w * 0.72, y_base, 0.0],
        color=C_DIM,
        stroke_width=1.5,
    )
    bars = VGroup()
    vals = VGroup()
    names = VGroup()
    for i, (label_tex, val, col) in enumerate(items):
        frac = max(0.08, min(1.0, (val - y_floor) / (y_ceil - y_floor)))
        h = max(0.28, frac * max_bar_h)
        is_hi = i == highlight_idx
        bar = Rectangle(
            width=bar_w,
            height=h,
            fill_color=col if is_hi else lerp_hex("#080C12", col, 0.68),
            fill_opacity=1.0,
            stroke_color=C_YELLOW if is_hi else col,
            stroke_width=2.2 if is_hi else 1.4,
        )
        bar.move_to([xs[i], y_base + h / 2.0, 0.0])
        v_txt = MathTex(f"{val:.2f}", font_size=21 if n <= 7 else 19, color=C_YELLOW if is_hi else col)
        v_txt.next_to(bar, UP, buff=0.12)
        n_txt = MathTex(label_tex, font_size=17 if n <= 7 else 15, color=C_WHITE if is_hi else C_SILVER)
        n_txt.next_to(bar, DOWN, buff=0.16)
        bars.add(bar)
        vals.add(v_txt)
        names.add(n_txt)
    grp = VGroup(base_line, bars, vals, names)
    grp.base_line = base_line
    grp.bars = bars
    grp.vals = vals
    grp.names = names
    return grp


# ===========================================================================
# 7:h3 — Train Pre-Norm LayerNorm Blocks and compare
# ===========================================================================
class Step7H3(BeatMovingCameraScene):
    step_id = "7:h3"
    step_title = "Train Pre-Norm LayerNorm Blocks and compare"

    NARRATION = [
        # Chapter 1: Pre-Norm vs Post-Norm
        {
            "id": "b1a_post_norm_trap",
            "narration": "In the original Transformer paper, LayerNorm sat right on the residual highway, forcing every backward gradient through a normalization bottleneck.",
            "pause": 0.25,
        },
        {
            "id": "b1b_pre_norm_highway",
            "narration": "Modern GPT models move LayerNorm inside each side branch before attention and before the feed forward layer, leaving the main residual highway completely unobstructed.",
            "pause": 0.30,
        },
        {
            "id": "b1c_unit_variance",
            "narration": "Every sublayer now receives clean zero-mean, unit-variance features, while gradients flow straight back to the embeddings without exploding or vanishing.",
            "pause": 0.32,
        },
        # Chapter 2: Final Norm Before Logits
        {
            "id": "b2a_raw_highway",
            "narration": "Because Pre-Norm never normalizes the residual stream itself, the activations exiting the last block still accumulate variance across layers.",
            "pause": 0.26,
        },
        {
            "id": "b2b_add_ln_f",
            "narration": "That is why we add one final LayerNorm right after the block stack and right before the linear language modeling head.",
            "pause": 0.30,
        },
        {
            "id": "b2c_clean_logits",
            "narration": "Normalizing one last time stabilizes the sixty five character logits before softmax and cross entropy compute the loss.",
            "pause": 0.32,
        },
        # Chapter 3: Training on M1 MPS
        {
            "id": "b3a_same_budget",
            "narration": "To make a fair comparison, we train with the exact same tiny budget: three layers, four heads, thirty two channels, and five thousand steps on M1.",
            "pause": 0.28,
        },
        {
            "id": "b3b_loss_curve",
            "narration": "Validation loss traces a cleaner curve and settles at 2.06, edging past the 2.07 mark of un-normed residual blocks.",
            "pause": 0.30,
        },
        {
            "id": "b3c_why_tiny_gain",
            "narration": "At just three tiny layers the loss gap is small, because Pre-Norm is not a shortcut for tiny models; it is the stabilizer that makes deep models trainable.",
            "pause": 0.34,
        },
        # Chapter 4: Architecture Complete
        {
            "id": "b4a_ladder_six",
            "narration": "Six rungs down the training ladder, we have moved from Bigram at 2.49 all the way down to a complete Pre-Norm Transformer at 2.06.",
            "pause": 0.28,
        },
        {
            "id": "b4b_bottleneck_size",
            "narration": "With the architecture now complete, the only thing holding loss near two is our tiny thirty two channel width and eight character window.",
            "pause": 0.30,
        },
        {
            "id": "b4c_ready_scale",
            "narration": "Pre-Norm LayerNorm unlocks safe scaling, so in Part I we can widen the network, lengthen the context, and add dropout.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Pre-Norm vs Post-Norm
        # -------------------------------------------------------------------
        with self.chapter(
            "Pre-Norm vs Post-Norm",
            "Applying LayerNorm BEFORE each sublayer keeps the residual highway clean.",
            slug="ch1_prenorm",
        ):
            with self.microbeat("b1a_post_norm_trap"):
                hdr1 = MathTex(
                    r"\text{Post-Norm: }\text{LN}(x + F(x))",
                    r"\quad\text{vs}\quad",
                    r"\text{Pre-Norm: }x + F(\text{LN}(x))",
                    font_size=28,
                )
                hdr1[0].set_color(C_RED)
                hdr1[1].set_color(C_GREY)
                hdr1[2].set_color(C_TEAL)
                self.set_header(hdr1, y=3.35, run_time=self.cue_time(0.24, lo=0.28, hi=0.50, leave=0.45))
                self.set_shape_badge(
                    r"x \in \mathbb{R}^{B \times T \times C}",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.32, leave=0.40),
                )

                # Left panel: Post-Norm (LN sits ON the highway)
                lx = -3.35
                post_title = MathTex(r"\text{Post-Norm (2017)}", font_size=24, color=C_RED).move_to([lx, 2.25, 0.0])
                post_in = MathTex(r"x", font_size=24, color=C_SILVER).move_to([lx - 1.15, -2.15, 0.0])
                post_rail_lo = Line([lx - 1.15, -1.85, 0.0], [lx - 1.15, 0.25, 0.0], color=C_SILVER, stroke_width=2.6)
                post_plus = VGroup(
                    Rectangle(width=0.44, height=0.44, fill_color=C_CELL_BG, fill_opacity=1.0, stroke_color=C_SILVER, stroke_width=1.6),
                    MathTex(r"+", font_size=24, color=C_WHITE),
                ).move_to([lx - 1.15, 0.50, 0.0])
                post_ln = make_gate_box(r"\text{LN}", color=C_RED, width=1.12, height=0.54).move_to([lx - 1.15, 1.32, 0.0])
                post_rail_hi = Arrow([lx - 1.15, 0.72, 0.0], [lx - 1.15, 1.05, 0.0], buff=0.0, color=C_RED, stroke_width=2.4)
                post_out = Arrow([lx - 1.15, 1.59, 0.0], [lx - 1.15, 1.98, 0.0], buff=0.0, color=C_RED, stroke_width=2.4)

                post_sub = make_gate_box(r"\text{SA / FFN}", color=C_BLUE, width=1.65, height=0.62).move_to([lx + 0.85, -0.65, 0.0])
                post_b1 = Line([lx - 1.15, -1.50, 0.0], [lx + 0.85, -1.50, 0.0], color=C_BLUE, stroke_width=2.0)
                post_b2 = Arrow([lx + 0.85, -1.50, 0.0], [lx + 0.85, -0.96, 0.0], buff=0.0, color=C_BLUE, stroke_width=2.0)
                post_b3 = Line([lx + 0.85, -0.34, 0.0], [lx + 0.85, 0.50, 0.0], color=C_BLUE, stroke_width=2.0)
                post_b4 = Arrow([lx + 0.85, 0.50, 0.0], [lx - 0.93, 0.50, 0.0], buff=0.0, color=C_BLUE, stroke_width=2.0)
                post_warn = MathTex(r"\text{LN blocks highway}", font_size=19, color=C_RED).move_to([lx + 0.25, -2.45, 0.0])

                post_grp = VGroup(
                    post_title, post_in, post_rail_lo, post_plus, post_ln, post_rail_hi, post_out,
                    post_sub, post_b1, post_b2, post_b3, post_b4, post_warn,
                )

                div = Line([0.0, 2.45, 0.0], [0.0, -2.55, 0.0], color=C_DIM, stroke_width=1.4)

                self.play(
                    FadeIn(div),
                    FadeIn(post_grp),
                    run_time=self.cue_time(0.85, lo=0.80, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_pre_norm_highway"):
                # Right panel: Pre-Norm (LN sits on the side branch; highway is clean)
                rx = 3.35
                pre_title = MathTex(r"\text{Pre-Norm (GPT)}", font_size=24, color=C_TEAL).move_to([rx, 2.25, 0.0])
                pre_in = MathTex(r"x", font_size=24, color=C_GREEN).move_to([rx - 1.25, -2.15, 0.0])
                pre_highway = Arrow(
                    [rx - 1.25, -1.85, 0.0],
                    [rx - 1.25, 1.98, 0.0],
                    buff=0.0,
                    color=C_GREEN,
                    stroke_width=3.2,
                )
                pre_plus = VGroup(
                    Rectangle(width=0.44, height=0.44, fill_color=C_CELL_BG, fill_opacity=1.0, stroke_color=C_GREEN, stroke_width=1.8),
                    MathTex(r"+", font_size=24, color=C_GREEN),
                ).move_to([rx - 1.25, 1.20, 0.0])

                pre_ln = _gold_badge_box(r"\text{LN}", width=1.20, height=0.50, font_size=22).move_to([rx + 0.85, -1.00, 0.0])
                pre_sub = make_gate_box(r"\text{SA / FFN}", color=C_TEAL, width=1.65, height=0.60).move_to([rx + 0.85, 0.15, 0.0])
                pre_b1 = Line([rx - 1.25, -1.60, 0.0], [rx + 0.85, -1.60, 0.0], color=C_GOLD, stroke_width=2.0)
                pre_b2 = Arrow([rx + 0.85, -1.60, 0.0], [rx + 0.85, -1.25, 0.0], buff=0.0, color=C_GOLD, stroke_width=2.0)
                pre_b3 = Arrow([rx + 0.85, -0.75, 0.0], [rx + 0.85, -0.15, 0.0], buff=0.0, color=C_TEAL, stroke_width=2.0)
                pre_b4 = Line([rx + 0.85, 0.45, 0.0], [rx + 0.85, 1.20, 0.0], color=C_TEAL, stroke_width=2.0)
                pre_b5 = Arrow([rx + 0.85, 1.20, 0.0], [rx - 1.03, 1.20, 0.0], buff=0.0, color=C_TEAL, stroke_width=2.0)
                pre_ok = MathTex(r"\text{clean gradient highway}", font_size=19, color=C_GREEN).move_to([rx + 0.20, -2.45, 0.0])

                pre_grp = VGroup(
                    pre_title, pre_in, pre_highway, pre_plus, pre_ln, pre_sub,
                    pre_b1, pre_b2, pre_b3, pre_b4, pre_b5, pre_ok,
                )

                self.play(
                    FadeIn(pre_grp),
                    run_time=self.cue_time(0.55, lo=0.55, hi=1.40, leave=0.35),
                    rate_func=smooth,
                )
                # Backward gradient pulse sliding cleanly down the Pre-Norm highway
                grad_line = Line([rx - 1.25, 1.90, 0.0], [rx - 1.25, -1.80, 0.0], color=C_YELLOW, stroke_width=5.0)
                self.play(
                    ShowPassingFlash(grad_line, time_width=0.45),
                    run_time=self.cue_time(0.85, lo=0.60, hi=1.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_unit_variance"):
                self.play(
                    FadeOut(VGroup(div, post_grp, pre_grp)),
                    run_time=self.cue_time(0.24, lo=0.22, hi=0.40, leave=0.45),
                    rate_func=smooth,
                )

                # Variance across depth: Un-normed drifting bars vs Pre-Norm steady unit-variance bars
                def _var_panel(cx: float, title_tex: str, vals: list[float], col: str, note_tex: str) -> VGroup:
                    t = MathTex(title_tex, font_size=24, color=col).move_to([cx, 2.05, 0.0])
                    base = Line([cx - 2.35, -1.40, 0.0], [cx + 2.35, -1.40, 0.0], color=C_DIM, stroke_width=1.4)
                    unit_y = -1.40 + 0.95
                    u_line = DashedLine([cx - 2.35, unit_y, 0.0], [cx + 2.35, unit_y, 0.0], color=C_GREY, stroke_width=1.0)
                    u_lbl = MathTex(r"\sigma=1", font_size=17, color=C_GREY).next_to(u_line, RIGHT, buff=0.10)
                    bs = VGroup()
                    ns = VGroup()
                    ls = VGroup()
                    xs = np.linspace(cx - 1.65, cx + 1.65, 4)
                    blk_names = [r"\text{In}", r"\text{Blk 1}", r"\text{Blk 2}", r"\text{Blk 3}"]
                    for i, v in enumerate(vals):
                        h = 0.95 * v
                        b = _sharp_bar(0.72, h, col).move_to([xs[i], -1.40 + h / 2.0, 0.0])
                        n = MathTex(f"{v:.1f}", font_size=19, color=col).next_to(b, UP, buff=0.08)
                        l = MathTex(blk_names[i], font_size=17, color=C_SILVER).next_to(b, DOWN, buff=0.14)
                        bs.add(b)
                        ns.add(n)
                        ls.add(l)
                    note = MathTex(note_tex, font_size=19, color=C_SILVER).move_to([cx, -2.25, 0.0])
                    return VGroup(t, base, u_line, u_lbl, bs, ns, ls, note)

                vp_raw = _var_panel(-3.2, r"\text{No LayerNorm: }\sigma\text{ drifts}", [1.0, 1.6, 2.3, 3.1], C_RED, r"\text{sublayers see shifting scales}")
                vp_ln = _var_panel(3.2, r"\text{Pre-Norm: }\text{LN}(x)\text{ steady}", [1.0, 1.0, 1.0, 1.0], C_TEAL, r"\mu = 0,\;\sigma = 1\text{ at every block}")

                self.play(
                    FadeIn(VGroup(vp_raw[0], vp_raw[1], vp_raw[2], vp_raw[3], vp_ln[0], vp_ln[1], vp_ln[2], vp_ln[3])),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in vp_raw[4]], lag_ratio=0.12),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in vp_ln[4]], lag_ratio=0.12),
                    FadeIn(VGroup(vp_raw[5], vp_raw[6], vp_raw[7], vp_ln[5], vp_ln[6], vp_ln[7])),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )
                ch1_end = VGroup(vp_raw, vp_ln)

        # -------------------------------------------------------------------
        # CHAPTER 2: Final Norm Before Logits
        # -------------------------------------------------------------------
        with self.chapter(
            "Final Norm Before Logits",
            "Pre-Norm leaves the highway un-normed, so ln_f normalizes x right before lm_head.",
            slug="ch2_ln_f",
        ):
            with self.microbeat("b2a_raw_highway"):
                hdr2 = MathTex(
                    r"\text{PreNormLM:}\quad",
                    r"x \to \text{blocks}(x) \to \text{ln\_f}(x) \to \text{lm\_head}(x)",
                    font_size=27,
                )
                hdr2[0].set_color(C_TEAL)
                hdr2[1].set_color(C_WHITE)
                self.play(
                    FadeOut(ch1_end),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )
                self.set_header(hdr2, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45, leave=0.40))
                self.set_shape_badge(
                    r"\text{ln\_f}: (B,T,32)\to(B,T,32)",
                    color=C_GOLD,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30, leave=0.35),
                )

                # Pipeline nodes
                b_emb = make_gate_box(r"\text{Tok+Pos}", r"(B,8,32)", C_BLUE, width=1.75, height=0.90).move_to([-4.75, 0.30, 0.0])
                b_blks = make_gate_box(r"3\times\text{Block}", r"\text{Pre-Norm}", C_TEAL, width=2.05, height=0.90).move_to([-1.85, 0.30, 0.0])
                a1 = Arrow(b_emb.get_right(), b_blks.get_left(), buff=0.10, color=C_SILVER, stroke_width=2.2)

                drift_note = MathTex(
                    r"\text{Highway sum: }x_3 = x_0 + \sum_{l=1}^{3} \Delta_l\;\;(\text{un-normed})",
                    font_size=22,
                    color=C_GOLD,
                ).move_to([-2.0, -1.20, 0.0])

                self.play(
                    FadeIn(b_emb), GrowArrow(a1), FadeIn(b_blks), FadeIn(drift_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.85, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_add_ln_f"):
                b_lnf = _gold_badge_box(r"\text{ln\_f}", width=1.42, height=0.90, font_size=26).move_to([1.05, 0.30, 0.0])
                b_head = make_gate_box(r"\text{lm\_head}", r"32 \to 65", C_PURPLE, width=1.85, height=0.90).move_to([4.00, 0.30, 0.0])
                a2 = Arrow(b_blks.get_right(), b_lnf.get_left(), buff=0.10, color=C_GOLD, stroke_width=2.4)
                a3 = Arrow(b_lnf.get_right(), b_head.get_left(), buff=0.10, color=C_PURPLE, stroke_width=2.4)
                lnf_cap = MathTex(r"\text{nn.LayerNorm}(n_{\text{embd}})", font_size=21, color=C_YELLOW).next_to(b_lnf, UP, buff=0.22)

                self.play(
                    GrowArrow(a2),
                    FadeIn(b_lnf, scale=0.92),
                    FadeIn(lnf_cap, shift=DOWN * 0.08),
                    GrowArrow(a3),
                    FadeIn(b_head),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_clean_logits"):
                # Small 12-bar logit spectrum preview below lm_head
                bar_vals = [0.22, 0.35, 0.18, 0.88, 0.30, 0.42, 0.19, 0.54, 0.25, 0.61, 0.20, 0.33]
                spec = VGroup()
                xs_s = np.linspace(2.6, 5.4, len(bar_vals))
                base_s = Line([2.4, -2.05, 0.0], [5.6, -2.05, 0.0], color=C_DIM, stroke_width=1.2)
                spec.add(base_s)
                for i, v in enumerate(bar_vals):
                    col = C_YELLOW if i == 3 else C_PURPLE
                    b = Rectangle(
                        width=0.16,
                        height=v * 1.15,
                        fill_color=col if i == 3 else lerp_hex("#0D0812", col, 0.65),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.0,
                    ).move_to([xs_s[i], -2.05 + (v * 1.15) / 2.0, 0.0])
                    spec.add(b)
                spec_lbl = MathTex(r"\text{65 stabilized logits} \to \text{CE loss}", font_size=20, color=C_SILVER).next_to(base_s, DOWN, buff=0.14)
                pulse_arr = Arrow(b_head.get_bottom(), [4.0, -0.78, 0.0], buff=0.06, color=C_PURPLE, stroke_width=2.0)

                self.play(
                    GrowArrow(pulse_arr),
                    FadeIn(spec),
                    FadeIn(spec_lbl),
                    ShowPassingFlash(
                        Line(b_emb.get_center(), b_head.get_center(), color=C_YELLOW, stroke_width=4.0),
                        time_width=0.45,
                    ),
                    run_time=self.cue_time(0.88, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )
                ch2_grp = VGroup(b_emb, b_blks, b_lnf, b_head, a1, a2, a3, drift_note, lnf_cap, spec, spec_lbl, pulse_arr)

        # -------------------------------------------------------------------
        # CHAPTER 3: Training on M1 MPS
        # -------------------------------------------------------------------
        with self.chapter(
            "Training on M1 MPS",
            "Same tiny 3-block budget on M1 MPS reaches 2.06 val loss with smoother dynamics.",
            slug="ch3_train_h3",
        ):
            with self.microbeat("b3a_same_budget"):
                hdr3 = MathTex(
                    r"\text{Tiny M1 Config:}\quad",
                    r"n_{\text{layer}}=3,\;n_{\text{head}}=4,\;n_{\text{embd}}=32,\;\text{block}=8",
                    font_size=26,
                )
                hdr3[0].set_color(C_GOLD)
                hdr3[1].set_color(C_WHITE)
                self.play(
                    FadeOut(ch2_grp),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )
                self.set_header(hdr3, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45, leave=0.40))
                self.set_shape_badge(
                    r"\text{lr}=10^{-3},\;5000\text{ steps}",
                    color=C_TEAL,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30, leave=0.35),
                )

                knobs = [
                    (r"\text{batch\_size}", "32", C_BLUE),
                    (r"\text{block\_size}", "8", C_BLUE),
                    (r"n_{\text{embd}}", "32", C_TEAL),
                    (r"n_{\text{head}}", "4", C_TEAL),
                    (r"n_{\text{layer}}", "3", C_TEAL),
                    (r"\text{max\_iters}", "5000", C_GOLD),
                    (r"\text{lr}", r"10^{-3}", C_GOLD),
                ]
                tiles = VGroup()
                for k_tex, v_tex, col in knobs:
                    box = Rectangle(
                        width=1.52,
                        height=1.18,
                        fill_color=lerp_hex("#060A10", col, 0.14),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.5,
                    )
                    kt = MathTex(k_tex, font_size=19, color=C_SILVER).move_to(box.get_center() + UP * 0.26)
                    vt = MathTex(v_tex, font_size=28, color=col).move_to(box.get_center() + DOWN * 0.20)
                    tiles.add(VGroup(box, kt, vt))
                tiles.arrange(RIGHT, buff=0.18).move_to([0.0, 0.45, 0.0])

                sub_cmp = MathTex(
                    r"\text{Exact same budget as 3-Block Res} \;\Rightarrow\; \text{isolates Pre-Norm + ln\_f}",
                    font_size=22,
                    color=C_SILVER,
                ).move_to([0.0, -1.20, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(t, shift=UP * 0.12) for t in tiles], lag_ratio=0.08),
                    FadeIn(sub_cmp),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_loss_curve"):
                self.play(
                    FadeOut(VGroup(tiles, sub_cmp)),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )
                axes_grp, to_pt = _make_loss_axes(
                    origin=(-4.5, -2.00),
                    width=8.8,
                    height=3.95,
                    x_max=5000.0,
                    y_min=1.9,
                    y_max=4.3,
                    y_ticks=(2.0, 2.5, 3.0, 3.5, 4.0),
                )
                steps = [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]
                res_vals = [4.22, 2.56, 2.38, 2.29, 2.22, 2.18, 2.14, 2.12, 2.10, 2.08, 2.07]
                ln_vals = [4.20, 2.51, 2.34, 2.25, 2.19, 2.15, 2.12, 2.10, 2.08, 2.07, 2.06]

                c_res = _make_polyline([to_pt(s, v) for s, v in zip(steps, res_vals)], C_BLUE, stroke_width=2.2)
                c_ln = _make_polyline([to_pt(s, v) for s, v in zip(steps, ln_vals)], C_TEAL, stroke_width=3.2)

                dot_res = Dot(to_pt(5000, 2.07), radius=0.06, color=C_BLUE)
                dot_ln = Dot(to_pt(5000, 2.06), radius=0.07, color=C_YELLOW)
                lbl_res = MathTex(r"\text{3-Block Res: }2.07", font_size=20, color=C_BLUE).move_to([2.85, 0.25, 0.0])
                lbl_ln = MathTex(r"\text{Pre-Norm + ln\_f: }2.06", font_size=21, color=C_TEAL).move_to([2.85, -0.35, 0.0])

                self.play(
                    FadeIn(axes_grp),
                    Create(c_res),
                    Create(c_ln),
                    run_time=self.cue_time(0.65, lo=0.70, hi=1.70, leave=0.35),
                    rate_func=smooth,
                )
                self.play(
                    FadeIn(dot_res), FadeIn(dot_ln), FadeIn(lbl_res), FadeIn(lbl_ln),
                    run_time=self.cue_time(0.80, lo=0.40, hi=1.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3c_why_tiny_gain"):
                note_box = Rectangle(
                    width=5.6,
                    height=1.10,
                    fill_color=lerp_hex("#060A10", C_GOLD, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.6,
                ).move_to([1.35, 1.30, 0.0])
                note_txt = VGroup(
                    MathTex(r"\text{At }n_{\text{layer}}=3,\;\Delta\text{loss} = -0.01", font_size=21, color=C_GOLD),
                    MathTex(r"\text{Real payoff: deep, wide stability in Part I}", font_size=19, color=C_WHITE),
                ).arrange(DOWN, buff=0.10).move_to(note_box)

                self.play(
                    FadeIn(note_box), FadeIn(note_txt),
                    run_time=self.cue_time(0.85, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )
                ch3_grp = VGroup(axes_grp, c_res, c_ln, dot_res, dot_ln, lbl_res, lbl_ln, note_box, note_txt)

        # -------------------------------------------------------------------
        # CHAPTER 4: Architecture Complete
        # -------------------------------------------------------------------
        with self.chapter(
            "Architecture Complete",
            "Six rungs down to 2.06; the Transformer architecture is ready to scale in Part I.",
            slug="ch4_arch_done",
        ):
            with self.microbeat("b4a_ladder_six"):
                hdr4 = MathTex(
                    r"\text{Video 7 Training Ladder: Bigram }(2.49) \to \text{Pre-Norm }(2.06)",
                    font_size=27,
                    color=C_TEAL,
                )
                self.play(
                    FadeOut(ch3_grp),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )
                self.set_header(hdr4, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45, leave=0.40))
                self.set_shape_badge(
                    r"\text{Val Loss: }2.06",
                    color=C_GREEN,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30, leave=0.35),
                )

                ladder6 = _make_ladder_chart(
                    [
                        (r"\text{Bigram}", 2.49, C_RED),
                        (r"\text{1-Head}", 2.41, C_GOLD),
                        (r"\text{4-Head}", 2.28, C_BLUE),
                        (r"\text{+FFWD}", 2.25, C_BLUE),
                        (r"\text{3-Blk Res}", 2.07, C_PURPLE),
                        (r"\text{Pre-Norm}", 2.06, C_TEAL),
                    ],
                    y_base=-1.65,
                    max_bar_h=3.15,
                    y_floor=1.80,
                    y_ceil=2.60,
                    total_width=10.2,
                    highlight_idx=5,
                )

                self.play(
                    FadeIn(ladder6.base_line),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in ladder6.bars], lag_ratio=0.10),
                    FadeIn(ladder6.vals),
                    FadeIn(ladder6.names),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_bottleneck_size"):
                bot_txt = MathTex(
                    r"\text{Bottleneck is now capacity: }n_{\text{embd}}=32,\;\text{block\_size}=8",
                    font_size=23,
                    color=C_GOLD,
                ).move_to([0.0, -2.55, 0.0])
                hi_rect = SurroundingRectangle(ladder6.bars[5], color=C_YELLOW, buff=0.08, stroke_width=2.0)

                self.play(
                    Create(hi_rect),
                    FadeIn(bot_txt, shift=UP * 0.10),
                    run_time=self.cue_time(0.85, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_ready_scale"):
                next_badge = _gold_badge_box(
                    r"\text{Next (Part I): Scale Up + Dropout}",
                    width=5.4,
                    height=0.58,
                    font_size=22,
                ).move_to([0.0, 2.25, 0.0])

                self.play(
                    FadeIn(next_badge, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.80, lo=0.55, hi=1.50, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 7:i5 — Train the scaled GPT on M1 and compare the full ladder
# ===========================================================================
class Step7I5(BeatMovingCameraScene):
    step_id = "7:i5"
    step_title = "Train the scaled GPT on M1 and compare the full ladder"

    NARRATION = [
        # Chapter 1: Scaling Up on M1
        {
            "id": "b1a_tiny_to_m1",
            "narration": "Now that our Pre-Norm Transformer is complete, we scale width from thirty two to two hundred fifty six channels and deepen the stack to four blocks.",
            "pause": 0.25,
        },
        {
            "id": "b1b_context_window",
            "narration": "We also expand block size from eight characters to one hundred twenty eight, letting attention span full lines of Shakespearean verse and speaker names.",
            "pause": 0.30,
        },
        {
            "id": "b1c_m1_tuning",
            "narration": "With a gentler learning rate of three times ten to the minus four and two thousand steps, this config fits cleanly inside eight gigabytes on Apple Silicon M1.",
            "pause": 0.32,
        },
        # Chapter 2: Curbing Overfitting with Dropout
        {
            "id": "b2a_overfit_risk",
            "narration": "Scaling up a model on one million characters of Tiny Shakespeare creates a new danger: memorizing training snippets while validation loss stalls.",
            "pause": 0.26,
        },
        {
            "id": "b2b_three_dropouts",
            "narration": "Dropout of zero point two randomly silences twenty percent of connections after attention softmax, after the output projection, and at the end of each feed forward layer.",
            "pause": 0.30,
        },
        {
            "id": "b2c_train_val_gap",
            "narration": "Acting like an ensemble of sub-networks during training, dropout keeps validation loss falling steadily down to 1.69.",
            "pause": 0.32,
        },
        # Chapter 3: The Complete M1 Ladder
        {
            "id": "b3a_seven_rungs",
            "narration": "Plotting all seven M1 rungs side by side shows every piece of Video 7 paying off, from Bigram at 2.49 through Pre-Norm at 2.06 down to Scaled GPT at 1.69.",
            "pause": 0.28,
        },
        {
            "id": "b3b_biggest_drop",
            "narration": "That single 0.37 drop from 2.06 to 1.69 is almost as large as every earlier architectural upgrade combined.",
            "pause": 0.30,
        },
        {
            "id": "b3c_shakespeare_voice",
            "narration": "Generated text leaps from Bigram gibberish to recognizable Shakespearean dialogue complete with uppercase speaker cues like Romeo and Gloucester.",
            "pause": 0.34,
        },
        # Chapter 4: Hitting the Laptop Ceiling
        {
            "id": "b4a_m1_ceiling",
            "narration": "Even with M1 acceleration, two thousand steps at width two hundred fifty six takes about eight minutes, putting Karpathy's full six layer model beyond laptop speed.",
            "pause": 0.28,
        },
        {
            "id": "b4b_next_step_gpu",
            "narration": "Notice the remaining gap between our M1 mark at 1.69 and Karpathy's full Video 7 target at 1.48.",
            "pause": 0.30,
        },
        {
            "id": "b4c_bridge_i6",
            "narration": "In Step I6, we hand this exact architecture to an ephemeral Colab GPU to push all the way down to 1.48.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Scaling Up on M1
        # -------------------------------------------------------------------
        with self.chapter(
            "Scaling Up on M1",
            "Widen to n_embd=256, deepen to 4 layers, and stretch context to block_size=128 on M1 MPS.",
            slug="ch1_scale_m1",
        ):
            with self.microbeat("b1a_tiny_to_m1"):
                hdr1 = MathTex(
                    r"\text{Tiny Pre-Norm (H3)}",
                    r"\;\longrightarrow\;",
                    r"\text{M1 Scaled GPT (I5)}",
                    font_size=29,
                )
                hdr1[0].set_color(C_SILVER)
                hdr1[1].set_color(C_GOLD)
                hdr1[2].set_color(C_TEAL)
                self.set_header(hdr1, y=3.35, run_time=self.cue_time(0.24, lo=0.28, hi=0.50, leave=0.45))
                self.set_shape_badge(
                    r"\text{M1 MPS (8 GB)}",
                    color=C_TEAL,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.32, leave=0.40),
                )

                rows_data = [
                    (r"n_{\text{embd}}", "32", "256", r"8\times"),
                    (r"n_{\text{head}}", "4", "4", r"d_k=64"),
                    (r"n_{\text{layer}}", "3", "4", r"+1\text{ blk}"),
                    (r"\text{block\_size}", "8", "128", r"16\times"),
                    (r"\text{dropout}", "0.0", "0.2", r"\text{reg}"),
                ]
                tbl = VGroup()
                col_xs = [-3.6, -1.1, 1.5, 3.8]
                # Column headers
                h_row = VGroup(
                    MathTex(r"\text{Knob}", font_size=22, color=C_GREY).move_to([col_xs[0], 1.95, 0.0]),
                    MathTex(r"\text{Tiny (H3)}", font_size=22, color=C_SILVER).move_to([col_xs[1], 1.95, 0.0]),
                    MathTex(r"\text{M1 GPT (I5)}", font_size=22, color=C_TEAL).move_to([col_xs[2], 1.95, 0.0]),
                    MathTex(r"\text{Scale}", font_size=22, color=C_GOLD).move_to([col_xs[3], 1.95, 0.0]),
                )
                h_line = Line([-4.9, 1.62, 0.0], [4.9, 1.62, 0.0], color=C_DIM, stroke_width=1.4)
                tbl.add(h_row, h_line)

                row_mobs = VGroup()
                for idx, (k_t, v_old, v_new, mult) in enumerate(rows_data):
                    y = 1.15 - idx * 0.72
                    bg = Rectangle(
                        width=9.8,
                        height=0.58,
                        fill_color=lerp_hex("#000000", C_TEAL, 0.09 if idx % 2 == 0 else 0.04),
                        fill_opacity=1.0,
                        stroke_width=0,
                    ).move_to([0.0, y, 0.0])
                    r_g = VGroup(
                        bg,
                        MathTex(k_t, font_size=23, color=C_WHITE).move_to([col_xs[0], y, 0.0]),
                        MathTex(v_old, font_size=23, color=C_GREY).move_to([col_xs[1], y, 0.0]),
                        MathTex(v_new, font_size=25, color=C_TEAL).move_to([col_xs[2], y, 0.0]),
                        MathTex(mult, font_size=21, color=C_GOLD).move_to([col_xs[3], y, 0.0]),
                    )
                    row_mobs.add(r_g)

                self.play(
                    FadeIn(tbl),
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.12) for r in row_mobs], lag_ratio=0.12),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )
                ch1_tbl = VGroup(tbl, row_mobs)

            with self.microbeat("b1b_context_window"):
                self.play(
                    FadeOut(ch1_tbl),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )

                # Visual contrast: 8-char strip vs 128-char dialogue block
                tiny_lbl = MathTex(r"\text{H3: block\_size} = 8\text{ chars}", font_size=22, color=C_GREY).move_to([-2.8, 1.85, 0.0])
                tiny_box = Rectangle(
                    width=2.1, height=0.62,
                    fill_color=lerp_hex("#060A10", C_BLUE, 0.18), fill_opacity=1.0,
                    stroke_color=C_GREY, stroke_width=1.4,
                ).move_to([-2.8, 1.05, 0.0])
                tiny_txt = MathTex(r"\text{``First Ci''}", font_size=22, color=C_SILVER).move_to(tiny_box)

                big_lbl = MathTex(r"\text{I5: block\_size} = 128\text{ chars (16}\times\text{ window)}", font_size=23, color=C_TEAL).move_to([0.0, -0.05, 0.0])
                big_box = Rectangle(
                    width=10.4, height=1.75,
                    fill_color=lerp_hex("#040B0D", C_TEAL, 0.14), fill_opacity=1.0,
                    stroke_color=C_TEAL, stroke_width=1.8,
                ).move_to([0.0, -1.30, 0.0])
                big_lines = VGroup(
                    MathTex(r"\text{First Citizen: Before we proceed any further, hear me speak.}", font_size=20, color=C_WHITE),
                    MathTex(r"\text{All: Speak, speak.   First Citizen: You are all resolved rather}", font_size=20, color=C_TEAL),
                    MathTex(r"\text{to die than to famish?}", font_size=20, color=C_GOLD),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(big_box)

                self.play(
                    FadeIn(tiny_lbl), FadeIn(tiny_box), FadeIn(tiny_txt),
                    run_time=self.cue_time(0.35, lo=0.35, hi=0.80, leave=0.40),
                    rate_func=smooth,
                )
                self.play(
                    FadeIn(big_lbl),
                    GrowFromEdge(big_box, LEFT),
                    LaggedStart(*[FadeIn(l, shift=RIGHT * 0.10) for l in big_lines], lag_ratio=0.18),
                    run_time=self.cue_time(0.88, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )
                ch1_ctx = VGroup(tiny_lbl, tiny_box, tiny_txt, big_lbl, big_box, big_lines)

            with self.microbeat("b1c_m1_tuning"):
                self.play(
                    FadeOut(ch1_ctx),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )
                cards = [
                    (r"\text{learning\_rate}", r"3 \times 10^{-4}", r"\text{gentler for wide net}", C_GOLD),
                    (r"\text{batch\_size}", r"32", r"\text{fits 8 GB M1 RAM}", C_BLUE),
                    (r"\text{max\_iters}", r"2000", r"\sim 8\text{ min on M1 MPS}", C_TEAL),
                ]
                c_grp = VGroup()
                for title_t, val_t, sub_t, col in cards:
                    box = Rectangle(
                        width=3.35, height=2.25,
                        fill_color=lerp_hex("#060A10", col, 0.13), fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.6,
                    )
                    t1 = MathTex(title_t, font_size=21, color=C_SILVER).move_to(box.get_center() + UP * 0.68)
                    t2 = MathTex(val_t, font_size=34, color=col).move_to(box.get_center() + UP * 0.02)
                    t3 = MathTex(sub_t, font_size=18, color=C_GREY).move_to(box.get_center() + DOWN * 0.68)
                    c_grp.add(VGroup(box, t1, t2, t3))
                c_grp.arrange(RIGHT, buff=0.36).move_to([0.0, 0.0, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=UP * 0.14) for c in c_grp], lag_ratio=0.14),
                    run_time=self.cue_time(0.88, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )
                ch1_cards = c_grp

        # -------------------------------------------------------------------
        # CHAPTER 2: Curbing Overfitting with Dropout
        # -------------------------------------------------------------------
        with self.chapter(
            "Curbing Overfitting with Dropout",
            "Dropout (0.2) in attention, projection, and FFN prevents memorization on Tiny Shakespeare.",
            slug="ch2_dropout",
        ):
            with self.microbeat("b2a_overfit_risk"):
                hdr2 = MathTex(
                    r"\text{Regularization:}\quad\text{dropout} = 0.2\text{ in 3 places}",
                    font_size=29,
                    color=C_GOLD,
                )
                self.play(
                    FadeOut(ch1_cards),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )
                self.set_header(hdr2, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45, leave=0.40))
                self.set_shape_badge(
                    r"p_{\text{drop}} = 0.2",
                    color=C_GOLD,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30, leave=0.35),
                )

                # Overfitting sketch: train drops, un-regularized val rebounds
                ax_ov, to_ov = _make_loss_axes(
                    origin=(-4.3, -1.95),
                    width=8.6,
                    height=3.85,
                    x_max=2000.0,
                    x_ticks=(0, 500, 1000, 1500, 2000),
                    y_min=1.3,
                    y_max=3.3,
                    y_ticks=(1.5, 2.0, 2.5, 3.0),
                )
                st_ov = [0, 400, 800, 1200, 1600, 2000]
                tr_ov = [3.15, 2.05, 1.72, 1.54, 1.42, 1.34]
                vl_bad = [3.18, 2.15, 1.92, 1.90, 1.97, 2.06]
                c_tr = _make_polyline([to_ov(s, v) for s, v in zip(st_ov, tr_ov)], C_BLUE, stroke_width=2.6)
                c_bad = _make_polyline([to_ov(s, v) for s, v in zip(st_ov, vl_bad)], C_RED, stroke_width=2.8)
                l_tr = MathTex(r"\text{Train loss}", font_size=20, color=C_BLUE).move_to([2.95, -1.35, 0.0])
                l_bad = MathTex(r"\text{Val without dropout (overfits)}", font_size=20, color=C_RED).move_to([1.95, 0.45, 0.0])

                self.play(
                    FadeIn(ax_ov), Create(c_tr), Create(c_bad), FadeIn(l_tr), FadeIn(l_bad),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )
                ov_grp = VGroup(ax_ov, c_tr, c_bad, l_tr, l_bad)

            with self.microbeat("b2b_three_dropouts"):
                self.play(
                    FadeOut(ov_grp),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )

                # Three dropout sites inside a Transformer block
                s1 = make_gate_box(r"\text{Head: softmax}(\text{wei})", "", C_BLUE, width=3.15, height=0.86).move_to([-3.85, 0.85, 0.0])
                s2 = make_gate_box(r"\text{MHA: proj}(\text{out})", "", C_TEAL, width=3.15, height=0.86).move_to([0.0, 0.85, 0.0])
                s3 = make_gate_box(r"\text{FFWD: }4C \to C", "", C_PURPLE, width=3.15, height=0.86).move_to([3.85, 0.85, 0.0])

                d1 = _gold_badge_box(r"\text{Dropout}(0.2)", width=2.45, height=0.56, font_size=21).move_to([-3.85, -0.55, 0.0])
                d2 = _gold_badge_box(r"\text{Dropout}(0.2)", width=2.45, height=0.56, font_size=21).move_to([0.0, -0.55, 0.0])
                d3 = _gold_badge_box(r"\text{Dropout}(0.2)", width=2.45, height=0.56, font_size=21).move_to([3.85, -0.55, 0.0])

                ar1 = Arrow(s1.get_bottom(), d1.get_top(), buff=0.08, color=C_GOLD, stroke_width=2.2)
                ar2 = Arrow(s2.get_bottom(), d2.get_top(), buff=0.08, color=C_GOLD, stroke_width=2.2)
                ar3 = Arrow(s3.get_bottom(), d3.get_top(), buff=0.08, color=C_GOLD, stroke_width=2.2)

                # Mini 10-neuron mask row showing 20% dropped cells
                mask_cells = VGroup()
                dropped = {2, 7}
                for i in range(10):
                    is_drop = i in dropped
                    cell = Rectangle(
                        width=0.54, height=0.38,
                        fill_color="#120808" if is_drop else lerp_hex("#060A10", C_TEAL, 0.45),
                        fill_opacity=1.0,
                        stroke_color=C_RED_D if is_drop else C_TEAL,
                        stroke_width=1.3,
                    )
                    lbl = MathTex("0" if is_drop else "1", font_size=18, color=C_RED if is_drop else C_WHITE).move_to(cell)
                    mask_cells.add(VGroup(cell, lbl))
                mask_cells.arrange(RIGHT, buff=0.08).move_to([0.0, -1.90, 0.0])
                mask_lbl = MathTex(r"\text{Random 20\% zeroed each train step (off in eval)}", font_size=19, color=C_SILVER).next_to(mask_cells, DOWN, buff=0.18)

                self.play(
                    FadeIn(VGroup(s1, s2, s3)),
                    GrowArrow(ar1), GrowArrow(ar2), GrowArrow(ar3),
                    FadeIn(VGroup(d1, d2, d3)),
                    run_time=self.cue_time(0.55, lo=0.55, hi=1.30, leave=0.35),
                    rate_func=smooth,
                )
                self.play(
                    LaggedStart(*[FadeIn(c, scale=0.85) for c in mask_cells], lag_ratio=0.06),
                    FadeIn(mask_lbl),
                    run_time=self.cue_time(0.85, lo=0.55, hi=1.50, leave=0.25),
                    rate_func=smooth,
                )
                drop_grp = VGroup(s1, s2, s3, d1, d2, d3, ar1, ar2, ar3, mask_cells, mask_lbl)

            with self.microbeat("b2c_train_val_gap"):
                self.play(
                    FadeOut(drop_grp),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )
                ax_ok, to_ok = _make_loss_axes(
                    origin=(-4.3, -1.95),
                    width=8.6,
                    height=3.85,
                    x_max=2000.0,
                    x_ticks=(0, 500, 1000, 1500, 2000),
                    y_min=1.3,
                    y_max=3.3,
                    y_ticks=(1.5, 2.0, 2.5, 3.0),
                )
                st_ok = [0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000]
                vl_ok = [3.22, 2.38, 2.12, 1.96, 1.85, 1.78, 1.74, 1.71, 1.69]
                c_ok = _make_polyline([to_ok(s, v) for s, v in zip(st_ok, vl_ok)], C_GREEN, stroke_width=3.2)
                d_ok = Dot(to_ok(2000, 1.69), radius=0.075, color=C_YELLOW)
                l_ok = MathTex(r"\text{M1 Scaled GPT Val Loss: }1.69", font_size=22, color=C_GREEN).move_to([1.65, 0.20, 0.0])

                self.play(
                    FadeIn(ax_ok),
                    Create(c_ok),
                    FadeIn(d_ok),
                    FadeIn(l_ok),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch2_end = VGroup(ax_ok, c_ok, d_ok, l_ok)

        # -------------------------------------------------------------------
        # CHAPTER 3: The Complete M1 Ladder
        # -------------------------------------------------------------------
        with self.chapter(
            "The Complete M1 Ladder",
            "Seven rungs on M1 MPS: from Bigram (2.49) down to Scaled GPT (1.69).",
            slug="ch3_m1_ladder",
        ):
            with self.microbeat("b3a_seven_rungs"):
                hdr3 = MathTex(
                    r"\text{Full M1 Training Ladder: }2.49 \to 1.69",
                    font_size=30,
                    color=C_GREEN,
                )
                self.play(
                    FadeOut(ch2_end),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )
                self.set_header(hdr3, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45, leave=0.40))
                self.set_shape_badge(
                    r"\text{7 M1 Rungs}",
                    color=C_GREEN,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30, leave=0.35),
                )

                ladder7 = _make_ladder_chart(
                    [
                        (r"\text{Bigram}", 2.49, C_RED),
                        (r"\text{1-Head}", 2.41, C_GOLD),
                        (r"\text{4-Head}", 2.28, C_BLUE),
                        (r"\text{+FFWD}", 2.25, C_BLUE),
                        (r"\text{3-Blk}", 2.07, C_PURPLE),
                        (r"\text{PreNorm}", 2.06, C_TEAL),
                        (r"\text{M1 GPT}", 1.69, C_GREEN),
                    ],
                    y_base=-1.70,
                    max_bar_h=3.20,
                    y_floor=1.35,
                    y_ceil=2.62,
                    total_width=10.8,
                    highlight_idx=6,
                )

                self.play(
                    FadeIn(ladder7.base_line),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in ladder7.bars], lag_ratio=0.09),
                    FadeIn(ladder7.vals),
                    FadeIn(ladder7.names),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_biggest_drop"):
                # Annotate the -0.37 drop from Pre-Norm (bar 5) to M1 GPT (bar 6)
                top5 = ladder7.bars[5].get_top()
                top6 = ladder7.bars[6].get_top()
                drop_arr = Arrow(
                    [top6[0], top5[1], 0.0],
                    [top6[0], top6[1] + 0.42, 0.0],
                    buff=0.04,
                    color=C_YELLOW,
                    stroke_width=2.8,
                )
                guide = DashedLine(
                    [top5[0] + 0.30, top5[1], 0.0],
                    [top6[0] + 0.30, top5[1], 0.0],
                    color=C_GREY,
                    stroke_width=1.2,
                )
                delta_badge = _gold_badge_box(r"\Delta = -0.37", width=1.85, height=0.50, font_size=21)
                delta_badge.next_to(guide, UP, buff=0.14).shift(RIGHT * 0.15)

                self.play(
                    Create(guide),
                    GrowArrow(drop_arr),
                    FadeIn(delta_badge, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.85, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )
                ch3_ladder = VGroup(ladder7, guide, drop_arr, delta_badge)

            with self.microbeat("b3c_shakespeare_voice"):
                self.play(
                    FadeOut(ch3_ladder),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )

                # Side-by-side sample comparison: Bigram vs M1 Scaled GPT
                def _sample_panel(cx: float, title_t: str, lines_t: list[str], col: str) -> VGroup:
                    box = Rectangle(
                        width=5.4, height=3.6,
                        fill_color=lerp_hex("#05080D", col, 0.11), fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.7,
                    ).move_to([cx, -0.10, 0.0])
                    ttl = MathTex(title_t, font_size=24, color=col).move_to([cx, 1.32, 0.0])
                    sep = Line([cx - 2.35, 1.00, 0.0], [cx + 2.35, 1.00, 0.0], color=C_DIM, stroke_width=1.2)
                    body = VGroup(*[MathTex(lt, font_size=19, color=C_WHITE) for lt in lines_t])
                    body.arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([cx, -0.40, 0.0])
                    return VGroup(box, ttl, sep, body)

                sp_bi = _sample_panel(
                    -3.05,
                    r"\text{Bigram (Val }2.49\text{)}",
                    [
                        r"\text{Shisacas le}",
                        r"\text{Heiet havenuke g h hough}",
                        r"\text{jooo me s mimerdndoun ave t.}",
                        r"\text{LApu is yfond es nigond}",
                    ],
                    C_RED,
                )
                sp_m1 = _sample_panel(
                    3.05,
                    r"\text{M1 Scaled GPT (Val }1.69\text{)}",
                    [
                        r"\text{ROMEO:}",
                        r"\text{And he we! sir: Villays here}",
                        r"\text{GLOUCESTER:}",
                        r"\text{Whatorous will then; by will}",
                    ],
                    C_GREEN,
                )

                self.play(
                    FadeIn(sp_bi, shift=RIGHT * 0.12),
                    FadeIn(sp_m1, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch3_samples = VGroup(sp_bi, sp_m1)

        # -------------------------------------------------------------------
        # CHAPTER 4: Hitting the Laptop Ceiling
        # -------------------------------------------------------------------
        with self.chapter(
            "Hitting the Laptop Ceiling",
            "M1 reaches 1.69 in ~8 minutes; Colab GPU unlocks Karpathy's 10.7M config at 1.48.",
            slug="ch4_m1_ceiling",
        ):
            with self.microbeat("b4a_m1_ceiling"):
                hdr4 = MathTex(
                    r"\text{M1 Ceiling }(1.69) \;\longrightarrow\; \text{Colab GPU Target }(1.48)",
                    font_size=28,
                    color=C_GOLD,
                )
                self.play(
                    FadeOut(ch3_samples),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )
                self.set_header(hdr4, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45, leave=0.40))
                self.set_shape_badge(
                    r"1.69 \to 1.48",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30, leave=0.35),
                )

                m1_box = make_gate_box(r"\text{M1 Air (MPS)}", r"256\text{d},\;4\text{L},\;\sim 8\text{ min}", C_GREEN, width=3.9, height=1.35).move_to([-2.9, 0.35, 0.0])
                gpu_box = make_gate_box(r"\text{Colab L4 GPU}", r"384\text{d},\;6\text{L},\;10.7\text{M}", C_GOLD, width=3.9, height=1.35).move_to([2.9, 0.35, 0.0])
                arr_go = Arrow(m1_box.get_right(), gpu_box.get_left(), buff=0.18, color=C_YELLOW, stroke_width=2.8)

                self.play(
                    FadeIn(m1_box), GrowArrow(arr_go), FadeIn(gpu_box),
                    run_time=self.cue_time(0.88, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_next_step_gpu"):
                # Loss gap bar pair: 1.69 vs 1.48
                y0 = -2.25
                base_g = Line([-4.6, y0, 0.0], [4.6, y0, 0.0], color=C_DIM, stroke_width=1.4)
                b_m1 = _sharp_bar(2.0, 1.25, C_GREEN).move_to([-2.9, y0 + 0.625, 0.0])
                b_gpu = _sharp_bar(2.0, 0.82, C_GOLD).move_to([2.9, y0 + 0.41, 0.0])
                n_m1 = MathTex(r"1.69", font_size=24, color=C_GREEN).next_to(b_m1, UP, buff=0.10)
                n_gpu = MathTex(r"1.48", font_size=24, color=C_YELLOW).next_to(b_gpu, UP, buff=0.10)
                dash_t = DashedLine([-4.5, y0 + 0.82, 0.0], [4.5, y0 + 0.82, 0.0], color=C_YELLOW, stroke_width=1.3)

                self.play(
                    FadeIn(base_g),
                    GrowFromEdge(b_m1, DOWN),
                    GrowFromEdge(b_gpu, DOWN),
                    Create(dash_t),
                    FadeIn(n_m1), FadeIn(n_gpu),
                    run_time=self.cue_time(0.88, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_bridge_i6"):
                hi_gpu = SurroundingRectangle(gpu_box, color=C_YELLOW, buff=0.10, stroke_width=2.2)
                self.play(
                    Create(hi_gpu),
                    run_time=self.cue_time(0.80, lo=0.55, hi=1.50, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 7:i6 — Train Karpathy's exact 10.7M GPT on Colab GPU
# ===========================================================================
class Step7I6(BeatMovingCameraScene):
    step_id = "7:i6"
    step_title = "Train Karpathy's exact 10.7M GPT on Colab GPU"

    NARRATION = [
        # Chapter 1: Karpathy's Exact 10.7M Config
        {
            "id": "b1a_exact_knobs",
            "narration": "Here is Karpathy's exact Video 7 configuration: three hundred eighty four channels, six attention heads, six layers, two hundred fifty six context length, and dropout zero point two.",
            "pause": 0.25,
        },
        {
            "id": "b1b_param_budget",
            "narration": "Stacked together, those six Pre-Norm Transformer blocks account for roughly ten point seven million trainable parameters.",
            "pause": 0.30,
        },
        {
            "id": "b1c_compute_jump",
            "narration": "Doubling context to two hundred fifty six quadruples attention work per head, and running sixty four sequences for five thousand steps demands a dedicated GPU.",
            "pause": 0.32,
        },
        # Chapter 2: Why Colab GPU Makes It Feasible
        {
            "id": "b2a_throughput",
            "narration": "A Colab L4 or T4 GPU executes thousands of matrix multiply tiles in parallel across dedicated tensor cores.",
            "pause": 0.26,
        },
        {
            "id": "b2b_wall_time",
            "narration": "What would grind for hours on a laptop finishes all five thousand training steps in roughly two to four minutes on a Colab L4.",
            "pause": 0.30,
        },
        {
            "id": "b2c_loss_descent",
            "narration": "Over those five thousand steps, validation loss plunges past our M1 ceiling of 1.69 all the way down to Karpathy's famous 1.48 mark.",
            "pause": 0.32,
        },
        # Chapter 3: From Gibberish to Shakespeare
        {
            "id": "b3a_three_samples",
            "narration": "Compare generated text across three milestones: Bigram gibberish at 2.49, noisy dialogue on M1 at 1.69, and fluent Shakespearean scenes at 1.48.",
            "pause": 0.28,
        },
        {
            "id": "b3b_character_mastery",
            "narration": "Predicting one character at a time, the ten point seven million parameter model learns speaker formatting, blank verse rhythm, punctuation, and grammatical English.",
            "pause": 0.30,
        },
        {
            "id": "b3c_no_rules",
            "narration": "Not a single grammar rule or dictionary was ever coded; every bit of structure emerged from self-attention, residual streams, LayerNorm, and cross entropy.",
            "pause": 0.34,
        },
        # Chapter 4: Video 7 Complete
        {
            "id": "b4a_full_8_ladder",
            "narration": "Across all eight rungs of Video 7, validation loss drops by more than a full nat, from 2.49 at Bigram down to 1.48 at the full GPT.",
            "pause": 0.28,
        },
        {
            "id": "b4b_char_limit",
            "narration": "Only one big limitation remains: because every token is a single character, a two hundred fifty six token window covers only about forty words.",
            "pause": 0.30,
        },
        {
            "id": "b4c_bridge_v8",
            "narration": "In Video 8, we replace characters with a GPT-4 style BPE tokenizer so this exact Transformer architecture can read whole subwords and scale to GPT-2.",
            "pause": 0.42,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Karpathy's Exact 10.7M Config
        # -------------------------------------------------------------------
        with self.chapter(
            "Karpathy's Exact 10.7M Config",
            "n_embd=384, n_head=6, n_layer=6, block_size=256, batch_size=64, max_iters=5000 (~10.7M params).",
            slug="ch1_exact_10m",
        ):
            with self.microbeat("b1a_exact_knobs"):
                hdr1 = MathTex(
                    r"\text{Karpathy's Exact Video 7 GPT:}\quad",
                    r"\sim 10.7\text{M Parameters}",
                    font_size=29,
                )
                hdr1[0].set_color(C_WHITE)
                hdr1[1].set_color(C_YELLOW)
                self.set_header(hdr1, y=3.35, run_time=self.cue_time(0.24, lo=0.28, hi=0.50, leave=0.45))
                self.set_shape_badge(
                    r"\text{Colab L4 / T4 GPU}",
                    color=C_GOLD,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.32, leave=0.40),
                )

                knobs_grid = [
                    (r"n_{\text{embd}}", "384", C_TEAL),
                    (r"n_{\text{head}}", "6", C_TEAL),
                    (r"n_{\text{layer}}", "6", C_TEAL),
                    (r"\text{block\_size}", "256", C_BLUE),
                    (r"\text{batch\_size}", "64", C_BLUE),
                    (r"\text{max\_iters}", "5000", C_GOLD),
                    (r"\text{dropout}", "0.2", C_PURPLE),
                    (r"\text{lr}", r"3\times 10^{-4}", C_GOLD),
                ]
                tiles = VGroup()
                for k_t, v_t, col in knobs_grid:
                    box = Rectangle(
                        width=2.35, height=1.32,
                        fill_color=lerp_hex("#060A10", col, 0.14), fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.6,
                    )
                    kt = MathTex(k_t, font_size=20, color=C_SILVER).move_to(box.get_center() + UP * 0.30)
                    vt = MathTex(v_t, font_size=28, color=col).move_to(box.get_center() + DOWN * 0.20)
                    tiles.add(VGroup(box, kt, vt))
                tiles.arrange_in_grid(rows=2, cols=4, buff=0.26).move_to([0.0, 0.15, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(t, shift=UP * 0.12) for t in tiles], lag_ratio=0.07),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_param_budget"):
                self.play(
                    FadeOut(tiles),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )

                # 6 stacked Transformer blocks on the left, parameter breakdown on the right
                stack = VGroup()
                for i in range(6):
                    b = Rectangle(
                        width=3.6, height=0.52,
                        fill_color=lerp_hex("#061015", C_TEAL, 0.22 + 0.08 * i), fill_opacity=1.0,
                        stroke_color=C_TEAL, stroke_width=1.5,
                    )
                    lbl = MathTex(rf"\text{{Block {i + 1}: 6 heads (}}d_k=64\text{{) + 1536 FFN}}", font_size=18, color=C_WHITE).move_to(b)
                    stack.add(VGroup(b, lbl))
                stack.arrange(UP, buff=0.10).move_to([-2.4, 0.05, 0.0])

                total_badge = _gold_badge_box(r"\approx 10.74\text{M params}", width=3.6, height=0.66, font_size=25).move_to([2.75, 1.15, 0.0])
                brkd = VGroup(
                    MathTex(r"\text{6 Blocks: }\approx 10.63\text{M}\;(99.0\%)", font_size=21, color=C_TEAL),
                    MathTex(r"\text{Pos Emb (256}\times\text{384): }0.10\text{M}", font_size=20, color=C_BLUE),
                    MathTex(r"\text{Tok + Head (65}\times\text{384): }0.05\text{M}", font_size=20, color=C_SILVER),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.24).move_to([2.75, -0.45, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(blk, shift=UP * 0.10) for blk in stack], lag_ratio=0.10),
                    FadeIn(total_badge, scale=0.92),
                    FadeIn(brkd),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )
                ch1_stack = VGroup(stack, total_badge, brkd)

            with self.microbeat("b1c_compute_jump"):
                self.play(
                    FadeOut(ch1_stack),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )
                eq_cost = MathTex(
                    r"\text{Attention cost} \propto B \cdot L \cdot T^2 \cdot C",
                    font_size=30,
                    color=C_GOLD,
                ).move_to([0.0, 1.55, 0.0])

                # 3 multiplier boxes: T^2 (4x), B (2x), Steps x Layers (3.75x) -> ~30x total compute
                m_cards = [
                    (r"T: 128 \to 256", r"4\times\text{ attn }T^2", C_BLUE),
                    (r"B: 32 \to 64", r"2\times\text{ batch}", C_TEAL),
                    (r"L,S: 4,2\text{k} \to 6,5\text{k}", r"3.75\times\text{ depth/steps}", C_PURPLE),
                ]
                mg = VGroup()
                for t_top, t_bot, col in m_cards:
                    box = Rectangle(
                        width=3.25, height=1.55,
                        fill_color=lerp_hex("#060A10", col, 0.14), fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.6,
                    )
                    m1 = MathTex(t_top, font_size=21, color=C_SILVER).move_to(box.get_center() + UP * 0.32)
                    m2 = MathTex(t_bot, font_size=24, color=col).move_to(box.get_center() + DOWN * 0.28)
                    mg.add(VGroup(box, m1, m2))
                mg.arrange(RIGHT, buff=0.35).move_to([0.0, -0.20, 0.0])

                tot_c = MathTex(r"\Rightarrow\;\sim 30\times\text{ more FLOPs than M1 GPT}", font_size=24, color=C_YELLOW).move_to([0.0, -1.95, 0.0])

                self.play(
                    FadeIn(eq_cost, shift=DOWN * 0.10),
                    LaggedStart(*[FadeIn(m, shift=UP * 0.12) for m in mg], lag_ratio=0.14),
                    FadeIn(tot_c),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )
                ch1_cost = VGroup(eq_cost, mg, tot_c)

        # -------------------------------------------------------------------
        # CHAPTER 2: Why Colab GPU Makes It Feasible
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Colab GPU Makes It Feasible",
            "GPU tensor cores finish 5,000 steps in ~2-4 minutes, pushing val loss down to 1.48.",
            slug="ch2_gpu_speed",
        ):
            with self.microbeat("b2a_throughput"):
                hdr2 = MathTex(
                    r"\text{GPU Tensor-Core Parallelism:}\quad (B, T, C) \text{ GEMM Tiles}",
                    font_size=28,
                    color=C_GOLD,
                )
                self.play(
                    FadeOut(ch1_cost),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )
                self.set_header(hdr2, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45, leave=0.40))
                self.set_shape_badge(
                    r"\text{64}\times\text{256} = 16{,}384\text{ tok/step}",
                    color=C_GOLD,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30, leave=0.35),
                )

                # Left: compact laptop core grid (2x4); Right: wide GPU tensor-core grid (6x8)
                def _core_grid(rows: int, cols: int, cell: float, col: str, title_t: str, cx: float) -> VGroup:
                    g = VGroup()
                    for r in range(rows):
                        for c in range(cols):
                            sq = Rectangle(
                                width=cell, height=cell,
                                fill_color=lerp_hex("#060A10", col, 0.55), fill_opacity=1.0,
                                stroke_color=col, stroke_width=0.9,
                            )
                            sq.move_to([
                                cx + (c - (cols - 1) / 2.0) * (cell + 0.06),
                                0.05 + ((rows - 1) / 2.0 - r) * (cell + 0.06),
                                0.0,
                            ])
                            g.add(sq)
                    ttl = MathTex(title_t, font_size=23, color=col).next_to(g, UP, buff=0.24)
                    return VGroup(ttl, g)

                g_m1 = _core_grid(2, 4, 0.34, C_BLUE, r"\text{Laptop MPS}", -3.2)
                g_gpu = _core_grid(6, 8, 0.34, C_GOLD, r"\text{Colab L4 / T4 Tensor Cores}", 2.2)
                div2 = Line([-0.65, 2.25, 0.0], [-0.65, -2.15, 0.0], color=C_DIM, stroke_width=1.4)

                self.play(
                    FadeIn(div2), FadeIn(g_m1[0]), FadeIn(g_gpu[0]),
                    LaggedStart(*[FadeIn(sq, scale=0.8) for sq in g_m1[1]], lag_ratio=0.05),
                    LaggedStart(*[FadeIn(sq, scale=0.8) for sq in g_gpu[1]], lag_ratio=0.015),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )
                ch2_cores = VGroup(div2, g_m1, g_gpu)

            with self.microbeat("b2b_wall_time"):
                self.play(
                    FadeOut(ch2_cores),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )

                # Horizontal wall-time comparison bars
                t_lbl = MathTex(r"\text{Wall-Clock Time for 10.7M GPT (5,000 steps)}", font_size=25, color=C_SILVER).move_to([0.0, 1.85, 0.0])
                b_lap = _sharp_bar(8.2, 0.68, C_RED).align_to([-4.2, 0.0, 0.0], LEFT).shift(UP * 0.55)
                b_l4 = _sharp_bar(0.85, 0.68, C_GREEN).align_to([-4.2, 0.0, 0.0], LEFT).shift(DOWN * 0.85)
                l_lap = MathTex(r"\text{Laptop (est.): }\sim 2\text{--}3\text{ hours}", font_size=22, color=C_RED).next_to(b_lap, UP, buff=0.14).align_to(b_lap, LEFT)
                l_l4 = MathTex(r"\text{Colab L4 GPU: }\sim 2\text{--}4\text{ minutes}", font_size=23, color=C_GREEN).next_to(b_l4, UP, buff=0.14).align_to(b_l4, LEFT)
                auto_k = MathTex(r"\text{Ephemeral GPU runtime auto-terminates after results return}", font_size=19, color=C_GREY).move_to([0.0, -2.05, 0.0])

                self.play(
                    FadeIn(t_lbl),
                    FadeIn(l_lap), GrowFromEdge(b_lap, LEFT),
                    FadeIn(l_l4), GrowFromEdge(b_l4, LEFT),
                    FadeIn(auto_k),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch2_time = VGroup(t_lbl, b_lap, b_l4, l_lap, l_l4, auto_k)

            with self.microbeat("b2c_loss_descent"):
                self.play(
                    FadeOut(ch2_time),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )
                ax_g, to_g = _make_loss_axes(
                    origin=(-4.5, -2.00),
                    width=8.8,
                    height=3.95,
                    x_max=5000.0,
                    x_ticks=(0, 1000, 2000, 3000, 4000, 5000),
                    y_min=1.3,
                    y_max=4.3,
                    y_ticks=(1.5, 2.0, 2.5, 3.0, 3.5, 4.0),
                )
                st_g = [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]
                vl_g = [4.28, 2.02, 1.72, 1.61, 1.56, 1.53, 1.51, 1.50, 1.49, 1.48, 1.48]
                c_gpu = _make_polyline([to_g(s, v) for s, v in zip(st_g, vl_g)], C_YELLOW, stroke_width=3.2)
                d_148 = Dot(to_g(5000, 1.48), radius=0.08, color=C_YELLOW)

                # Reference dashed lines for Bigram (2.49) and M1 GPT (1.69)
                ref_bi = DashedLine(to_g(0, 2.49), to_g(5000, 2.49), color=C_RED, stroke_width=1.2)
                ref_m1 = DashedLine(to_g(0, 1.69), to_g(5000, 1.69), color=C_GREEN, stroke_width=1.2)
                t_bi = MathTex(r"\text{Bigram }2.49", font_size=18, color=C_RED).move_to([3.1, to_g(5000, 2.49)[1] + 0.22, 0.0])
                t_m1 = MathTex(r"\text{M1 GPT }1.69", font_size=18, color=C_GREEN).move_to([3.1, to_g(5000, 1.69)[1] + 0.22, 0.0])
                t_g = MathTex(r"\text{10.7M: }1.48", font_size=21, color=C_YELLOW).next_to(d_148, RIGHT, buff=0.16)

                self.play(
                    FadeIn(ax_g), Create(ref_bi), Create(ref_m1), FadeIn(t_bi), FadeIn(t_m1),
                    Create(c_gpu), FadeIn(d_148), FadeIn(t_g),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )
                ch2_curve = VGroup(ax_g, ref_bi, ref_m1, t_bi, t_m1, c_gpu, d_148, t_g)

        # -------------------------------------------------------------------
        # CHAPTER 3: From Gibberish to Shakespeare
        # -------------------------------------------------------------------
        with self.chapter(
            "From Gibberish to Shakespeare",
            "Pure character-level prediction emerges into speaker cues, blank verse, and coherent dialogue.",
            slug="ch3_shakespeare",
        ):
            with self.microbeat("b3a_three_samples"):
                hdr3 = MathTex(
                    r"\text{Qualitative Leap: }2.49 \to 1.69 \to 1.48",
                    font_size=29,
                    color=C_YELLOW,
                )
                self.play(
                    FadeOut(ch2_curve),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )
                self.set_header(hdr3, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45, leave=0.40))
                self.set_shape_badge(
                    r"\text{65-char vocab}",
                    color=C_TEAL,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30, leave=0.35),
                )

                def _col_card(cx: float, ttl: str, lines: list[str], col: str) -> VGroup:
                    box = Rectangle(
                        width=3.65, height=3.85,
                        fill_color=lerp_hex("#05080D", col, 0.11), fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.7,
                    ).move_to([cx, -0.05, 0.0])
                    t = MathTex(ttl, font_size=21, color=col).move_to([cx, 1.50, 0.0])
                    sp = Line([cx - 1.55, 1.18, 0.0], [cx + 1.55, 1.18, 0.0], color=C_DIM, stroke_width=1.1)
                    body = VGroup(*[MathTex(l, font_size=17, color=C_WHITE) for l in lines])
                    body.arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([cx, -0.35, 0.0])
                    return VGroup(box, t, sp, body)

                c1 = _col_card(-4.05, r"\text{Bigram (2.49)}", [
                    r"\text{Shisacas le}",
                    r"\text{Heiet havenuke}",
                    r"\text{jooo me s mimer}",
                    r"\text{LApu is yfond}",
                ], C_RED)
                c2 = _col_card(0.0, r"\text{M1 GPT (1.69)}", [
                    r"\text{ROMEO:}",
                    r"\text{And he we! sir:}",
                    r"\text{GLOUCESTER:}",
                    r"\text{Whatorous will}",
                ], C_GREEN)
                c3 = _col_card(4.05, r"\text{10.7M GPU (1.48)}", [
                    r"\text{MENENIUS:}",
                    r"\text{I am no traitor,}",
                    r"\text{nor will I yield}",
                    r"\text{to this proud lord.}",
                ], C_YELLOW)

                self.play(
                    LaggedStart(FadeIn(c1, shift=UP * 0.12), FadeIn(c2, shift=UP * 0.12), FadeIn(c3, shift=UP * 0.12), lag_ratio=0.18),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_character_mastery"):
                hi_c3 = SurroundingRectangle(c3, color=C_YELLOW, buff=0.08, stroke_width=2.2)
                tags = VGroup(
                    _gold_badge_box(r"\text{Speaker Cues}", width=2.25, height=0.46, font_size=18),
                    _gold_badge_box(r"\text{Blank Verse}", width=2.05, height=0.46, font_size=18),
                    _gold_badge_box(r"\text{Punctuation}", width=2.05, height=0.46, font_size=18),
                    _gold_badge_box(r"\text{Grammar}", width=1.80, height=0.46, font_size=18),
                ).arrange(RIGHT, buff=0.24).move_to([0.0, -2.55, 0.0])

                self.play(
                    Create(hi_c3),
                    LaggedStart(*[FadeIn(tg, shift=UP * 0.10) for tg in tags], lag_ratio=0.12),
                    run_time=self.cue_time(0.88, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3c_no_rules"):
                rule_line = MathTex(
                    r"\text{0 hand-coded rules}\;\Longleftarrow\;\text{Attention + Residuals + LayerNorm + Cross-Entropy}",
                    font_size=21,
                    color=C_TEAL,
                ).move_to([0.0, 2.35, 0.0])

                self.play(
                    FadeIn(rule_line, shift=DOWN * 0.08),
                    ShowPassingFlash(hi_c3.copy().set_color(C_WHITE), time_width=0.45),
                    run_time=self.cue_time(0.85, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )
                ch3_all = VGroup(c1, c2, c3, hi_c3, tags, rule_line)

        # -------------------------------------------------------------------
        # CHAPTER 4: Video 7 Complete
        # -------------------------------------------------------------------
        with self.chapter(
            "Video 7 Complete",
            "Full 8-rung ladder from Bigram (2.49) to Karpathy 10.7M GPT (1.48); next: BPE in Video 8.",
            slug="ch4_v7_done",
        ):
            with self.microbeat("b4a_full_8_ladder"):
                hdr4 = MathTex(
                    r"\text{Video 7 Complete: }2.49 \to 1.48\;\;(\Delta = -1.01\text{ nats})",
                    font_size=28,
                    color=C_YELLOW,
                )
                self.play(
                    FadeOut(ch3_all),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.45),
                    rate_func=smooth,
                )
                self.set_header(hdr4, y=3.35, run_time=self.cue_time(0.22, lo=0.24, hi=0.45, leave=0.40))
                self.set_shape_badge(
                    r"\text{Val Loss: }1.48",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.30, leave=0.35),
                )

                ladder8 = _make_ladder_chart(
                    [
                        (r"\text{Bigram}", 2.49, C_RED),
                        (r"\text{1-Hd}", 2.41, C_GOLD),
                        (r"\text{4-Hd}", 2.28, C_BLUE),
                        (r"\text{FFWD}", 2.25, C_BLUE),
                        (r"\text{3-Blk}", 2.07, C_PURPLE),
                        (r"\text{LN}", 2.06, C_TEAL),
                        (r"\text{M1}", 1.69, C_GREEN),
                        (r"\text{10.7M}", 1.48, C_GOLD),
                    ],
                    y_base=-1.65,
                    max_bar_h=3.20,
                    y_floor=1.20,
                    y_ceil=2.62,
                    total_width=11.2,
                    highlight_idx=7,
                )

                self.play(
                    FadeIn(ladder8.base_line),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in ladder8.bars], lag_ratio=0.08),
                    FadeIn(ladder8.vals),
                    FadeIn(ladder8.names),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_char_limit"):
                lim_txt = MathTex(
                    r"\text{Char-level limit: }256\text{ chars} \approx 40\text{ words of context}",
                    font_size=22,
                    color=C_SILVER,
                ).move_to([0.0, -2.55, 0.0])

                self.play(
                    FadeIn(lim_txt, shift=UP * 0.10),
                    run_time=self.cue_time(0.85, lo=0.60, hi=1.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_bridge_v8"):
                v8_badge = _gold_badge_box(
                    r"\text{Next (Video 8): GPT-4 BPE Tokenizer} \to \text{GPT-2}",
                    width=7.2,
                    height=0.58,
                    font_size=22,
                ).move_to([0.0, 2.25, 0.0])

                self.play(
                    FadeIn(v8_badge, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.80, lo=0.55, hi=1.50, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)
