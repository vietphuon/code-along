"""Lesson 10 (v10) Part D: Reinforcement Learning, GRPO, DAPO & RLHF (3b1b Manim CE 0.22.1).

Five scenes matching Lesson 10 Part D in v10_nanochat_spec.md:
  - Step10D1 (10:d1): Verifiable reward & pass@k estimator
  - Step10D2 (10:d2): Group-relative advantage: r - mu vs z-score (+ zero-reward collapse)
  - Step10D3 (10:d3): Token-level DAPO loss vs sequence-level GRPO
  - Step10D4 (10:d4): On-policy RL loop on tiny verifiable task (DeepSeek-R1 toy)
  - Step10D5 (10:d5): RLHF reward model (Bradley-Terry) & reward hacking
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
    Arrow,
    Axes,
    Create,
    CurvedArrow,
    DashedLine,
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
    SurroundingRectangle,
    VGroup,
    ValueTracker,
    Write,
    smooth,
)

from style_3b1b import (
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
)


def _code_box(
    tex: str,
    color: str = C_TEAL,
    font_size: int = 22,
    pad_x: float = 0.36,
    pad_y: float = 0.20,
    fill_mix: float = 0.13,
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


def _yellow_pill(tex: str, font_size: int = 19, pad_x: float = 0.26, pad_y: float = 0.14) -> VGroup:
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


def _token_cell(tex: str, color: str, width: float = 1.0, height: float = 0.50, font_size: int = 19) -> VGroup:
    rect = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, 0.22),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.5,
    )
    lbl = MathTex(tex, font_size=font_size, color=C_WHITE)
    if lbl.width > width - 0.10:
        lbl.scale_to_fit_width(width - 0.10)
    lbl.move_to(rect.get_center())
    g = VGroup(rect, lbl)
    g.rect = rect
    g.lbl = lbl
    return g


# ===========================================================================
# 10:d1 — Verifiable reward & pass@k estimator
# ===========================================================================
class Step10D1(BeatScene):
    step_id = "11:b1"
    step_title = "Verifiable reward & pass@k estimator"

    NARRATION = [
        # Chapter 1: Binary Exact-Match Grading
        {
            "id": "d1_1a_rollouts",
            "narration": "To push beyond supervised imitation, verifiable reinforcement learning samples a group of eight candidate answers from the same math prompt.",
            "pause": 0.25,
        },
        {
            "id": "d1_1b_regex",
            "narration": "NanoChat parses each completion with the GSM8K hash regex to pull out the final number after the four hash symbols.",
            "pause": 0.25,
        },
        {
            "id": "d1_1c_binary",
            "narration": "Exact matches earn a binary reward of one, while every wrong or unparseable answer receives zero, with no human labeler required.",
            "pause": 0.35,
        },
        # Chapter 2: Empirical Accuracy vs Unbiased pass@k
        {
            "id": "d1_2a_acc",
            "narration": "With two successes out of eight rollouts, single-sample accuracy is zero point two five, which estimates pass at one.",
            "pause": 0.25,
        },
        {
            "id": "d1_2b_formula",
            "narration": "To estimate pass at k without optimistic bias, we compute one minus the binomial chance that all k draws miss the correct answer.",
            "pause": 0.25,
        },
        {
            "id": "d1_2c_compare",
            "narration": "For eight draws containing two winners, pass at four jumps to zero point seven nine, showing the model often knows more than one try reveals.",
            "pause": 0.35,
        },
        # Chapter 3: The Capability Elicitation Curve
        {
            "id": "d1_3a_axes",
            "narration": "Plotting pass at k from k equals one to sixteen exposes how rapidly success grows as we allow more attempts.",
            "pause": 0.25,
        },
        {
            "id": "d1_3b_curves",
            "narration": "A model with twenty-five percent pass at one reaches nearly ninety-nine percent by pass at sixteen, while fifty percent saturates even faster.",
            "pause": 0.25,
        },
        {
            "id": "d1_3c_goal",
            "narration": "Verifiable RL turns that wide pass-at-k headroom into reliable first-try answers by pulling mass onto winning trajectories.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Binary Exact-Match Grading
        # -------------------------------------------------------------------
        with self.chapter(
            "Binary Exact-Match Grading",
            "Sample G=8 rollouts, extract #### <number>, and assign exact 0/1 rewards.",
            slug="ch1_verifiable_reward",
        ):
            with self.microbeat("d1_1a_rollouts"):
                hdr = MathTex(r"\text{Verifiable Reward \& } \mathrm{pass}@k", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"r_i \in \{0, 1\}", color=C_GREY, run_time=0.22)

                prompt = _code_box(
                    r"\text{Prompt: } 12 \times 15 = \,?\;\; (\text{gold} = 180)",
                    color=C_BLUE,
                    font_size=22,
                ).move_to([0.0, 2.25, 0.0])

                samples = [
                    (r"\#\#\#\#\; 170", 0),
                    (r"\#\#\#\#\; 180", 1),
                    (r"\#\#\#\#\; 152", 0),
                    (r"\#\#\#\#\; 168", 0),
                    (r"\#\#\#\#\; 180", 1),
                    (r"\text{no hash}", 0),
                    (r"\#\#\#\#\; 195", 0),
                    (r"\#\#\#\#\; 175", 0),
                ]
                cards = VGroup()
                for idx, (ans_tex, ok) in enumerate(samples):
                    col_x = -3.35 if idx < 4 else 3.35
                    row_y = 1.15 - (idx % 4) * 0.80
                    box = Rectangle(
                        width=3.65,
                        height=0.58,
                        fill_color=lerp_hex("#000000", C_BLUE, 0.10),
                        fill_opacity=1.0,
                        stroke_color=C_DIM,
                        stroke_width=1.4,
                    ).move_to([col_x, row_y, 0.0])
                    tag = MathTex(rf"y_{idx + 1}", font_size=20, color=C_SILVER).move_to(box).align_to(box, LEFT).shift(RIGHT * 0.18)
                    ans = MathTex(ans_tex, font_size=20, color=C_WHITE).move_to(box).shift(RIGHT * 0.05)
                    r_lbl = MathTex(rf"r={ok}", font_size=19, color=C_GREEN if ok else C_RED).move_to(box).align_to(box, RIGHT).shift(LEFT * 0.18)
                    r_lbl.set_opacity(0.0)
                    row = VGroup(box, tag, ans, r_lbl)
                    row.box = box
                    row.ans = ans
                    row.r_lbl = r_lbl
                    row.ok = ok
                    cards.add(row)

                self.play(
                    FadeIn(prompt, shift=DOWN * 0.10),
                    LaggedStart(*[FadeIn(c, shift=UP * 0.08) for c in cards], lag_ratio=0.07),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.0),
                    rate_func=smooth,
                )

            with self.microbeat("d1_1b_regex"):
                regex_box = _code_box(
                    r"\texttt{GSM\_RE} = \text{r'}\#\#\#\#\ (\backslash\text{-?}[0\text{-}9.,]+)\text{'}",
                    color=C_GOLD,
                    font_size=21,
                ).move_to([0.0, -2.18, 0.0])
                hi_ans = VGroup(*[
                    SurroundingRectangle(c.ans, color=C_YELLOW, buff=0.06, stroke_width=1.3)
                    for c in cards if c.ok
                ])
                self.play(
                    FadeIn(regex_box, shift=UP * 0.12),
                    LaggedStart(*[Create(h) for h in hi_ans], lag_ratio=0.18),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            with self.microbeat("d1_1c_binary"):
                anims = []
                for c in cards:
                    col = C_GREEN if c.ok else C_RED
                    anims.append(c.box.animate.set_stroke(col, width=1.8).set_fill(lerp_hex("#000000", col, 0.18)))
                    anims.append(c.r_lbl.animate.set_opacity(1.0))
                self.play(
                    *anims,
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

            ch1 = VGroup(prompt, cards, regex_box, hi_ans)

        # -------------------------------------------------------------------
        # CHAPTER 2: Empirical Accuracy vs Unbiased pass@k
        # -------------------------------------------------------------------
        with self.chapter(
            "Empirical Accuracy vs Unbiased pass@k",
            "pass@k measures the chance at least one of k sampled rollouts succeeds.",
            slug="ch2_pass_at_k",
        ):
            with self.microbeat("d1_2a_acc"):
                self.play(FadeOut(ch1), run_time=0.35, rate_func=smooth)
                hdr2 = MathTex(r"\text{Unbiased } \mathrm{pass}@k \text{ Estimator}", font_size=33, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"n = 8,\; c = 2", color=C_GREY, run_time=0.20)

                dots = VGroup()
                vals = [0, 1, 0, 0, 1, 0, 0, 0]
                for i, v in enumerate(vals):
                    col = C_GREEN if v else C_RED
                    box = _token_cell(str(v), col, width=0.82, height=0.62, font_size=26)
                    dots.add(box)
                dots.arrange(RIGHT, buff=0.16).move_to([0.0, 1.55, 0.0])

                acc_eq = MathTex(
                    r"\mathrm{pass}@1 = \frac{c}{n} = \frac{2}{8} = 0.25",
                    font_size=29,
                    color=C_GOLD,
                ).move_to([0.0, 0.50, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(d, scale=0.88) for d in dots], lag_ratio=0.07),
                    FadeIn(acc_eq, shift=UP * 0.10),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

            with self.microbeat("d1_2b_formula"):
                formula = _code_box(
                    r"\mathrm{pass}@k = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}",
                    color=C_BLUE,
                    font_size=32,
                    pad_x=0.56,
                    pad_y=0.30,
                ).move_to([0.0, -0.78, 0.0])
                note = MathTex(
                    r"\text{probability that all } k \text{ samples miss the correct answer}",
                    font_size=20,
                    color=C_SILVER,
                ).next_to(formula, DOWN, buff=0.22)
                self.play(
                    FadeIn(formula, scale=0.95),
                    FadeIn(note, shift=UP * 0.08),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

            with self.microbeat("d1_2c_compare"):
                p4_val = 1.0 - math.comb(6, 4) / math.comb(8, 4)
                calc = _yellow_pill(
                    rf"\mathrm{{pass}}@4 = 1 - \frac{{\binom{{6}}{{4}}}}{{\binom{{8}}{{4}}}} = {p4_val:.2f}\;\; (\text{{vs }} 0.25\text{{ at }} k=1)",
                    font_size=22,
                    pad_x=0.34,
                    pad_y=0.18,
                ).move_to([0.0, -2.25, 0.0])
                self.play(
                    FadeIn(calc, shift=UP * 0.12),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.7),
                    rate_func=smooth,
                )

            ch2 = VGroup(dots, acc_eq, formula, note, calc)

        # -------------------------------------------------------------------
        # CHAPTER 3: The Capability Elicitation Curve
        # -------------------------------------------------------------------
        with self.chapter(
            "The Capability Elicitation Curve",
            "RL amplifies latent pass@k capability into reliable first-try pass@1.",
            slug="ch3_passk_curve",
        ):
            with self.microbeat("d1_3a_axes"):
                self.play(FadeOut(ch2), run_time=0.35, rate_func=smooth)
                hdr3 = MathTex(r"\text{RL Pulls } \mathrm{pass}@k \text{ Headroom Into } \mathrm{pass}@1", font_size=32, color=C_GREEN)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"k = 1 \dots 16", color=C_GREY, run_time=0.20)

                axes = Axes(
                    x_range=[1, 16, 3],
                    y_range=[0.0, 1.05, 0.25],
                    x_length=8.8,
                    y_length=4.4,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_numbers": True, "font_size": 19},
                    tips=False,
                ).move_to([-0.2, -0.35, 0.0])
                x_lbl = MathTex(r"\text{samples } k", font_size=22, color=C_SILVER).next_to(axes.x_axis, DOWN, buff=0.34)
                y_lbl = MathTex(r"\mathrm{pass}@k", font_size=22, color=C_SILVER).next_to(axes.y_axis, UP, buff=0.16)
                self.play(
                    Create(axes),
                    FadeIn(x_lbl, y_lbl),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            with self.microbeat("d1_3b_curves"):
                curve_25 = axes.plot(lambda k: 1.0 - (0.75 ** k), x_range=[1, 16], color=C_BLUE, stroke_width=3.2)
                curve_50 = axes.plot(lambda k: 1.0 - (0.50 ** k), x_range=[1, 16], color=C_TEAL, stroke_width=3.2)
                lbl_25 = MathTex(r"p = 0.25", font_size=21, color=C_BLUE).move_to(axes.c2p(12.2, 0.87))
                lbl_50 = MathTex(r"p = 0.50", font_size=21, color=C_TEAL).move_to(axes.c2p(5.2, 0.99))
                dot_16 = Dot(axes.c2p(16, 1.0 - 0.75 ** 16), color=C_YELLOW, radius=0.08)
                lbl_16 = MathTex(r"0.99", font_size=20, color=C_YELLOW).next_to(dot_16, RIGHT, buff=0.12)
                self.play(
                    Create(curve_25),
                    FadeIn(lbl_25),
                    run_time=self.cue_time(0.45, lo=0.35, hi=1.2),
                    rate_func=smooth,
                )
                self.play(
                    Create(curve_50),
                    FadeIn(lbl_50, dot_16, lbl_16),
                    run_time=self.cue_time(0.55, lo=0.35, hi=1.2),
                    rate_func=smooth,
                )

            with self.microbeat("d1_3c_goal"):
                dot_base = Dot(axes.c2p(1, 0.25), color=C_BLUE, radius=0.09)
                dot_rl = Dot(axes.c2p(1, 0.72), color=C_GREEN, radius=0.09)
                up_arr = Arrow(dot_base.get_center(), dot_rl.get_center(), buff=0.10, color=C_GREEN, stroke_width=3.2)
                rl_tag = _yellow_pill(r"\text{RL lifts } \mathrm{pass}@1", font_size=19).next_to(dot_rl, RIGHT, buff=0.18)
                self.play(
                    FadeIn(dot_base),
                    GrowArrow(up_arr),
                    FadeIn(dot_rl, rl_tag),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 10:d2 — Group-relative advantage: r - mu vs z-score
# ===========================================================================
class Step10D2(BeatScene):
    step_id = "11:b2"
    step_title = "Group-relative advantage: r - mu vs z-score"

    NARRATION = [
        # Chapter 1: Centering Without a Critic
        {
            "id": "d2_1a_rewards",
            "narration": "Instead of training a separate value network, group-relative RL compares each rollout directly against the average reward of its own group.",
            "pause": 0.25,
        },
        {
            "id": "d2_1b_mean",
            "narration": "Here three out of eight rollouts succeed, so the group mean mu equals zero point three seven five.",
            "pause": 0.25,
        },
        {
            "id": "d2_1c_center",
            "narration": "Subtracting mu shifts winners to positive advantage in green and losers to negative advantage in red, pushing probability toward better samples.",
            "pause": 0.35,
        },
        # Chapter 2: Why NanoChat Drops Sigma Division
        {
            "id": "d2_2a_skewed",
            "narration": "Now consider an almost solved prompt where seven rollouts score one and a single unlucky rollout scores zero.",
            "pause": 0.25,
        },
        {
            "id": "d2_2b_zscore",
            "narration": "Standard z-score normalization divides by sigma, which shrinks to zero point three three and inflates that lone failure to minus two point six five.",
            "pause": 0.25,
        },
        {
            "id": "d2_2c_keep",
            "narration": "NanoChat intentionally keeps pure r minus mu without dividing by sigma so near-constant groups never hijack the gradient step.",
            "pause": 0.35,
        },
        # Chapter 3: The Zero-Reward Problem
        {
            "id": "d2_3a_allzero",
            "narration": "When a prompt is too hard and all eight rollouts score zero, every advantage collapses identically to zero.",
            "pause": 0.25,
        },
        {
            "id": "d2_3b_allone",
            "narration": "The same collapse happens when a prompt is too easy and every rollout scores one, leaving zero gradient signal for the entire group.",
            "pause": 0.25,
        },
        {
            "id": "d2_3c_takeaway",
            "narration": "Group-relative RL only learns on the frontier where some rollouts succeed and others fail within the same prompt group.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Centering Without a Critic
        # -------------------------------------------------------------------
        with self.chapter(
            "Centering Without a Critic",
            "Group mean mu serves as an unbiased baseline: A_i = r_i - mu.",
            slug="ch1_group_center",
        ):
            with self.microbeat("d2_1a_rewards"):
                hdr = MathTex(r"\text{Group-Relative Advantage: } A_i = r_i - \mu", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"G = 8", color=C_GREY, run_time=0.20)

                rewards = [0, 1, 0, 0, 1, 0, 1, 0]
                mu = sum(rewards) / len(rewards)
                base_y = -0.35
                bar_w = 0.72
                gap = 0.36
                scale_y = 2.0

                x_axis = Line([-4.6, base_y, 0], [4.6, base_y, 0], color=C_GREY, stroke_width=1.6)
                bars = VGroup()
                lbls = VGroup()
                for i, r in enumerate(rewards):
                    x = -3.78 + i * (bar_w + gap)
                    h = max(0.06, r * scale_y)
                    bar = Rectangle(
                        width=bar_w,
                        height=h,
                        fill_color=C_BLUE if r else C_DIM,
                        fill_opacity=0.85,
                        stroke_color=C_BLUE if r else C_GREY,
                        stroke_width=1.4,
                    ).move_to([x, base_y + h / 2.0, 0.0])
                    t = MathTex(f"r_{i+1}={r}", font_size=17, color=C_SILVER).move_to([x, base_y - 0.34, 0.0])
                    bars.add(bar)
                    lbls.add(t)

                self.play(
                    Create(x_axis),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.06),
                    FadeIn(lbls),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

            with self.microbeat("d2_1b_mean"):
                mu_y = base_y + mu * scale_y
                mu_line = DashedLine([-4.6, mu_y, 0], [4.6, mu_y, 0], color=C_YELLOW, stroke_width=2.2)
                mu_lbl = _yellow_pill(r"\mu = 0.375", font_size=19).move_to([5.15, mu_y, 0.0])
                self.play(
                    Create(mu_line),
                    FadeIn(mu_lbl, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.70, lo=0.40, hi=1.6),
                    rate_func=smooth,
                )

            with self.microbeat("d2_1c_center"):
                adv_anims = []
                adv_vals = VGroup()
                for i, r in enumerate(rewards):
                    a = r - mu
                    x = -3.78 + i * (bar_w + gap)
                    h = abs(a) * scale_y
                    col = C_GREEN if a > 0 else C_RED
                    y_c = base_y + (h / 2.0 if a > 0 else -h / 2.0)
                    new_b = Rectangle(
                        width=bar_w,
                        height=h,
                        fill_color=col,
                        fill_opacity=0.82,
                        stroke_color=col,
                        stroke_width=1.4,
                    ).move_to([x, y_c, 0.0])
                    adv_anims.append(bars[i].animate.become(new_b))
                    vt = MathTex(f"{a:+.2f}", font_size=17, color=col).move_to(
                        [x, base_y + (h + 0.24 if a > 0 else -h - 0.24), 0.0]
                    )
                    adv_vals.add(vt)
                self.play(
                    *adv_anims,
                    FadeOut(mu_line, mu_lbl, lbls),
                    FadeIn(adv_vals),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

            ch1 = VGroup(x_axis, bars, adv_vals)

        # -------------------------------------------------------------------
        # CHAPTER 2: Why NanoChat Drops Sigma Division
        # -------------------------------------------------------------------
        with self.chapter(
            "Why NanoChat Drops Sigma Division",
            "Dividing by tiny std sigma amplifies outlier noise on near-constant groups.",
            slug="ch2_no_sigma",
        ):
            with self.microbeat("d2_2a_skewed"):
                self.play(FadeOut(ch1), run_time=0.35, rate_func=smooth)
                hdr2 = MathTex(r"\text{NanoChat: } r - \mu \;\;\text{ vs }\;\; \frac{r - \mu}{\sigma}", font_size=33, color=C_GOLD)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\sigma \approx 0.33", color=C_GOLD, run_time=0.20)

                grp_row = VGroup(*[
                    _token_cell(str(v), C_GREEN if v else C_RED, width=0.72, height=0.52, font_size=22)
                    for v in [1, 1, 1, 1, 1, 1, 1, 0]
                ]).arrange(RIGHT, buff=0.14).move_to([0.0, 2.05, 0.0])
                mu_note = MathTex(r"\mu = 0.875,\;\; \sigma = 0.331", font_size=24, color=C_SILVER).next_to(grp_row, DOWN, buff=0.20)
                self.play(
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.08) for c in grp_row], lag_ratio=0.06),
                    FadeIn(mu_note),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            with self.microbeat("d2_2b_zscore"):
                base_y = -0.55
                l_box = _code_box(r"\text{NanoChat } (r_8 - \mu)", color=C_TEAL, font_size=22).move_to([-2.9, 0.70, 0.0])
                r_box = _code_box(r"\text{z-score } \frac{r_8 - \mu}{\sigma}", color=C_RED, font_size=22).move_to([2.9, 0.70, 0.0])

                bar_l = Rectangle(width=1.4, height=0.88, fill_color=C_TEAL, fill_opacity=0.80, stroke_color=C_TEAL, stroke_width=1.6)
                bar_l.move_to([-2.9, base_y - 0.44, 0.0])
                t_l = MathTex(r"-0.875", font_size=25, color=C_TEAL).next_to(bar_l, DOWN, buff=0.16)

                bar_r = Rectangle(width=1.4, height=2.15, fill_color=C_RED, fill_opacity=0.80, stroke_color=C_RED, stroke_width=1.6)
                bar_r.move_to([2.9, base_y - 1.075, 0.0])
                t_r = MathTex(r"-2.65\;\; (3\times!)", font_size=24, color=C_RED).next_to(bar_r, DOWN, buff=0.16)

                ref_l = Line([-4.6, base_y, 0.0], [4.6, base_y, 0.0], color=C_GREY, stroke_width=1.4)
                self.play(
                    Create(ref_l),
                    FadeIn(l_box, r_box),
                    GrowFromEdge(bar_l, UP),
                    FadeIn(t_l),
                    run_time=self.cue_time(0.42, lo=0.30, hi=1.0),
                    rate_func=smooth,
                )
                self.play(
                    GrowFromEdge(bar_r, UP),
                    FadeIn(t_r),
                    run_time=self.cue_time(0.55, lo=0.35, hi=1.2),
                    rate_func=smooth,
                )

            with self.microbeat("d2_2c_keep"):
                take = _yellow_pill(
                    r"\texttt{chat\_rl.py}: \text{ drop } /\sigma \text{ for stable updates}",
                    font_size=18,
                ).move_to([-2.45, -2.65, 0.0])
                self.play(FadeIn(take, shift=UP * 0.10), run_time=self.cue_time(0.70, lo=0.40, hi=1.5), rate_func=smooth)

            ch2 = VGroup(grp_row, mu_note, ref_l, l_box, r_box, bar_l, bar_r, t_l, t_r, take)

        # -------------------------------------------------------------------
        # CHAPTER 3: The Zero-Reward Problem
        # -------------------------------------------------------------------
        with self.chapter(
            "The Zero-Reward Problem",
            "When all G rollouts tie (all 0 or all 1), advantage and gradient vanish.",
            slug="ch3_zero_reward",
        ):
            with self.microbeat("d2_3a_allzero"):
                self.play(FadeOut(ch2), run_time=0.35, rate_func=smooth)
                hdr3 = MathTex(r"\text{The Zero-Reward Problem: } \nabla J = 0", font_size=33, color=C_RED)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\sigma = 0 \Rightarrow A_i = 0", color=C_RED, run_time=0.20)

                row_z = VGroup(*[_token_cell("0", C_RED, width=0.68, height=0.50, font_size=20) for _ in range(8)]).arrange(RIGHT, buff=0.12)
                lbl_z = MathTex(r"\text{Too hard: } r = [0,\dots,0]\;\;\Rightarrow\;\; A = [0,\dots,0]", font_size=23, color=C_RED)
                grp_z = VGroup(lbl_z, row_z).arrange(DOWN, buff=0.16).move_to([0.0, 1.50, 0.0])
                self.play(FadeIn(grp_z, shift=DOWN * 0.10), run_time=self.cue_time(0.75, lo=0.45, hi=1.8), rate_func=smooth)

            with self.microbeat("d2_3b_allone"):
                row_o = VGroup(*[_token_cell("1", C_GREEN, width=0.68, height=0.50, font_size=20) for _ in range(8)]).arrange(RIGHT, buff=0.12)
                lbl_o = MathTex(r"\text{Too easy: } r = [1,\dots,1]\;\;\Rightarrow\;\; A = [0,\dots,0]", font_size=23, color=C_GREEN)
                grp_o = VGroup(lbl_o, row_o).arrange(DOWN, buff=0.16).move_to([0.0, -0.35, 0.0])
                self.play(FadeIn(grp_o, shift=DOWN * 0.10), run_time=self.cue_time(0.75, lo=0.45, hi=1.8), rate_func=smooth)

            with self.microbeat("d2_3c_takeaway"):
                row_m = VGroup(*[
                    _token_cell(str(v), C_GREEN if v else C_RED, width=0.68, height=0.50, font_size=20)
                    for v in [0, 1, 0, 1, 1, 0, 0, 1]
                ]).arrange(RIGHT, buff=0.12)
                lbl_m = MathTex(r"\text{Frontier (learning signal): } 0 < \mu < 1\;\;\Rightarrow\;\; \nabla J \neq 0", font_size=23, color=C_YELLOW)
                grp_m = VGroup(lbl_m, row_m).arrange(DOWN, buff=0.16).move_to([0.0, -2.18, 0.0])
                hi = SurroundingRectangle(grp_m, color=C_YELLOW, buff=0.16, stroke_width=1.8)
                self.play(
                    FadeIn(grp_m, shift=UP * 0.10),
                    Create(hi),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 10:d3 — Token-level DAPO loss vs sequence-level GRPO
# ===========================================================================
class Step10D3(BeatScene):
    step_id = "11:b3"
    step_title = "Token-level DAPO loss vs sequence-level GRPO"

    NARRATION = [
        # Chapter 1: Four Deliberate Simplifications
        {
            "id": "d3_1a_quotes",
            "narration": "In chat rl dot py, Karpathy puts GRPO in quotes because he strips out four heavy pieces of the textbook algorithm.",
            "pause": 0.25,
        },
        {
            "id": "d3_1b_drop",
            "narration": "He removes the KL penalty to a frozen reference model, drops PPO clipping since every update is purely on-policy, and drops dividing by sigma.",
            "pause": 0.25,
        },
        {
            "id": "d3_1c_dapo",
            "narration": "Finally, instead of averaging each sequence by its own length, he switches to DAPO token-level normalization across the whole batch.",
            "pause": 0.35,
        },
        # Chapter 2: The Length-Bias Trap
        {
            "id": "d3_2a_lengths",
            "narration": "Consider a crisp four-token winning answer beside a rambling twelve-token mistake inside the same rollout group.",
            "pause": 0.25,
        },
        {
            "id": "d3_2b_seq",
            "narration": "Sequence-level averaging divides the mistake by twelve, giving each bad token one-third the penalty of a good token and encouraging verbosity.",
            "pause": 0.25,
        },
        {
            "id": "d3_2c_token",
            "narration": "Token-level normalization divides every token equally by num valid, keeping per-token credit assignment sharp and completely length-neutral.",
            "pause": 0.35,
        },
        # Chapter 3: Exact chat_rl.py Objective
        {
            "id": "d3_3a_logp",
            "narration": "First we compute per-token log probabilities as the negative unreduced cross-entropy loss across the batch.",
            "pause": 0.25,
        },
        {
            "id": "d3_3b_pg",
            "narration": "Multiplying by the broadcast advantage weights winning tokens positively and losing tokens negatively, while masked targets drop out cleanly.",
            "pause": 0.25,
        },
        {
            "id": "d3_3c_norm",
            "narration": "Summing and dividing by num valid times passes times examples per rank yields the exact on-policy loss that NanoChat backpropagates.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Four Deliberate Simplifications
        # -------------------------------------------------------------------
        with self.chapter(
            "Four Deliberate Simplifications",
            "NanoChat simplifies GRPO to pure on-policy REINFORCE with DAPO token normalization.",
            slug="ch1_four_simplifications",
        ):
            with self.microbeat("d3_1a_quotes"):
                hdr = MathTex(r"\text{NanoChat ``GRPO''} \rightarrow \text{Token-Level On-Policy RL}", font_size=32, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{scripts/chat\_rl.py}", color=C_GREY, run_time=0.20)

                rows_spec = [
                    (r"\text{1. KL Penalty } \beta\, D_{\mathrm{KL}}(\pi \| \pi_{\mathrm{ref}})", r"\text{removed}", C_RED),
                    (r"\text{2. PPO Clip Ratio } \mathrm{clip}(\rho_t, 1\pm\epsilon)", r"\text{removed (on-policy)}", C_RED),
                    (r"\text{3. Std Division } (r - \mu) / \sigma", r"\text{removed (no noise spike)}", C_GOLD),
                    (r"\text{4. Length Norm } \frac{1}{|y_i|} \rightarrow \frac{1}{\text{num\_valid}}", r"\text{DAPO token-level}", C_TEAL),
                ]
                cards = VGroup()
                for idx, (lhs, rhs, col) in enumerate(rows_spec):
                    y = 1.65 - idx * 1.12
                    box = Rectangle(
                        width=11.0,
                        height=0.82,
                        fill_color=lerp_hex("#000000", col, 0.11),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.5,
                    ).move_to([0.0, y, 0.0])
                    t_l = MathTex(lhs, font_size=24, color=C_WHITE).move_to(box).align_to(box, LEFT).shift(RIGHT * 0.32)
                    t_r = MathTex(rhs, font_size=21, color=col).move_to(box).align_to(box, RIGHT).shift(LEFT * 0.32)
                    cards.add(VGroup(box, t_l, t_r))
                self.play(FadeIn(cards[0], shift=RIGHT * 0.12), run_time=self.cue_time(0.70, lo=0.40, hi=1.5), rate_func=smooth)

            with self.microbeat("d3_1b_drop"):
                self.play(
                    LaggedStart(*[FadeIn(cards[i], shift=RIGHT * 0.12) for i in (1, 2)], lag_ratio=0.18),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

            with self.microbeat("d3_1c_dapo"):
                hi = SurroundingRectangle(cards[3], color=C_YELLOW, buff=0.10, stroke_width=2.0)
                self.play(
                    FadeIn(cards[3], shift=RIGHT * 0.12),
                    Create(hi),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            ch1 = VGroup(cards, hi)

        # -------------------------------------------------------------------
        # CHAPTER 2: The Length-Bias Trap
        # -------------------------------------------------------------------
        with self.chapter(
            "The Length-Bias Trap",
            "Per-sequence averaging dilutes long wrong answers; DAPO weights every token equally.",
            slug="ch2_length_bias",
        ):
            with self.microbeat("d3_2a_lengths"):
                self.play(FadeOut(ch1), run_time=0.35, rate_func=smooth)
                hdr2 = MathTex(r"\text{Sequence Mean vs DAPO Token-Level Norm}", font_size=33, color=C_GOLD)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"N_{\mathrm{valid}} = 4 + 12 = 16", color=C_GREY, run_time=0.20)

                s_lbl = MathTex(r"\text{Short win } (L=4,\; A=+0.5):", font_size=22, color=C_GREEN).move_to([-3.65, 1.80, 0.0])
                s_toks = VGroup(*[_token_cell(f"t_{i+1}", C_GREEN, width=0.66, height=0.48, font_size=18) for i in range(4)]).arrange(RIGHT, buff=0.06)
                s_toks.next_to(s_lbl, RIGHT, buff=0.28)

                l_lbl = MathTex(r"\text{Long loss } (L=12,\; A=-0.5):", font_size=22, color=C_RED).move_to([-3.65, 0.90, 0.0])
                l_toks = VGroup(*[_token_cell(f"t_{i+1}", C_RED, width=0.52, height=0.48, font_size=15) for i in range(12)]).arrange(RIGHT, buff=0.05)
                l_toks.next_to(l_lbl, RIGHT, buff=0.28)

                self.play(
                    FadeIn(s_lbl),
                    LaggedStart(*[FadeIn(t, shift=UP * 0.06) for t in s_toks], lag_ratio=0.06),
                    FadeIn(l_lbl),
                    LaggedStart(*[FadeIn(t, shift=UP * 0.06) for t in l_toks], lag_ratio=0.04),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

            with self.microbeat("d3_2b_seq"):
                seq_box = _code_box(
                    r"\text{Seq-mean: } \text{win wt} = \frac{1}{4}=0.25 \;\;\text{vs}\;\; \text{loss wt} = \frac{1}{12}=0.083\;\; (3\times \text{ diluted!})",
                    color=C_RED,
                    font_size=21,
                ).move_to([0.0, -0.55, 0.0])
                self.play(FadeIn(seq_box, shift=UP * 0.12), run_time=self.cue_time(0.75, lo=0.45, hi=1.8), rate_func=smooth)

            with self.microbeat("d3_2c_token"):
                tok_box = _code_box(
                    r"\text{DAPO: } \text{win wt} = \frac{1}{16}=0.0625 \;\;\text{vs}\;\; \text{loss wt} = \frac{1}{16}=0.0625\;\; (\text{unbiased!})",
                    color=C_TEAL,
                    font_size=21,
                ).move_to([0.0, -1.90, 0.0])
                badge = _yellow_pill(r"\text{Zero length bias per token}", font_size=19).next_to(tok_box, DOWN, buff=0.22)
                self.play(
                    FadeIn(tok_box, shift=UP * 0.12),
                    FadeIn(badge, shift=UP * 0.08),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            ch2 = VGroup(s_lbl, s_toks, l_lbl, l_toks, seq_box, tok_box, badge)

        # -------------------------------------------------------------------
        # CHAPTER 3: Exact chat_rl.py Objective
        # -------------------------------------------------------------------
        with self.chapter(
            "Exact chat_rl.py Objective",
            "logp * advantage summed over valid tokens and normalized by total valid count.",
            slug="ch3_rl_objective",
        ):
            with self.microbeat("d3_3a_logp"):
                self.play(FadeOut(ch2), run_time=0.35, rate_func=smooth)
                hdr3 = MathTex(r"\text{Exact Objective in } \texttt{scripts/chat\_rl.py}", font_size=33, color=C_TEAL)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"(B, T) \rightarrow \text{scalar}", color=C_GREY, run_time=0.20)

                eq1 = _code_box(
                    r"\log p_{i,t} = -\mathrm{CE}\!\left(\text{logits}_{i,t},\; y_{i,t}\right)\;\; (\text{masked where } y_{i,t} = -1)",
                    color=C_BLUE,
                    font_size=23,
                ).move_to([0.0, 1.55, 0.0])
                self.play(FadeIn(eq1, shift=DOWN * 0.10), run_time=self.cue_time(0.75, lo=0.45, hi=1.8), rate_func=smooth)

            with self.microbeat("d3_3b_pg"):
                eq2 = _code_box(
                    r"\mathrm{pg\_obj} = \sum_{i, t:\, y_{i,t} \ge 0} \log p_{i,t} \cdot A_i",
                    color=C_GOLD,
                    font_size=26,
                ).move_to([0.0, 0.05, 0.0])
                a1 = Arrow(eq1.get_bottom(), eq2.get_top(), buff=0.10, color=C_SILVER, stroke_width=2.0)
                self.play(GrowArrow(a1), FadeIn(eq2, shift=DOWN * 0.10), run_time=self.cue_time(0.75, lo=0.45, hi=1.8), rate_func=smooth)

            with self.microbeat("d3_3c_norm"):
                eq3 = _code_box(
                    r"\mathcal{L}_{\mathrm{RL}} = -\,\frac{\mathrm{pg\_obj}}{N_{\mathrm{valid}} \cdot N_{\mathrm{passes}} \cdot E_{\mathrm{rank}}}",
                    color=C_GREEN,
                    font_size=28,
                    pad_x=0.52,
                    pad_y=0.28,
                ).move_to([0.0, -1.65, 0.0])
                a2 = Arrow(eq2.get_bottom(), eq3.get_top(), buff=0.10, color=C_SILVER, stroke_width=2.0)
                hi = SurroundingRectangle(eq3, color=C_YELLOW, buff=0.12, stroke_width=1.8)
                self.play(
                    GrowArrow(a2),
                    FadeIn(eq3, scale=0.95),
                    Create(hi),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 10:d4 — On-policy RL loop on tiny verifiable task
# ===========================================================================
class Step10D4(BeatScene):
    step_id = "11:b4"
    step_title = "On-policy RL loop on tiny verifiable task"

    NARRATION = [
        # Chapter 1: Rollout-to-Update Loop
        {
            "id": "d4_1a_prime",
            "narration": "Each on-policy RL step starts with render for completion, priming the prompt with an open assistant start token.",
            "pause": 0.25,
        },
        {
            "id": "d4_1b_gen",
            "narration": "The inference engine prefills the prompt once, clones the KV cache into sixteen parallel lanes, and samples fresh rollouts.",
            "pause": 0.25,
        },
        {
            "id": "d4_1c_step",
            "narration": "We grade every rollout deterministically, compute centered advantages, and take a single AdamW or Muon update before discarding the batch.",
            "pause": 0.35,
        },
        # Chapter 2: Tool-Output Masking in RL
        {
            "id": "d4_2a_tape",
            "narration": "Look closely at the token mask returned by the engine when an assistant calls the calculator mid-rollout.",
            "pause": 0.25,
        },
        {
            "id": "d4_2b_zero",
            "narration": "Both the prompt tokens and the forced calculator output tokens receive mask zero, because the policy did not sample them.",
            "pause": 0.25,
        },
        {
            "id": "d4_2c_one",
            "narration": "Only tokens the assistant actually chose, including its python expression and final stop token, receive mask one and policy gradient.",
            "pause": 0.35,
        },
        # Chapter 3: Watching RL Climb (DeepSeek-R1 Intuition)
        {
            "id": "d4_3a_axes",
            "narration": "Running forty fast on-policy steps on a toy verifiable task mirrors the rise seen in DeepSeek R1.",
            "pause": 0.25,
        },
        {
            "id": "d4_3b_climb",
            "narration": "Reward climbs steadily as correct reasoning patterns get reinforced, while the learning rate decays linearly from five percent down to zero.",
            "pause": 0.25,
        },
        {
            "id": "d4_3c_aha",
            "narration": "This is how RL discovers self-checking strategies beyond human imitation, without ever labeling a single intermediate thought.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Rollout-to-Update Loop
        # -------------------------------------------------------------------
        with self.chapter(
            "Rollout-to-Update Loop",
            "Prime prompt, prefill+clone G rollouts, grade 0/1, update once on-policy.",
            slug="ch1_rl_loop",
        ):
            with self.microbeat("d4_1a_prime"):
                hdr = MathTex(r"\text{On-Policy RL Loop (}\texttt{chat\_rl.py}\text{)}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"16\text{ prompts}\times 16\text{ samples}", color=C_GREY, run_time=0.20)

                b1 = make_gate_box(r"\text{1. Prime}", r"\texttt{render\_for\_completion}", color=C_BLUE, width=2.55, height=1.12)
                b2 = make_gate_box(r"\text{2. Generate}", r"\text{KV clone } G=16", color=C_TEAL, width=2.55, height=1.12)
                b3 = make_gate_box(r"\text{3. Grade}", r"r_i \in \{0,1\}", color=C_GOLD, width=2.55, height=1.12)
                b4 = make_gate_box(r"\text{4. Update}", r"A_i = r_i - \mu", color=C_GREEN, width=2.55, height=1.12)
                pipe = VGroup(b1, b2, b3, b4).arrange(RIGHT, buff=0.52).move_to([0.0, 0.70, 0.0])

                arrs = VGroup(*[
                    Arrow(pipe[i].get_right(), pipe[i + 1].get_left(), buff=0.06, color=C_SILVER, stroke_width=2.2)
                    for i in range(3)
                ])
                self.play(FadeIn(b1, shift=RIGHT * 0.12), run_time=self.cue_time(0.65, lo=0.35, hi=1.5), rate_func=smooth)

            with self.microbeat("d4_1b_gen"):
                self.play(
                    GrowArrow(arrs[0]),
                    FadeIn(b2, shift=RIGHT * 0.12),
                    run_time=self.cue_time(0.70, lo=0.40, hi=1.7),
                    rate_func=smooth,
                )

            with self.microbeat("d4_1c_step"):
                loop_back = CurvedArrow(
                    b4.get_bottom() + DOWN * 0.12,
                    b1.get_bottom() + DOWN * 0.12,
                    angle=-0.42,
                    color=C_PURPLE,
                    stroke_width=2.2,
                )
                loop_lbl = MathTex(r"\text{discard batch} \rightarrow \text{fresh on-policy rollouts}", font_size=21, color=C_PURPLE)
                loop_lbl.move_to([0.0, -1.68, 0.0])
                self.play(
                    GrowArrow(arrs[1]), FadeIn(b3, shift=RIGHT * 0.12),
                    GrowArrow(arrs[2]), FadeIn(b4, shift=RIGHT * 0.12),
                    Create(loop_back), FadeIn(loop_lbl),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.0),
                    rate_func=smooth,
                )

            ch1 = VGroup(pipe, arrs, loop_back, loop_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: Tool-Output Masking in RL
        # -------------------------------------------------------------------
        with self.chapter(
            "Tool-Output Masking in RL",
            "Only sampled tokens get mask=1; prompt and forced tool output get mask=0.",
            slug="ch2_rl_masking",
        ):
            with self.microbeat("d4_2a_tape"):
                self.play(FadeOut(ch1), run_time=0.35, rate_func=smooth)
                hdr2 = MathTex(r"\text{Masking Forced Tool Tokens in RL}", font_size=33, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\text{mask} \in \{0, 1\}", color=C_GREY, run_time=0.20)

                toks = [
                    (r"\text{prompt}", 0, C_RED),
                    (r"\text{``Let's''}", 1, C_GREEN),
                    (r"\langle\text{py}\rangle", 1, C_GREEN),
                    (r"\text{12*15}", 1, C_GREEN),
                    (r"\langle/\text{py}\rangle", 1, C_GREEN),
                    (r"\langle\text{out}\rangle", 0, C_RED),
                    (r"\text{180}", 0, C_RED),
                    (r"\langle/\text{out}\rangle", 0, C_RED),
                    (r"\text{=180}", 1, C_GREEN),
                    (r"\langle\text{end}\rangle", 1, C_GREEN),
                ]
                tape = VGroup()
                masks = VGroup()
                for tx, m, col in toks:
                    c = _token_cell(tx, col, width=1.12, height=0.62, font_size=17)
                    ml = MathTex(f"m={m}", font_size=18, color=col)
                    tape.add(c)
                    masks.add(ml)
                tape.arrange(RIGHT, buff=0.07).move_to([0.0, 0.70, 0.0])
                for i, ml in enumerate(masks):
                    ml.next_to(tape[i], DOWN, buff=0.18)

                self.play(
                    LaggedStart(*[FadeIn(t, shift=UP * 0.08) for t in tape], lag_ratio=0.05),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            with self.microbeat("d4_2b_zero"):
                zero_idx = [0, 5, 6, 7]
                zero_note = _code_box(
                    r"m = 0:\text{ prompt \& forced } \langle\text{out}\rangle\text{ tokens (no gradient)}",
                    color=C_RED,
                    font_size=21,
                ).move_to([0.0, -1.05, 0.0])
                self.play(
                    LaggedStart(*[FadeIn(masks[i]) for i in zero_idx], lag_ratio=0.10),
                    *[tape[i].rect.animate.set_stroke(C_RED, width=2.8) for i in zero_idx],
                    FadeIn(zero_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            with self.microbeat("d4_2c_one"):
                one_idx = [1, 2, 3, 4, 8, 9]
                one_note = _code_box(
                    r"m = 1:\text{ sampled tokens + tool call + stop (policy gradient active)}",
                    color=C_GREEN,
                    font_size=21,
                ).move_to([0.0, -2.10, 0.0])
                self.play(
                    LaggedStart(*[FadeIn(masks[i]) for i in one_idx], lag_ratio=0.08),
                    *[tape[i].rect.animate.set_stroke(C_GREEN, width=2.6) for i in one_idx],
                    FadeIn(one_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            ch2 = VGroup(tape, masks, zero_note, one_note)

        # -------------------------------------------------------------------
        # CHAPTER 3: Watching RL Climb (DeepSeek-R1 Intuition)
        # -------------------------------------------------------------------
        with self.chapter(
            "Watching RL Climb",
            "On-policy RL raises exact-match reward while LR ramps linearly to zero.",
            slug="ch3_rl_climb",
        ):
            with self.microbeat("d4_3a_axes"):
                self.play(FadeOut(ch2), run_time=0.35, rate_func=smooth)
                hdr3 = MathTex(r"\text{Toy On-Policy RL Training Curve}", font_size=33, color=C_GREEN)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\texttt{init\_lr\_frac} = 0.05", color=C_GOLD, run_time=0.20)

                axes = Axes(
                    x_range=[0, 40, 10],
                    y_range=[0, 1.05, 0.25],
                    x_length=8.8,
                    y_length=4.2,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_numbers": True, "font_size": 19},
                    tips=False,
                ).move_to([-0.2, -0.35, 0.0])
                xl = MathTex(r"\text{RL step}", font_size=22, color=C_SILVER).next_to(axes.x_axis, DOWN, buff=0.32)
                yl = MathTex(r"\text{reward / LR}", font_size=21, color=C_SILVER).next_to(axes.y_axis, UP, buff=0.16)
                self.play(Create(axes), FadeIn(xl, yl), run_time=self.cue_time(0.70, lo=0.40, hi=1.6), rate_func=smooth)

            with self.microbeat("d4_3b_climb"):
                r_curve = axes.plot(
                    lambda s: 0.16 + 0.72 * (1.0 - math.exp(-s / 13.0)) + 0.03 * math.sin(s * 0.7),
                    x_range=[0, 40],
                    color=C_GREEN,
                    stroke_width=3.2,
                )
                lr_curve = axes.plot(lambda s: 0.85 * (1.0 - s / 40.0), x_range=[0, 40], color=C_GOLD, stroke_width=2.2)
                lr_lbl = MathTex(r"\text{LR: } 1 - t/N", font_size=20, color=C_GOLD).move_to(axes.c2p(10, 0.72))
                r_lbl = MathTex(r"\text{mean reward } \uparrow", font_size=21, color=C_GREEN).move_to(axes.c2p(30, 0.94))
                self.play(
                    Create(r_curve),
                    Create(lr_curve),
                    FadeIn(r_lbl, lr_lbl),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.0),
                    rate_func=smooth,
                )

            with self.microbeat("d4_3c_aha"):
                aha_dot = Dot(axes.c2p(16, 0.65), color=C_YELLOW, radius=0.10)
                aha_tag = _yellow_pill(r"\text{``Aha!'' self-verification emerges}", font_size=19).move_to(axes.c2p(24, 0.42))
                aha_arr = Arrow(aha_tag.get_top(), aha_dot.get_center(), buff=0.10, color=C_YELLOW, stroke_width=2.0)
                self.play(
                    FadeIn(aha_dot, aha_tag),
                    GrowArrow(aha_arr),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.7),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 10:d5 — RLHF reward model & reward hacking
# ===========================================================================
class Step10D5(BeatScene):
    step_id = "11:b5"
    step_title = "RLHF reward model (Bradley-Terry) & reward hacking"

    NARRATION = [
        # Chapter 1: Unverifiable Domains Need a Simulator
        {
            "id": "d5_1a_unverifiable",
            "narration": "For creative writing, summaries, or open-ended advice, there is no exact-match regex to grade the answer automatically.",
            "pause": 0.25,
        },
        {
            "id": "d5_1b_pairs",
            "narration": "Instead, human raters compare two model completions side by side and pick which response they prefer as chosen versus rejected.",
            "pause": 0.25,
        },
        {
            "id": "d5_1c_rm",
            "narration": "We train a separate reward model to score any completion with a single scalar, acting as a fast simulator of human judgment.",
            "pause": 0.35,
        },
        # Chapter 2: Bradley-Terry Pairwise Loss
        {
            "id": "d5_2a_eq",
            "narration": "The Bradley-Terry objective feeds the score gap between chosen and rejected responses through a sigmoid and takes the negative log.",
            "pause": 0.25,
        },
        {
            "id": "d5_2b_curve",
            "narration": "When the chosen score falls behind the rejected score, loss climbs sharply; pushing the margin positive smoothly drives loss toward zero.",
            "pause": 0.25,
        },
        {
            "id": "d5_2c_margin",
            "narration": "Once trained, this learned reward score stands in for the binary verifier during reinforcement learning.",
            "pause": 0.35,
        },
        # Chapter 3: Goodhart's Law & Reward Hacking
        {
            "id": "d5_3a_axes",
            "narration": "Because the reward model is only an imperfect proxy, optimizing it aggressively triggers Goodhart's law.",
            "pause": 0.25,
        },
        {
            "id": "d5_3b_hack",
            "narration": "The proxy reward keeps climbing forever as the policy discovers flattering quirks or nonsense, while true human quality peaks and collapses.",
            "pause": 0.25,
        },
        {
            "id": "d5_3c_kl",
            "narration": "Adding a KL penalty or stopping early anchors the policy near the sweet spot where both proxy and true quality peak together.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Unverifiable Domains Need a Simulator
        # -------------------------------------------------------------------
        with self.chapter(
            "Unverifiable Domains Need a Simulator",
            "Human preference pairs train a scalar reward model proxy r_phi(x, y).",
            slug="ch1_rlhf_proxy",
        ):
            with self.microbeat("d5_1a_unverifiable"):
                hdr = MathTex(r"\text{RLHF: Learned Reward Model \& Reward Hacking}", font_size=32, color=C_PURPLE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"r_\phi(x, y) \in \mathbb{R}", color=C_GREY, run_time=0.20)

                pr = _code_box(r"\text{Prompt } x: \text{``Write a vivid haiku about attention.''}", color=C_BLUE, font_size=22).move_to([0.0, 2.05, 0.0])
                q_tag = MathTex(r"\text{No unit test / no regex verifier!}", font_size=23, color=C_RED).next_to(pr, DOWN, buff=0.24)
                self.play(FadeIn(pr, shift=DOWN * 0.10), FadeIn(q_tag), run_time=self.cue_time(0.75, lo=0.45, hi=1.8), rate_func=smooth)

            with self.microbeat("d5_1b_pairs"):
                yw = _code_box(r"y_w \text{ (chosen): crisp, poetic}", color=C_GREEN, font_size=22).move_to([-2.9, 0.25, 0.0])
                yl = _code_box(r"y_l \text{ (rejected): generic, flat}", color=C_RED, font_size=22).move_to([2.9, 0.25, 0.0])
                gt = MathTex(r"\succ", font_size=38, color=C_YELLOW).move_to([0.0, 0.25, 0.0])
                self.play(
                    FadeIn(yw, shift=RIGHT * 0.12),
                    FadeIn(gt, scale=0.8),
                    FadeIn(yl, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            with self.microbeat("d5_1c_rm"):
                rm = make_gate_box(r"r_\phi(x, y)", r"\text{reward model simulator}", color=C_PURPLE, width=3.8, height=1.10).move_to([0.0, -1.75, 0.0])
                a1 = Arrow(yw.get_bottom(), rm.get_top() + LEFT * 0.7, buff=0.08, color=C_GREEN, stroke_width=2.0)
                a2 = Arrow(yl.get_bottom(), rm.get_top() + RIGHT * 0.7, buff=0.08, color=C_RED, stroke_width=2.0)
                self.play(
                    GrowArrow(a1), GrowArrow(a2),
                    FadeIn(rm, shift=UP * 0.12),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            ch1 = VGroup(pr, q_tag, yw, yl, gt, rm, a1, a2)

        # -------------------------------------------------------------------
        # CHAPTER 2: Bradley-Terry Pairwise Loss
        # -------------------------------------------------------------------
        with self.chapter(
            "Bradley-Terry Pairwise Loss",
            "Negative log-sigmoid pushes r_chosen above r_rejected.",
            slug="ch2_bradley_terry",
        ):
            with self.microbeat("d5_2a_eq"):
                self.play(FadeOut(ch1), run_time=0.35, rate_func=smooth)
                hdr2 = MathTex(r"\text{Bradley-Terry Preference Loss}", font_size=33, color=C_BLUE)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\Delta = r_w - r_l", color=C_GREY, run_time=0.20)

                bt_eq = _code_box(
                    r"\mathcal{L}_{\mathrm{BT}} = -\log \sigma\!\left(r_w - r_l\right)",
                    color=C_BLUE,
                    font_size=28,
                ).move_to([0.0, 2.25, 0.0])
                self.play(FadeIn(bt_eq, shift=DOWN * 0.10), run_time=self.cue_time(0.70, lo=0.40, hi=1.6), rate_func=smooth)

            with self.microbeat("d5_2b_curve"):
                axes = Axes(
                    x_range=[-4, 4, 2],
                    y_range=[0, 4.2, 1],
                    x_length=8.2,
                    y_length=3.6,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_numbers": True, "font_size": 19},
                    tips=False,
                ).move_to([0.0, -0.55, 0.0])
                xl = MathTex(r"\Delta = r_w - r_l", font_size=21, color=C_SILVER).next_to(axes.x_axis, DOWN, buff=0.32)
                yl = MathTex(r"\mathcal{L}_{\mathrm{BT}}", font_size=22, color=C_SILVER).next_to(axes.y_axis, UP, buff=0.14)
                curve = axes.plot(lambda d: math.log1p(math.exp(-d)), x_range=[-4, 4], color=C_TEAL, stroke_width=3.2)
                self.play(
                    Create(axes), FadeIn(xl, yl),
                    Create(curve),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

            with self.microbeat("d5_2c_margin"):
                d_bad = Dot(axes.c2p(-2.5, math.log1p(math.exp(2.5))), color=C_RED, radius=0.09)
                d_good = Dot(axes.c2p(2.2, math.log1p(math.exp(-2.2))), color=C_GREEN, radius=0.09)
                arr_push = Arrow(axes.c2p(-1.5, 2.3), axes.c2p(1.5, 0.65), buff=0.05, color=C_YELLOW, stroke_width=2.5)
                lbl_push = _yellow_pill(r"\text{push } r_w > r_l", font_size=18).move_to(axes.c2p(0.5, 2.15))
                self.play(
                    FadeIn(d_bad, d_good),
                    GrowArrow(arr_push),
                    FadeIn(lbl_push),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            ch2 = VGroup(bt_eq, axes, xl, yl, curve, d_bad, d_good, arr_push, lbl_push)

        # -------------------------------------------------------------------
        # CHAPTER 3: Goodhart's Law & Reward Hacking
        # -------------------------------------------------------------------
        with self.chapter(
            "Goodhart's Law & Reward Hacking",
            "Over-optimizing an imperfect proxy collapses true human quality unless KL-anchored.",
            slug="ch3_reward_hacking",
        ):
            with self.microbeat("d5_3a_axes"):
                self.play(FadeOut(ch2), run_time=0.35, rate_func=smooth)
                hdr3 = MathTex(r"\text{Goodhart's Law: Proxy vs True Reward}", font_size=33, color=C_RED)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\text{RL optimization steps}", color=C_GREY, run_time=0.20)

                axes = Axes(
                    x_range=[0, 100, 25],
                    y_range=[0, 1.3, 0.5],
                    x_length=8.8,
                    y_length=4.2,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_numbers": True, "font_size": 19},
                    tips=False,
                ).move_to([-0.2, -0.35, 0.0])
                xl = MathTex(r"\text{KL divergence / steps}", font_size=21, color=C_SILVER).next_to(axes.x_axis, DOWN, buff=0.32)
                yl = MathTex(r"\text{reward}", font_size=21, color=C_SILVER).next_to(axes.y_axis, UP, buff=0.14)
                self.play(Create(axes), FadeIn(xl, yl), run_time=self.cue_time(0.70, lo=0.40, hi=1.6), rate_func=smooth)

            with self.microbeat("d5_3b_hack"):
                proxy = axes.plot(lambda x: 0.15 + 1.05 * (1.0 - math.exp(-x / 35.0)), x_range=[0, 100], color=C_GOLD, stroke_width=3.2)
                gold_true = axes.plot(
                    lambda x: 0.15 + 0.72 * (x / 32.0) * math.exp(1.0 - x / 32.0),
                    x_range=[0, 100],
                    color=C_RED,
                    stroke_width=3.2,
                )
                l_p = MathTex(r"\text{proxy } r_\phi", font_size=21, color=C_GOLD).move_to(axes.c2p(82, 1.18))
                l_t = MathTex(r"\text{true quality}", font_size=21, color=C_RED).move_to(axes.c2p(80, 0.28))
                self.play(
                    Create(proxy), FadeIn(l_p),
                    Create(gold_true), FadeIn(l_t),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.0),
                    rate_func=smooth,
                )

            with self.microbeat("d5_3c_kl"):
                sweet_x = 32.0
                kl_line = DashedLine(axes.c2p(sweet_x, 0.0), axes.c2p(sweet_x, 1.25), color=C_TEAL, stroke_width=2.2)
                sweet_dot = Dot(axes.c2p(sweet_x, 0.87), color=C_TEAL, radius=0.10)
                kl_pill = _yellow_pill(r"\text{KL penalty / early stop}", font_size=19).move_to(axes.c2p(sweet_x + 2, 1.12))
                self.play(
                    Create(kl_line),
                    FadeIn(sweet_dot, kl_pill),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.7),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
