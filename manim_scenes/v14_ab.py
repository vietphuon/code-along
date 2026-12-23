"""Track 3 (v12) Parts A & B: Arena Rules, Stat-Sig, MuonH, Aux-beta2, Polar Express, RowFloor & Post-Pin CWD.

Six 3Blue1Brown Manim CE 0.22.1 scenes matching steps/v12.py (a1..b3):
  - Step12A1 (12:a1): Locked 124M / 524,288 Batch & Half-Horizon Proxy Budget
  - Step12A2 (12:a2): Track 3 Stat-Sig Gate (3.28 - avg)sqrt(n) >= 0.004 & Pairwise Test
  - Step12A3 (12:a3): Clean MuonH Hyperball Update & Exact Parameter Split
  - Step12B1 (12:b1): Aux-beta2 Split & Bias-Correction-Free Aux Adam (#44/#46)
  - Step12B2 (12:b2): Polar Express Minimax Quintic & RowFloor (rho=1.0)
  - Step12B3 (12:b3): Radial Brake, Radius Pin & Post-Pin Cautious Weight Decay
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
    UP,
    Arrow,
    Axes,
    Circle,
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    GrowArrow,
    LaggedStart,
    Line,
    MathTex,
    Rectangle,
    VGroup,
    Write,
    smooth,
)

from style_3b1b import (
    BeatScene,
    C_BLUE,
    C_GOLD,
    C_GREEN,
    C_GREY,
    C_PURPLE,
    C_RED,
    C_SILVER,
    C_TEAL,
    C_WHITE,
    C_YELLOW,
    lerp_hex,
)


def _box(tex: str, color: str = C_TEAL, fs: int = 23, pad_x: float = 0.36, pad_y: float = 0.22, fill_mix: float = 0.14) -> VGroup:
    lbl = MathTex(tex, font_size=fs, color=color)
    rect = Rectangle(
        width=lbl.width + pad_x,
        height=lbl.height + pad_y,
        fill_color=lerp_hex("#000000", color, fill_mix),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    lbl.move_to(rect.get_center())
    g = VGroup(rect, lbl)
    g.rect = rect
    g.lbl = lbl
    return g


def _bar_pair(label: str, val_a: float, val_b: float, text_a: str, text_b: str, col_a: str, col_b: str, max_w: float = 5.6) -> VGroup:
    m = max(val_a, val_b, 1e-6)
    wa = max(0.35, max_w * (val_a / m))
    wb = max(0.35, max_w * (val_b / m))
    ra = Rectangle(width=wa, height=0.44, fill_color=lerp_hex("#000000", col_a, 0.36), fill_opacity=1.0, stroke_color=col_a, stroke_width=1.5)
    rb = Rectangle(width=wb, height=0.44, fill_color=lerp_hex("#000000", col_b, 0.40), fill_opacity=1.0, stroke_color=col_b, stroke_width=1.7)
    rb.next_to(ra, DOWN, buff=0.22).align_to(ra, LEFT)
    ta = MathTex(text_a, font_size=21, color=col_a).next_to(ra, RIGHT, buff=0.22)
    tb = MathTex(text_b, font_size=21, color=col_b).next_to(rb, RIGHT, buff=0.22)
    hdr = MathTex(label, font_size=24, color=C_WHITE).next_to(ra, UP, buff=0.24).align_to(ra, LEFT)
    return VGroup(hdr, ra, rb, ta, tb)


# ===========================================================================
# 12:a1 — Locked 124M / 524,288 Batch & Half-Horizon Proxy Budget
# ===========================================================================
class Step12A1(BeatScene):
    step_id = "14:a1"
    step_title = "Locked 124M / 524,288 Batch & Proxy Budget"

    NARRATION = [
        {"id": "a1_1_lock", "narration": "Track three isolates pure optimizer progress by freezing GPT one twenty four million, sequence length one thousand twenty four, and batch size five hundred twenty four thousand.", "pause": 0.25},
        {"id": "a1_2_rules", "narration": "Every submission gets exactly one forward and backward pass per step, with zero third party optimizer imports.", "pause": 0.25},
        {"id": "a1_3_proxy", "narration": "To save compute when tuning, screen ideas at half horizon first, then promote only winners to full certification runs.", "pause": 0.25},
        {"id": "a1_4_cost", "narration": "On one Colab A one hundred, clean MuonH runs at two point six seconds per step, costing nineteen compute units per seed.", "pause": 0.25},
        {"id": "a1_5_soap", "narration": "By contrast, exact eigendecomposition SOAP runs at five point eight seconds per step, more than doubling your cost per run.", "pause": 0.25},
        {"id": "a1_6_take", "narration": "That is why non SOAP lanes fit a monthly Colab pool cleanly while leaving headroom for eight seed verification.", "pause": 0.35},
    ]

    def construct(self):
        self.set_header(MathTex(r"\text{Track 3 Arena: Locked Spec \& } 1\times\text{A100 Budget}", font_size=34, color=C_WHITE))

        with self.chapter("Locked Architecture", "Frozen 124M model, 524K batch, 1 fwd/bwd", "ch1"):
            with self.microbeat("a1_1_lock"):
                cards = VGroup(
                    _box(r"\text{GPT}(50304,\,12,\,768)", C_BLUE, fs=24),
                    _box(r"\text{seq\_len} = 1024", C_TEAL, fs=24),
                    _box(r"B = 524{,}288\text{ tok}", C_GOLD, fs=24),
                ).arrange(RIGHT, buff=0.35).move_to(UP * 1.45)
                self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cards], lag_ratio=0.22), run_time=self.cue_time(0.82))

            with self.microbeat("a1_2_rules"):
                rules = VGroup(
                    _box(r"\text{fwd\_bwd\_per\_step} = 1", C_GREEN, fs=23),
                    _box(r"\text{no third-party opt imports}", C_RED, fs=23),
                ).arrange(RIGHT, buff=0.45).next_to(cards, DOWN, buff=0.48)
                self.play(FadeIn(rules, shift=UP * 0.15), run_time=self.cue_time(0.75))

        with self.chapter("Half-Horizon Proxy", "Screen at T/2, certify winners at T", "ch2"):
            with self.microbeat("a1_3_proxy"):
                axis_line = Line(LEFT * 5.0, RIGHT * 5.0, color=C_GREY, stroke_width=2.0).move_to(DOWN * 0.65)
                half_bar = Rectangle(width=5.0, height=0.36, fill_color=lerp_hex("#000000", C_TEAL, 0.4), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.6)
                half_bar.align_to(axis_line, LEFT).move_to([axis_line.get_left()[0] + 2.5, -0.65, 0.0])
                half_lbl = MathTex(r"\text{Proxy: } 1465\text{ steps } (9.4\text{ CU})", font_size=21, color=C_TEAL).next_to(half_bar, DOWN, buff=0.20)
                full_lbl = MathTex(r"\text{Full Seed: } 2930\text{ steps } (18.8\text{ CU})", font_size=21, color=C_YELLOW).next_to(axis_line, UP, buff=0.20)
                self.play(Create(axis_line), FadeIn(full_lbl), run_time=self.cue_time(0.45))
                self.play(Create(half_bar), Write(half_lbl), run_time=self.cue_time(0.75))

        with self.chapter("1xA100 Cost Gap", "Clean MuonH vs SOAP eigh", "ch3"):
            with self.microbeat("a1_4_cost"):
                self.play(FadeOut(VGroup(cards, rules, axis_line, half_bar, half_lbl, full_lbl)), run_time=0.35)
                pair = _bar_pair(
                    r"\text{Cost per Full Seed (Colab } 1\times\text{A100, } 8.9\text{ CU/hr)}",
                    18.83, 38.58,
                    r"\text{Clean MuonH: } 2.6\text{ s/step} \rightarrow 18.8\text{ CU}",
                    r"\text{SOAP eigh: } 5.8\text{ s/step} \rightarrow 38.6\text{ CU}",
                    C_GREEN, C_RED, max_w=4.8,
                ).move_to(UP * 0.55)
                self.play(FadeIn(pair[0]), Create(pair[1]), Write(pair[3]), run_time=self.cue_time(0.80))

            with self.microbeat("a1_5_soap"):
                self.play(Create(pair[2]), Write(pair[4]), run_time=self.cue_time(0.80))

            with self.microbeat("a1_6_take"):
                note = _box(r"n=8\text{ MuonH PR} \approx 151\text{ CU} \;\ll\; 937.8\text{ CU/mo}", C_YELLOW, fs=24)
                note.move_to(DOWN * 1.45)
                self.play(FadeIn(note, shift=UP * 0.14), run_time=self.cue_time(0.78))

        self.finish(0.5)


# ===========================================================================
# 12:a2 — Track 3 Stat-Sig Gate (3.28 - avg)*sqrt(n) >= 0.004 & Pairwise
# ===========================================================================
class Step12A2(BeatScene):
    step_id = "14:a2"
    step_title = "Track 3 Stat-Sig Gate & Pairwise Test"

    NARRATION = [
        {"id": "a2_1_eq", "narration": "To prevent lucky single seed noise, Track three enforces a fixed sigma gate: three point two eight minus mean loss times root n must reach zero point zero zero four.", "pause": 0.25},
        {"id": "a2_2_dots", "narration": "Here are the eight real seeds from Record forty six at step two thousand six hundred eighty five.", "pause": 0.25},
        {"id": "a2_3_fail", "narration": "Their mean sits at three point two seven eight six three, scoring zero point zero zero three eight seven, which narrowly fails the gate.", "pause": 0.25},
        {"id": "a2_4_pass", "narration": "Just five steps later at two thousand six hundred ninety, every seed drops slightly and the score crosses to zero point zero zero four seven three.", "pause": 0.25},
        {"id": "a2_5_pw", "narration": "When comparing two records across different step counts, the pairwise rule converts each hundred saved steps into zero point zero zero four five loss.", "pause": 0.25},
        {"id": "a2_6_end", "narration": "Both gates keep optimization claims honest and reproducible before anyone celebrates a new record.", "pause": 0.35},
    ]

    def construct(self):
        self.set_header(MathTex(r"(3.28 - \bar{\ell})\sqrt{n} \;\ge\; 0.004", font_size=38, color=C_YELLOW))

        s2685 = [3.27825, 3.27823, 3.27806, 3.28039, 3.27964, 3.27840, 3.27742, 3.27865]
        s2690 = [3.27795, 3.27791, 3.27776, 3.28008, 3.27935, 3.27810, 3.27713, 3.27835]

        def x_of(v: float) -> float:
            return -5.2 + (v - 3.2768) / (3.2808 - 3.2768) * 10.4

        with self.chapter("Record #46 Seeds", "Real n=8 seed table at steps 2685 vs 2690", "ch1"):
            with self.microbeat("a2_1_eq"):
                base = Line([x_of(3.2768), 0.1, 0], [x_of(3.2808), 0.1, 0], color=C_GREY, stroke_width=2.0)
                t_line = DashedLine([x_of(3.28), -1.1, 0], [x_of(3.28), 1.4, 0], color=C_YELLOW, stroke_width=2.0)
                t_lbl = MathTex(r"3.2800", font_size=20, color=C_YELLOW).next_to(t_line, UP, buff=0.12)
                req = 3.28 - 0.004 / math.sqrt(8)
                r_line = DashedLine([x_of(req), -1.1, 0], [x_of(req), 1.4, 0], color=C_GREEN, stroke_width=2.0)
                r_lbl = MathTex(r"\text{req}\le 3.27859", font_size=19, color=C_GREEN).next_to(r_line, UP, buff=0.12).shift(LEFT * 0.65)
                self.play(Create(base), Create(t_line), Write(t_lbl), Create(r_line), Write(r_lbl), run_time=self.cue_time(0.85))

            with self.microbeat("a2_2_dots"):
                dots = VGroup(*[
                    Dot([x_of(v), 0.45 + (i % 3) * 0.25 - 0.25, 0], radius=0.10, color=C_BLUE)
                    for i, v in enumerate(s2685)
                ])
                lbl_step = MathTex(r"\text{Step } 2685\;(n=8)", font_size=23, color=C_WHITE).move_to(DOWN * 1.45)
                self.play(LaggedStart(*[FadeIn(d, scale=0.6) for d in dots], lag_ratio=0.10), Write(lbl_step), run_time=self.cue_time(0.82))

            with self.microbeat("a2_3_fail"):
                m85 = sum(s2685) / 8
                m_line = Line([x_of(m85), -0.9, 0], [x_of(m85), 1.15, 0], color=C_RED, stroke_width=3.2)
                badge = _box(r"\text{score} = 0.00387 < 0.004\;\;\times", C_RED, fs=23).move_to(DOWN * 2.25)
                self.play(Create(m_line), FadeIn(badge, shift=UP * 0.12), run_time=self.cue_time(0.78))

            with self.microbeat("a2_4_pass"):
                m90 = sum(s2690) / 8
                new_dots_pos = [[x_of(v), 0.45 + (i % 3) * 0.25 - 0.25, 0] for i, v in enumerate(s2690)]
                new_lbl = MathTex(r"\text{Step } 2690\;(n=8)", font_size=23, color=C_GREEN).move_to(DOWN * 1.45)
                new_m = Line([x_of(m90), -0.9, 0], [x_of(m90), 1.15, 0], color=C_GREEN, stroke_width=3.2)
                new_badge = _box(r"\text{score} = 0.00473 \ge 0.004\;\;\checkmark", C_GREEN, fs=23).move_to(DOWN * 2.25)
                self.play(
                    *[d.animate.move_to(p).set_color(C_TEAL) for d, p in zip(dots, new_dots_pos)],
                    m_line.animate.move_to(new_m.get_center()).set_color(C_GREEN),
                    FadeOut(lbl_step), FadeIn(new_lbl),
                    FadeOut(badge), FadeIn(new_badge),
                    run_time=self.cue_time(0.85),
                )

        with self.chapter("Pairwise Significance", "0.0045 loss per 100 steps slope", "ch2"):
            with self.microbeat("a2_5_pw"):
                self.play(FadeOut(VGroup(base, t_line, t_lbl, r_line, r_lbl, dots, m_line, new_lbl, new_badge)), run_time=0.35)
                pw_eq = _box(r"\frac{(\ell_A - \ell_B) + 0.0045 \cdot \Delta S / 100}{\sqrt{1/n_A + 1/n_B}} \;\ge\; 0.004", C_BLUE, fs=26).move_to(UP * 0.9)
                ex1 = _box(r"\#11 \text{ vs } \#13\;(15\text{ steps}):\; 0.00167 < 0.004\;\times", C_RED, fs=22).move_to(DOWN * 0.45)
                ex2 = _box(r"\#6 \text{ vs } \#12\;(50\text{ steps}):\; 0.00648 \ge 0.004\;\checkmark", C_GREEN, fs=22).move_to(DOWN * 1.45)
                self.play(FadeIn(pw_eq), run_time=self.cue_time(0.5))
                self.play(FadeIn(ex1, shift=UP * 0.1), FadeIn(ex2, shift=UP * 0.1), run_time=self.cue_time(0.55))

            with self.microbeat("a2_6_end"):
                self.play(ex2.animate.scale(1.04), run_time=self.cue_time(0.70))

        self.finish(0.5)


# ===========================================================================
# 12:a3 — Clean MuonH Hyperball Update & Exact Parameter Split
# ===========================================================================
class Step12A3(BeatScene):
    step_id = "14:a3"
    step_title = "Clean MuonH Hyperball & Param Split"

    NARRATION = [
        {"id": "a3_1_split", "narration": "MuonH cleanly splits a Transformer into four disjoint parameter groups so every tensor uses its ideal optimizer.", "pause": 0.25},
        {"id": "a3_2_assign", "narration": "Hidden two dimensional block weights go to MuonH, while embeddings, the output head, and one D gains or biases go to auxiliary Adam.", "pause": 0.25},
        {"id": "a3_3_ball", "narration": "Geometrically, think of a hidden weight matrix as a point sitting on a sphere of fixed Frobenius radius R zero.", "pause": 0.25},
        {"id": "a3_4_step", "narration": "First we take a Nesterov Newton Schulz orthogonalized step scaled by the square root of output over input dimension.", "pause": 0.25},
        {"id": "a3_5_proj", "narration": "That step nudges the matrix slightly outside the sphere, so we immediately project it back onto exact radius R zero.", "pause": 0.25},
        {"id": "a3_6_aspect", "narration": "Tall matrices automatically receive a larger tangential step than wide ones, matching spectral norm steepest descent.", "pause": 0.35},
    ]

    def construct(self):
        self.set_header(MathTex(r"\text{MuonH: } W \leftarrow R_0 \frac{W - \eta\,\text{NS}_5(G_{\text{nest}})}{\|W - \eta\,\text{NS}_5(G_{\text{nest}})\|_F}", font_size=30, color=C_WHITE))

        with self.chapter("Exact 4-Way Split", "Zero overlaps, zero dropped params", "ch1"):
            with self.microbeat("a3_1_split"):
                g_top = VGroup(
                    _box(r"\text{blocks.* (2D)} \rightarrow \text{MuonH}", C_TEAL, fs=22),
                    _box(r"\text{embed} \rightarrow \text{Adam}", C_BLUE, fs=22),
                    _box(r"\text{proj head} \rightarrow \text{Adam}", C_GOLD, fs=22),
                    _box(r"\text{1D gains \& bias} \rightarrow \text{Aux Adam}", C_PURPLE, fs=22),
                ).arrange_in_grid(rows=2, cols=2, buff=(0.45, 0.35)).move_to(UP * 0.2)
                self.play(FadeIn(g_top[0], shift=UP * 0.12), run_time=self.cue_time(0.75))

            with self.microbeat("a3_2_assign"):
                self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.12) for b in g_top[1:]], lag_ratio=0.22), run_time=self.cue_time(0.80))

        with self.chapter("Hyperball Projection", "Fixed Frobenius radius ||W||_F = R_0", "ch2"):
            with self.microbeat("a3_3_ball"):
                self.play(FadeOut(g_top), run_time=0.35)
                cx, cy, R = -1.2, -0.25, 2.0
                sphere = Circle(radius=R, color=C_BLUE, stroke_width=2.2).move_to([cx, cy, 0])
                origin_d = Dot([cx, cy, 0], color=C_GREY, radius=0.06)
                ang0 = math.radians(60)
                p0 = np.array([cx + R * math.cos(ang0), cy + R * math.sin(ang0), 0])
                vec_w = Arrow([cx, cy, 0], p0, buff=0, color=C_TEAL, stroke_width=3.5)
                lbl_w = MathTex(r"W_t\;(\|W_t\|_F = R_0)", font_size=22, color=C_TEAL).next_to(p0, UP + RIGHT, buff=0.12)
                self.play(Create(sphere), FadeIn(origin_d), GrowArrow(vec_w), Write(lbl_w), run_time=self.cue_time(0.80))

            with self.microbeat("a3_4_step"):
                tang = np.array([math.sin(ang0), -math.cos(ang0), 0]) * 1.45
                p_raw = p0 + tang
                u_arr = Arrow(p0, p_raw, buff=0, color=C_YELLOW, stroke_width=3.2)
                u_lbl = MathTex(r"-\eta\,\text{scale}\cdot U", font_size=21, color=C_YELLOW).next_to(u_arr, RIGHT, buff=0.12)
                d_raw = Dot(p_raw, color=C_RED, radius=0.09)
                self.play(GrowArrow(u_arr), Write(u_lbl), FadeIn(d_raw), run_time=self.cue_time(0.80))

            with self.microbeat("a3_5_proj"):
                d_vec = p_raw - np.array([cx, cy, 0])
                p_proj = np.array([cx, cy, 0]) + d_vec / np.linalg.norm(d_vec) * R
                proj_arr = Arrow(p_raw, p_proj, buff=0.05, color=C_GREEN, stroke_width=2.8)
                d_proj = Dot(p_proj, color=C_GREEN, radius=0.10)
                p_lbl = MathTex(r"W_{t+1}\in\mathbb{S}_{R_0}", font_size=22, color=C_GREEN).next_to(d_proj, RIGHT + DOWN, buff=0.14)
                self.play(GrowArrow(proj_arr), FadeIn(d_proj), Write(p_lbl), run_time=self.cue_time(0.80))

            with self.microbeat("a3_6_aspect"):
                asp = _box(r"\text{scale} = \sqrt{\max(1,\, d_{\text{out}}/d_{\text{in}})}\;\;(64\times 16 \Rightarrow 2\times)", C_GOLD, fs=22)
                asp.move_to(RIGHT * 3.1 + DOWN * 1.65)
                self.play(FadeIn(asp, shift=LEFT * 0.14), run_time=self.cue_time(0.75))

        self.finish(0.5)


# ===========================================================================
# 12:b1 — Aux-beta2 Split & Bias-Correction-Free Aux Adam
# ===========================================================================
class Step12B1(BeatScene):
    step_id = "14:b1"
    step_title = "Aux-beta2 Split & Raw Aux Adam"

    NARRATION = [
        {"id": "b1_1_intro", "narration": "Record forty four shaved forty five steps at zero extra flops simply by tuning auxiliary beta two per parameter family.", "pause": 0.25},
        {"id": "b1_2_lanes", "narration": "RMSNorm gains use beta two zero point nine nine, attention projection biases use zero point nine nine six five, and all other biases use zero point nine nine seven.", "pause": 0.25},
        {"id": "b1_3_catch", "narration": "There is also a subtle trap: Record forty six omits Adam's usual bias correction term, matching Center Shrink Adam at rho equal to one.", "pause": 0.25},
        {"id": "b1_4_step1", "narration": "On step one with beta one zero point eight and beta two zero point nine nine, raw first moment divided by root second moment equals two times sign of g.", "pause": 0.25},
        {"id": "b1_5_cmp", "narration": "Standard PyTorch AdamW divides out the bias correction factor, cutting that very first step in half to one times sign of g.", "pause": 0.25},
        {"id": "b1_6_end", "narration": "Catching that difference matters whenever you faithfully reproduce or ablate Track three baselines.", "pause": 0.35},
    ]

    def construct(self):
        self.set_header(MathTex(r"\text{Aux-}\beta_2\text{ Split \& Bias-Correction-Free Adam}", font_size=33, color=C_WHITE))

        with self.chapter("Per-Family beta2", "Zero-FLOP lever worth ~-45 steps", "ch1"):
            with self.microbeat("b1_1_intro"):
                eq = _box(r"\text{No extra FLOPs} \;\Rightarrow\; \approx -45\text{ steps in \#44}", C_GREEN, fs=24).move_to(UP * 1.95)
                self.play(FadeIn(eq, shift=UP * 0.12), run_time=self.cue_time(0.75))

            with self.microbeat("b1_2_lanes"):
                lanes = VGroup(
                    _box(r"\text{.gains} \;\rightarrow\; \beta_2 = 0.9900", C_TEAL, fs=23),
                    _box(r"\text{.attn.proj.bias} \;\rightarrow\; \beta_2 = 0.9965", C_GOLD, fs=23),
                    _box(r"\text{other } <\text{2D} \;\rightarrow\; \beta_2 = 0.9970", C_BLUE, fs=23),
                ).arrange(DOWN, buff=0.32).move_to(UP * 0.15)
                self.play(LaggedStart(*[FadeIn(l, shift=RIGHT * 0.15) for l in lanes], lag_ratio=0.25), run_time=self.cue_time(0.84))

        with self.chapter("No Bias Correction", "Step-1 magnitude: 2.0x vs 1.0x", "ch2"):
            with self.microbeat("b1_3_catch"):
                self.play(FadeOut(VGroup(eq, lanes)), run_time=0.35)
                raw_eq = _box(r"u_t = \frac{m_t}{\sqrt{v_t} + \varepsilon} \quad (\text{NO } 1-\beta^t \text{ divisor!})", C_YELLOW, fs=25).move_to(UP * 1.55)
                self.play(FadeIn(raw_eq), run_time=self.cue_time(0.75))

            with self.microbeat("b1_4_step1"):
                cmp = _bar_pair(
                    r"\text{Step-1 Update Magnitude } (\beta_1=0.8,\;\beta_2=0.99)",
                    2.0, 1.0,
                    r"\#46 \text{ Raw Adam: } \frac{0.2}{\sqrt{0.01}} = 2.0\,\mathrm{sign}(g)",
                    r"\text{AdamW (bias-corr): } 1.0\,\mathrm{sign}(g)",
                    C_TEAL, C_RED, max_w=4.6,
                ).move_to(DOWN * 0.45)
                self.play(FadeIn(cmp[0]), Create(cmp[1]), Write(cmp[3]), run_time=self.cue_time(0.82))

            with self.microbeat("b1_5_cmp"):
                self.play(Create(cmp[2]), Write(cmp[4]), run_time=self.cue_time(0.78))

            with self.microbeat("b1_6_end"):
                self.play(cmp[1].animate.set_stroke(C_YELLOW, width=2.8), run_time=self.cue_time(0.65))

        self.finish(0.5)


# ===========================================================================
# 12:b2 — Polar Express Minimax Quintic & RowFloor (rho=1.0)
# ===========================================================================
class Step12B2(BeatScene):
    step_id = "14:b2"
    step_title = "Polar Express & RowFloor (rho=1.0)"

    NARRATION = [
        {"id": "b2_1_pe", "narration": "Polar Express replaces Muon's single fixed quintic with five minimax polynomials that push tiny singular values straight toward one.", "pause": 0.25},
        {"id": "b2_2_curve", "narration": "On an ill conditioned spectrum, the yellow Polar Express curve stays noticeably closer to the exact target line at one than blue Newton Schulz five.", "pause": 0.25},
        {"id": "b2_3_rf", "narration": "Next, Record forty six adds RowFloor, worth roughly eighteen steps with zero eigendecomposition.", "pause": 0.25},
        {"id": "b2_4_lift", "narration": "For each output row whose update to weight ratio falls below zero point three eight two five, we lift just that row up to the floor.", "pause": 0.25},
        {"id": "b2_5_clamp", "narration": "Rows that are already active stay untouched thanks to the minimum clamp at one.", "pause": 0.25},
        {"id": "b2_6_end", "narration": "With no Frobenius renorm before the radius pin, RowFloor leaves behind a pure per row shape upgrade that stops dead neurons.", "pause": 0.35},
    ]

    def construct(self):
        self.set_header(MathTex(r"\text{Polar Express } p_5(\Sigma) \;\;+\;\; \text{RowFloor } (\rho=1.0)", font_size=33, color=C_WHITE))

        def eval_ns5(s: float) -> float:
            x = s
            for _ in range(5):
                x = 3.4445 * x - 4.7750 * x**3 + 2.0315 * x**5
            return max(0.0, min(1.3, x))

        coeffs = [
            (8.156554524902461, -22.48329292557795, 15.878769915207462),
            (4.042929935166739, -2.808917465908714, 0.5000178451051316),
            (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
            (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
            (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
        ]

        def eval_pe(s: float) -> float:
            x = s / 1.02
            for a, b, c in coeffs:
                x = a * x + b * x**3 + c * x**5
            return max(0.0, min(1.3, x))

        with self.chapter("Polar Express", "5 minimax quintics flatten small singular values", "ch1"):
            with self.microbeat("b2_1_pe"):
                ax = Axes(
                    x_range=[0, 1.0, 0.25], y_range=[0, 1.25, 0.5],
                    x_length=8.6, y_length=3.9,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                ).move_to(DOWN * 0.25)
                tgt = DashedLine(ax.c2p(0, 1.0), ax.c2p(1.0, 1.0), color=C_GREEN, stroke_width=2.0)
                t_lbl = MathTex(r"\sigma' = 1.0", font_size=20, color=C_GREEN).next_to(tgt, RIGHT, buff=0.14)
                x_lbl = MathTex(r"\sigma / \|G\|_F", font_size=22, color=C_SILVER).next_to(ax.x_axis, DOWN, buff=0.22)
                self.play(Create(ax), Create(tgt), Write(t_lbl), Write(x_lbl), run_time=self.cue_time(0.80))

            with self.microbeat("b2_2_curve"):
                c_ns = ax.plot(eval_ns5, x_range=[0.0, 1.0, 0.01], color=C_BLUE, stroke_width=3.2)
                c_pe = ax.plot(eval_pe, x_range=[0.0, 1.0, 0.01], color=C_YELLOW, stroke_width=3.5)
                leg = VGroup(
                    MathTex(r"\text{Muon NS5}", font_size=21, color=C_BLUE),
                    MathTex(r"\text{Polar Express (k=5)}", font_size=21, color=C_YELLOW),
                ).arrange(RIGHT, buff=0.6).move_to(UP * 2.15)
                self.play(Create(c_ns), Create(c_pe), FadeIn(leg), run_time=self.cue_time(0.82))

        with self.chapter("RowFloor (rho=1)", "Lift under-updated output rows to 0.3825 ||w_i||", "ch2"):
            with self.microbeat("b2_3_rf"):
                self.play(FadeOut(VGroup(ax, tgt, t_lbl, x_lbl, c_ns, c_pe, leg)), run_time=0.35)
                eq = _box(r"f_i = \max\!\left(1,\;\frac{0.3825\,\|w_i\|_2}{\|u_i\|_2}\right)", C_TEAL, fs=26).move_to(UP * 1.9)
                rows_raw = [0.05, 0.80, 0.10]
                rows_lbl = [r"\text{row }0", r"\text{row }1", r"\text{row }2"]
                max_w = 5.4
                bars = VGroup()
                vals_txt = VGroup()
                names = VGroup()
                for i, (rv, nl) in enumerate(zip(rows_raw, rows_lbl)):
                    y = 0.65 - i * 0.95
                    nm = MathTex(nl, font_size=22, color=C_SILVER).move_to([-4.2, y, 0])
                    bg = Rectangle(width=max_w, height=0.42, fill_color="#121821", fill_opacity=1.0, stroke_color=C_GREY, stroke_width=1.0)
                    bg.align_to([-3.2, 0, 0], LEFT).set_y(y)
                    br = Rectangle(width=max_w * (rv / 0.95), height=0.42, fill_color=lerp_hex("#000000", C_RED if rv < 0.3825 else C_GREEN, 0.45), fill_opacity=1.0, stroke_color=C_RED if rv < 0.3825 else C_GREEN, stroke_width=1.5)
                    br.align_to(bg, LEFT).set_y(y)
                    vt = MathTex(f"{rv:.2f}", font_size=21, color=C_WHITE).next_to(bg, RIGHT, buff=0.25)
                    names.add(nm); bars.add(VGroup(bg, br)); vals_txt.add(vt)
                floor_x = -3.2 + max_w * (0.3825 / 0.95)
                f_line = DashedLine([floor_x, -1.85, 0], [floor_x, 1.25, 0], color=C_YELLOW, stroke_width=2.2)
                f_lbl = MathTex(r"0.3825", font_size=19, color=C_YELLOW).next_to(f_line, DOWN, buff=0.12)
                self.play(FadeIn(eq), FadeIn(names), FadeIn(bars), FadeIn(vals_txt), Create(f_line), Write(f_lbl), run_time=self.cue_time(0.80))

            with self.microbeat("b2_4_lift"):
                tgt_w0 = max_w * (0.3825 / 0.95)
                tgt_w2 = max_w * (0.3825 / 0.95)
                b0_new = Rectangle(width=tgt_w0, height=0.42, fill_color=lerp_hex("#000000", C_TEAL, 0.48), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.7).align_to(bars[0][0], LEFT).set_y(0.65)
                b2_new = Rectangle(width=tgt_w2, height=0.42, fill_color=lerp_hex("#000000", C_TEAL, 0.48), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.7).align_to(bars[2][0], LEFT).set_y(-1.25)
                t0_new = MathTex(r"0.38\;\uparrow", font_size=21, color=C_TEAL).next_to(bars[0][0], RIGHT, buff=0.25)
                t2_new = MathTex(r"0.38\;\uparrow", font_size=21, color=C_TEAL).next_to(bars[2][0], RIGHT, buff=0.25)
                self.play(bars[0][1].animate.become(b0_new), bars[2][1].animate.become(b2_new), FadeOut(vals_txt[0]), FadeIn(t0_new), FadeOut(vals_txt[2]), FadeIn(t2_new), run_time=self.cue_time(0.80))

            with self.microbeat("b2_5_clamp"):
                self.play(bars[1][1].animate.set_stroke(C_GREEN, width=3.0), run_time=self.cue_time(0.70))

            with self.microbeat("b2_6_end"):
                self.play(eq.animate.set_stroke(C_YELLOW, width=2.2), run_time=self.cue_time(0.60))

        self.finish(0.5)


# ===========================================================================
# 12:b3 — Radial Brake, Radius Pin & Post-Pin Cautious Weight Decay
# ===========================================================================
class Step12B3(BeatScene):
    step_id = "14:b3"
    step_title = "Radial Brake, Pin & Post-Pin CWD"

    NARRATION = [
        {"id": "b3_1_rad", "narration": "Record forty six decomposes each update into a radial part parallel to the weights and a tangential part along the sphere.", "pause": 0.25},
        {"id": "b3_2_brake", "narration": "Because weights move along negative u, outward growth means the dot product is negative, so we dampen outward motion by half.", "pause": 0.25},
        {"id": "b3_3_pin", "narration": "Next, a radius pin rescales the matrix back to its intended first order norm, wiping out finite tangential drift.", "pause": 0.25},
        {"id": "b3_4_pre", "narration": "If you apply cautious weight decay before that pin, the global rescale immediately pushes norm right back onto unmasked coordinates.", "pause": 0.25},
        {"id": "b3_5_post", "narration": "Applying the sign aligned mask after the radius pin preserves every anisotropic coordinate shrinkage cleanly.", "pause": 0.25},
        {"id": "b3_6_end", "narration": "That single ordering flip unlocked roughly nineteen additional steps on top of RowFloor in Record forty six.", "pause": 0.35},
    ]

    def construct(self):
        self.set_header(MathTex(r"\text{Pin First, Then CWD: } p \leftarrow p\,(1 - \eta\,\lambda\,\mathbf{1}[u\cdot p > 0])", font_size=28, color=C_WHITE))

        with self.chapter("Radial Brake & Pin", "Dampen outward growth 0.5x, then rescale", "ch1"):
            with self.microbeat("b3_1_rad"):
                pipe = VGroup(
                    _box(r"1.\;\text{split } u = u_{\parallel} + u_{\perp}", C_BLUE, fs=21),
                    _box(r"2.\;u_{\parallel}\!\times 0.5\text{ if } u\cdot p < 0", C_GOLD, fs=21),
                    _box(r"3.\;\text{step \& radius pin}", C_YELLOW, fs=21),
                    _box(r"4.\;\text{CWD mask } 1[u\cdot p > 0]", C_GREEN, fs=21),
                ).arrange(RIGHT, buff=0.22).move_to(UP * 1.55)
                self.play(LaggedStart(*[FadeIn(p, shift=UP * 0.12) for p in pipe[:2]], lag_ratio=0.25), run_time=self.cue_time(0.80))

            with self.microbeat("b3_2_brake"):
                o = np.array([-3.2, -1.0, 0])
                p_vec = Arrow(o, o + RIGHT * 2.2, buff=0, color=C_TEAL, stroke_width=3.8)
                p_lbl = MathTex(r"p", font_size=23, color=C_TEAL).next_to(p_vec, DOWN, buff=0.14)
                out_full = Arrow(o + RIGHT * 2.2, o + RIGHT * 3.6, buff=0, color=C_RED, stroke_width=2.6)
                out_half = Arrow(o + RIGHT * 2.2, o + RIGHT * 2.9, buff=0, color=C_GOLD, stroke_width=3.8)
                o_lbl = MathTex(r"0.5\times\text{ outward}", font_size=20, color=C_GOLD).next_to(out_half, UP, buff=0.16)
                self.play(GrowArrow(p_vec), Write(p_lbl), GrowArrow(out_full), run_time=self.cue_time(0.45))
                self.play(GrowArrow(out_half), Write(o_lbl), run_time=self.cue_time(0.45))

            with self.microbeat("b3_3_pin"):
                self.play(FadeIn(pipe[2], shift=UP * 0.12), run_time=self.cue_time(0.70))

        with self.chapter("PRE vs POST Ordering", "Why radius pin ruins PRE-pin CWD", "ch2"):
            with self.microbeat("b3_4_pre"):
                self.play(FadeOut(VGroup(p_vec, p_lbl, out_full, out_half, o_lbl)), run_time=0.30)
                pre_box = _box(r"\text{PRE-pin CWD: } \text{rescale inflates unmasked } u\cdot p\le 0\;\;\times", C_RED, fs=23).move_to(DOWN * 0.15)
                self.play(FadeIn(pre_box, shift=RIGHT * 0.15), run_time=self.cue_time(0.78))

            with self.microbeat("b3_5_post"):
                post_box = _box(r"\text{POST-pin CWD: } \text{0.000000 leak on } u\cdot p\le 0\;\;\checkmark", C_GREEN, fs=23).move_to(DOWN * 1.15)
                self.play(FadeIn(pipe[3], shift=UP * 0.12), FadeIn(post_box, shift=RIGHT * 0.15), run_time=self.cue_time(0.78))

            with self.microbeat("b3_6_end"):
                win = _box(r"\#46:\; CWD=0.025\;\text{POST-pin}\;\approx -19\text{ steps}", C_YELLOW, fs=23).move_to(DOWN * 2.25)
                self.play(FadeIn(win, shift=UP * 0.12), run_time=self.cue_time(0.72))

        self.finish(0.5)
