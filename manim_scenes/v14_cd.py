"""Track 3 (v12) Parts C & D: PowerCool, Tail-EMA, SOAP eigh, Track 2 (350M), muP & Barnacle Audit.

Six 3Blue1Brown Manim CE 0.22.1 scenes matching steps/v12.py (c1..d3):
  - Step12C1 (12:c1): PowerCool LR Schedule & Aligned Momentum Cooldown
  - Step12C2 (12:c2): Tail-EMA Eval Readout (Skip Embed, lambda=0.6)
  - Step12C3 (12:c3): SOAP Kronecker Eigenbasis & Exact eigh Cost on 1xA100
  - Step12D1 (12:d1): Track 2 Medium (350M, <= 2.92) & FlexAttention Window Budget
  - Step12D2 (12:d2): muP / Width-Consistent LR & Init Scaling for 350M
  - Step12D3 (12:d3): Skeptical Replication & Barnacle-Removal Ablation Harness
"""
from __future__ import annotations

import math
import numpy as np
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Axes,
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    LaggedStart,
    Line,
    MathTex,
    Rectangle,
    VGroup,
    Write,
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


# ===========================================================================
# 12:c1 — PowerCool LR Schedule & Aligned Momentum Cooldown
# ===========================================================================
class Step12C1(BeatScene):
    step_id = "14:c1"
    step_title = "PowerCool LR & Aligned Momentum Cooldown"

    NARRATION = [
        {"id": "c1_1_lr", "narration": "Record forty six uses PowerCool, holding learning rate flat early before decaying with power one point two toward endpoint t end.", "pause": 0.25},
        {"id": "c1_2_mu", "narration": "Its Muon momentum warms from zero point eight five to zero point nine five, then cools back down over the final two hundred steps.", "pause": 0.25},
        {"id": "c1_3_bug", "narration": "Look closely at the schedule: cooldown starts at step two thousand seven hundred, while the winning validation stops at two thousand six hundred ninety.", "pause": 0.25},
        {"id": "c1_4_dead", "narration": "That means the momentum cooldown literally never fired before Record forty six crossed the finish line.", "pause": 0.25},
        {"id": "c1_5_fix", "narration": "Pulling t end and cooldown inside your real target step window makes every late step actually anneal as intended.", "pause": 0.25},
        {"id": "c1_6_end", "narration": "Always plot schedules against your stopping step before spending compute tuning them.", "pause": 0.35},
    ]

    def construct(self):
        self.set_header(MathTex(r"\eta(t) = \min\!\left(\eta_0,\; c\,(t_{\text{end}} - t)^{1.2}\right)", font_size=33, color=C_WHITE))

        with self.chapter("PowerCool + Dead Zone", "MU_COOLDOWN never started before step 2690", "ch1"):
            with self.microbeat("c1_1_lr"):
                ax = Axes(
                    x_range=[0, 3000, 1000], y_range=[0.0, 1.15, 0.5],
                    x_length=9.6, y_length=3.9,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                ).move_to(DOWN * 0.25)
                c_mu = 3.31695e-6
                lr0 = 0.0375
                lr_curve = ax.plot(lambda t: min(lr0, c_mu * max(0.0, 2900.0 - t) ** 1.2) / lr0, x_range=[0, 2950, 25], color=C_BLUE, stroke_width=3.2)
                xl = MathTex(r"\text{training step } t", font_size=21, color=C_SILVER).next_to(ax.x_axis, DOWN, buff=0.22)
                self.play(Create(ax), Create(lr_curve), Write(xl), run_time=self.cue_time(0.82))

            with self.microbeat("c1_2_mu"):
                def mu_norm(t: float, t_end: float = 2900.0) -> float:
                    if t < 300:
                        return 0.2 + 0.75 * (t / 300.0)
                    cd0 = t_end - 200.0
                    if t > cd0:
                        return max(0.2, 0.95 - 0.75 * ((t - cd0) / 200.0))
                    return 0.95

                mu_orig = ax.plot(lambda t: mu_norm(t, 2900.0), x_range=[0, 2950, 15], color=C_GOLD, stroke_width=3.2)
                leg = VGroup(
                    MathTex(r"\text{PowerCool LR}", font_size=20, color=C_BLUE),
                    MathTex(r"\mu(t)\;(\text{orig } t_{\text{end}}=2900)", font_size=20, color=C_GOLD),
                ).arrange(RIGHT, buff=0.5).move_to(UP * 2.15)
                self.play(Create(mu_orig), FadeIn(leg), run_time=self.cue_time(0.80))

            with self.microbeat("c1_3_bug"):
                stop_line = DashedLine(ax.c2p(2690, 0), ax.c2p(2690, 1.12), color=C_RED, stroke_width=2.4)
                stop_lbl = MathTex(r"\text{stop } 2690", font_size=20, color=C_RED).next_to(stop_line, UP, buff=0.10)
                self.play(Create(stop_line), Write(stop_lbl), run_time=self.cue_time(0.75))

            with self.microbeat("c1_4_dead"):
                dead = Rectangle(width=ax.c2p(2900, 0)[0] - ax.c2p(2700, 0)[0], height=3.3, fill_color=C_RED, fill_opacity=0.22, stroke_color=C_RED, stroke_width=1.4)
                dead.move_to([(ax.c2p(2700, 0)[0] + ax.c2p(2900, 0)[0]) / 2, ax.c2p(0, 0.55)[1], 0])
                dead_lbl = MathTex(r"\text{unused}", font_size=17, color=C_RED).next_to(dead, RIGHT, buff=0.14)
                self.play(FadeIn(dead), Write(dead_lbl), run_time=self.cue_time(0.75))

            with self.microbeat("c1_5_fix"):
                mu_aligned = ax.plot(lambda t: mu_norm(t, 2690.0), x_range=[0, 2690, 15], color=C_GREEN, stroke_width=3.5)
                fix_box = _box(r"\text{Aligned } t_{\text{end}}=2690:\; \mu \text{ cools } 0.95\rightarrow 0.85\;\checkmark", C_GREEN, fs=21).move_to(DOWN * 2.75)
                self.play(Create(mu_aligned), FadeOut(dead), FadeOut(dead_lbl), FadeIn(fix_box), run_time=self.cue_time(0.82))

            with self.microbeat("c1_6_end"):
                self.play(stop_line.animate.set_color(C_GREEN), run_time=self.cue_time(0.65))

        self.finish(0.5)


# ===========================================================================
# 12:c2 — Tail-EMA Eval Readout (Skip Embed, lambda=0.6)
# ===========================================================================
class Step12C2(BeatScene):
    step_id = "14:c2"
    step_title = "Tail-EMA Eval Readout (lambda=0.6)"

    NARRATION = [
        {"id": "c2_1_big", "narration": "The single largest lever in Record forty six costs zero training steps: a lazy FP thirty two Tail EMA evaluated only at validation.", "pause": 0.25},
        {"id": "c2_2_raw", "narration": "Near the end of training, raw weights bounce rapidly across the loss valley floor, adding noise to every checkpoint readout.", "pause": 0.25},
        {"id": "c2_3_swa", "narration": "A full weight average smooths out that bounce, but because the loss is still descending, it lags behind the latest optimum.", "pause": 0.25},
        {"id": "c2_4_blend", "narration": "Blending forty percent live weights with sixty percent EMA cancels the oscillation while still tracking the downward slope.", "pause": 0.25},
        {"id": "c2_5_embed", "narration": "We exclude token embeddings from the EMA and always restore the live training weights in a finally block right after eval.", "pause": 0.25},
        {"id": "c2_6_end", "narration": "That partial readout alone buys roughly forty two steps on Track three.", "pause": 0.35},
    ]

    def construct(self):
        self.set_header(MathTex(r"w_{\text{eval}} = (1 - \lambda)\,w_t + \lambda\,\text{EMA}_t \quad (\lambda = 0.6,\;\tau = 150)", font_size=30, color=C_WHITE))

        with self.chapter("Partial Blend vs Raw vs SWA", "Cancels oscillation without lagging descent", "ch1"):
            with self.microbeat("c2_1_big"):
                ax = Axes(
                    x_range=[0, 30, 10], y_range=[3.272, 3.308, 0.01],
                    x_length=9.6, y_length=3.7,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                ).move_to(DOWN * 0.15)
                tgt = DashedLine(ax.c2p(0, 3.28), ax.c2p(30, 3.28), color=C_YELLOW, stroke_width=1.8)
                t_lbl = MathTex(r"3.28", font_size=19, color=C_YELLOW).next_to(tgt, RIGHT, buff=0.12)
                self.play(Create(ax), Create(tgt), Write(t_lbl), run_time=self.cue_time(0.78))

            with self.microbeat("c2_2_raw"):
                raw_fn = lambda t: 3.304 - 0.00095 * t + 0.0036 * math.sin(t * 1.45)
                c_raw = ax.plot(raw_fn, x_range=[0, 30, 0.2], color=C_RED, stroke_width=2.6)
                lr_t = MathTex(r"\text{Raw } w_t\text{ (noisy)}", font_size=20, color=C_RED).move_to([-3.6, 2.05, 0])
                self.play(Create(c_raw), FadeIn(lr_t), run_time=self.cue_time(0.80))

            with self.microbeat("c2_3_swa"):
                swa_fn = lambda t: 3.304 - 0.00095 * max(0.0, t - 5.2) + 0.0005 * math.sin(t * 1.45)
                c_swa = ax.plot(swa_fn, x_range=[0, 30, 0.3], color=C_GOLD, stroke_width=2.6)
                ls_t = MathTex(r"\text{Full SWA } \lambda=1\text{ (lags)}", font_size=20, color=C_GOLD).move_to([0.0, 2.05, 0])
                self.play(Create(c_swa), FadeIn(ls_t), run_time=self.cue_time(0.80))

            with self.microbeat("c2_4_blend"):
                b_fn = lambda t: 3.304 - 0.00095 * t - 0.0014 + 0.0009 * math.sin(t * 1.45)
                c_b = ax.plot(b_fn, x_range=[0, 30, 0.2], color=C_GREEN, stroke_width=3.6)
                lb_t = MathTex(r"\text{Tail-EMA } \lambda=0.6", font_size=20, color=C_GREEN).move_to([3.7, 2.05, 0])
                self.play(Create(c_b), FadeIn(lb_t), run_time=self.cue_time(0.82))

        with self.chapter("Safe Eval Hook", "Skip embed, stash & restore in finally", "ch2"):
            with self.microbeat("c2_5_embed"):
                hook = _box(r"\text{stash} \rightarrow \text{blend (skip embed)} \rightarrow \text{eval} \rightarrow \text{finally: restore}", C_TEAL, fs=21).move_to(DOWN * 2.55)
                self.play(FadeIn(hook, shift=UP * 0.14), run_time=self.cue_time(0.80))

            with self.microbeat("c2_6_end"):
                win = MathTex(r"\approx -42\text{ steps free at eval time}", font_size=22, color=C_YELLOW).next_to(hook, DOWN, buff=0.18)
                self.play(Write(win), run_time=self.cue_time(0.70))

        self.finish(0.5)


# ===========================================================================
# 12:c3 — SOAP Kronecker Eigenbasis & Exact eigh Cost on 1xA100
# ===========================================================================
class Step12C3(BeatScene):
    step_id = "14:c3"
    step_title = "SOAP Eigenbasis & Exact eigh Cost"

    NARRATION = [
        {"id": "c3_1_proj", "narration": "SOAP Muon improves sample efficiency by rotating each momentum matrix into the Kronecker eigenbasis of row and column gradient covariances.", "pause": 0.25},
        {"id": "c3_2_scale", "narration": "Inside that rotated frame, it normalizes by second moment EMA and projects back while preserving the exact Frobenius norm.", "pause": 0.25},
        {"id": "c3_3_qr", "narration": "Instead of recomputing full eigendecompositions every step, Record forty six sorts Rayleigh quotients and refreshes the basis with QR.", "pause": 0.25},
        {"id": "c3_4_cost", "narration": "Still, on a real three thousand seventy two by seven hundred sixty eight MLP weight, exact eigh costs roughly seventy times one matmul.", "pause": 0.25},
        {"id": "c3_5_ws1", "narration": "Eight H two hundreds shard that work across devices, whereas one Colab A one hundred pays every layer alone.", "pause": 0.25},
        {"id": "c3_6_end", "narration": "That hardware asymmetry is why non SOAP lanes give far faster iteration per compute unit on a single GPU.", "pause": 0.35},
    ]

    def construct(self):
        self.set_header(MathTex(r"P = Q_r\!\left(\frac{Q_r^\top U Q_c}{\sqrt{v} + \varepsilon}\right)\!Q_c^\top", font_size=34, color=C_WHITE))

        with self.chapter("Kronecker Eigenbasis", "Rotate -> Adam-scale -> Rotate back", "ch1"):
            with self.microbeat("c3_1_proj"):
                pipe = VGroup(
                    _box(r"U \in \mathbb{R}^{m\times n}", C_BLUE, fs=22),
                    _box(r"Q_r^\top U Q_c", C_TEAL, fs=22),
                    _box(r"/ \sqrt{v + \varepsilon}", C_GOLD, fs=22),
                    _box(r"Q_r(\cdot)Q_c^\top\;\text{(renorm)}", C_GREEN, fs=22),
                ).arrange(RIGHT, buff=0.35).move_to(UP * 1.45)
                self.play(LaggedStart(*[FadeIn(p, shift=UP * 0.12) for p in pipe[:2]], lag_ratio=0.25), run_time=self.cue_time(0.80))

            with self.microbeat("c3_2_scale"):
                self.play(LaggedStart(*[FadeIn(p, shift=UP * 0.12) for p in pipe[2:]], lag_ratio=0.25), run_time=self.cue_time(0.80))

            with self.microbeat("c3_3_qr"):
                qr_box = _box(r"\text{QR refresh: sort } \mathrm{diag}(Q^\top G Q),\;\text{permute } v,\;\mathrm{qr}(GQ)", C_PURPLE, fs=21).move_to(UP * 0.25)
                self.play(FadeIn(qr_box, shift=UP * 0.12), run_time=self.cue_time(0.78))

        with self.chapter("Unsharded 1xA100 Cost", "Exact eigh dominates wide MLP layers", "ch2"):
            with self.microbeat("c3_4_cost"):
                r_eigh = Rectangle(width=6.0, height=0.44, fill_color=lerp_hex("#000000", C_RED, 0.4), fill_opacity=1.0, stroke_color=C_RED, stroke_width=1.6).move_to([-1.2, -0.95, 0])
                r_ns5 = Rectangle(width=0.30, height=0.44, fill_color=lerp_hex("#000000", C_GREEN, 0.45), fill_opacity=1.0, stroke_color=C_GREEN, stroke_width=1.6).align_to(r_eigh, LEFT).set_y(-1.65)
                t_eigh = MathTex(r"\text{Exact eigh (row+col): } \approx 265\text{ GF proxy}", font_size=21, color=C_RED).next_to(r_eigh, RIGHT, buff=0.22)
                t_ns5 = MathTex(r"1\times\text{NS5 matmul: } \approx 3.6\text{ GF proxy } (\sim 70\times\text{ less})", font_size=21, color=C_GREEN).next_to(r_ns5, RIGHT, buff=0.22)
                self.play(Create(r_eigh), Write(t_eigh), Create(r_ns5), Write(t_ns5), run_time=self.cue_time(0.82))

            with self.microbeat("c3_5_ws1"):
                cmp = _box(r"1\times\text{A100 }(ws=1):\; 5.8\text{ s/step (SOAP) vs } 2.6\text{ s/step (MuonH)}", C_YELLOW, fs=21).move_to(DOWN * 2.65)
                self.play(FadeIn(cmp, shift=UP * 0.12), run_time=self.cue_time(0.75))

            with self.microbeat("c3_6_end"):
                self.play(cmp.animate.set_stroke(C_GREEN, width=2.4), run_time=self.cue_time(0.65))

        self.finish(0.5)


# ===========================================================================
# 12:d1 — Track 2 Medium (350M, <= 2.92) & FlexAttention Window Budget
# ===========================================================================
class Step12D1(BeatScene):
    step_id = "14:d1"
    step_title = "Track 2 Medium (350M) & Window Budget"

    NARRATION = [
        {"id": "d1_1_scale", "narration": "Track two bridges from one hundred twenty four million to GPT two medium: sixteen layers, dimension one thousand twenty four, and sequence length four thousand ninety six.", "pause": 0.25},
        {"id": "d1_2_params", "narration": "With untied embeddings and four x MLPs, total parameters jump from about one hundred fifty five million to over three hundred million.", "pause": 0.25},
        {"id": "d1_3_ws", "narration": "FlexAttention keeps that longer context fast by ramping block window sizes from three up to twenty three one hundred twenty eight token blocks.", "pause": 0.25},
        {"id": "d1_4_save", "narration": "Early in training, short windows skip over eighty five percent of the full four K attention matrix.", "pause": 0.25},
        {"id": "d1_5_loss", "narration": "Record eighteen's two runs hit two point nine one six five and two point nine one six six, clearing the two point nine two bar at p zero point zero zero four six.", "pause": 0.25},
        {"id": "d1_6_end", "narration": "With only one open PR on Track two, porting newer Track one upgrades is a huge grant ready upside.", "pause": 0.35},
    ]

    def construct(self):
        self.set_header(MathTex(r"\text{Track 2 Medium (350M, target }\le 2.92\text{)}", font_size=34, color=C_WHITE))

        with self.chapter("Depth & Width Jump", "11L x 768D -> 16L x 1024D", "ch1"):
            with self.microbeat("d1_1_scale"):
                t1 = _box(r"\text{Track 1: } 11L\times 768D\;\;(\text{ctx }2048)", C_BLUE, fs=22).move_to(LEFT * 3.1 + UP * 1.45)
                t2 = _box(r"\text{Track 2: } 16L\times 1024D\;\;(\text{ctx }4096)", C_TEAL, fs=22).move_to(RIGHT * 3.1 + UP * 1.45)
                self.play(FadeIn(t1), FadeIn(t2), run_time=self.cue_time(0.80))

            with self.microbeat("d1_2_params"):
                p1 = MathTex(r"\sim 155\text{M params}", font_size=24, color=C_BLUE).next_to(t1, DOWN, buff=0.28)
                p2 = MathTex(r"\sim 304\text{M+ params (350M class)}", font_size=24, color=C_TEAL).next_to(t2, DOWN, buff=0.28)
                self.play(Write(p1), Write(p2), run_time=self.cue_time(0.75))

        with self.chapter("Window Warmup & Target", "Short windows save >85% early; p=0.0046", "ch2"):
            with self.microbeat("d1_3_ws"):
                w_box = _box(r"ws_{\text{short}} = \min(11,\;\lfloor ws_{\text{long}}/2\rfloor),\;\; ws_{\text{long}}:\; 3 \rightarrow 23\;\text{blocks (128 tok)}", C_GOLD, fs=21).move_to(DOWN * 0.15)
                self.play(FadeIn(w_box, shift=UP * 0.12), run_time=self.cue_time(0.80))

            with self.microbeat("d1_4_save"):
                s_bar = Rectangle(width=8.6, height=0.38, fill_color="#121821", fill_opacity=1.0, stroke_color=C_GREY, stroke_width=1.2).move_to(DOWN * 1.05)
                used = Rectangle(width=8.6 * (3 * 128 / 4096), height=0.38, fill_color=lerp_hex("#000000", C_TEAL, 0.55), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.6).align_to(s_bar, LEFT).set_y(-1.05)
                sl = MathTex(r"> 85\%\text{ masked early}", font_size=21, color=C_GREEN).move_to([0.8, -1.05, 0])
                self.play(FadeIn(s_bar), Create(used), Write(sl), run_time=self.cue_time(0.80))

            with self.microbeat("d1_5_loss"):
                v_box = _box(r"\#18:\; [2.9165,\;2.9166] < 2.92\;\;(p = 0.0046 < 0.01)\;\;\checkmark", C_GREEN, fs=22).move_to(DOWN * 2.15)
                self.play(FadeIn(v_box, shift=UP * 0.12), run_time=self.cue_time(0.80))

            with self.microbeat("d1_6_end"):
                self.play(v_box.animate.set_stroke(C_YELLOW, width=2.5), run_time=self.cue_time(0.65))

        self.finish(0.5)


# ===========================================================================
# 12:d2 — muP / Width-Consistent LR & Init Scaling for 350M
# ===========================================================================
class Step12D2(BeatScene):
    step_id = "14:d2"
    step_title = "muP Width-Consistent LR & Init Scaling"

    NARRATION = [
        {"id": "d2_1_prob", "narration": "If you transfer a fixed weight initialization standard deviation from width sixty four to one thousand twenty four, output variance explodes with width.", "pause": 0.25},
        {"id": "d2_2_init", "narration": "Scaling init std by one over square root of input dimension keeps activation spread completely stable across a sixteen x width jump.", "pause": 0.25},
        {"id": "d2_3_adam", "narration": "For AdamW learning rates, scale inversely with width multiplier so seven sixty eight to ten twenty four shrinks by zero point seven five x.", "pause": 0.25},
        {"id": "d2_4_muon", "narration": "Muon's orthogonalized steps automatically track aspect ratio, scaling by square root of output over input dimension.", "pause": 0.25},
        {"id": "d2_5_depth", "narration": "Finally, Track three tapers MLP input weights smoothly with depth from one point zero at layer zero down to zero point seven at the top.", "pause": 0.25},
        {"id": "d2_6_end", "narration": "Together, these rules let small proxy sweeps predict three hundred fifty million parameter behavior reliably.", "pause": 0.35},
    ]

    def construct(self):
        self.set_header(MathTex(r"\sigma_{\text{init}} = \sqrt{\frac{0.33}{d_{\text{in}}}}\left(1 - 0.30\frac{l}{L-1}\right)", font_size=32, color=C_WHITE))

        with self.chapter("Activation Variance", "Fixed std explodes vs 1/sqrt(d_in) stays O(1)", "ch1"):
            with self.microbeat("d2_1_prob"):
                b_bad = Rectangle(width=5.4, height=0.46, fill_color=lerp_hex("#000000", C_RED, 0.42), fill_opacity=1.0, stroke_color=C_RED, stroke_width=1.6).move_to([-1.2, 1.35, 0])
                t_bad = MathTex(r"\text{Fixed } \sigma=0.05\text{ at } d=1024:\; \text{std} \approx 1.60\;\;\times", font_size=21, color=C_RED).next_to(b_bad, RIGHT, buff=0.22)
                self.play(Create(b_bad), Write(t_bad), run_time=self.cue_time(0.80))

            with self.microbeat("d2_2_init"):
                b_ok = Rectangle(width=1.9, height=0.46, fill_color=lerp_hex("#000000", C_GREEN, 0.46), fill_opacity=1.0, stroke_color=C_GREEN, stroke_width=1.7).align_to(b_bad, LEFT).set_y(0.55)
                t_ok = MathTex(r"\mu\text{P } 1/\sqrt{d_{\text{in}}}\text{ at } d=1024:\; \text{std} \approx 0.57\;\;\checkmark", font_size=21, color=C_GREEN).next_to(b_ok, RIGHT, buff=0.22)
                self.play(Create(b_ok), Write(t_ok), run_time=self.cue_time(0.80))

        with self.chapter("LR & Depth Rules", "Adam 1/w, Muon sqrt(d_out/d_in), MLP depth taper", "ch2"):
            with self.microbeat("d2_3_adam"):
                c1 = _box(r"\text{AdamW LR} \propto \frac{d_{\text{base}}}{d_{\text{in}}}\;\;(768\rightarrow 1024:\;0.75\times)", C_BLUE, fs=22).move_to(DOWN * 0.60)
                self.play(FadeIn(c1, shift=UP * 0.12), run_time=self.cue_time(0.75))

            with self.microbeat("d2_4_muon"):
                c2 = _box(r"\text{Muon LR} \propto \sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\;\;(4\times\text{ MLP}:\;2.0\times)", C_TEAL, fs=22).move_to(DOWN * 1.50)
                self.play(FadeIn(c2, shift=UP * 0.12), run_time=self.cue_time(0.75))

            with self.microbeat("d2_5_depth"):
                c3 = _box(r"\text{depth taper: } 1.00 \;(l=0) \;\longrightarrow\; 0.70 \;(l=L-1)", C_GOLD, fs=22).move_to(DOWN * 2.40)
                self.play(FadeIn(c3, shift=UP * 0.12), run_time=self.cue_time(0.75))

            with self.microbeat("d2_6_end"):
                self.play(c2.animate.set_stroke(C_YELLOW, width=2.4), run_time=self.cue_time(0.65))

        self.finish(0.5)


# ===========================================================================
# 12:d3 — Skeptical Replication & Barnacle-Removal Ablation Harness
# ===========================================================================
class Step12D3(BeatScene):
    step_id = "14:d3"
    step_title = "Skeptical Replication & Barnacle Audit"

    NARRATION = [
        {"id": "d3_1_why", "narration": "Track three welcomes skeptical replications and barnacle removal audits as first class results, yet zero of ninety five open PRs do one.", "pause": 0.25},
        {"id": "d3_2_pair", "narration": "Run leave one out ablations on fresh paired seeds and measure delta equals ablated loss minus full stack loss.", "pause": 0.25},
        {"id": "d3_3_keep", "narration": "Removing Tail EMA raises loss by one point seven millinats with a huge z score, proving it is load bearing: KEEP.", "pause": 0.25},
        {"id": "d3_4_barn", "narration": "Removing an unused momentum cooldown moves loss inside noise, labeling it a BARNACLE you can safely delete.", "pause": 0.25},
        {"id": "d3_5_hurt", "narration": "If removing a component actually lowers loss significantly, flag it as HURTS and cut it immediately.", "pause": 0.25},
        {"id": "d3_6_end", "narration": "Clean, statistically honest ablations build real credibility for research grants and residencies.", "pause": 0.35},
    ]

    def construct(self):
        self.set_header(MathTex(r"\Delta_i = \ell_{\text{ablated}} - \ell_{\text{full}} \quad (\text{paired across } n=8\text{ seeds})", font_size=30, color=C_WHITE))

        with self.chapter("Paired Ablation Verdicts", "KEEP / BARNACLE / HURTS", "ch1"):
            with self.microbeat("d3_1_why"):
                banner = _box(r"0\text{ of }95\text{ open Track 3 PRs are skeptical barnacle audits!}", C_YELLOW, fs=23).move_to(UP * 2.0)
                self.play(FadeIn(banner, shift=UP * 0.12), run_time=self.cue_time(0.75))

            with self.microbeat("d3_2_pair"):
                zero_x = -0.3
                z_line = DashedLine([zero_x, -2.15, 0], [zero_x, 1.30, 0], color=C_GREY, stroke_width=2.0)
                z_lbl = MathTex(r"\Delta = 0", font_size=20, color=C_GREY).next_to(z_line, UP, buff=0.10)
                self.play(Create(z_line), Write(z_lbl), run_time=self.cue_time(0.70))

            with self.microbeat("d3_3_keep"):
                b_keep = Rectangle(width=4.0, height=0.52, fill_color=lerp_hex("#000000", C_GREEN, 0.45), fill_opacity=1.0, stroke_color=C_GREEN, stroke_width=1.7)
                b_keep.align_to([zero_x, 0, 0], LEFT).set_y(0.65)
                l_keep = MathTex(r"\text{Tail-EMA}", font_size=22, color=C_WHITE).move_to([-4.6, 0.65, 0])
                v_keep = MathTex(r"+1.7\text{ mnat}\;\rightarrow\;\textbf{KEEP}", font_size=21, color=C_GREEN).next_to(b_keep, RIGHT, buff=0.20)
                self.play(FadeIn(l_keep), Create(b_keep), Write(v_keep), run_time=self.cue_time(0.80))

            with self.microbeat("d3_4_barn"):
                b_barn = Rectangle(width=0.22, height=0.52, fill_color=lerp_hex("#000000", C_GOLD, 0.45), fill_opacity=1.0, stroke_color=C_GOLD, stroke_width=1.7)
                b_barn.align_to([zero_x, 0, 0], LEFT).set_y(-0.45)
                l_barn = MathTex(r"\text{mu\_cooldown}", font_size=22, color=C_WHITE).move_to([-4.6, -0.45, 0])
                v_barn = MathTex(r"+0.01\text{ mnat}\;\rightarrow\;\textbf{BARNACLE (prune)}", font_size=21, color=C_GOLD).next_to(b_barn, RIGHT, buff=0.20)
                self.play(FadeIn(l_barn), Create(b_barn), Write(v_barn), run_time=self.cue_time(0.80))

            with self.microbeat("d3_5_hurt"):
                b_hurt = Rectangle(width=2.1, height=0.52, fill_color=lerp_hex("#000000", C_RED, 0.45), fill_opacity=1.0, stroke_color=C_RED, stroke_width=1.7)
                b_hurt.align_to([zero_x, 0, 0], RIGHT).set_y(-1.55)
                l_hurt = MathTex(r"\text{bad\_gate}", font_size=22, color=C_WHITE).move_to([-4.6, -1.55, 0])
                v_hurt = MathTex(r"-0.9\text{ mnat}\;\rightarrow\;\textbf{HURTS (drop)}", font_size=21, color=C_RED).next_to(z_line, RIGHT, buff=0.22).set_y(-1.55)
                self.play(FadeIn(l_hurt), Create(b_hurt), Write(v_hurt), run_time=self.cue_time(0.80))

            with self.microbeat("d3_6_end"):
                self.play(b_keep.animate.set_stroke(C_YELLOW, width=2.8), run_time=self.cue_time(0.65))

        self.finish(0.5)
