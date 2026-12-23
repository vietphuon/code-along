"""Lesson 10 (v10) Part E: Inference Engine, KV Cache, Tools & MBU (3b1b Manim CE 0.22.1).

Four scenes matching Lesson 10 Part E in v10_nanochat_spec.md:
  - Step10E1 (10:e1): sample_next_token: greedy, temperature & top-k
  - Step10E2 (10:e2): KVCache prefill -> clone & bit-exact decode
  - Step10E3 (10:e3): RowState tool-use state machine (mask=0 forced tokens)
  - Step10E4 (10:e4): Sandboxed execute_code + prefill/decode FLOPs & MBU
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


def _softmax(xs: list[float], temp: float = 1.0) -> list[float]:
    m = max(xs)
    exps = [math.exp((x - m) / temp) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def _bar_group(
    probs: list[float],
    labels: list[str],
    colors: list[str],
    base_y: float = -1.65,
    max_h: float = 3.2,
    bar_w: float = 1.05,
    gap: float = 0.42,
) -> tuple[VGroup, VGroup, VGroup]:
    n = len(probs)
    total_w = n * bar_w + (n - 1) * gap
    x0 = -total_w / 2.0 + bar_w / 2.0
    bars = VGroup()
    plbls = VGroup()
    xlbls = VGroup()
    for i, (p, lb, col) in enumerate(zip(probs, labels, colors)):
        x = x0 + i * (bar_w + gap)
        h = max(0.03, p * max_h)
        bar = Rectangle(
            width=bar_w,
            height=h,
            fill_color=col,
            fill_opacity=0.84,
            stroke_color=col,
            stroke_width=1.4,
        ).move_to([x, base_y + h / 2.0, 0.0])
        pl = MathTex(f"{p:.2f}", font_size=19, color=C_WHITE).move_to([x, base_y + h + 0.22, 0.0])
        xl = MathTex(lb, font_size=20, color=C_SILVER).move_to([x, base_y - 0.30, 0.0])
        bars.add(bar)
        plbls.add(pl)
        xlbls.add(xl)
    return bars, plbls, xlbls


# ===========================================================================
# 10:e1 — sample_next_token: greedy, temperature & top-k
# ===========================================================================
class Step10E1(BeatScene):
    step_id = "12:a1"
    step_title = "sample_next_token: greedy, temperature & top-k"

    NARRATION = [
        # Chapter 1: Greedy Argmax
        {
            "id": "e1_1a_logits",
            "narration": "At every autoregressive decode step, the model emits one raw logit score per vocabulary token before turning it into a choice.",
            "pause": 0.25,
        },
        {
            "id": "e1_1b_greedy",
            "narration": "When temperature is zero, sample next token skips randomness entirely and returns the deterministic argmax token.",
            "pause": 0.25,
        },
        {
            "id": "e1_1c_peak",
            "narration": "Greedy decoding is fast and repeatable for grading, though it cannot explore diverse reasoning paths.",
            "pause": 0.35,
        },
        # Chapter 2: Temperature Scaling
        {
            "id": "e1_2a_base",
            "narration": "For sampling, we divide logits by temperature T before softmax, starting from a balanced distribution at T equals one.",
            "pause": 0.25,
        },
        {
            "id": "e1_2b_cold",
            "narration": "Cooling down to T equals zero point five sharpens the spectrum so the leader absorbs almost all probability mass.",
            "pause": 0.25,
        },
        {
            "id": "e1_2c_hot",
            "narration": "Warming up to T equals two flattens the bars toward uniform, trading precision for surprise.",
            "pause": 0.35,
        },
        # Chapter 3: Top-k Truncation & Multinomial Draw
        {
            "id": "e1_3a_topk",
            "narration": "To block absurd low-probability tail tokens, optional top-k keeps only the k highest logits and masks the rest to minus infinity.",
            "pause": 0.25,
        },
        {
            "id": "e1_3b_renorm",
            "narration": "After softmax, those truncated bars vanish to exact zero and the surviving k candidates renormalize to sum to one.",
            "pause": 0.25,
        },
        {
            "id": "e1_3c_draw",
            "narration": "Finally, torch multinomial draws one weighted sample from that clean distribution to emit the next token.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        logits = [3.2, 2.4, 1.5, 0.8, 0.2, -0.4]
        tok_labels = [r"\text{``the''}", r"\text{``a''}", r"\text{``one''}", r"\text{``an''}", r"\text{``my''}", r"\text{``z''}"]
        cols = [C_BLUE, C_TEAL, C_GOLD, C_PURPLE, C_GREY, C_DIM]
        base_y = -1.65

        # -------------------------------------------------------------------
        # CHAPTER 1: Greedy Argmax
        # -------------------------------------------------------------------
        with self.chapter(
            "Greedy Argmax",
            "At temperature T=0, sample_next_token takes deterministic argmax.",
            slug="ch1_greedy",
        ):
            with self.microbeat("e1_1a_logits"):
                hdr = MathTex(r"\texttt{sample\_next\_token}: \text{Greedy, } T,\; \text{top-}k", font_size=32, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{nanochat/engine.py}", color=C_GREY, run_time=0.20)

                x_axis = Line([-4.8, base_y, 0.0], [4.8, base_y, 0.0], color=C_GREY, stroke_width=1.6)
                p1 = _softmax(logits, 1.0)
                bars, plbls, xlbls = _bar_group(p1, tok_labels, cols, base_y=base_y)
                mode_tag = _code_box(r"\text{raw logits } \rightarrow \mathrm{softmax}(z)", color=C_BLUE, font_size=22).move_to([0.0, 2.20, 0.0])
                self.play(
                    Create(x_axis),
                    FadeIn(mode_tag),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.06),
                    FadeIn(plbls, xlbls),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

            with self.microbeat("e1_1b_greedy"):
                pg = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                g_bars, g_plbls, _ = _bar_group(pg, tok_labels, [C_YELLOW] + [C_DIM] * 5, base_y=base_y)
                g_tag = _yellow_pill(r"T = 0.0 \;\Rightarrow\; \arg\max(z)", font_size=20).move_to([0.0, 2.20, 0.0])
                self.play(
                    FadeOut(mode_tag), FadeIn(g_tag),
                    *[bars[i].animate.become(g_bars[i]) for i in range(6)],
                    *[plbls[i].animate.become(g_plbls[i]) for i in range(6)],
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

            with self.microbeat("e1_1c_peak"):
                hi = SurroundingRectangle(bars[0], color=C_YELLOW, buff=0.08, stroke_width=1.8)
                self.play(Create(hi), Indicate(bars[0], color=C_YELLOW, scale_factor=1.04), run_time=self.cue_time(0.70, lo=0.40, hi=1.6), rate_func=smooth)

            self.play(FadeOut(hi, g_tag), run_time=0.25, rate_func=smooth)

        # -------------------------------------------------------------------
        # CHAPTER 2: Temperature Scaling
        # -------------------------------------------------------------------
        with self.chapter(
            "Temperature Scaling",
            "Dividing logits by T sharpens (T<1) or flattens (T>1) probabilities.",
            slug="ch2_temperature",
        ):
            with self.microbeat("e1_2a_base"):
                hdr2 = MathTex(r"\text{Temperature Scaling: } p = \mathrm{softmax}(z / T)", font_size=32, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                b1, l1, _ = _bar_group(p1, tok_labels, cols, base_y=base_y)
                t_lbl = _code_box(r"T = 1.00 \text{ (baseline)}", color=C_TEAL, font_size=22).move_to([0.0, 2.20, 0.0])
                self.play(
                    FadeIn(t_lbl),
                    *[bars[i].animate.become(b1[i]) for i in range(6)],
                    *[plbls[i].animate.become(l1[i]) for i in range(6)],
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            with self.microbeat("e1_2b_cold"):
                p_cold = _softmax(logits, 0.5)
                bc, lc, _ = _bar_group(p_cold, tok_labels, cols, base_y=base_y)
                t_cold = _code_box(r"T = 0.50 \text{ (sharper, safer)}", color=C_BLUE, font_size=22).move_to([0.0, 2.20, 0.0])
                self.play(
                    FadeOut(t_lbl), FadeIn(t_cold),
                    *[bars[i].animate.become(bc[i]) for i in range(6)],
                    *[plbls[i].animate.become(lc[i]) for i in range(6)],
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            with self.microbeat("e1_2c_hot"):
                p_hot = _softmax(logits, 2.0)
                bh, lh, _ = _bar_group(p_hot, tok_labels, cols, base_y=base_y)
                t_hot = _code_box(r"T = 2.00 \text{ (flatter, riskier)}", color=C_GOLD, font_size=22).move_to([0.0, 2.20, 0.0])
                self.play(
                    FadeOut(t_cold), FadeIn(t_hot),
                    *[bars[i].animate.become(bh[i]) for i in range(6)],
                    *[plbls[i].animate.become(lh[i]) for i in range(6)],
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            self.play(FadeOut(t_hot), run_time=0.25, rate_func=smooth)

        # -------------------------------------------------------------------
        # CHAPTER 3: Top-k Truncation & Multinomial Draw
        # -------------------------------------------------------------------
        with self.chapter(
            "Top-k Truncation & Multinomial Draw",
            "Slice logits outside top-k to -inf, renormalize, and draw with multinomial.",
            slug="ch3_topk",
        ):
            with self.microbeat("e1_3a_topk"):
                hdr3 = MathTex(r"\text{Top-}k \text{ Filtering (} k = 3 \text{) + Multinomial Draw}", font_size=32, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\text{top\_k} = 3", color=C_GOLD, run_time=0.20)

                cut_x = (bars[2].get_right()[0] + bars[3].get_left()[0]) / 2.0
                cut_line = DashedLine([cut_x, base_y - 0.5, 0.0], [cut_x, 1.85, 0.0], color=C_RED, stroke_width=2.4)
                cut_lbl = MathTex(r"z \leftarrow -\infty", font_size=20, color=C_RED).move_to([cut_x + 1.15, 1.65, 0.0])
                self.play(Create(cut_line), FadeIn(cut_lbl), run_time=self.cue_time(0.72, lo=0.40, hi=1.6), rate_func=smooth)

            with self.microbeat("e1_3b_renorm"):
                p_top3 = _softmax(logits[:3], 1.0) + [0.0, 0.0, 0.0]
                bt, lt, _ = _bar_group(p_top3, tok_labels, [C_BLUE, C_TEAL, C_GOLD, C_DIM, C_DIM, C_DIM], base_y=base_y)
                r_tag = _code_box(r"\sum_{i=1}^{3} p_i = 1.00", color=C_TEAL, font_size=22).move_to([-2.0, 2.20, 0.0])
                self.play(
                    FadeIn(r_tag),
                    *[bars[i].animate.become(bt[i]) for i in range(6)],
                    *[plbls[i].animate.become(lt[i]) for i in range(6)],
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

            with self.microbeat("e1_3c_draw"):
                draw_pill = _yellow_pill(r"\texttt{torch.multinomial(probs, 1)} \rightarrow \text{``a''}", font_size=20).move_to([1.6, 2.20, 0.0])
                hi_draw = SurroundingRectangle(bars[1], color=C_YELLOW, buff=0.08, stroke_width=2.0)
                self.play(
                    FadeIn(draw_pill, shift=LEFT * 0.12),
                    Create(hi_draw),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 10:e2 — KVCache prefill -> clone & bit-exact decode
# ===========================================================================
class Step10E2(BeatScene):
    step_id = "12:a2"
    step_title = "KVCache prefill -> clone & bit-exact decode"

    NARRATION = [
        # Chapter 1: KVCache Tensor Layout
        {
            "id": "e2_1a_shape",
            "narration": "NanoChat stores past keys and values inside a single pre-allocated cache tensor indexed by layer, batch, time, kv head, and head dim.",
            "pause": 0.25,
        },
        {
            "id": "e2_1b_seqlens",
            "narration": "An integer tensor called cache seqlens tracks how many tokens each row has filled so attention never reads uninitialized slots.",
            "pause": 0.25,
        },
        {
            "id": "e2_1c_smear",
            "narration": "It also caches one prev embedding vector per row so the bigram smear residual stays exact across single-token decode steps.",
            "pause": 0.35,
        },
        # Chapter 2: Prefill Once, Clone to Many Lanes
        {
            "id": "e2_2a_b1",
            "narration": "When sampling sixteen rollouts from one prompt, running the prompt sixteen separate times wastes huge prefill compute.",
            "pause": 0.25,
        },
        {
            "id": "e2_2b_clone",
            "narration": "Instead, the engine prefills at batch size one, then calls prefill clone to broadcast those prompt keys and values into every decode lane.",
            "pause": 0.25,
        },
        {
            "id": "e2_2c_diverge",
            "narration": "From the next token onward, each lane advances its own cache slot independently while sharing zero mutable state.",
            "pause": 0.35,
        },
        # Chapter 3: Bit-Exact Parity Check
        {
            "id": "e2_3a_naive",
            "narration": "To verify correctness, we compare naive full-sequence recomputation against our cached single-token forward pass.",
            "pause": 0.25,
        },
        {
            "id": "e2_3b_diff",
            "narration": "Overlaying every output logit shows absolute error below one part in one hundred thousand across the full sequence.",
            "pause": 0.25,
        },
        {
            "id": "e2_3c_win",
            "narration": "Caching cuts decode attention work from quadratic to linear per step without changing the mathematics by a hair.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: KVCache Tensor Layout
        # -------------------------------------------------------------------
        with self.chapter(
            "KVCache Tensor Layout",
            "Shape (n_layers, B, T, H_kv, D) with cache_seqlens pointer and prev_embedding.",
            slug="ch1_kv_layout",
        ):
            with self.microbeat("e2_1a_shape"):
                hdr = MathTex(r"\texttt{KVCache}: \text{Layout, Clone \& Parity}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"(L,\, B,\, T,\, H_{kv},\, D)", color=C_BLUE, run_time=0.20)

                grid = VGroup()
                for r in range(3):
                    row = VGroup()
                    for c in range(8):
                        filled = c < 5
                        rect = Rectangle(
                            width=0.90,
                            height=0.58,
                            fill_color=lerp_hex("#000000", C_BLUE if r < 2 else C_TEAL, 0.34 if filled else 0.05),
                            fill_opacity=1.0,
                            stroke_color=C_BLUE if filled else C_DIM,
                            stroke_width=1.4 if filled else 1.0,
                        )
                        txt = MathTex(rf"t_{c}" if r == 0 else (rf"K_{c}" if r == 1 else rf"V_{c}"), font_size=17, color=C_WHITE if filled else C_GREY).move_to(rect)
                        row.add(VGroup(rect, txt))
                    row.arrange(RIGHT, buff=0.06)
                    grid.add(row)
                grid.arrange(DOWN, buff=0.10).move_to([0.3, 0.70, 0.0])
                lbls = VGroup(
                    MathTex(r"\text{pos}", font_size=20, color=C_SILVER).next_to(grid[0], LEFT, buff=0.24),
                    MathTex(r"K", font_size=22, color=C_BLUE).next_to(grid[1], LEFT, buff=0.24),
                    MathTex(r"V", font_size=22, color=C_TEAL).next_to(grid[2], LEFT, buff=0.24),
                )
                self.play(
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.10) for r in grid], lag_ratio=0.12),
                    FadeIn(lbls),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

            with self.microbeat("e2_1b_seqlens"):
                ptr_x = grid[0][5].get_left()[0] - 0.03
                ptr_line = Line([ptr_x, 1.85, 0.0], [ptr_x, -0.50, 0.0], color=C_YELLOW, stroke_width=2.8)
                ptr_lbl = _yellow_pill(r"\texttt{cache\_seqlens} = 5", font_size=19).move_to([ptr_x + 0.35, 2.20, 0.0])
                self.play(Create(ptr_line), FadeIn(ptr_lbl, shift=DOWN * 0.08), run_time=self.cue_time(0.72, lo=0.40, hi=1.6), rate_func=smooth)

            with self.microbeat("e2_1c_smear"):
                smear_box = _code_box(
                    r"\texttt{prev\_embedding} \in \mathbb{R}^{B \times C}\;\; \text{(preserves bigram Smear across decode steps)}",
                    color=C_GOLD,
                    font_size=21,
                ).move_to([0.0, -1.65, 0.0])
                self.play(FadeIn(smear_box, shift=UP * 0.12), run_time=self.cue_time(0.75, lo=0.45, hi=1.8), rate_func=smooth)

            ch1 = VGroup(grid, lbls, ptr_line, ptr_lbl, smear_box)

        # -------------------------------------------------------------------
        # CHAPTER 2: Prefill Once, Clone to Many Lanes
        # -------------------------------------------------------------------
        with self.chapter(
            "Prefill Once, Clone to Many Lanes",
            "kv_cache_decode.prefill(kv_cache_prefill) shares prompt KV across num_samples.",
            slug="ch2_prefill_clone",
        ):
            with self.microbeat("e2_2a_b1"):
                self.play(FadeOut(ch1), run_time=0.35, rate_func=smooth)
                hdr2 = MathTex(r"\text{Batch=1 Prefill} \rightarrow \text{Clone to } G \text{ Lanes}", font_size=33, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"B=1 \rightarrow B=G", color=C_TEAL, run_time=0.20)

                prefill = Rectangle(width=3.0, height=0.80, fill_color=lerp_hex("#000000", C_BLUE, 0.32), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.8)
                prefill.move_to([-3.6, 0.0, 0.0])
                pt = MathTex(r"\text{Prompt KV } (B=1)", font_size=21, color=C_WHITE).move_to(prefill)
                pf_grp = VGroup(prefill, pt)
                self.play(FadeIn(pf_grp, shift=RIGHT * 0.12), run_time=self.cue_time(0.70, lo=0.40, hi=1.6), rate_func=smooth)

            with self.microbeat("e2_2b_clone"):
                lanes = VGroup()
                clone_arrs = VGroup()
                for i in range(4):
                    y = 1.65 - i * 1.10
                    base_r = Rectangle(width=2.6, height=0.64, fill_color=lerp_hex("#000000", C_BLUE, 0.28), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.5).move_to([1.2, y, 0.0])
                    bt = MathTex(rf"\text{{lane }} {i+1}\text{{ (copied)}}", font_size=19, color=C_SILVER).move_to(base_r)
                    lanes.add(VGroup(base_r, bt))
                    clone_arrs.add(Arrow(prefill.get_right(), base_r.get_left(), buff=0.08, color=C_TEAL, stroke_width=1.9))
                self.play(
                    LaggedStart(*[GrowArrow(a) for a in clone_arrs], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(l, shift=RIGHT * 0.10) for l in lanes], lag_ratio=0.10),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

            with self.microbeat("e2_2c_diverge"):
                gens = VGroup()
                toks = [r"180", r"175", r"190", r"168"]
                cols = [C_GREEN, C_GOLD, C_PURPLE, C_RED]
                for i in range(4):
                    y = 1.65 - i * 1.10
                    ext = VGroup()
                    for j in range(3):
                        c = Rectangle(width=0.72, height=0.58, fill_color=lerp_hex("#000000", cols[i], 0.26), fill_opacity=1.0, stroke_color=cols[i], stroke_width=1.4)
                        tx = MathTex(toks[i] if j == 2 else rf"y_{j+1}", font_size=17, color=C_WHITE).move_to(c)
                        ext.add(VGroup(c, tx))
                    ext.arrange(RIGHT, buff=0.06).next_to(lanes[i], RIGHT, buff=0.16)
                    gens.add(ext)
                self.play(
                    LaggedStart(*[FadeIn(g, shift=RIGHT * 0.08) for g in gens], lag_ratio=0.10),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            ch2 = VGroup(pf_grp, lanes, clone_arrs, gens)

        # -------------------------------------------------------------------
        # CHAPTER 3: Bit-Exact Parity Check
        # -------------------------------------------------------------------
        with self.chapter(
            "Bit-Exact Parity Check",
            "Cached decode matches naive full recomputation within 1e-5.",
            slug="ch3_kv_parity",
        ):
            with self.microbeat("e2_3a_naive"):
                self.play(FadeOut(ch2), run_time=0.35, rate_func=smooth)
                hdr3 = MathTex(r"\text{Parity: Full Recompute vs Cached Decode}", font_size=32, color=C_GREEN)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\max|\Delta| < 10^{-5}", color=C_GREEN, run_time=0.20)

                n_box = _code_box(r"\text{Naive full forward } O(T^2):\;\; [2.41,\; -0.83,\; 1.19,\; 0.54]", color=C_GOLD, font_size=23).move_to([0.0, 1.50, 0.0])
                c_box = _code_box(r"\text{KVCache decode } O(T):\;\;\;\; [2.41,\; -0.83,\; 1.19,\; 0.54]", color=C_TEAL, font_size=23).move_to([0.0, 0.35, 0.0])
                self.play(FadeIn(n_box, shift=DOWN * 0.10), FadeIn(c_box, shift=UP * 0.10), run_time=self.cue_time(0.75, lo=0.45, hi=1.8), rate_func=smooth)

            with self.microbeat("e2_3b_diff"):
                eq_badge = _yellow_pill(r"\max |\text{logits}_{\mathrm{naive}} - \text{logits}_{\mathrm{kv}}| = 3.2 \times 10^{-6}", font_size=21).move_to([0.0, -0.95, 0.0])
                self.play(FadeIn(eq_badge, scale=0.92), run_time=self.cue_time(0.72, lo=0.40, hi=1.6), rate_func=smooth)

            with self.microbeat("e2_3c_win"):
                win = _code_box(r"\text{Exact same math} \;\;\bullet\;\; \text{No redundant } K, V \text{ recompute}", color=C_GREEN, font_size=23).move_to([0.0, -2.18, 0.0])
                self.play(FadeIn(win, shift=UP * 0.10), run_time=self.cue_time(0.70, lo=0.40, hi=1.6), rate_func=smooth)

        self.finish(tail=0.5)


# ===========================================================================
# 10:e3 — RowState tool-use state machine
# ===========================================================================
class Step10E3(BeatScene):
    step_id = "12:b1"
    step_title = "RowState tool-use state machine (mask=0 forced tokens)"

    NARRATION = [
        # Chapter 1: The RowState Finite Automaton
        {
            "id": "e3_1a_sample",
            "narration": "Each parallel generation row runs a tiny state machine called RowState that intercepts tool calls token by token.",
            "pause": 0.25,
        },
        {
            "id": "e3_1b_buf",
            "narration": "When the model emits python start, the row switches to buffering mode and collects expression tokens until it sees python end.",
            "pause": 0.25,
        },
        {
            "id": "e3_1c_force",
            "narration": "At python end, the engine evaluates the expression, pushes output tokens onto a forced deque with mask zero, and resumes normal sampling.",
            "pause": 0.35,
        },
        # Chapter 2: Live Calculator Injection Trace
        {
            "id": "e3_2a_expr",
            "narration": "Watch a live math turn: the assistant samples twelve times fifteen between python start and python end tags.",
            "pause": 0.25,
        },
        {
            "id": "e3_2b_calc",
            "narration": "The engine invokes use calculator, gets back one hundred eighty, and queues output start, one eighty, and output end.",
            "pause": 0.25,
        },
        {
            "id": "e3_2c_resume",
            "narration": "After draining the forced queue, sampling resumes seamlessly so the model finishes with the exact answer and assistant end.",
            "pause": 0.35,
        },
        # Chapter 3: Allowlist Security Boundary
        {
            "id": "e3_3a_allow",
            "narration": "Because model output is untrusted, use calculator restricts expressions to basic arithmetic or safe dot count string calls.",
            "pause": 0.25,
        },
        {
            "id": "e3_3b_block",
            "narration": "It bans power operators, double underscores, import, exec, eval, open, and getattr, running with empty builtins and a three-second alarm.",
            "pause": 0.25,
        },
        {
            "id": "e3_3c_done",
            "narration": "That clean state machine gives every language model an exact calculator while preserving spotless token masks for reinforcement learning.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The RowState Finite Automaton
        # -------------------------------------------------------------------
        with self.chapter(
            "The RowState Finite Automaton",
            "Sampling -> python block -> calculator -> forced_tokens deque (mask=0).",
            slug="ch1_rowstate_fsm",
        ):
            with self.microbeat("e3_1a_sample"):
                hdr = MathTex(r"\texttt{RowState} \text{ Tool-Use State Machine}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{nanochat/engine.py}", color=C_GREY, run_time=0.20)

                s1 = make_gate_box(r"\text{SAMPLING}", r"m = 1", color=C_GREEN, width=2.4, height=1.05).move_to([-4.2, 0.55, 0.0])
                s2 = make_gate_box(r"\text{IN\_PYTHON}", r"\text{buffer expr}", color=C_GOLD, width=2.4, height=1.05).move_to([-0.8, 0.55, 0.0])
                s3 = make_gate_box(r"\text{FORCED}", r"m = 0\text{ deque}", color=C_RED, width=2.4, height=1.05).move_to([2.6, 0.55, 0.0])
                s4 = make_gate_box(r"\text{DONE}", r"\langle\text{end}\rangle / \langle\text{bos}\rangle", color=C_PURPLE, width=1.9, height=1.05).move_to([5.3, 0.55, 0.0])
                self.play(FadeIn(s1, shift=RIGHT * 0.10), run_time=self.cue_time(0.70, lo=0.40, hi=1.6), rate_func=smooth)

            with self.microbeat("e3_1b_buf"):
                a12 = Arrow(s1.get_right(), s2.get_left(), buff=0.06, color=C_GOLD, stroke_width=2.2)
                l12 = MathTex(r"\langle\text{py}\rangle", font_size=18, color=C_GOLD).next_to(a12, UP, buff=0.10)
                self.play(GrowArrow(a12), FadeIn(l12, s2), run_time=self.cue_time(0.75, lo=0.45, hi=1.8), rate_func=smooth)

            with self.microbeat("e3_1c_force"):
                a23 = Arrow(s2.get_right(), s3.get_left(), buff=0.06, color=C_RED, stroke_width=2.2)
                l23 = MathTex(r"\langle/\text{py}\rangle", font_size=18, color=C_RED).next_to(a23, UP, buff=0.10)
                a34 = Arrow(s3.get_right(), s4.get_left(), buff=0.06, color=C_PURPLE, stroke_width=2.0)
                back = CurvedArrow(s3.get_bottom() + DOWN * 0.10, s1.get_bottom() + DOWN * 0.10, angle=-0.42, color=C_GREEN, stroke_width=2.2)
                blbl = MathTex(r"\text{deque empty} \rightarrow \text{resume sampling}", font_size=20, color=C_GREEN).move_to([-0.8, -1.75, 0.0])
                self.play(
                    GrowArrow(a23), FadeIn(l23, s3),
                    GrowArrow(a34), FadeIn(s4),
                    Create(back), FadeIn(blbl),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.0),
                    rate_func=smooth,
                )

            ch1 = VGroup(s1, s2, s3, s4, a12, l12, a23, l23, a34, back, blbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: Live Calculator Injection Trace
        # -------------------------------------------------------------------
        with self.chapter(
            "Live Calculator Injection Trace",
            "Model emits 12*15; engine injects <|output_start|>180<|output_end|>.",
            slug="ch2_calc_trace",
        ):
            with self.microbeat("e3_2a_expr"):
                self.play(FadeOut(ch1), run_time=0.35, rate_func=smooth)
                hdr2 = MathTex(r"\text{Live Trace: } 12 \times 15 \rightarrow 180", font_size=33, color=C_GOLD)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                parts = [
                    (r"\langle\text{py}\rangle", C_GOLD, 1),
                    (r"\text{12*15}", C_GOLD, 1),
                    (r"\langle/\text{py}\rangle", C_GOLD, 1),
                    (r"\langle\text{out}\rangle", C_RED, 0),
                    (r"\text{180}", C_RED, 0),
                    (r"\langle/\text{out}\rangle", C_RED, 0),
                    (r"\text{Ans: 180}", C_GREEN, 1),
                    (r"\langle\text{end}\rangle", C_GREEN, 1),
                ]
                tape = VGroup()
                mlbls = VGroup()
                for tx, col, m in parts:
                    box = Rectangle(width=1.34, height=0.68, fill_color=lerp_hex("#000000", col, 0.22), fill_opacity=1.0, stroke_color=col, stroke_width=1.5)
                    lb = MathTex(tx, font_size=18, color=C_WHITE).move_to(box)
                    tape.add(VGroup(box, lb))
                    mlbls.add(MathTex(f"m={m}", font_size=17, color=col))
                tape.arrange(RIGHT, buff=0.09).move_to([0.0, 0.85, 0.0])
                for i, ml in enumerate(mlbls):
                    ml.next_to(tape[i], DOWN, buff=0.18)

                self.play(
                    LaggedStart(*[FadeIn(tape[i], shift=UP * 0.08) for i in range(3)], lag_ratio=0.16),
                    LaggedStart(*[FadeIn(mlbls[i]) for i in range(3)], lag_ratio=0.16),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            with self.microbeat("e3_2b_calc"):
                calc_pill = _yellow_pill(r"\texttt{use\_calculator('12*15')} \rightarrow \text{'180'}", font_size=20).move_to([0.0, -0.95, 0.0])
                arr_c = Arrow(tape[2].get_bottom() + DOWN * 0.45, calc_pill.get_top(), buff=0.08, color=C_YELLOW, stroke_width=2.0)
                arr_o = Arrow(calc_pill.get_top(), tape[4].get_bottom() + DOWN * 0.45, buff=0.08, color=C_RED, stroke_width=2.0)
                self.play(
                    GrowArrow(arr_c), FadeIn(calc_pill),
                    GrowArrow(arr_o),
                    LaggedStart(*[FadeIn(tape[i], shift=UP * 0.08) for i in range(3, 6)], lag_ratio=0.12),
                    LaggedStart(*[FadeIn(mlbls[i]) for i in range(3, 6)], lag_ratio=0.12),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.0),
                    rate_func=smooth,
                )

            with self.microbeat("e3_2c_resume"):
                self.play(
                    LaggedStart(*[FadeIn(tape[i], shift=RIGHT * 0.08) for i in range(6, 8)], lag_ratio=0.18),
                    LaggedStart(*[FadeIn(mlbls[i]) for i in range(6, 8)], lag_ratio=0.18),
                    run_time=self.cue_time(0.72, lo=0.40, hi=1.6),
                    rate_func=smooth,
                )

            ch2 = VGroup(tape, mlbls, calc_pill, arr_c, arr_o)

        # -------------------------------------------------------------------
        # CHAPTER 3: Allowlist Security Boundary
        # -------------------------------------------------------------------
        with self.chapter(
            "Allowlist Security Boundary",
            "use_calculator permits arithmetic + safe .count(), blocking dangerous ops.",
            slug="ch3_calc_guard",
        ):
            with self.microbeat("e3_3a_allow"):
                self.play(FadeOut(ch2), run_time=0.35, rate_func=smooth)
                hdr3 = MathTex(r"\texttt{use\_calculator}: \text{Allowlist Guard}", font_size=33, color=C_TEAL)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\text{SIGALRM } 3\text{s}", color=C_GOLD, run_time=0.20)

                ok_box = _code_box(
                    r"\checkmark\; \text{0-9 * + - / . ( )}\;\;\; \bullet\;\;\; \text{``strawberry''.count(``r'')}",
                    color=C_GREEN,
                    font_size=23,
                ).move_to([0.0, 1.35, 0.0])
                self.play(FadeIn(ok_box, shift=DOWN * 0.10), run_time=self.cue_time(0.72, lo=0.40, hi=1.6), rate_func=smooth)

            with self.microbeat("e3_3b_block"):
                bad_box = _code_box(
                    r"\times\; \text{**,\; \_\_,\; import,\; exec,\; eval,\; open,\; getattr}",
                    color=C_RED,
                    font_size=23,
                ).move_to([0.0, 0.05, 0.0])
                self.play(FadeIn(bad_box, shift=UP * 0.10), run_time=self.cue_time(0.72, lo=0.40, hi=1.6), rate_func=smooth)

            with self.microbeat("e3_3c_done"):
                end_box = _code_box(
                    r"\texttt{eval(expr,\; \{\text{\_\_builtins\_\_}: \{\}\},\; \{\})}\;\; (\text{timeout } 3\text{s})",
                    color=C_BLUE,
                    font_size=22,
                ).move_to([0.0, -1.45, 0.0])
                self.play(FadeIn(end_box, shift=UP * 0.10), run_time=self.cue_time(0.70, lo=0.40, hi=1.6), rate_func=smooth)

        self.finish(tail=0.5)


# ===========================================================================
# 10:e4 — Sandboxed execute_code + prefill/decode FLOPs & MBU
# ===========================================================================
class Step10E4(BeatScene):
    step_id = "12:b2"
    step_title = "Sandboxed execute_code + prefill/decode FLOPs & MBU"

    NARRATION = [
        # Chapter 1: Subprocess Sandbox (execution.py)
        {
            "id": "e4_1a_subproc",
            "narration": "For full Python code evaluation, NanoChat runs untrusted code inside a fresh subprocess inside a temporary directory.",
            "pause": 0.25,
        },
        {
            "id": "e4_1b_guard",
            "narration": "It scrubs the environment, disables system, fork, popen, and rmtree, caps memory on Linux, and kills execution after five seconds.",
            "pause": 0.25,
        },
        {
            "id": "e4_1c_caveat",
            "narration": "The source explicitly notes this lightweight guard is not kernel-level isolation like seccomp or a container.",
            "pause": 0.35,
        },
        # Chapter 2: Prefill vs Decode Arithmetic
        {
            "id": "e4_2a_prefill",
            "narration": "During prefill, large matrix multiplies process the whole prompt together, keeping GPU tensor cores saturated.",
            "pause": 0.25,
        },
        {
            "id": "e4_2b_decode",
            "narration": "During single-token decode, each step reads every model weight plus the entire KV cache just to multiply a single vector.",
            "pause": 0.25,
        },
        {
            "id": "e4_2c_bytes",
            "narration": "KV bytes per token equals two times layers times kv heads times head dim times dtype bytes, growing linearly with context.",
            "pause": 0.35,
        },
        # Chapter 3: The Roofline & MBU
        {
            "id": "e4_3a_axes",
            "narration": "Plotting throughput against arithmetic intensity gives the classic roofline with a memory slope on the left and a compute ceiling on the right.",
            "pause": 0.25,
        },
        {
            "id": "e4_3b_dots",
            "narration": "Batch-one decode sits deep inside the memory-bandwidth zone, while prompt prefill climbs cleanly onto the flat compute roof.",
            "pause": 0.25,
        },
        {
            "id": "e4_3c_mbu",
            "narration": "That is why inference benchmarking tracks MBU, achieved bytes per second divided by peak memory bandwidth, alongside training MFU.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Subprocess Sandbox (execution.py)
        # -------------------------------------------------------------------
        with self.chapter(
            "Subprocess Sandbox",
            "execution.py isolates code in a guarded temp subprocess (not kernel seccomp).",
            slug="ch1_sandbox",
        ):
            with self.microbeat("e4_1a_subproc"):
                hdr = MathTex(r"\texttt{execute\_code} \text{ Sandbox \& Inference Roofline}", font_size=32, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{nanochat/execution.py}", color=C_GREY, run_time=0.20)

                outer = Rectangle(width=10.0, height=3.8, fill_color=lerp_hex("#000000", C_BLUE, 0.08), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=2.0).move_to([0.0, 0.15, 0.0])
                otitle = MathTex(r"\text{Fresh Subprocess in } \texttt{TemporaryDirectory}", font_size=22, color=C_BLUE).next_to(outer, UP, buff=0.14)
                self.play(Create(outer), FadeIn(otitle), run_time=self.cue_time(0.70, lo=0.40, hi=1.6), rate_func=smooth)

            with self.microbeat("e4_1b_guard"):
                items = VGroup(
                    _code_box(r"\texttt{env=\{'PATH':'/usr/bin:/bin'\}}", color=C_TEAL, font_size=19),
                    _code_box(r"\text{disable: } \texttt{system, fork, Popen, rmtree}", color=C_RED, font_size=19),
                    _code_box(r"\text{timeout } = 5.0\text{s} \;\;\bullet\;\; \text{RLIMIT} = 256\text{ MB}", color=C_GOLD, font_size=19),
                ).arrange(DOWN, buff=0.28).move_to(outer.get_center())
                self.play(LaggedStart(*[FadeIn(it, shift=RIGHT * 0.10) for it in items], lag_ratio=0.18), run_time=self.cue_time(0.76, lo=0.45, hi=1.9), rate_func=smooth)

            with self.microbeat("e4_1c_caveat"):
                warn = _yellow_pill(r"\text{Best-effort guard — NOT kernel / seccomp isolation}", font_size=19).move_to([0.0, -2.35, 0.0])
                self.play(FadeIn(warn, shift=UP * 0.10), run_time=self.cue_time(0.70, lo=0.40, hi=1.6), rate_func=smooth)

            ch1 = VGroup(outer, otitle, items, warn)

        # -------------------------------------------------------------------
        # CHAPTER 2: Prefill vs Decode Arithmetic
        # -------------------------------------------------------------------
        with self.chapter(
            "Prefill vs Decode Arithmetic",
            "Prefill is compute-bound; decode reads weights + KV cache per token.",
            slug="ch2_prefill_decode",
        ):
            with self.microbeat("e4_2a_prefill"):
                self.play(FadeOut(ch1), run_time=0.35, rate_func=smooth)
                hdr2 = MathTex(r"\text{Prefill (Compute) vs Decode (Memory BW)}", font_size=32, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\texttt{infer\_bench.py}", color=C_GREY, run_time=0.20)

                l_box = _code_box(r"\text{Prefill: big GEMMs } (T \gg 1)", color=C_GREEN, font_size=22).move_to([-3.2, 1.55, 0.0])
                l_sub = MathTex(r"\text{compute-bound (high FLOPs/byte)}", font_size=19, color=C_SILVER).next_to(l_box, DOWN, buff=0.18)
                self.play(FadeIn(l_box, l_sub, shift=DOWN * 0.10), run_time=self.cue_time(0.72, lo=0.40, hi=1.7), rate_func=smooth)

            with self.microbeat("e4_2b_decode"):
                r_box = _code_box(r"\text{Decode: read weights + KV } (T = 1)", color=C_RED, font_size=22).move_to([3.2, 1.55, 0.0])
                r_sub = MathTex(r"\text{bandwidth-bound (low FLOPs/byte)}", font_size=19, color=C_SILVER).next_to(r_box, DOWN, buff=0.18)
                self.play(FadeIn(r_box, r_sub, shift=DOWN * 0.10), run_time=self.cue_time(0.72, lo=0.40, hi=1.7), rate_func=smooth)

            with self.microbeat("e4_2c_bytes"):
                eq_f = _code_box(
                    r"\text{decode\_flops} = 2N_{\mathrm{mm}} + \sum 4 h q \min(\text{ctx}, \text{win})",
                    color=C_BLUE,
                    font_size=22,
                ).move_to([0.0, -0.35, 0.0])
                eq_kv = _code_box(
                    r"\text{kv\_bytes\_per\_token} = L \cdot 2 \cdot H_{kv} \cdot D \cdot s_{\mathrm{dtype}}",
                    color=C_GOLD,
                    font_size=22,
                ).move_to([0.0, -1.55, 0.0])
                self.play(FadeIn(eq_f, shift=UP * 0.10), FadeIn(eq_kv, shift=UP * 0.10), run_time=self.cue_time(0.76, lo=0.45, hi=1.9), rate_func=smooth)

            ch2 = VGroup(l_box, l_sub, r_box, r_sub, eq_f, eq_kv)

        # -------------------------------------------------------------------
        # CHAPTER 3: The Roofline & MBU
        # -------------------------------------------------------------------
        with self.chapter(
            "The Roofline & MBU",
            "MBU = achieved bytes/s / peak bandwidth mirrors training MFU.",
            slug="ch3_roofline_mbu",
        ):
            with self.microbeat("e4_3a_axes"):
                self.play(FadeOut(ch2), run_time=0.35, rate_func=smooth)
                hdr3 = MathTex(r"\text{Roofline Model \& MBU}", font_size=33, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\mathrm{MBU} = \frac{\mathrm{BW}_{\mathrm{ach}}}{\mathrm{BW}_{\mathrm{peak}}}", color=C_GOLD, run_time=0.20)

                axes = Axes(
                    x_range=[0, 10, 2],
                    y_range=[0, 5, 1],
                    x_length=8.8,
                    y_length=3.75,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_numbers": False},
                    tips=False,
                ).move_to([-0.15, 0.10, 0.0])
                xl = MathTex(r"\text{arithmetic intensity (FLOPs / byte)}", font_size=21, color=C_SILVER).next_to(axes.x_axis, DOWN, buff=0.46)
                yl = MathTex(r"\text{TFLOPs / s}", font_size=21, color=C_SILVER).next_to(axes.y_axis, UP, buff=0.14)

                slope = Line(axes.c2p(0, 0), axes.c2p(4.2, 4.0), color=C_TEAL, stroke_width=3.2)
                ceil_l = Line(axes.c2p(4.2, 4.0), axes.c2p(9.8, 4.0), color=C_BLUE, stroke_width=3.2)
                ridge = DashedLine(axes.c2p(4.2, 0), axes.c2p(4.2, 4.0), color=C_GREY, stroke_width=1.6)
                r_lbl = MathTex(r"\text{ridge point}", font_size=18, color=C_SILVER).next_to(ridge, DOWN, buff=0.10)
                self.play(
                    Create(axes), FadeIn(xl, yl),
                    Create(slope), Create(ceil_l), Create(ridge), FadeIn(r_lbl),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

            with self.microbeat("e4_3b_dots"):
                d_dec = Dot(axes.c2p(1.3, 1.24), color=C_RED, radius=0.11)
                l_dec = MathTex(r"\text{Decode } B=1", font_size=20, color=C_RED).next_to(d_dec, RIGHT, buff=0.14)
                d_pre = Dot(axes.c2p(7.6, 3.85), color=C_GREEN, radius=0.11)
                l_pre = MathTex(r"\text{Prefill}", font_size=20, color=C_GREEN).next_to(d_pre, DOWN, buff=0.16)
                self.play(FadeIn(d_dec, l_dec), FadeIn(d_pre, l_pre), run_time=self.cue_time(0.74, lo=0.40, hi=1.8), rate_func=smooth)

            with self.microbeat("e4_3c_mbu"):
                mbu_pill = _yellow_pill(r"\mathrm{MBU} = \frac{\text{achieved bytes/s}}{\text{peak HBM bandwidth}}", font_size=19).move_to(axes.c2p(7.05, 1.65))
                self.play(FadeIn(mbu_pill, shift=UP * 0.10), run_time=self.cue_time(0.70, lo=0.40, hi=1.6), rate_func=smooth)

        self.finish(tail=0.5)
