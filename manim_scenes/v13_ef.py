"""Track 1 (v11) Parts E & F: Era 5 Frontier Innovations and Arena Verification (Grant Sanderson 3b1b Manim CE 0.22.1).

Eight scenes matching Track 1 (v11) Parts E & F (Records #81-#92 & Track 1/Track 3 rules) in steps/v11.py:
  - Step11E1 (11:e1): MUDD Skip Connections & Dynamic Cross-Layer Mixing Gates
  - Step11E2 (11:e2): Learnable XSA (Exclusive Self-Attention) & Algebraic Rewrite
  - Step11E3 (11:e3): Full-Stack FP8 MLP Forward/Backward Delayed-Scale Simulation
  - Step11E4 (11:e4): Prefix Token Prediction Auxiliary Loss
  - Step11E5 (11:e5): Canonical BPE Validation Masking
  - Step11E6 (11:e6): ANVIL2 Stack (Sampled Softmax, N-Gram Table, Twin-Rail, Tail EMA)
  - Step11F1 (11:f1): Track 3 Min-Steps Optimizer Harness (Fixed-Arch Budget Verifier)
  - Step11F2 (11:f2): Track 1 8xH100 Speedrun Ruleset & p < 0.01 One-Sided t-Test Verifier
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
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    GrowArrow,
    LaggedStart,
    Line,
    MathTex,
    Polygon,
    Rectangle,
    VGroup,
    ValueTracker,
    always_redraw,
    smooth,
)

from style_3b1b import (
    BeatScene,
    C_BLUE,
    C_BLUE_D,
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
    make_token_chip,
)


def _code_box(
    tex: str,
    color: str = C_TEAL,
    font_size: int = 23,
    pad_x: float = 0.38,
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


def _yellow_pill(
    tex: str,
    font_size: int = 20,
    pad_x: float = 0.28,
    pad_y: float = 0.16,
) -> VGroup:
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
    max_w: float = 4.8,
) -> VGroup:
    """Compact sharp-corner before/after wallclock comparison bars."""
    hdr = MathTex(title_tex, font_size=23, color=C_WHITE)
    w_old = max_w
    w_new = max(0.55, max_w * (new_val / max(old_val, 1e-6)))

    r_old = Rectangle(
        width=w_old,
        height=0.38,
        fill_color=lerp_hex("#000000", old_color, 0.35),
        fill_opacity=1.0,
        stroke_color=old_color,
        stroke_width=1.5,
    )
    r_new = Rectangle(
        width=w_new,
        height=0.38,
        fill_color=lerp_hex("#000000", new_color, 0.42),
        fill_opacity=1.0,
        stroke_color=new_color,
        stroke_width=1.7,
    )
    r_new.next_to(r_old, DOWN, buff=0.16).align_to(r_old, LEFT)

    t_old = MathTex(old_label, font_size=20, color=C_WHITE).next_to(r_old, RIGHT, buff=0.20)
    t_new = MathTex(new_label, font_size=20, color=new_color).next_to(r_new, RIGHT, buff=0.20)

    bars = VGroup(r_old, t_old, r_new, t_new)
    hdr.next_to(bars, UP, buff=0.18).align_to(r_old, LEFT)
    grp = VGroup(hdr, bars)
    grp.r_old = r_old
    grp.r_new = r_new
    return grp


def _code_card(
    lines: list[tuple[str, str]],
    border_color: str = C_TEAL,
    font_size: int = 21,
    buff: float = 0.14,
    pad_x: float = 0.50,
    pad_y: float = 0.36,
) -> VGroup:
    """Sharp-corner multi-line code card built strictly from MathTex lines."""
    text_grp = VGroup(*[MathTex(tex, font_size=font_size, color=col) for tex, col in lines])
    text_grp.arrange(DOWN, aligned_edge=LEFT, buff=buff)
    frame = Rectangle(
        width=text_grp.width + pad_x,
        height=text_grp.height + pad_y,
        fill_color=lerp_hex("#000000", border_color, 0.09),
        fill_opacity=1.0,
        stroke_color=border_color,
        stroke_width=1.5,
    ).move_to(text_grp.get_center())
    card = VGroup(frame, text_grp)
    card.frame = frame
    card.lines = text_grp
    return card


def _student_t_pdf(u: float, df: int) -> float:
    """Exact Student-t probability density function."""
    c = math.exp(math.lgamma(0.5 * (df + 1)) - math.lgamma(0.5 * df)) / math.sqrt(df * math.pi)
    return c * (1.0 + (u * u) / df) ** (-0.5 * (df + 1))


# ===========================================================================
# 11:e1 - MUDD Skip Connections & Dynamic Cross-Layer Mixing Gates
# ===========================================================================
class Step11E1(BeatScene):
    step_id = "13:e1"
    step_title = "MUDD Skip Connections and Dynamic Cross-Layer Mixing Gates"

    NARRATION = [
        # Chapter 1: From Static Skips to Per-Token Routing
        {
            "id": "e1_1a_static",
            "narration": "Records eighty one and eighty five cut speedrun time from 1.406 minutes to 1.271 minutes by replacing fixed scalar skips with MUDD dynamic gates.",
            "pause": 0.25,
        },
        {
            "id": "e1_1b_tokens",
            "narration": "Static skip weights force every token in a sentence, from factual nouns to glue prepositions, to blend earlier layers with the exact same scalars.",
            "pause": 0.25,
        },
        {
            "id": "e1_1c_idea",
            "narration": "Multiway Dynamic Dense connections let each token inspect its own hidden state and pick custom mixing weights across all K cached streams.",
            "pause": 0.35,
        },
        # Chapter 2: The Tiny Two-Layer GELU Gate
        {
            "id": "e1_2a_mlp",
            "narration": "A narrow two layer GELU gate maps each token vector x through W one, GELU, and W two plus bias b two, then multiplies by scale.",
            "pause": 0.25,
        },
        {
            "id": "e1_2b_zeroinit",
            "narration": "Initializing W two to zero with b two set to zero, zero, ten times scale zero point one starts training as a clean identity pass on the newest stream.",
            "pause": 0.25,
        },
        {
            "id": "e1_2c_live",
            "narration": "Once gradients reach W two, the gate opens smoothly so different tokens pull distinct mixtures from shallow, middle, and deep cached states.",
            "pause": 0.35,
        },
        # Chapter 3: Stacking and Mixing Across Depth
        {
            "id": "e1_3a_stack",
            "narration": "To mix all K cached streams without Python loops, PyTorch stacks the list along dimension negative two into a four dimensional tensor.",
            "pause": 0.25,
        },
        {
            "id": "e1_3b_broadcast",
            "narration": "Unsqueezing the gate coefficients on the last axis broadcasts each token's depth weight cleanly across all D feature channels.",
            "pause": 0.25,
        },
        {
            "id": "e1_3c_sum",
            "narration": "Summing along the depth axis collapses the weighted streams back into a single dynamically routed hidden tensor of shape B by T by D.",
            "pause": 0.35,
        },
        # Chapter 4: Conditional Routing Win and Implementation
        {
            "id": "e1_4a_code",
            "narration": "The entire MUDD mixing block takes four lines of standard PyTorch with tiny parameter count and almost zero extra FLOPs.",
            "pause": 0.25,
        },
        {
            "id": "e1_4b_ablation",
            "narration": "On a conditional routing task where token parity selects between two earlier states, static scalars stall while MUDD cuts error by over three times.",
            "pause": 0.25,
        },
        {
            "id": "e1_4c_impact",
            "narration": "Dynamic per token layer mixing trimmed nearly ten percent off total wallclock time and anchored Era five of the NanoGPT speedrun.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: From Static Skips to Per-Token Routing
        # -------------------------------------------------------------------
        with self.chapter(
            "From Static Skips to Per-Token Routing",
            "MUDD replaces rigid layer-wide scalar skips with token-specific cross-layer mixing gates.",
            slug="ch1_mudd_motivation",
        ):
            with self.microbeat("e1_1a_static"):
                hdr = MathTex(r"\text{MUDD Dynamic Cross-Layer Skips}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))
                self.set_shape_badge(r"s_k \in \mathbb{R}^{B \times T \times D}", color=C_GREY, run_time=self.cue_time(0.16, lo=0.14, hi=0.22))

                static_box = _code_box(
                    r"\text{Static: } y = \lambda_0 s_0 + \lambda_1 s_1 + \lambda_2 s_2",
                    color=C_RED,
                    font_size=23,
                ).move_to([-2.75, 1.60, 0.0])
                arr_trans = Arrow([-0.15, 1.60, 0.0], [0.75, 1.60, 0.0], buff=0.04, color=C_TEAL, stroke_width=2.5)
                dyn_box = _code_box(
                    r"\text{MUDD: } y_t = \sum_{k=0}^{K-1} \mu_k(x_t)\, s_{k,t}",
                    color=C_TEAL,
                    font_size=23,
                ).next_to(arr_trans, RIGHT, buff=0.16)

                self.play(
                    FadeIn(static_box, shift=UP * 0.10),
                    GrowArrow(arr_trans),
                    FadeIn(dyn_box, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.72, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("e1_1b_tokens"):
                tok_a = make_token_chip("Paris", r"t_1", color=C_GOLD, width=1.15, height=0.48).move_to([-4.65, -0.05, 0.0])
                tok_b = make_token_chip("of", r"t_2", color=C_BLUE, width=1.15, height=0.48).move_to([-4.65, -1.65, 0.0])

                rigid_a = make_numeric_vector([0.20, 0.30, 0.50], color=C_RED, cell_w=0.72, cell_h=0.36, horizontal=True, fmt=".2f")
                rigid_b = make_numeric_vector([0.20, 0.30, 0.50], color=C_RED, cell_w=0.72, cell_h=0.36, horizontal=True, fmt=".2f")
                rigid_a.move_to([-1.65, -0.05, 0.0])
                rigid_b.move_to([-1.65, -1.65, 0.0])
                rigid_lbl = MathTex(r"\text{Same static } \lambda \text{ for all tokens}", font_size=20, color=C_RED).move_to([-1.65, 0.62, 0.0])

                arr_a = Arrow(tok_a.box.get_right(), rigid_a.get_left(), buff=0.12, color=C_RED, stroke_width=2.0)
                arr_b = Arrow(tok_b.box.get_right(), rigid_b.get_left(), buff=0.12, color=C_RED, stroke_width=2.0)

                self.play(
                    FadeIn(tok_a, tok_b, shift=RIGHT * 0.10),
                    FadeIn(rigid_lbl),
                    GrowArrow(arr_a),
                    GrowArrow(arr_b),
                    FadeIn(rigid_a, rigid_b, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("e1_1c_idea"):
                dyn_a = make_numeric_vector([0.68, 0.12, 0.20], color=C_GOLD, cell_w=0.72, cell_h=0.36, horizontal=True, fmt=".2f")
                dyn_b = make_numeric_vector([0.08, 0.64, 0.28], color=C_TEAL, cell_w=0.72, cell_h=0.36, horizontal=True, fmt=".2f")
                dyn_a.move_to([3.20, -0.05, 0.0])
                dyn_b.move_to([3.20, -1.65, 0.0])
                dyn_lbl = MathTex(r"\text{Token-specific } \mu(x_t) \text{ per layer}", font_size=20, color=C_TEAL).move_to([3.20, 0.62, 0.0])

                arr_ma = Arrow(rigid_a.get_right(), dyn_a.get_left(), buff=0.18, color=C_GOLD, stroke_width=2.2)
                arr_mb = Arrow(rigid_b.get_right(), dyn_b.get_left(), buff=0.18, color=C_TEAL, stroke_width=2.2)

                note_a = MathTex(r"\text{factual } \to \text{ deep recall}", font_size=18, color=C_GOLD).next_to(dyn_a, DOWN, buff=0.14)
                note_b = MathTex(r"\text{syntax } \to \text{ mid context}", font_size=18, color=C_TEAL).next_to(dyn_b, DOWN, buff=0.14)

                self.play(
                    FadeIn(dyn_lbl),
                    GrowArrow(arr_ma),
                    GrowArrow(arr_mb),
                    FadeIn(dyn_a, dyn_b, note_a, note_b, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.76, lo=0.38, hi=1.70),
                    rate_func=smooth,
                )

            ch1_all = VGroup(
                static_box, arr_trans, dyn_box, tok_a, tok_b,
                rigid_a, rigid_b, rigid_lbl, arr_a, arr_b,
                dyn_a, dyn_b, dyn_lbl, arr_ma, arr_mb, note_a, note_b,
            )

        # -------------------------------------------------------------------
        # CHAPTER 2: The Tiny Two-Layer GELU Gate
        # -------------------------------------------------------------------
        with self.chapter(
            "The Tiny Two-Layer GELU Gate",
            "A narrow 2-layer GELU MLP starts as an identity skip via zero-init w2 and opens smoothly.",
            slug="ch2_gelu_gate",
        ):
            with self.microbeat("e1_2a_mlp"):
                hdr2 = MathTex(r"\text{Gate MLP: } \mu = (W_2\,\text{GELU}(W_1 x) + b_2)\cdot \text{scale}", font_size=30, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                b_x = make_gate_box(r"x", r"(B,T,D)", color=C_BLUE, width=1.45, height=0.84)
                b_w1 = make_gate_box(r"W_1", r"m \times D", color=C_PURPLE, width=1.55, height=0.84)
                b_gelu = make_gate_box(r"\text{GELU}", r"h", color=C_GOLD, width=1.55, height=0.84)
                b_w2 = make_gate_box(r"W_2 + b_2", r"K \times m", color=C_TEAL, width=1.85, height=0.84)
                b_sc = make_gate_box(r"\times s", r"\mu\,(B,T,K)", color=C_GREEN, width=1.65, height=0.84)

                pipe = VGroup(b_x, b_w1, b_gelu, b_w2, b_sc).arrange(RIGHT, buff=0.58).move_to([0.0, 1.55, 0.0])
                p_arrows = VGroup(*[
                    Arrow(pipe[i].get_right(), pipe[i + 1].get_left(), buff=0.06, color=C_SILVER, stroke_width=2.1)
                    for i in range(4)
                ])

                self.play(
                    FadeOut(ch1_all),
                    LaggedStart(*[FadeIn(b, shift=UP * 0.10) for b in pipe], lag_ratio=0.12),
                    LaggedStart(*[GrowArrow(a) for a in p_arrows], lag_ratio=0.12),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e1_2b_zeroinit"):
                init_eq = _code_box(
                    r"W_2 = \mathbf{0},\;\; b_2 = [0,\, 0,\, 10],\;\; \text{scale} = 0.1",
                    color=C_GOLD,
                    font_size=22,
                ).move_to([-2.45, -0.35, 0.0])
                init_arr = Arrow(init_eq.get_right(), [1.60, -0.35, 0.0], buff=0.16, color=C_YELLOW, stroke_width=2.4)
                vec_init = make_numeric_vector(
                    [0.00, 0.00, 1.00],
                    color=C_YELLOW,
                    cell_w=0.82,
                    cell_h=0.40,
                    horizontal=True,
                    fmt=".2f",
                    label_tex=r"\mu_{\text{init}} \Rightarrow y = s_2",
                    label_dir=DOWN,
                ).move_to([3.45, -0.50, 0.0])

                pill_id = _yellow_pill(r"\text{Step 0: exact identity pass on } s_2", font_size=19).move_to([0.0, -2.25, 0.0])

                self.play(
                    FadeIn(init_eq, shift=RIGHT * 0.10),
                    GrowArrow(init_arr),
                    FadeIn(vec_init, shift=LEFT * 0.10),
                    FadeIn(pill_id, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e1_2c_live"):
                live_eq = _code_box(
                    r"W_2 \neq \mathbf{0}:\;\; \mu(x_t) \text{ adapts per token}",
                    color=C_TEAL,
                    font_size=22,
                ).move_to([-2.45, -0.35, 0.0])

                vec_t1 = make_numeric_vector(
                    [0.42, 0.18, 0.40],
                    color=C_TEAL,
                    cell_w=0.82,
                    cell_h=0.38,
                    horizontal=True,
                    fmt=".2f",
                    label_tex=r"\mu(x_{t_1})",
                    label_dir=RIGHT,
                ).move_to([3.20, -0.10, 0.0])
                vec_t2 = make_numeric_vector(
                    [0.09, 0.61, 0.30],
                    color=C_BLUE,
                    cell_w=0.82,
                    cell_h=0.38,
                    horizontal=True,
                    fmt=".2f",
                    label_tex=r"\mu(x_{t_2})",
                    label_dir=RIGHT,
                ).move_to([3.20, -1.05, 0.0])

                pill_live = _yellow_pill(r"\text{Gradients unlock dynamic cross-layer routing}", font_size=19).move_to([0.0, -2.25, 0.0])

                self.play(
                    FadeOut(init_eq, vec_init, pill_id),
                    FadeIn(live_eq, vec_t1, vec_t2, pill_live, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            ch2_all = VGroup(pipe, p_arrows, init_arr, live_eq, vec_t1, vec_t2, pill_live)

        # -------------------------------------------------------------------
        # CHAPTER 3: Stacking and Mixing Across Depth
        # -------------------------------------------------------------------
        with self.chapter(
            "Stacking and Mixing Across Depth",
            "Stack K cached states on dim=-2, broadcast unsqueezed weights, and sum across depth.",
            slug="ch3_stack_mix",
        ):
            with self.microbeat("e1_3a_stack"):
                hdr3 = MathTex(r"\text{Tensorized Depth Mixing: } (B,T,K,1) \odot (B,T,K,D)", font_size=30, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))
                self.set_shape_badge(r"\texttt{stacked}: (B, T, K, D)", color=C_GOLD, run_time=self.cue_time(0.16, lo=0.14, hi=0.22))

                slab_cols = [C_BLUE, C_PURPLE, C_TEAL]
                slabs = VGroup()
                for k, col in enumerate(slab_cols):
                    rect = Rectangle(
                        width=2.65,
                        height=0.56,
                        fill_color=lerp_hex("#000000", col, 0.24),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.7,
                    )
                    lbl = MathTex(rf"s_{k} \in \mathbb{{R}}^{{B \times T \times D}}", font_size=21, color=C_WHITE).move_to(rect)
                    slabs.add(VGroup(rect, lbl))
                slabs.arrange(DOWN, buff=0.26).move_to([-3.35, 0.15, 0.0])

                stack_lbl = MathTex(r"\texttt{torch.stack(states, dim=-2)}", font_size=20, color=C_GOLD).next_to(slabs, UP, buff=0.22)

                self.play(
                    FadeOut(ch2_all),
                    LaggedStart(*[FadeIn(s, shift=RIGHT * 0.12) for s in slabs], lag_ratio=0.16),
                    FadeIn(stack_lbl),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e1_3b_broadcast"):
                w_vals = [0.42, 0.18, 0.40]
                w_boxes = VGroup()
                mul_syms = VGroup()
                for k, (val, col) in enumerate(zip(w_vals, slab_cols)):
                    wb = Rectangle(
                        width=1.25,
                        height=0.56,
                        fill_color=lerp_hex("#000000", C_YELLOW, 0.18),
                        fill_opacity=1.0,
                        stroke_color=C_YELLOW,
                        stroke_width=1.6,
                    )
                    wt = MathTex(rf"\mu_{k}={val:.2f}", font_size=20, color=C_YELLOW).move_to(wb)
                    wg = VGroup(wb, wt).move_to([0.25, slabs[k].get_center()[1], 0.0])
                    ms = MathTex(r"\odot", font_size=26, color=C_SILVER).move_to(
                        [(slabs[k].get_right()[0] + wg.get_left()[0]) / 2.0, slabs[k].get_center()[1], 0.0]
                    )
                    w_boxes.add(wg)
                    mul_syms.add(ms)

                bcast_lbl = MathTex(r"\texttt{coefs.unsqueeze(-1)}", font_size=20, color=C_YELLOW).next_to(w_boxes, UP, buff=0.22)

                self.play(
                    FadeIn(bcast_lbl),
                    LaggedStart(*[FadeIn(m) for m in mul_syms], lag_ratio=0.14),
                    LaggedStart(*[FadeIn(w, shift=LEFT * 0.10) for w in w_boxes], lag_ratio=0.14),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e1_3c_sum"):
                sum_box = make_gate_box(r"\sum_{k=0}^{K-1}", r"\texttt{dim=-2}", color=C_GREEN, width=1.60, height=1.05).move_to([2.95, 0.15, 0.0])
                sum_arrows = VGroup(*[
                    Arrow(w_boxes[k].get_right(), sum_box.get_left() + UP * (0.30 - 0.30 * k), buff=0.08, color=slab_cols[k], stroke_width=2.1)
                    for k in range(3)
                ])
                out_arr = Arrow(sum_box.get_right(), [4.35, 0.15, 0.0], buff=0.06, color=C_GREEN, stroke_width=2.4)
                out_box = make_gate_box(r"y", r"(B,T,D)", color=C_GREEN, width=1.45, height=0.88).next_to(out_arr, RIGHT, buff=0.10)

                eq_bot = _code_box(
                    r"y = (\texttt{coefs.unsqueeze(-1)} \times \texttt{stacked}).\texttt{sum(dim=-2)}",
                    color=C_GREEN,
                    font_size=21,
                ).move_to([0.0, -2.05, 0.0])

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in sum_arrows], lag_ratio=0.12),
                    FadeIn(sum_box, shift=LEFT * 0.08),
                    GrowArrow(out_arr),
                    FadeIn(out_box, shift=LEFT * 0.10),
                    FadeIn(eq_bot, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.38, hi=1.70),
                    rate_func=smooth,
                )

            ch3_all = VGroup(
                slabs, stack_lbl, w_boxes, mul_syms, bcast_lbl,
                sum_box, sum_arrows, out_arr, out_box, eq_bot,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Conditional Routing Win and Implementation
        # -------------------------------------------------------------------
        with self.chapter(
            "Conditional Routing Win and Implementation",
            "Four lines of PyTorch beat static skips by >3x MSE and cut wallclock by nearly 10%.",
            slug="ch4_code_ablation",
        ):
            with self.microbeat("e1_4a_code"):
                hdr4 = MathTex(r"\texttt{mudd\_dynamic\_mix(x, states, w1, w2, b2, scale)}", font_size=28, color=C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))
                self.set_shape_badge(r"\text{Records \#81 \& \#85}", color=C_TEAL, run_time=self.cue_time(0.16, lo=0.14, hi=0.22))

                card = _code_card(
                    [
                        (r"\texttt{h = F.gelu(F.linear(x, w1))}", C_BLUE),
                        (r"\texttt{coefs = (F.linear(h, w2) + b2) * scale}", C_GOLD),
                        (r"\texttt{stacked = torch.stack(states, dim=-2)}", C_TEAL),
                        (r"\texttt{return (coefs.unsqueeze(-1) * stacked).sum(dim=-2)}", C_GREEN),
                    ],
                    border_color=C_TEAL,
                    font_size=21,
                ).move_to([0.0, 1.55, 0.0])

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(card.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.10) for ln in card.lines], lag_ratio=0.15),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e1_4b_ablation"):
                abl = _speed_bar(
                    r"\text{Conditional Layer Routing MSE (45 steps)}",
                    r"0.490 \text{ (Static scalar skip)}",
                    r"0.042 \text{ (MUDD dynamic gate)}",
                    0.490,
                    0.042,
                    old_color=C_RED,
                    new_color=C_GREEN,
                    max_w=4.4,
                ).move_to([-1.15, -0.35, 0.0])
                pill_win = _yellow_pill(r"> 10\times \text{ lower routing MSE!}", font_size=19).move_to([4.15, -0.52, 0.0])

                self.play(
                    FadeIn(abl, shift=UP * 0.10),
                    FadeIn(pill_win, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e1_4c_impact"):
                speed = _speed_bar(
                    r"\text{Records \#81 \& \#85 Wallclock (8}\times\text{H100)}",
                    r"1.406\text{m (Static skips)}",
                    r"1.271\text{m (MUDD, }-9.6\%\text{)}",
                    1.406,
                    1.271,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=4.8,
                ).move_to([-0.55, -2.25, 0.0])

                self.play(
                    FadeIn(speed, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.36, hi=1.55),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:e2 - Learnable XSA (Exclusive Self-Attention) & Algebraic Rewrite
# ===========================================================================
class Step11E2(BeatScene):
    step_id = "13:e2"
    step_title = "Learnable XSA (Exclusive Self-Attention) and Algebraic Rewrite"

    NARRATION = [
        # Chapter 1: The Self-Copying Redundancy Trap
        {
            "id": "e2_1a_problem",
            "narration": "Standard causal attention often puts heavy weight on the current token, copying its own value vector v straight back into the residual stream.",
            "pause": 0.25,
        },
        {
            "id": "e2_1b_decompose",
            "narration": "Geometrically, any attention output vector y decomposes cleanly into a component parallel to v and a component strictly orthogonal to v.",
            "pause": 0.25,
        },
        {
            "id": "e2_1c_goal",
            "narration": "Exclusive Self Attention strips away that redundant self projection so every attention head spends its budget on fresh context from earlier tokens.",
            "pause": 0.35,
        },
        # Chapter 2: Learnable Projection Gate via Tanh Alpha
        {
            "id": "e2_2a_formula",
            "narration": "Record eighty two added a learnable scalar alpha per head and subtracted tanh of alpha times the parallel projection of y onto unit vector v hat.",
            "pause": 0.25,
        },
        {
            "id": "e2_2b_sweep",
            "narration": "As tanh of alpha sweeps from zero up to one, the output arrow glides smoothly from raw y all the way down to the orthogonal vector.",
            "pause": 0.25,
        },
        {
            "id": "e2_2c_corners",
            "narration": "At alpha equal to zero the layer acts as an exact identity map, while at full strength the output becomes strictly perpendicular to v.",
            "pause": 0.35,
        },
        # Chapter 3: Algebraic Rewrite Without Square Root
        {
            "id": "e2_3a_unit",
            "narration": "Computing unit vector v hat directly requires taking a square root and dividing for every token and head on every forward pass.",
            "pause": 0.25,
        },
        {
            "id": "e2_3b_cancel",
            "narration": "Record eighty six spotted that multiplying v hat by itself puts the squared L2 norm in the denominator, canceling the square root completely.",
            "pause": 0.25,
        },
        {
            "id": "e2_3c_exact",
            "narration": "Dividing the dot product of y and v by the sum of squares of v gives the exact same math to machine precision with zero square root.",
            "pause": 0.35,
        },
        # Chapter 4: Side-by-Side PyTorch and Speedrun Gain
        {
            "id": "e2_4a_code",
            "narration": "Both versions fit in three clean lines of PyTorch, with the algebraic rewrite replacing vector norm by v dot square dot sum.",
            "pause": 0.25,
        },
        {
            "id": "e2_4b_verify",
            "narration": "Unit checks verify machine precision agreement, exact identity at zero, and near zero dot product with v at saturation.",
            "pause": 0.25,
        },
        {
            "id": "e2_4c_impact",
            "narration": "Stacking Learnable XSA with its square root free rewrite across Records eighty two and eighty six pushed the run down to 1.266 minutes.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The Self-Copying Redundancy Trap
        # -------------------------------------------------------------------
        with self.chapter(
            "The Self-Copying Redundancy Trap",
            "Attention output y splits into a redundant component along self-value v and a novel orthogonal piece.",
            slug="ch1_xsa_redundancy",
        ):
            with self.microbeat("e2_1a_problem"):
                hdr = MathTex(r"\text{Exclusive Self-Attention (XSA)}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))
                self.set_shape_badge(r"y, v \in \mathbb{R}^{B \times T \times H \times D}", color=C_GREY, run_time=self.cue_time(0.16, lo=0.14, hi=0.22))

                eq_attn = _code_box(
                    r"y_t = \underbrace{\sum_{j < t} a_{t,j} v_j}_{\text{new context}} \;+\; \underbrace{a_{t,t}\, v_t}_{\text{self-copy!}}",
                    color=C_GOLD,
                    font_size=24,
                ).move_to([0.0, 1.85, 0.0])

                self.play(
                    FadeIn(eq_attn, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("e2_1b_decompose"):
                orig = np.array([-3.65, -2.05, 0.0])
                v_end = orig + np.array([4.15, 0.0, 0.0])
                y_end = orig + np.array([2.55, 2.35, 0.0])
                proj_end = orig + np.array([2.55, 0.0, 0.0])

                arr_v = Arrow(orig, v_end, buff=0.0, color=C_GOLD, stroke_width=3.2, max_tip_length_to_length_ratio=0.12)
                lbl_v = MathTex(r"v", font_size=25, color=C_GOLD).next_to(v_end, RIGHT, buff=0.12)
                arr_y = Arrow(orig, y_end, buff=0.0, color=C_BLUE, stroke_width=3.6, max_tip_length_to_length_ratio=0.12)
                lbl_y = MathTex(r"y", font_size=25, color=C_BLUE).next_to(y_end, UP + RIGHT, buff=0.10)

                drop_line = DashedLine(y_end, proj_end, color=C_SILVER, stroke_width=1.8)
                arr_par = Arrow(orig, proj_end, buff=0.0, color=C_RED, stroke_width=3.4, max_tip_length_to_length_ratio=0.14)
                lbl_par = MathTex(r"y_{\parallel} = \langle y, \hat{v}\rangle \hat{v}", font_size=21, color=C_RED).next_to(arr_par, DOWN, buff=0.16)

                arr_perp = Arrow(orig, orig + np.array([0.0, 2.35, 0.0]), buff=0.0, color=C_TEAL, stroke_width=3.4, max_tip_length_to_length_ratio=0.14)
                lbl_perp = MathTex(r"y_{\perp}", font_size=24, color=C_TEAL).next_to(arr_perp, LEFT, buff=0.14)

                sq_rt = VGroup(
                    Line(orig + np.array([0.24, 0.0, 0.0]), orig + np.array([0.24, 0.24, 0.0]), color=C_SILVER, stroke_width=1.6),
                    Line(orig + np.array([0.24, 0.24, 0.0]), orig + np.array([0.0, 0.24, 0.0]), color=C_SILVER, stroke_width=1.6),
                )

                self.play(
                    GrowArrow(arr_v),
                    FadeIn(lbl_v),
                    GrowArrow(arr_y),
                    FadeIn(lbl_y),
                    Create(drop_line),
                    GrowArrow(arr_par),
                    FadeIn(lbl_par),
                    GrowArrow(arr_perp),
                    FadeIn(lbl_perp, sq_rt),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("e2_1c_goal"):
                goal_box = _code_box(
                    r"y = \underbrace{y_{\parallel}}_{\text{redundant}} + \underbrace{y_{\perp}}_{\text{exclusive context}}",
                    color=C_TEAL,
                    font_size=23,
                ).move_to([3.35, -0.35, 0.0])
                pill_xsa = _yellow_pill(r"\text{Remove } y_{\parallel} \Rightarrow \text{ pure novel context}", font_size=19).move_to([3.35, -1.65, 0.0])

                self.play(
                    FadeIn(goal_box, shift=LEFT * 0.10),
                    FadeIn(pill_xsa, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            ch1_all = VGroup(
                eq_attn, arr_v, lbl_v, arr_y, lbl_y, drop_line,
                arr_par, lbl_par, arr_perp, lbl_perp, sq_rt, goal_box, pill_xsa,
            )

        # -------------------------------------------------------------------
        # CHAPTER 2: Learnable Projection Gate via Tanh Alpha
        # -------------------------------------------------------------------
        with self.chapter(
            "Learnable Projection Gate via Tanh Alpha",
            "Sweeping tanh(alpha) from 0 to 1 interpolates smoothly from identity to strict orthogonality.",
            slug="ch2_learnable_gate",
        ):
            with self.microbeat("e2_2a_formula"):
                hdr2 = MathTex(r"y_{\text{xsa}} = y - \tanh(\alpha)\,\langle y, \hat{v}\rangle\,\hat{v}", font_size=33, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                o2 = np.array([-4.45, -1.75, 0.0])
                v2_end = o2 + np.array([4.25, 0.0, 0.0])
                y2_end = o2 + np.array([2.65, 2.55, 0.0])
                perp2_end = o2 + np.array([0.0, 2.55, 0.0])

                v2_arr = Arrow(o2, v2_end, buff=0.0, color=C_GOLD, stroke_width=3.2, max_tip_length_to_length_ratio=0.12)
                v2_lbl = MathTex(r"v", font_size=24, color=C_GOLD).next_to(v2_end, RIGHT, buff=0.10)
                y2_ghost = Arrow(o2, y2_end, buff=0.0, color=C_BLUE_D, stroke_width=2.4, stroke_opacity=0.65)
                y2_lbl = MathTex(r"y", font_size=24, color=C_BLUE).next_to(y2_end, UP + RIGHT, buff=0.08)

                g_track = ValueTracker(0.0)
                y_live = always_redraw(
                    lambda: Arrow(
                        o2,
                        o2 + np.array([2.65 * (1.0 - g_track.get_value()), 2.55, 0.0]),
                        buff=0.0,
                        color=C_TEAL,
                        stroke_width=3.8,
                        max_tip_length_to_length_ratio=0.13,
                    )
                )
                sub_live = always_redraw(
                    lambda: Line(
                        y2_end,
                        o2 + np.array([2.65 * (1.0 - g_track.get_value()), 2.55, 0.0]),
                        color=C_RED,
                        stroke_width=3.2,
                    )
                )

                g_card = _code_box(
                    r"\alpha \in \mathbb{R}^{1 \times 1 \times H \times 1} \text{ (per-head gate)}",
                    color=C_BLUE,
                    font_size=22,
                ).move_to([2.95, 1.55, 0.0])

                self.play(
                    FadeOut(ch1_all),
                    GrowArrow(v2_arr),
                    FadeIn(v2_lbl, y2_ghost, y2_lbl, y_live, sub_live),
                    FadeIn(g_card, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e2_2b_sweep"):
                sweep_lbl = MathTex(r"-\tanh(\alpha)\,y_{\parallel}", font_size=21, color=C_RED).move_to(o2 + np.array([1.35, 2.92, 0.0]))
                bar_bg = Rectangle(width=3.8, height=0.28, fill_color=C_DIM, fill_opacity=0.6, stroke_color=C_GREY, stroke_width=1.2).move_to([2.95, 0.35, 0.0])
                bar_fill = always_redraw(
                    lambda: Rectangle(
                        width=max(0.04, 3.8 * g_track.get_value()),
                        height=0.28,
                        fill_color=C_TEAL,
                        fill_opacity=1.0,
                        stroke_width=0,
                    ).align_to(bar_bg, LEFT).move_to([bar_bg.get_left()[0] + max(0.04, 3.8 * g_track.get_value()) / 2.0, bar_bg.get_center()[1], 0.0])
                )
                bar_t = MathTex(r"\tanh(\alpha): \; 0.00 \;\to\; 1.00", font_size=21, color=C_TEAL).next_to(bar_bg, UP, buff=0.14)

                self.add(bar_fill)
                self.play(
                    FadeIn(sweep_lbl, bar_bg, bar_t),
                    g_track.animate.set_value(1.0),
                    run_time=self.cue_time(0.80, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("e2_2c_corners"):
                rt_mark = VGroup(
                    Line(o2 + np.array([0.26, 0.0, 0.0]), o2 + np.array([0.26, 0.26, 0.0]), color=C_YELLOW, stroke_width=2.2),
                    Line(o2 + np.array([0.26, 0.26, 0.0]), o2 + np.array([0.0, 0.26, 0.0]), color=C_YELLOW, stroke_width=2.2),
                )
                orth_lbl = MathTex(r"y_{\text{xsa}} \perp v", font_size=23, color=C_YELLOW).next_to(perp2_end, LEFT, buff=0.12)

                c_zero = _code_box(r"\alpha = 0 \;\Rightarrow\; y_{\text{xsa}} = y \text{ (identity)}", color=C_BLUE, font_size=20).move_to([2.95, -0.80, 0.0])
                c_one = _code_box(r"\tanh(\alpha) = 1 \;\Rightarrow\; \langle y_{\text{xsa}}, v\rangle = 0", color=C_GREEN, font_size=20).move_to([2.95, -1.85, 0.0])

                self.play(
                    Create(rt_mark),
                    FadeIn(orth_lbl, c_zero, c_one, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            ch2_all = VGroup(
                v2_arr, v2_lbl, y2_ghost, y2_lbl, y_live, sub_live,
                g_card, sweep_lbl, bar_bg, bar_fill, bar_t, rt_mark, orth_lbl, c_zero, c_one,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: Algebraic Rewrite Without Square Root
        # -------------------------------------------------------------------
        with self.chapter(
            "Algebraic Rewrite Without Square Root",
            "Factoring out 1/||v|| twice turns unit-vector projection into dot / ||v||^2 with zero sqrt.",
            slug="ch3_algebraic_rewrite",
        ):
            with self.microbeat("e2_3a_unit"):
                hdr3 = MathTex(r"\text{Record \#86 Algebraic Rewrite: Zero Square Root}", font_size=32, color=C_YELLOW)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                unit_box = _code_box(
                    r"\hat{v} = \frac{v}{\|v\|_2} = \frac{v}{\sqrt{\sum_d v_d^2}}",
                    color=C_RED,
                    font_size=24,
                ).move_to([-3.35, 1.35, 0.0])
                cost_tag = _code_box(
                    r"\text{Bottleneck: } \texttt{rsqrt} \text{ per } (B, T, H)",
                    color=C_RED,
                    font_size=20,
                ).next_to(unit_box, DOWN, buff=0.22)

                self.play(
                    FadeOut(ch2_all),
                    FadeIn(unit_box, shift=UP * 0.10),
                    FadeIn(cost_tag, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("e2_3b_cancel"):
                step1 = MathTex(r"\langle y,\, \hat{v}\rangle\,\hat{v}", font_size=28, color=C_WHITE)
                step2 = MathTex(r"= \left\langle y,\, \frac{v}{\|v\|_2} \right\rangle \frac{v}{\|v\|_2}", font_size=28, color=C_GOLD)
                step3 = MathTex(r"= \frac{\langle y,\, v\rangle}{\|v\|_2^2}\, v", font_size=30, color=C_TEAL)
                deriv = VGroup(step1, step2, step3).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([2.45, 0.55, 0.0])

                arr_u = Arrow(unit_box.get_right(), step1.get_left(), buff=0.22, color=C_GOLD, stroke_width=2.3)

                self.play(
                    GrowArrow(arr_u),
                    LaggedStart(*[FadeIn(s, shift=LEFT * 0.10) for s in deriv], lag_ratio=0.22),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("e2_3c_exact"):
                final_eq = _code_box(
                    r"y_{\text{xsa}} = y - \tanh(\alpha)\,\frac{\sum_d y_d v_d}{\max(\sum_d v_d^2,\,\varepsilon)}\, v",
                    color=C_GREEN,
                    font_size=24,
                    pad_x=0.44,
                    pad_y=0.28,
                ).move_to([0.0, -1.55, 0.0])
                pill_eq = _yellow_pill(r"\text{Exact same math } (\texttt{atol} < 10^{-6}), \text{ zero } \sqrt{\cdot}\text{!}", font_size=19).move_to([0.0, -2.55, 0.0])

                self.play(
                    FadeIn(final_eq, shift=UP * 0.10),
                    FadeIn(pill_eq, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            ch3_all = VGroup(unit_box, cost_tag, deriv, arr_u, final_eq, pill_eq)

        # -------------------------------------------------------------------
        # CHAPTER 4: Side-by-Side PyTorch and Speedrun Gain
        # -------------------------------------------------------------------
        with self.chapter(
            "Side-by-Side PyTorch and Speedrun Gain",
            "Three-line rewrite passes all precision checks and pushes Records #82 and #86 to 1.266m.",
            slug="ch4_code_speedup",
        ):
            with self.microbeat("e2_4a_code"):
                hdr4 = MathTex(r"\text{Unit-Vector vs Algebraic Rewrite in PyTorch}", font_size=31, color=C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                c_left = _code_card(
                    [
                        (r"\text{\# Unit-vector XSA (Record \#82)}", C_SILVER),
                        (r"\texttt{v\_hat = v / v.norm(dim=-1, keepdim=True).clamp\_min(eps)}", C_RED),
                        (r"\texttt{proj = (y * v\_hat).sum(dim=-1, keepdim=True) * v\_hat}", C_GOLD),
                        (r"\texttt{return y - torch.tanh(alpha) * proj}", C_BLUE),
                    ],
                    border_color=C_RED,
                    font_size=16,
                    pad_x=0.34,
                    pad_y=0.28,
                ).move_to([-3.20, 1.45, 0.0])

                c_right = _code_card(
                    [
                        (r"\text{\# Algebraic rewrite (Record \#86, no sqrt)}", C_SILVER),
                        (r"\texttt{dot = (y * v).sum(dim=-1, keepdim=True)}", C_TEAL),
                        (r"\texttt{denom = v.square().sum(dim=-1, keepdim=True).clamp\_min(eps)}", C_GREEN),
                        (r"\texttt{return y - torch.tanh(alpha) * (dot / denom) * v}", C_YELLOW),
                    ],
                    border_color=C_TEAL,
                    font_size=16,
                    pad_x=0.34,
                    pad_y=0.28,
                ).move_to([3.05, 1.45, 0.0])

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(c_left, shift=RIGHT * 0.10),
                    FadeIn(c_right, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e2_4b_verify"):
                chk1 = _code_box(r"\text{PASS: } \|o_1 - o_2\|_\infty < 10^{-6}", color=C_GREEN, font_size=19)
                chk2 = _code_box(r"\text{PASS: } \alpha = 0 \Rightarrow o = y", color=C_BLUE, font_size=19)
                chk3 = _code_box(r"\text{PASS: } \tanh\alpha = 1 \Rightarrow \langle o, v\rangle = 0", color=C_TEAL, font_size=19)
                chks = VGroup(chk1, chk2, chk3).arrange(RIGHT, buff=0.24).move_to([0.0, -0.35, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=UP * 0.10) for c in chks], lag_ratio=0.16),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("e2_4c_impact"):
                speed = _speed_bar(
                    r"\text{Records \#82 \& \#86 Wallclock (8}\times\text{H100)}",
                    r"1.363\text{m (Pre-XSA)}",
                    r"1.266\text{m (XSA + Rewrite)}",
                    1.363,
                    1.266,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=4.8,
                ).move_to([-0.55, -2.15, 0.0])

                self.play(
                    FadeIn(speed, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.36, hi=1.55),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:e3 - Full-Stack FP8 MLP Forward/Backward Delayed-Scale Simulation
# ===========================================================================
class Step11E3(BeatScene):
    step_id = "13:e3"
    step_title = "Full-Stack FP8 MLP Forward and Backward Delayed-Scale Simulation"

    NARRATION = [
        # Chapter 1: Why Full-Stack FP8 Doubles Tensor Core Throughput
        {
            "id": "e3_1a_bf16",
            "narration": "Records eighty four, eighty nine, and ninety moved MLP and QKV forward and backward GEMMs into FP8 to unlock Hopper's two x Tensor Core peak.",
            "pause": 0.25,
        },
        {
            "id": "e3_1b_e4m3",
            "narration": "Each E4M3 byte packs one sign bit, four exponent bits, and three mantissa bits, reaching a representable maximum of four hundred forty eight.",
            "pause": 0.25,
        },
        {
            "id": "e3_1c_scale",
            "narration": "Delayed scaling divides four hundred forty eight by each tensor's tracked absolute maximum, rounding values to FP8 before rescaling back.",
            "pause": 0.35,
        },
        # Chapter 2: Quantized Forward Pass and Saved Context
        {
            "id": "e3_2a_quant",
            "narration": "Inside our custom autograd function, forward quantizes input activations x with scale sx and weight matrix w with scale sw.",
            "pause": 0.25,
        },
        {
            "id": "e3_2b_gemm",
            "narration": "The forward matrix multiply then computes x quantized times w quantized transposed directly at FP8 Tensor Core throughput.",
            "pause": 0.25,
        },
        {
            "id": "e3_2c_ctx",
            "narration": "Forward saves x quantized, w quantized, and the gradient scale sdy inside ctx so backward reuses the quantized tensors without extra casts.",
            "pause": 0.35,
        },
        # Chapter 3: Quantized Backward Pass (All Three GEMMs in FP8)
        {
            "id": "e3_3a_dy",
            "narration": "During backpropagation, backward quantizes incoming upstream gradient grad out using delayed scale sdy to produce dy quantized.",
            "pause": 0.25,
        },
        {
            "id": "e3_3b_twogemm",
            "narration": "Both backward GEMMs then run in FP8, computing grad x as dy quantized times w quantized and grad w as dy quantized transposed times x quantized.",
            "pause": 0.25,
        },
        {
            "id": "e3_3c_none",
            "narration": "Backward returns grad x, grad w, and three None entries matching the three non differentiable delayed scale arguments.",
            "pause": 0.35,
        },
        # Chapter 4: Quantization Accuracy and Speedrun Wallclock Drop
        {
            "id": "e3_4a_code",
            "narration": "All three quantized matrix multiplies live cleanly inside a twelve line PyTorch autograd Function subclass.",
            "pause": 0.25,
        },
        {
            "id": "e3_4b_error",
            "narration": "Compared against exact FP32 math, forward output, input gradient, and weight gradient all stay well under one percent relative L2 error.",
            "pause": 0.25,
        },
        {
            "id": "e3_4c_impact",
            "narration": "Running full stack FP8 across MLP and QKV layers slashed wallclock time from 1.328 minutes all the way down to 1.130 minutes.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Why Full-Stack FP8 Doubles Tensor Core Throughput
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Full-Stack FP8 Doubles Throughput",
            "E4M3 packs 1 sign, 4 exponent, and 3 mantissa bits (max 448) for 2x H100 Tensor Core speed.",
            slug="ch1_fp8_throughput",
        ):
            with self.microbeat("e3_1a_bf16"):
                hdr = MathTex(r"\text{Full-Stack FP8 E4M3 Delayed-Scale Linear}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))
                self.set_shape_badge(r"\text{H100 FP8: } 2\times \text{ BF16 TFLOPS}", color=C_GOLD, run_time=self.cue_time(0.16, lo=0.14, hi=0.22))

                tflops = _speed_bar(
                    r"\text{NVIDIA H100 Peak Tensor Core Throughput}",
                    r"989\text{ TFLOPS (BF16)}",
                    r"1979\text{ TFLOPS (FP8 E4M3)}",
                    1979.0,
                    1979.0,
                    old_color=C_BLUE,
                    new_color=C_TEAL,
                    max_w=5.0,
                )
                # Resize BF16 bar accurately to half width of FP8 bar
                tflops.r_old.stretch_to_fit_width(2.50, about_edge=LEFT)
                tflops[1][1].next_to(tflops.r_old, RIGHT, buff=0.20)
                tflops.move_to([-0.45, 1.55, 0.0])

                self.play(
                    FadeIn(tflops, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("e3_1b_e4m3"):
                bit_specs = [
                    ("S", C_GOLD),
                    ("E_3", C_BLUE), ("E_2", C_BLUE), ("E_1", C_BLUE), ("E_0", C_BLUE),
                    ("M_2", C_TEAL), ("M_1", C_TEAL), ("M_0", C_TEAL),
                ]
                bits = VGroup()
                for sym, col in bit_specs:
                    rect = Rectangle(
                        width=0.72,
                        height=0.56,
                        fill_color=lerp_hex("#000000", col, 0.28),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.6,
                    )
                    lbl = MathTex(sym, font_size=21, color=C_WHITE).move_to(rect)
                    bits.add(VGroup(rect, lbl))
                bits.arrange(RIGHT, buff=0.06).move_to([-1.40, -0.25, 0.0])

                b_lbl = MathTex(r"\text{FP8 E4M3 (8 bits)}", font_size=21, color=C_SILVER).next_to(bits, UP, buff=0.14)
                max_box = _yellow_pill(r"\texttt{fp8\_max} = 448.0", font_size=20).move_to([3.75, -0.25, 0.0])

                self.play(
                    FadeIn(b_lbl),
                    LaggedStart(*[FadeIn(b, shift=UP * 0.08) for b in bits], lag_ratio=0.08),
                    FadeIn(max_box, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e3_1c_scale"):
                q_eq = _code_box(
                    r"s = \frac{448}{\max(\text{amax},\, 10^{-12})}, \quad "
                    r"\hat{q}(t) = \frac{\text{clamp}(\text{round}(t \cdot s),\, -448,\, 448)}{s}",
                    color=C_TEAL,
                    font_size=22,
                    pad_x=0.40,
                    pad_y=0.26,
                ).move_to([0.0, -1.95, 0.0])

                self.play(
                    FadeIn(q_eq, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            ch1_all = VGroup(tflops, bits, b_lbl, max_box, q_eq)

        # -------------------------------------------------------------------
        # CHAPTER 2: Quantized Forward Pass and Saved Context
        # -------------------------------------------------------------------
        with self.chapter(
            "Quantized Forward Pass and Saved Context",
            "Forward quantizes x and w, runs FP8 GEMM #1, and caches (x_q, w_q, sdy) for backward.",
            slug="ch2_fp8_forward",
        ):
            with self.microbeat("e3_2a_quant"):
                hdr2 = MathTex(r"\text{Forward Pass: Quantize } x, w \text{ and Run GEMM \#1}", font_size=31, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                bx = make_gate_box(r"x", r"\text{FP32}", color=C_BLUE, width=1.25, height=0.78).move_to([-5.10, 1.35, 0.0])
                bw = make_gate_box(r"w", r"\text{FP32}", color=C_PURPLE, width=1.25, height=0.78).move_to([-5.10, -0.35, 0.0])
                qx = make_gate_box(r"q(x, s_x)", r"\to x_q", color=C_TEAL, width=1.95, height=0.78).move_to([-2.35, 1.35, 0.0])
                qw = make_gate_box(r"q(w, s_w)", r"\to w_q", color=C_GOLD, width=1.95, height=0.78).move_to([-2.35, -0.35, 0.0])

                ax = Arrow(bx.get_right(), qx.get_left(), buff=0.08, color=C_BLUE, stroke_width=2.2)
                aw = Arrow(bw.get_right(), qw.get_left(), buff=0.08, color=C_PURPLE, stroke_width=2.2)

                self.play(
                    FadeOut(ch1_all),
                    FadeIn(bx, bw, shift=RIGHT * 0.10),
                    GrowArrow(ax),
                    GrowArrow(aw),
                    FadeIn(qx, qw, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e3_2b_gemm"):
                gemm1 = make_gate_box(r"x_q \, @ \, w_q^{\top}", r"\text{FP8 GEMM \#1}", color=C_GREEN, width=2.45, height=1.10).move_to([1.35, 0.50, 0.0])
                ag1 = Arrow(qx.get_right(), gemm1.get_left() + UP * 0.22, buff=0.08, color=C_TEAL, stroke_width=2.2)
                ag2 = Arrow(qw.get_right(), gemm1.get_left() + DOWN * 0.22, buff=0.08, color=C_GOLD, stroke_width=2.2)

                ay = Arrow(gemm1.get_right(), [3.85, 0.50, 0.0], buff=0.08, color=C_GREEN, stroke_width=2.4)
                by = make_gate_box(r"y", r"\text{out}", color=C_GREEN, width=1.25, height=0.84).next_to(ay, RIGHT, buff=0.08)

                self.play(
                    GrowArrow(ag1),
                    GrowArrow(ag2),
                    FadeIn(gemm1, shift=UP * 0.08),
                    GrowArrow(ay),
                    FadeIn(by, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e3_2c_ctx"):
                ctx_box = _code_box(
                    r"\texttt{ctx.save\_for\_backward(x\_q, w\_q, sdy)}",
                    color=C_YELLOW,
                    font_size=22,
                    pad_x=0.44,
                    pad_y=0.28,
                ).move_to([0.0, -2.05, 0.0])
                ctx_a1 = DashedLine(qx.get_bottom(), ctx_box.get_top() + LEFT * 1.40, color=C_TEAL, stroke_width=1.8)
                ctx_a2 = DashedLine(qw.get_bottom(), ctx_box.get_top() + LEFT * 0.40, color=C_GOLD, stroke_width=1.8)

                self.play(
                    Create(ctx_a1),
                    Create(ctx_a2),
                    FadeIn(ctx_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            ch2_all = VGroup(bx, bw, qx, qw, ax, aw, gemm1, ag1, ag2, ay, by, ctx_box, ctx_a1, ctx_a2)

        # -------------------------------------------------------------------
        # CHAPTER 3: Quantized Backward Pass (All Three GEMMs in FP8)
        # -------------------------------------------------------------------
        with self.chapter(
            "Quantized Backward Pass (3 FP8 GEMMs)",
            "Backward quantizes grad_out with sdy and runs both grad_x and grad_w in FP8.",
            slug="ch3_fp8_backward",
        ):
            with self.microbeat("e3_3a_dy"):
                hdr3 = MathTex(r"\text{Backward Pass: Quantize } \nabla y \text{ and Run GEMMs \#2 \& \#3}", font_size=30, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                b_dy = make_gate_box(r"\texttt{grad\_out}", r"\text{FP32}", color=C_RED, width=1.85, height=0.82).move_to([-4.65, 0.90, 0.0])
                q_dy = make_gate_box(r"q(\nabla y,\, s_{dy})", r"\to dy_q", color=C_YELLOW, width=2.20, height=0.82).move_to([-1.55, 0.90, 0.0])
                a_dy = Arrow(b_dy.get_right(), q_dy.get_left(), buff=0.08, color=C_RED, stroke_width=2.3)

                saved = _code_box(r"\text{From \texttt{ctx}: } (x_q,\, w_q,\, s_{dy})", color=C_GREY, font_size=20).move_to([-3.10, -0.55, 0.0])

                self.play(
                    FadeOut(ch2_all),
                    FadeIn(b_dy, saved, shift=RIGHT * 0.10),
                    GrowArrow(a_dy),
                    FadeIn(q_dy, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e3_3b_twogemm"):
                g2 = make_gate_box(r"dy_q \, @ \, w_q", r"\texttt{grad\_x (GEMM \#2)}", color=C_BLUE, width=2.85, height=0.92).move_to([2.95, 1.50, 0.0])
                g3 = make_gate_box(r"dy_q^{\top} \, @ \, x_q", r"\texttt{grad\_w (GEMM \#3)}", color=C_GOLD, width=2.85, height=0.92).move_to([2.95, -0.15, 0.0])

                a_g2 = Arrow(q_dy.get_right(), g2.get_left(), buff=0.10, color=C_BLUE, stroke_width=2.3)
                a_g3 = Arrow(q_dy.get_right(), g3.get_left(), buff=0.10, color=C_GOLD, stroke_width=2.3)

                self.play(
                    GrowArrow(a_g2),
                    GrowArrow(a_g3),
                    FadeIn(g2, g3, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e3_3c_none"):
                ret_box = _code_box(
                    r"\texttt{return (grad\_x,\; grad\_w,\; None,\; None,\; None)}",
                    color=C_GREEN,
                    font_size=22,
                    pad_x=0.40,
                    pad_y=0.24,
                ).move_to([0.0, -1.75, 0.0])
                sig_lbl = MathTex(
                    r"\text{Matches forward inputs: } (x,\; w,\; s_x,\; s_w,\; s_{dy})",
                    font_size=19,
                    color=C_SILVER,
                ).next_to(ret_box, DOWN, buff=0.18)

                self.play(
                    FadeIn(ret_box, shift=UP * 0.10),
                    FadeIn(sig_lbl),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            ch3_all = VGroup(b_dy, q_dy, a_dy, saved, g2, g3, a_g2, a_g3, ret_box, sig_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 4: Quantization Accuracy and Speedrun Wallclock Drop
        # -------------------------------------------------------------------
        with self.chapter(
            "Quantization Accuracy and Speedrun Gain",
            "Forward and both backward gradients stay < 1% relative L2 error and drop run time to 1.13m.",
            slug="ch4_accuracy_impact",
        ):
            with self.microbeat("e3_4a_code"):
                hdr4 = MathTex(r"\texttt{FP8LinearSim(torch.autograd.Function)}", font_size=31, color=C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                card = _code_card(
                    [
                        (r"\texttt{x\_q, w\_q = \_q\_e4m3(x, sx), \_q\_e4m3(w, sw)}", C_TEAL),
                        (r"\texttt{ctx.save\_for\_backward(x\_q, w\_q, sdy); return x\_q @ w\_q.T}", C_GREEN),
                        (r"\texttt{dy\_q = \_q\_e4m3(grad\_out, sdy)}", C_YELLOW),
                        (r"\texttt{return dy\_q @ w\_q, dy\_q.T @ x\_q, None, None, None}", C_GOLD),
                    ],
                    border_color=C_TEAL,
                    font_size=19,
                ).move_to([0.0, 1.65, 0.0])

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(card.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.10) for ln in card.lines], lag_ratio=0.15),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e3_4b_error"):
                e_cards = VGroup(
                    _code_box(r"\text{Fwd } y: \; 0.14\% < 1\%", color=C_GREEN, font_size=20),
                    _code_box(r"\texttt{grad\_x}: \; 0.16\% < 1\%", color=C_BLUE, font_size=20),
                    _code_box(r"\texttt{grad\_w}: \; 0.15\% < 1\%", color=C_GOLD, font_size=20),
                ).arrange(RIGHT, buff=0.32).move_to([0.0, -0.25, 0.0])
                e_sub = MathTex(r"\text{Relative } L_2 \text{ error vs exact FP32 reference (all PASS)}", font_size=19, color=C_SILVER).next_to(e_cards, DOWN, buff=0.16)

                self.play(
                    LaggedStart(*[FadeIn(c, shift=UP * 0.10) for c in e_cards], lag_ratio=0.15),
                    FadeIn(e_sub),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e3_4c_impact"):
                speed = _speed_bar(
                    r"\text{Records \#84, \#89 \& \#90 Wallclock (8}\times\text{H100)}",
                    r"1.328\text{m (BF16 MLP)}",
                    r"1.130\text{m (Full-Stack FP8, }-14.9\%\text{)}",
                    1.328,
                    1.130,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=4.6,
                ).move_to([-0.55, -2.15, 0.0])

                self.play(
                    FadeIn(speed, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.36, hi=1.55),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:e4 - Prefix Token Prediction Auxiliary Loss
# ===========================================================================
class Step11E4(BeatScene):
    step_id = "13:e4"
    step_title = "Prefix Token Prediction Auxiliary Loss"

    NARRATION = [
        # Chapter 1: Free Hierarchical Supervision Hidden Inside BPE
        {
            "id": "e4_1a_insight",
            "narration": "Record eighty eight shaved nearly a full second off the run by extracting a free prefix target for every multi byte token in the BPE vocabulary.",
            "pause": 0.25,
        },
        {
            "id": "e4_1b_mapping",
            "narration": "Whenever the true next token is abcd, the model also receives gradient credit for assigning probability mass to its longest proper prefix abc.",
            "pause": 0.25,
        },
        {
            "id": "e4_1c_single",
            "narration": "Single byte tokens have no shorter prefix in the vocabulary, so the prefix table maps them to negative one to skip cleanly.",
            "pause": 0.35,
        },
        # Chapter 2: Building the Prefix Table in O(V log V)
        {
            "id": "e4_2a_sort",
            "narration": "Sorting vocabulary bytes lexicographically guarantees that every proper prefix appears immediately before all tokens that extend it.",
            "pause": 0.25,
        },
        {
            "id": "e4_2b_push",
            "narration": "Walking the sorted list with an ancestor stack records the stack top as each token's parent prefix before pushing the current token on top.",
            "pause": 0.25,
        },
        {
            "id": "e4_2c_pop",
            "narration": "Whenever a new byte string does not start with the stack top, the while loop pops stale prefixes until a true ancestor or empty stack remains.",
            "pause": 0.35,
        },
        # Chapter 3: Dual Cross-Entropy Loss With Zero Extra Parameters
        {
            "id": "e4_3a_lookup",
            "narration": "During training, one integer gather maps every target token ID straight through the precomputed prefix table into prefix targets.",
            "pause": 0.25,
        },
        {
            "id": "e4_3b_ignore",
            "narration": "Both cross entropy terms read the exact same output logits, with ignore index negative one masking out single byte targets automatically.",
            "pause": 0.25,
        },
        {
            "id": "e4_3c_combine",
            "narration": "Adding w prefix times auxiliary cross entropy enriches shared logit geometry with zero extra parameters and zero extra matrix multiplies.",
            "pause": 0.35,
        },
        # Chapter 4: Implementation and Record #88 Impact
        {
            "id": "e4_4a_code",
            "narration": "Both the O of V log V prefix table builder and the dual cross entropy loss fit cleanly in fourteen lines of PyTorch.",
            "pause": 0.25,
        },
        {
            "id": "e4_4b_check",
            "narration": "Setting w prefix to zero recovers standard cross entropy exactly, while positive weights add smooth hierarchical prefix supervision.",
            "pause": 0.25,
        },
        {
            "id": "e4_4c_impact",
            "narration": "This purely vocabulary derived training signal pushed Record eighty eight from 1.256 minutes down to 1.243 minutes.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Free Hierarchical Supervision Hidden Inside BPE
        # -------------------------------------------------------------------
        with self.chapter(
            "Free Hierarchical Supervision in BPE",
            "Every multi-byte token points to its longest proper prefix; 1-byte tokens map to -1.",
            slug="ch1_bpe_prefixes",
        ):
            with self.microbeat("e4_1a_insight"):
                hdr = MathTex(r"\text{Prefix Token Prediction Auxiliary Loss}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))
                self.set_shape_badge(r"\text{Record \#88: } O(V \log V)", color=C_GOLD, run_time=self.cue_time(0.16, lo=0.14, hi=0.22))

                c_abcd = make_token_chip("abcd", r"\text{id}=4", color=C_TEAL, width=1.18, height=0.52)
                c_abc = make_token_chip("abc", r"\text{id}=3", color=C_GOLD, width=1.12, height=0.52)
                c_ab = make_token_chip("ab", r"\text{id}=2", color=C_BLUE, width=1.05, height=0.52)
                c_a = make_token_chip("a", r"\text{id}=0", color=C_PURPLE, width=0.98, height=0.52)
                c_none = make_token_chip("-1", r"\text{ignore}", color=C_RED, width=1.05, height=0.52)

                chain = VGroup(c_abcd, c_abc, c_ab, c_a, c_none).arrange(RIGHT, buff=0.72).move_to([0.0, 1.45, 0.0])
                c_arrs = VGroup(*[
                    Arrow(chain[i].box.get_right(), chain[i + 1].box.get_left(), buff=0.08, color=C_SILVER, stroke_width=2.1)
                    for i in range(4)
                ])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=UP * 0.10) for c in chain], lag_ratio=0.14),
                    LaggedStart(*[GrowArrow(a) for a in c_arrs], lag_ratio=0.14),
                    run_time=self.cue_time(0.76, lo=0.38, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("e4_1b_mapping"):
                toks = ["a", "b", "ab", "abc", "abcd", "ba"]
                probs = [0.06, 0.05, 0.10, 0.27, 0.44, 0.08]
                b_cols = [C_GREY, C_GREY, C_BLUE, C_GOLD, C_TEAL, C_GREY]
                bars = VGroup()
                for tk, p, col in zip(toks, probs, b_cols):
                    bar = Rectangle(
                        width=0.68,
                        height=max(0.18, p * 3.1),
                        fill_color=lerp_hex("#000000", col, 0.48),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.6,
                    )
                    lbl = MathTex(rf"\texttt{{{tk}}}", font_size=19, color=C_WHITE)
                    bars.add(VGroup(bar, lbl))
                base_y = -1.65
                for i, bg in enumerate(bars):
                    bx = -4.25 + i * 1.05
                    bg[0].move_to([bx, base_y + bg[0].height / 2.0, 0.0])
                    bg[1].next_to(bg[0], DOWN, buff=0.12)

                t_main = MathTex(r"\text{Main target}", font_size=18, color=C_TEAL).next_to(bars[4][0], UP, buff=0.12)
                t_pref = MathTex(r"\text{Prefix target}", font_size=18, color=C_GOLD).next_to(bars[3][0], UP, buff=0.12)

                self.play(
                    LaggedStart(*[FadeIn(b, shift=UP * 0.10) for b in bars], lag_ratio=0.10),
                    FadeIn(t_main, t_pref),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e4_1c_single"):
                tbl_box = _code_box(
                    r"\texttt{prefix\_table} = [-1,\; -1,\; 0,\; 2,\; 3,\; 1]",
                    color=C_GOLD,
                    font_size=21,
                ).move_to([3.35, -0.55, 0.0])
                tbl_note = MathTex(
                    r"\text{1-byte } (\texttt{a}, \texttt{b}) \to -1 \text{ (ignored)}",
                    font_size=19,
                    color=C_RED,
                ).next_to(tbl_box, DOWN, buff=0.22)

                self.play(
                    FadeIn(tbl_box, shift=LEFT * 0.10),
                    FadeIn(tbl_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            ch1_all = VGroup(chain, c_arrs, bars, t_main, t_pref, tbl_box, tbl_note)

        # -------------------------------------------------------------------
        # CHAPTER 2: Building the Prefix Table in O(V log V)
        # -------------------------------------------------------------------
        with self.chapter(
            "Building the Prefix Table in O(V log V)",
            "Lexicographic byte sorting plus a single ancestor stack computes every longest proper prefix.",
            slug="ch2_ancestor_stack",
        ):
            with self.microbeat("e4_2a_sort"):
                hdr2 = MathTex(r"\text{Sorted Byte Ancestor Stack: } O(V \log V)", font_size=32, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                sorted_items = [
                    (r"(\texttt{b'a'},\; 0)", C_BLUE),
                    (r"(\texttt{b'ab'},\; 2)", C_BLUE),
                    (r"(\texttt{b'abc'},\; 3)", C_BLUE),
                    (r"(\texttt{b'abcd'},\; 4)", C_BLUE),
                    (r"(\texttt{b'b'},\; 1)", C_GOLD),
                    (r"(\texttt{b'ba'},\; 5)", C_GOLD),
                ]
                s_rows = VGroup()
                for tex, col in sorted_items:
                    r = Rectangle(
                        width=2.65,
                        height=0.46,
                        fill_color=lerp_hex("#000000", col, 0.18),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.4,
                    )
                    t = MathTex(tex, font_size=20, color=C_WHITE).move_to(r)
                    s_rows.add(VGroup(r, t))
                s_rows.arrange(DOWN, buff=0.12).move_to([-4.25, -0.05, 0.0])
                s_hdr = MathTex(r"\texttt{sorted(byte\_to\_id)}", font_size=20, color=C_SILVER).next_to(s_rows, UP, buff=0.18)

                self.play(
                    FadeOut(ch1_all),
                    FadeIn(s_hdr),
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.10) for r in s_rows], lag_ratio=0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e4_2b_push"):
                st_frames = VGroup()
                for txt, col in [(r"\texttt{abcd}\,(4)", C_TEAL), (r"\texttt{abc}\,(3)", C_TEAL), (r"\texttt{ab}\,(2)", C_BLUE), (r"\texttt{a}\,(0)", C_BLUE)]:
                    r = Rectangle(
                        width=2.05,
                        height=0.46,
                        fill_color=lerp_hex("#000000", col, 0.24),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.5,
                    )
                    t = MathTex(txt, font_size=19, color=C_WHITE).move_to(r)
                    st_frames.add(VGroup(r, t))
                st_frames.arrange(DOWN, buff=0.10).move_to([-0.25, 0.15, 0.0])
                st_hdr = MathTex(r"\text{Ancestor stack (a-branch)}", font_size=20, color=C_TEAL).next_to(st_frames, UP, buff=0.18)

                fills_a = _code_card(
                    [
                        (r"\texttt{table[0] = -1} \;\;(\text{stack empty})", C_SILVER),
                        (r"\texttt{table[2] = 0} \;\;\;(\texttt{ab} \leftarrow \texttt{a})", C_BLUE),
                        (r"\texttt{table[3] = 2} \;\;\;(\texttt{abc} \leftarrow \texttt{ab})", C_TEAL),
                        (r"\texttt{table[4] = 3} \;\;\;(\texttt{abcd} \leftarrow \texttt{abc})", C_GREEN),
                    ],
                    border_color=C_TEAL,
                    font_size=19,
                ).move_to([3.65, 0.70, 0.0])

                self.play(
                    FadeIn(st_hdr),
                    LaggedStart(*[FadeIn(f, shift=DOWN * 0.08) for f in reversed(st_frames)], lag_ratio=0.14),
                    FadeIn(fills_a, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.76, lo=0.38, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("e4_2c_pop"):
                pop_box = _code_box(
                    r"\texttt{while not b.startswith(top): stack.pop()}",
                    color=C_RED,
                    font_size=19,
                ).move_to([1.85, -1.25, 0.0])
                fills_b = _code_box(
                    r"\texttt{table[1] = -1} \;(\texttt{b}), \quad \texttt{table[5] = 1} \;(\texttt{ba} \leftarrow \texttt{b})",
                    color=C_GOLD,
                    font_size=19,
                ).move_to([1.85, -2.25, 0.0])

                self.play(
                    st_frames.animate.set_opacity(0.32),
                    FadeIn(pop_box, shift=UP * 0.08),
                    FadeIn(fills_b, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            ch2_all = VGroup(s_rows, s_hdr, st_frames, st_hdr, fills_a, pop_box, fills_b)

        # -------------------------------------------------------------------
        # CHAPTER 3: Dual Cross-Entropy Loss With Zero Extra Parameters
        # -------------------------------------------------------------------
        with self.chapter(
            "Dual Cross-Entropy With Zero Extra Weights",
            "A single gather builds prefix targets, sharing logits via ignore_index=-1.",
            slug="ch3_dual_ce",
        ):
            with self.microbeat("e4_3a_lookup"):
                hdr3 = MathTex(r"\mathcal{L} = \text{CE}(\text{logits}, y) + w_{\text{prefix}}\,\text{CE}(\text{logits}, \text{prefix}[y])", font_size=28, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                t_vec = make_numeric_vector([0, 2, 3, 4], color=C_BLUE, cell_w=0.74, cell_h=0.40, horizontal=True, fmt="d", label_tex=r"\texttt{targets}", label_dir=UP)
                t_vec.move_to([-3.65, 1.15, 0.0])
                g_arr = Arrow(t_vec.get_right(), [-0.55, 1.15, 0.0], buff=0.14, color=C_GOLD, stroke_width=2.3)
                g_lbl = MathTex(r"\texttt{prefix\_table[targets]}", font_size=18, color=C_GOLD).next_to(g_arr, UP, buff=0.10)
                p_vec = make_numeric_vector([-1, 0, 2, 3], color=C_GOLD, cell_w=0.74, cell_h=0.40, horizontal=True, fmt="d", label_tex=r"\texttt{prefix\_targets}", label_dir=UP)
                p_vec.move_to([1.65, 1.15, 0.0])

                self.play(
                    FadeOut(ch2_all),
                    FadeIn(t_vec, shift=RIGHT * 0.10),
                    GrowArrow(g_arr),
                    FadeIn(g_lbl, p_vec, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e4_3b_ignore"):
                lg_box = make_gate_box(r"\texttt{logits}", r"(B \cdot T, V)", color=C_TEAL, width=2.25, height=0.86).move_to([-4.10, -0.95, 0.0])
                ce_main = make_gate_box(r"\text{CE}_{\text{main}}", r"\texttt{targets}", color=C_BLUE, width=2.35, height=0.82).move_to([-0.25, -0.35, 0.0])
                ce_aux = make_gate_box(r"\text{CE}_{\text{aux}}", r"\texttt{ignore\_index=-1}", color=C_GOLD, width=2.75, height=0.82).move_to([-0.25, -1.65, 0.0])

                a_m = Arrow(lg_box.get_right(), ce_main.get_left(), buff=0.10, color=C_BLUE, stroke_width=2.2)
                a_p = Arrow(lg_box.get_right(), ce_aux.get_left(), buff=0.10, color=C_GOLD, stroke_width=2.2)

                self.play(
                    FadeIn(lg_box, shift=RIGHT * 0.10),
                    GrowArrow(a_m),
                    GrowArrow(a_p),
                    FadeIn(ce_main, ce_aux, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e4_3c_combine"):
                sum_box = make_gate_box(r"\mathcal{L}_{\text{total}}", r"L_m + w_p L_p", color=C_GREEN, width=2.25, height=0.92).move_to([3.75, -1.00, 0.0])
                a_s1 = Arrow(ce_main.get_right(), sum_box.get_left() + UP * 0.18, buff=0.10, color=C_BLUE, stroke_width=2.2)
                a_s2 = Arrow(ce_aux.get_right(), sum_box.get_left() + DOWN * 0.18, buff=0.10, color=C_GOLD, stroke_width=2.2)
                pill_z = _yellow_pill(r"0 \text{ extra params}, \; 0 \text{ extra matmuls}", font_size=19).move_to([3.55, -2.35, 0.0])

                self.play(
                    GrowArrow(a_s1),
                    GrowArrow(a_s2),
                    FadeIn(sum_box, shift=LEFT * 0.10),
                    FadeIn(pill_z, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            ch3_all = VGroup(t_vec, g_arr, g_lbl, p_vec, lg_box, ce_main, ce_aux, a_m, a_p, sum_box, a_s1, a_s2, pill_z)

        # -------------------------------------------------------------------
        # CHAPTER 4: Implementation and Record #88 Impact
        # -------------------------------------------------------------------
        with self.chapter(
            "Implementation and Record #88 Impact",
            "Fourteen lines of PyTorch add prefix supervision and cut wallclock to 1.243m.",
            slug="ch4_code_impact",
        ):
            with self.microbeat("e4_4a_code"):
                hdr4 = MathTex(r"\texttt{build\_prefix\_table} \;+\; \texttt{prefix\_aux\_loss}", font_size=30, color=C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                c_l = _code_card(
                    [
                        (r"\texttt{for b, tid in sorted(byte\_to\_id.items()):}", C_BLUE),
                        (r"\texttt{\ \ while stack and not b.startswith(stack[-1][0]): stack.pop()}", C_RED),
                        (r"\texttt{\ \ if stack: table[tid] = stack[-1][1]}", C_GOLD),
                        (r"\texttt{\ \ stack.append((b, tid))}", C_TEAL),
                    ],
                    border_color=C_BLUE,
                    font_size=15,
                    pad_x=0.32,
                    pad_y=0.26,
                ).move_to([-2.95, 1.45, 0.0])

                c_r = _code_card(
                    [
                        (r"\texttt{main = F.cross\_entropy(logits.view(-1,V), tgt.view(-1))}", C_BLUE),
                        (r"\texttt{pt = prefix\_table[tgt]}", C_GOLD),
                        (r"\texttt{aux = F.cross\_entropy(..., pt.view(-1), ignore\_index=-1)}", C_TEAL),
                        (r"\texttt{return main + w\_prefix * aux}", C_GREEN),
                    ],
                    border_color=C_TEAL,
                    font_size=15,
                    pad_x=0.32,
                    pad_y=0.26,
                ).move_to([3.15, 1.45, 0.0])

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(c_l, shift=RIGHT * 0.10),
                    FadeIn(c_r, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e4_4b_check"):
                chk_a = _code_box(r"w_{\text{prefix}} = 0.0 \;\Rightarrow\; \mathcal{L} = \mathcal{L}_{\text{main}} \text{ (exact)}", color=C_BLUE, font_size=20)
                chk_b = _code_box(r"w_{\text{prefix}} = 0.5 \;\Rightarrow\; \mathcal{L}_{\text{main}} + 0.5\,\mathcal{L}_{\text{aux}}", color=C_GREEN, font_size=20)
                chks = VGroup(chk_a, chk_b).arrange(RIGHT, buff=0.38).move_to([0.0, -0.35, 0.0])

                self.play(
                    FadeIn(chks, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.36, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("e4_4c_impact"):
                speed = _speed_bar(
                    r"\text{Record \#88 Wallclock (8}\times\text{H100)}",
                    r"1.256\text{m (Main CE only)}",
                    r"1.243\text{m (+ Prefix Aux Loss)}",
                    1.256,
                    1.243,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=4.8,
                ).move_to([-0.55, -2.15, 0.0])

                self.play(
                    FadeIn(speed, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.36, hi=1.55),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:e5 - Canonical BPE Validation Masking
# ===========================================================================
class Step11E5(BeatScene):
    step_id = "13:e5"
    step_title = "Canonical BPE Validation Masking"

    NARRATION = [
        # Chapter 1: Token Pairs That BPE Can Never Emit
        {
            "id": "e5_1a_illegal",
            "narration": "Record ninety one lowered validation loss for free by exploiting a deterministic rule of greedy Byte Pair Encoding.",
            "pause": 0.25,
        },
        {
            "id": "e5_1b_waste",
            "narration": "Because BPE always merges adjacent a and b into token ab, an unmasked model wastes real probability mass on the impossible sequence a followed by b.",
            "pause": 0.25,
        },
        {
            "id": "e5_1c_valid",
            "narration": "Zeroing out non canonical continuations before softmax keeps the distribution strictly normalized while putting all mass on valid BPE strings.",
            "pause": 0.35,
        },
        # Chapter 2: Building the V-by-V Non-Canonical Matrix
        {
            "id": "e5_2a_vocab",
            "narration": "Consider an eight token mini BPE vocabulary built from bytes a, b, c, d plus four ordered merges ab, cd, abc, and aa.",
            "pause": 0.25,
        },
        {
            "id": "e5_2b_test",
            "narration": "For every previous token p and candidate next token c, we concatenate their bytes and check whether re encoding returns p followed by c.",
            "pause": 0.25,
        },
        {
            "id": "e5_2c_grid",
            "narration": "Checking all sixty four pairs flags seven non canonical transitions, including direct merges like a b and subtle re segmentations like abc followed by d.",
            "pause": 0.35,
        },
        # Chapter 3: Masking Logits to Negative Infinity at Validation
        {
            "id": "e5_3a_gather",
            "narration": "At validation time, indexing the boolean matrix with each previous token pulls the exact row of illegal next tokens.",
            "pause": 0.25,
        },
        {
            "id": "e5_3b_fill",
            "narration": "Calling masked fill with negative infinity drives every impossible logit to negative infinity right before softmax.",
            "pause": 0.25,
        },
        {
            "id": "e5_3c_renorm",
            "narration": "Softmax then assigns exact zero probability to every illegal token and rescales the remaining valid probabilities so they still sum to one.",
            "pause": 0.35,
        },
        # Chapter 4: Zero-Retraining Ablation and Record #91
        {
            "id": "e5_4a_code",
            "narration": "Both the offline mask table builder and the validation loss hook take nine clean lines of PyTorch with zero model retraining.",
            "pause": 0.25,
        },
        {
            "id": "e5_4b_ablation",
            "narration": "Across canonical BPE byte strings, pruning those ten point nine percent impossible pairs strictly drops validation cross entropy on every batch.",
            "pause": 0.25,
        },
        {
            "id": "e5_4c_impact",
            "narration": "That exact probability renormalization delivered Record ninety one, dropping wallclock time from 1.130 minutes to 1.126 minutes.",
            "pause": 0.45,
        },
    ]

    @staticmethod
    def _build_mini_bpe_mask() -> tuple[list[str], list[list[bool]]]:
        id_to_bytes = [b"a", b"b", b"c", b"d", b"ab", b"cd", b"abc", b"aa"]
        merge_ranks = {(b"a", b"b"): 0, (b"c", b"d"): 1, (b"ab", b"c"): 2, (b"a", b"a"): 3}
        bytes_to_id = {b: i for i, b in enumerate(id_to_bytes)}

        def encode(raw: bytes) -> list[int]:
            pieces = [bytes([x]) for x in raw]
            while len(pieces) > 1:
                best_r, best_i = None, None
                for i in range(len(pieces) - 1):
                    r = merge_ranks.get((pieces[i], pieces[i + 1]))
                    if r is not None and (best_r is None or r < best_r):
                        best_r, best_i = r, i
                if best_r is None:
                    break
                pieces[best_i : best_i + 2] = [pieces[best_i] + pieces[best_i + 1]]
            return [bytes_to_id[p] for p in pieces]

        mask = [
            [encode(id_to_bytes[p] + id_to_bytes[c]) != [p, c] for c in range(len(id_to_bytes))]
            for p in range(len(id_to_bytes))
        ]
        return [b.decode("ascii") for b in id_to_bytes], mask

    def construct(self) -> None:
        tok_names, mask_8x8 = self._build_mini_bpe_mask()

        # -------------------------------------------------------------------
        # CHAPTER 1: Token Pairs That BPE Can Never Emit
        # -------------------------------------------------------------------
        with self.chapter(
            "Token Pairs That BPE Can Never Emit",
            "BPE always merges (a, b) into ab, so mass on impossible continuations is pure waste.",
            slug="ch1_bpe_canonical",
        ):
            with self.microbeat("e5_1a_illegal"):
                hdr = MathTex(r"\text{Canonical BPE Validation Masking}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))
                self.set_shape_badge(r"\text{Record \#91: zero retraining}", color=C_TEAL, run_time=self.cue_time(0.16, lo=0.14, hi=0.22))

                b_raw = _code_box(r"\texttt{b'ab'}", color=C_BLUE, font_size=24).move_to([-4.35, 1.55, 0.0])
                a_enc = Arrow(b_raw.get_right(), [-1.75, 1.55, 0.0], buff=0.10, color=C_TEAL, stroke_width=2.3)
                e_lbl = MathTex(r"\texttt{bpe\_encode}", font_size=19, color=C_TEAL).next_to(a_enc, UP, buff=0.08)
                ok_box = _code_box(r"[\texttt{'ab'}] \text{ (canonical)}", color=C_GREEN, font_size=23).move_to([0.20, 1.55, 0.0])
                neq = MathTex(r"\neq", font_size=30, color=C_RED).move_to([2.35, 1.55, 0.0])
                bad_box = _code_box(r"[\texttt{'a'},\, \texttt{'b'}] \text{ (impossible!)}", color=C_RED, font_size=22).move_to([4.45, 1.55, 0.0])

                self.play(
                    FadeIn(b_raw, shift=RIGHT * 0.10),
                    GrowArrow(a_enc),
                    FadeIn(e_lbl, ok_box, neq, bad_box, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e5_1b_waste"):
                raw_p = [0.14, 0.18, 0.12, 0.11, 0.14, 0.10, 0.09, 0.12]
                illegal_a = mask_8x8[0]  # prev = 'a' -> a, b, aa are non-canonical
                bars_w = VGroup()
                base_y = -1.65
                for i, (tk, p, is_bad) in enumerate(zip(tok_names, raw_p, illegal_a)):
                    col = C_RED if is_bad else C_TEAL
                    rect = Rectangle(
                        width=0.66,
                        height=p * 9.5,
                        fill_color=lerp_hex("#000000", col, 0.45),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.6,
                    )
                    rect.move_to([-4.60 + i * 0.96, base_y + rect.height / 2.0, 0.0])
                    lbl = MathTex(rf"\texttt{{{tk}}}", font_size=18, color=C_WHITE).next_to(rect, DOWN, buff=0.10)
                    val = MathTex(f"{p:.2f}", font_size=16, color=col).next_to(rect, UP, buff=0.06)
                    bars_w.add(VGroup(rect, lbl, val))
                w_hdr = MathTex(r"\text{Unmasked } P(\text{next} \mid \text{prev}=\texttt{'a'}) \text{: red mass is wasted!}", font_size=21, color=C_RED).move_to([-1.20, 0.45, 0.0])

                self.play(
                    FadeIn(w_hdr),
                    LaggedStart(*[FadeIn(b, shift=UP * 0.10) for b in bars_w], lag_ratio=0.08),
                    run_time=self.cue_time(0.76, lo=0.38, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("e5_1c_valid"):
                pill_val = _yellow_pill(r"44\% \text{ leaked mass } \to \text{ valid tokens!}", font_size=19).move_to([4.15, -0.35, 0.0])
                eq_ren = _code_box(r"\sum_{c \in \text{canonical}} P_{\text{mask}}(c \mid p) = 1.000", color=C_GREEN, font_size=19).move_to([4.15, -1.35, 0.0])

                self.play(
                    FadeIn(pill_val, shift=LEFT * 0.10),
                    FadeIn(eq_ren, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.36, hi=1.55),
                    rate_func=smooth,
                )

            ch1_all = VGroup(b_raw, a_enc, e_lbl, ok_box, neq, bad_box, bars_w, w_hdr, pill_val, eq_ren)

        # -------------------------------------------------------------------
        # CHAPTER 2: Building the V-by-V Non-Canonical Matrix
        # -------------------------------------------------------------------
        with self.chapter(
            "Building the V-by-V Non-Canonical Matrix",
            "Re-encoding every concatenated pair bytes[p] + bytes[c] flags all 7 impossible transitions.",
            slug="ch2_canonical_matrix",
        ):
            with self.microbeat("e5_2a_vocab"):
                hdr2 = MathTex(r"\text{8-Token Mini BPE Vocabulary \& Non-Canonical Matrix}", font_size=30, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                v_card = _code_card(
                    [
                        (r"\text{Tokens: } \texttt{a, b, c, d, ab, cd, abc, aa}", C_BLUE),
                        (r"\text{Rank 0: } (\texttt{a}, \texttt{b}) \to \texttt{ab}", C_TEAL),
                        (r"\text{Rank 1: } (\texttt{c}, \texttt{d}) \to \texttt{cd}", C_TEAL),
                        (r"\text{Rank 2: } (\texttt{ab}, \texttt{c}) \to \texttt{abc}", C_GOLD),
                        (r"\text{Rank 3: } (\texttt{a}, \texttt{a}) \to \texttt{aa}", C_GOLD),
                    ],
                    border_color=C_BLUE,
                    font_size=19,
                ).move_to([-3.55, 0.95, 0.0])

                self.play(
                    FadeOut(ch1_all),
                    FadeIn(v_card, shift=RIGHT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("e5_2b_test"):
                test_card = _code_card(
                    [
                        (r"\texttt{bpe\_encode(bytes[p] + bytes[c]) != [p, c]}", C_YELLOW),
                        (r"(\texttt{a},\, \texttt{b}) \to [\texttt{ab}] \;\Rightarrow\; \text{non-canonical}", C_RED),
                        (r"(\texttt{abc},\, \texttt{d}) \to [\texttt{ab}, \texttt{cd}] \;\Rightarrow\; \text{re-segmented!}", C_RED),
                        (r"(\texttt{b},\, \texttt{a}) \to [\texttt{b}, \texttt{a}] \;\Rightarrow\; \text{canonical}", C_GREEN),
                    ],
                    border_color=C_GOLD,
                    font_size=18,
                ).move_to([-3.55, -1.45, 0.0])

                self.play(
                    FadeIn(test_card, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e5_2c_grid"):
                cell_sz = 0.44
                grid = VGroup()
                origin_g = np.array([1.25, 1.55, 0.0])
                for p in range(8):
                    r_lbl = MathTex(rf"\texttt{{{tok_names[p]}}}", font_size=16, color=C_SILVER).move_to(
                        origin_g + np.array([-0.55, -p * cell_sz, 0.0])
                    )
                    grid.add(r_lbl)
                    for c in range(8):
                        if p == 0:
                            c_lbl = MathTex(rf"\texttt{{{tok_names[c]}}}", font_size=16, color=C_SILVER).move_to(
                                origin_g + np.array([c * cell_sz, 0.45, 0.0])
                            )
                            grid.add(c_lbl)
                        is_bad = mask_8x8[p][c]
                        sq = Rectangle(
                            width=cell_sz - 0.04,
                            height=cell_sz - 0.04,
                            fill_color=lerp_hex("#000000", C_RED if is_bad else C_TEAL, 0.62 if is_bad else 0.14),
                            fill_opacity=1.0,
                            stroke_color=C_RED if is_bad else C_DIM,
                            stroke_width=1.4 if is_bad else 0.8,
                        ).move_to(origin_g + np.array([c * cell_sz, -p * cell_sz, 0.0]))
                        if is_bad:
                            mark = MathTex(r"\times", font_size=18, color=C_WHITE).move_to(sq)
                            grid.add(VGroup(sq, mark))
                        else:
                            grid.add(sq)

                g_cap = MathTex(r"\text{7 / 64 pairs non-canonical (10.9\%)}", font_size=19, color=C_RED).move_to([2.80, -2.15, 0.0])

                self.play(
                    FadeIn(grid, shift=LEFT * 0.12),
                    FadeIn(g_cap, shift=UP * 0.08),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            ch2_all = VGroup(v_card, test_card, grid, g_cap)

        # -------------------------------------------------------------------
        # CHAPTER 3: Masking Logits to Negative Infinity at Validation
        # -------------------------------------------------------------------
        with self.chapter(
            "Masking Logits to Negative Infinity",
            "Gathering row non_canonical[prev], filling with -inf, and renormalizing softmax.",
            slug="ch3_mask_renorm",
        ):
            with self.microbeat("e5_3a_gather"):
                hdr3 = MathTex(r"\texttt{logits.masked\_fill(non\_canonical[prev], -inf)}", font_size=29, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                row_cells = VGroup()
                for tk, is_bad in zip(tok_names, mask_8x8[0]):
                    col = C_RED if is_bad else C_TEAL
                    r = Rectangle(
                        width=1.08,
                        height=0.50,
                        fill_color=lerp_hex("#000000", col, 0.34 if is_bad else 0.16),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.5,
                    )
                    t = MathTex(r"\text{True}" if is_bad else r"\text{False}", font_size=18, color=C_WHITE).move_to(r)
                    top_l = MathTex(rf"\texttt{{{tk}}}", font_size=18, color=C_SILVER).next_to(r, UP, buff=0.10)
                    row_cells.add(VGroup(r, t, top_l))
                row_cells.arrange(RIGHT, buff=0.10).move_to([0.0, 1.50, 0.0])
                r_title = MathTex(r"\texttt{bad = non\_canonical[prev='a']}", font_size=20, color=C_GOLD).next_to(row_cells, UP, buff=0.18)

                self.play(
                    FadeOut(ch2_all),
                    FadeIn(r_title),
                    LaggedStart(*[FadeIn(c, shift=UP * 0.08) for c in row_cells], lag_ratio=0.07),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e5_3b_fill"):
                raw_lg = [0.6, 0.9, 0.4, 0.3, 0.6, 0.2, 0.1, 0.4]
                lg_cells = VGroup()
                for val, is_bad in zip(raw_lg, mask_8x8[0]):
                    col = C_RED if is_bad else C_BLUE
                    r = Rectangle(
                        width=1.08,
                        height=0.50,
                        fill_color=lerp_hex("#000000", col, 0.42 if is_bad else 0.20),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.5,
                    )
                    t = MathTex(r"-\infty" if is_bad else f"{val:+.1f}", font_size=19, color=C_WHITE).move_to(r)
                    lg_cells.add(VGroup(r, t))
                lg_cells.arrange(RIGHT, buff=0.10).move_to([0.0, 0.10, 0.0])
                lg_title = MathTex(r"\texttt{masked\_logits}", font_size=20, color=C_BLUE).next_to(lg_cells, UP, buff=0.12)

                self.play(
                    FadeIn(lg_title),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.08) for c in lg_cells], lag_ratio=0.07),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e5_3c_renorm"):
                # Exact softmax of masked logits [ -inf, -inf, 0.4, 0.3, 0.6, 0.2, 0.1, -inf ]
                exps = [0.0 if is_bad else math.exp(v) for v, is_bad in zip(raw_lg, mask_8x8[0])]
                z_sum = sum(exps)
                m_probs = [e / z_sum for e in exps]

                p_bars = VGroup()
                base_p = -2.55
                for i, (tk, p, is_bad) in enumerate(zip(tok_names, m_probs, mask_8x8[0])):
                    col = C_RED if is_bad else C_GREEN
                    bh = max(0.06, p * 5.2)
                    bar = Rectangle(
                        width=0.88,
                        height=bh,
                        fill_color=lerp_hex("#000000", col, 0.55 if not is_bad else 0.30),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.5,
                    )
                    x_pos = lg_cells[i].get_center()[0]
                    bar.move_to([x_pos, base_p + bh / 2.0, 0.0])
                    pt = MathTex("0.00" if is_bad else f"{p:.2f}", font_size=17, color=col).next_to(bar, UP, buff=0.06)
                    pl = MathTex(rf"\texttt{{{tk}}}", font_size=17, color=C_SILVER).next_to(bar, DOWN, buff=0.08)
                    p_bars.add(VGroup(bar, pt, pl))

                sum_note = _yellow_pill(r"\text{Exact 0 on illegal pairs; valid probs grow \& sum to 1.00}", font_size=18).move_to([0.0, -0.78, 0.0])

                self.play(
                    FadeIn(sum_note, shift=UP * 0.08),
                    LaggedStart(*[FadeIn(b, shift=UP * 0.10) for b in p_bars], lag_ratio=0.07),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            ch3_all = VGroup(row_cells, r_title, lg_cells, lg_title, p_bars, sum_note)

        # -------------------------------------------------------------------
        # CHAPTER 4: Zero-Retraining Ablation and Record #91
        # -------------------------------------------------------------------
        with self.chapter(
            "Zero-Retraining Ablation and Record #91",
            "Nine lines prune 10.9% illegal transitions, lower CE strictly, and drop wallclock to 1.126m.",
            slug="ch4_ablation_impact",
        ):
            with self.microbeat("e5_4a_code"):
                hdr4 = MathTex(r"\texttt{build\_mini\_canonical\_mask} \;+\; \texttt{canonical\_masked\_val\_loss}", font_size=26, color=C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                card = _code_card(
                    [
                        (r"\texttt{if bpe\_encode(id\_to\_bytes[p] + id\_to\_bytes[c]) != [p, c]:}", C_BLUE),
                        (r"\texttt{\ \ \ \ non\_canonical[p, c] = True}", C_RED),
                        (r"\texttt{masked = logits.masked\_fill(non\_canonical[prev\_tokens], float('-inf'))}", C_GOLD),
                        (r"\texttt{return F.cross\_entropy(masked.reshape(-1, V), targets.reshape(-1))}", C_GREEN),
                    ],
                    border_color=C_TEAL,
                    font_size=17,
                ).move_to([0.0, 1.65, 0.0])

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(card.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.10) for ln in card.lines], lag_ratio=0.15),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e5_4b_ablation"):
                ce_bar = _speed_bar(
                    r"\text{Validation Cross-Entropy on Canonical BPE Streams}",
                    r"2.42\text{ nats (Unmasked)}",
                    r"2.27\text{ nats (Canonical Mask)}",
                    2.42,
                    2.27,
                    old_color=C_RED,
                    new_color=C_GREEN,
                    max_w=4.4,
                ).move_to([-1.25, -0.30, 0.0])
                pruned_pill = _yellow_pill(r"10.9\% \text{ pairs pruned for free!}", font_size=19).move_to([4.10, -0.45, 0.0])

                self.play(
                    FadeIn(ce_bar, shift=UP * 0.10),
                    FadeIn(pruned_pill, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("e5_4c_impact"):
                speed = _speed_bar(
                    r"\text{Record \#91 Wallclock (8}\times\text{H100)}",
                    r"1.130\text{m (Unmasked val)}",
                    r"1.126\text{m (Canonical Mask)}",
                    1.130,
                    1.126,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=4.8,
                ).move_to([-0.55, -2.15, 0.0])

                self.play(
                    FadeIn(speed, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.36, hi=1.55),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:e6 - ANVIL2 Stack (Sampled Softmax, N-Gram Table, Twin-Rail, Tail EMA)
# ===========================================================================
class Step11E6(BeatScene):
    step_id = "13:e6"
    step_title = "ANVIL2 Stack: Sampled Softmax, N-Gram Table, Twin-Rail, Tail EMA"

    NARRATION = [
        # Chapter 1: Sampled Softmax and Hashed N-Gram Embeddings
        {
            "id": "e6_1a_barrier",
            "narration": "Record ninety two shattered the one minute barrier, plunging from 1.126 minutes all the way to 39.9 seconds using the four part ANVIL2 stack.",
            "pause": 0.25,
        },
        {
            "id": "e6_1b_sampled",
            "narration": "In early training, Sampled Softmax gathers only active batch targets plus K random negatives from the LM head and remaps indices via searchsorted.",
            "pause": 0.25,
        },
        {
            "id": "e6_1c_ngram",
            "narration": "Alongside token embeddings, a hashed bigram and trigram table feeds local multi token context straight into the residual stream.",
            "pause": 0.35,
        },
        # Chapter 2: Twin-Rail Velocity and Six-Step ANVIL Whitening
        {
            "id": "e6_2a_rails",
            "narration": "For matrix weights, ANVIL2 tracks two momentum rails: a fast rail with beta zero point eight five and a slow rail with beta zero point nine eight.",
            "pause": 0.25,
        },
        {
            "id": "e6_2b_blend",
            "narration": "Once engaged mid run, the step blends forty three point eight five percent fast rail with the slow rail to form a smooth Nesterov lookahead gradient.",
            "pause": 0.25,
        },
        {
            "id": "e6_2c_whiten",
            "narration": "Six custom quintic polynomial maps then whiten the lookahead matrix, flattening skewed singular values into a clean near orthogonal update.",
            "pause": 0.35,
        },
        # Chapter 3: Slow-Rail Cautious Weight Decay and Tail EMA
        {
            "id": "e6_3a_cwd",
            "narration": "Before applying the update, slow rail cautious weight decay restricts decay strictly to coordinates where slow momentum and parameter share the same sign.",
            "pause": 0.25,
        },
        {
            "id": "e6_3b_step",
            "narration": "Applying that masked decay alongside the whitened step shrinks aligned weights cleanly without fighting active optimization directions.",
            "pause": 0.25,
        },
        {
            "id": "e6_3c_ema",
            "narration": "Over the final training steps, Tail Weight Averaging exponentially blends live weights into an EMA copy to cancel mini batch jitter.",
            "pause": 0.35,
        },
        # Chapter 4: Full ANVIL2 Stack Ablation and Sub-40s Record
        {
            "id": "e6_4a_curves",
            "narration": "Racing the combined ANVIL2 stack against baseline AdamW on a trigram language model opens a wide loss gap within just thirty steps.",
            "pause": 0.25,
        },
        {
            "id": "e6_4b_synergy",
            "narration": "Each pillar reinforces the others, pairing fast early softmax and n gram lookup with twin rail whitening and variance free tail averaging.",
            "pause": 0.25,
        },
        {
            "id": "e6_4c_impact",
            "narration": "Together with CUDA graphs and full FP8, ANVIL2 pushed the eight H100 GPT two record to 39.9 seconds, over sixty seven times faster than 2024.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Sampled Softmax and Hashed N-Gram Embeddings
        # -------------------------------------------------------------------
        with self.chapter(
            "Sampled Softmax & Hashed N-Gram Table",
            "Record #92 pairs active-subset Sampled Softmax with hashed bigram and trigram embeddings.",
            slug="ch1_softmax_ngram",
        ):
            with self.microbeat("e6_1a_barrier"):
                hdr = MathTex(r"\text{Record \#92: The ANVIL2 Stack (39.9s)}", font_size=34, color=C_YELLOW)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))
                self.set_shape_badge(r"1.126\text{m} \to 0.665\text{m (39.9s)}", color=C_YELLOW, run_time=self.cue_time(0.16, lo=0.14, hi=0.22))

                pillars = VGroup(
                    make_gate_box(r"\text{1. Sampled}", r"\text{Softmax}", color=C_BLUE, width=2.55, height=0.84),
                    make_gate_box(r"\text{2. N-Gram}", r"\text{Hash Table}", color=C_TEAL, width=2.55, height=0.84),
                    make_gate_box(r"\text{3. Twin-Rail}", r"\text{ANVIL + CWD}", color=C_GOLD, width=2.55, height=0.84),
                    make_gate_box(r"\text{4. Tail EMA}", r"\text{Weight Avg}", color=C_GREEN, width=2.55, height=0.84),
                ).arrange(RIGHT, buff=0.24).move_to([0.0, 1.75, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(p, shift=UP * 0.10) for p in pillars], lag_ratio=0.12),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e6_1b_sampled"):
                full_h = Rectangle(width=1.45, height=2.10, fill_color=lerp_hex("#000000", C_RED, 0.18), fill_opacity=1.0, stroke_color=C_RED, stroke_width=1.5).move_to([-4.75, -0.75, 0.0])
                full_t = MathTex(r"W_{\text{head}}\,(V, D)", font_size=18, color=C_RED).next_to(full_h, UP, buff=0.10)

                a_samp = Arrow(full_h.get_right(), [-2.45, -0.75, 0.0], buff=0.10, color=C_BLUE, stroke_width=2.2)
                sub_h = Rectangle(width=1.45, height=0.92, fill_color=lerp_hex("#000000", C_BLUE, 0.34), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.7).move_to([-1.55, -0.75, 0.0])
                sub_t = MathTex(r"W_{\text{head}}[\texttt{cands}]", font_size=18, color=C_BLUE).next_to(sub_h, UP, buff=0.10)
                sub_note = MathTex(r"\texttt{cands} = \text{uniq}(\text{pos} \cup \text{neg})", font_size=17, color=C_SILVER).next_to(sub_h, DOWN, buff=0.14)

                self.play(
                    FadeIn(full_h, full_t, shift=RIGHT * 0.10),
                    GrowArrow(a_samp),
                    FadeIn(sub_h, sub_t, sub_note, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e6_1c_ngram"):
                ng_card = _code_card(
                    [
                        (r"h_{\text{bi}} = (36313\,t_{-1} + 27191\,t_0) \bmod M", C_TEAL),
                        (r"h_{\text{tri}} = (51827\,t_{-2} + 36313\,t_{-1} + 27191\,t_0) \bmod M", C_GOLD),
                        (r"x \leftarrow x + E_{\text{ng}}[h_{\text{bi}}] + E_{\text{ng}}[h_{\text{tri}}]", C_GREEN),
                    ],
                    border_color=C_TEAL,
                    font_size=18,
                ).move_to([3.10, -0.75, 0.0])

                self.play(
                    FadeIn(ng_card, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            ch1_all = VGroup(pillars, full_h, full_t, a_samp, sub_h, sub_t, sub_note, ng_card)

        # -------------------------------------------------------------------
        # CHAPTER 2: Twin-Rail Velocity and Six-Step ANVIL Whitening
        # -------------------------------------------------------------------
        with self.chapter(
            "Twin-Rail Momentum & ANVIL Whitening",
            "Fast (0.85) and slow (0.98) rails blend into Nesterov lookahead, then 6 quintic maps whiten.",
            slug="ch2_twin_rail",
        ):
            with self.microbeat("e6_2a_rails"):
                hdr2 = MathTex(r"\text{Twin-Rail Velocity } (\beta_f=0.85,\; \beta_s=0.98) \text{ \& ANVIL-6}", font_size=29, color=C_GOLD)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                fast_b = make_gate_box(r"v_{\text{fast}}", r"\beta = 0.85 \text{ (agile)}", color=C_TEAL, width=2.85, height=0.86).move_to([-4.25, 1.35, 0.0])
                slow_b = make_gate_box(r"v_{\text{slow}}", r"\beta = 0.98 \text{ (smooth)}", color=C_GOLD, width=2.85, height=0.86).move_to([-4.25, -0.20, 0.0])

                self.play(
                    FadeOut(ch1_all),
                    FadeIn(fast_b, slow_b, shift=RIGHT * 0.12),
                    run_time=self.cue_time(0.72, lo=0.36, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("e6_2b_blend"):
                blend_b = make_gate_box(r"\text{Blend}", r"0.4385\,v_f + 0.5615\,v_s", color=C_BLUE, width=3.15, height=0.96).move_to([-0.25, 0.58, 0.0])
                af = Arrow(fast_b.get_right(), blend_b.get_left() + UP * 0.22, buff=0.08, color=C_TEAL, stroke_width=2.2)
                asw = Arrow(slow_b.get_right(), blend_b.get_left() + DOWN * 0.22, buff=0.08, color=C_GOLD, stroke_width=2.2)

                nest_b = make_gate_box(r"g_{\text{nest}}", r"\texttt{grad.lerp(blend, m)}", color=C_PURPLE, width=3.05, height=0.96).move_to([3.95, 0.58, 0.0])
                an = Arrow(blend_b.get_right(), nest_b.get_left(), buff=0.08, color=C_BLUE, stroke_width=2.3)

                self.play(
                    GrowArrow(af),
                    GrowArrow(asw),
                    FadeIn(blend_b, shift=LEFT * 0.08),
                    GrowArrow(an),
                    FadeIn(nest_b, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e6_2c_whiten"):
                skew_vals = [1.0, 0.58, 0.26, 0.12, 0.06]
                flat_vals = [0.96, 0.99, 0.98, 0.95, 0.93]
                base_w = -2.55
                b_skew = VGroup()
                b_flat = VGroup()
                for i, (sv, fv) in enumerate(zip(skew_vals, flat_vals)):
                    rs = Rectangle(width=0.38, height=sv * 1.45, fill_color=lerp_hex("#000000", C_RED, 0.55), fill_opacity=1.0, stroke_color=C_RED, stroke_width=1.4)
                    rs.move_to([-4.60 + i * 0.48, base_w + rs.height / 2.0, 0.0])
                    b_skew.add(rs)

                    rf = Rectangle(width=0.38, height=fv * 1.45, fill_color=lerp_hex("#000000", C_GREEN, 0.55), fill_opacity=1.0, stroke_color=C_GREEN, stroke_width=1.4)
                    rf.move_to([2.75 + i * 0.48, base_w + rf.height / 2.0, 0.0])
                    b_flat.add(rf)

                s_lbl = MathTex(r"\sigma(g_{\text{nest}}) \text{ skewed}", font_size=19, color=C_RED).move_to([-3.65, -2.85, 0.0])
                f_lbl = MathTex(r"\sigma(O) \approx 1 \text{ whitened}", font_size=19, color=C_GREEN).move_to([3.70, -2.85, 0.0])

                anv_box = _code_box(r"6 \times \big(a X + (b A + c A^2) X\big),\; A = X X^{\top}", color=C_YELLOW, font_size=19).move_to([0.0, -1.78, 0.0])

                self.play(
                    FadeIn(b_skew, s_lbl, shift=UP * 0.08),
                    FadeIn(anv_box, shift=UP * 0.08),
                    FadeIn(b_flat, f_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.76, lo=0.38, hi=1.70),
                    rate_func=smooth,
                )

            ch2_all = VGroup(fast_b, slow_b, blend_b, af, asw, nest_b, an, b_skew, b_flat, s_lbl, f_lbl, anv_box)

        # -------------------------------------------------------------------
        # CHAPTER 3: Slow-Rail Cautious Weight Decay and Tail EMA
        # -------------------------------------------------------------------
        with self.chapter(
            "Slow-Rail Cautious Weight Decay & Tail EMA",
            "Slow-rail CWD protects opposing weights while Tail EMA averages the noisy final steps.",
            slug="ch3_cwd_ema",
        ):
            with self.microbeat("e6_3a_cwd"):
                hdr3 = MathTex(r"\text{Slow-Rail CWD Mask } (v_{\text{slow}} \cdot \theta \ge 0) \text{ \& Tail EMA}", font_size=30, color=C_TEAL)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                signs = [(r"+", r"+", "1", C_GREEN), (r"-", r"+", "0", C_RED), (r"-", r"-", "1", C_GREEN), (r"+", r"-", "0", C_RED)]
                cols_g = VGroup()
                for vs, ps, m, col in signs:
                    c1 = _code_box(rf"v_s: {vs}", color=C_GOLD, font_size=19, pad_x=0.22, pad_y=0.14)
                    c2 = _code_box(rf"\theta: {ps}", color=C_BLUE, font_size=19, pad_x=0.22, pad_y=0.14)
                    c3 = _code_box(rf"\text{{mask}}={m}", color=col, font_size=19, pad_x=0.22, pad_y=0.14)
                    col_v = VGroup(c1, c2, c3).arrange(DOWN, buff=0.14)
                    cols_g.add(col_v)
                cols_g.arrange(RIGHT, buff=0.30).move_to([-2.45, 0.70, 0.0])
                cwd_hdr = MathTex(r"\texttt{cwd\_mask = (v\_slow * param >= 0)}", font_size=19, color=C_GOLD).next_to(cols_g, UP, buff=0.18)

                self.play(
                    FadeOut(ch2_all),
                    FadeIn(cwd_hdr),
                    LaggedStart(*[FadeIn(c, shift=UP * 0.08) for c in cols_g], lag_ratio=0.12),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("e6_3b_step"):
                step_eq = _code_card(
                    [
                        (r"\theta \leftarrow \theta - \eta\,\lambda\,(\theta \odot \texttt{cwd\_mask})", C_GOLD),
                        (r"\theta \leftarrow \theta - \eta\,O_{\text{ANVIL}}", C_TEAL),
                    ],
                    border_color=C_TEAL,
                    font_size=21,
                ).move_to([-2.45, -1.75, 0.0])

                self.play(
                    FadeIn(step_eq, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.36, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("e6_3c_ema"):
                ax_e = Axes(
                    x_range=[0, 10, 2],
                    y_range=[0.0, 2.0, 1.0],
                    x_length=4.55,
                    y_length=2.45,
                    axis_config={"color": C_DIM, "stroke_width": 1.4, "include_tip": False},
                ).move_to([3.45, 0.45, 0.0])

                xs = np.linspace(0.5, 9.5, 19)
                live_y = [1.45 + 0.38 * math.sin(2.4 * x) * math.exp(-0.08 * x) - 0.07 * x for x in xs]
                ema_y = []
                cur = live_y[0]
                for yv in live_y:
                    cur = 0.8 * cur + 0.2 * yv
                    ema_y.append(cur)

                live_pts = [ax_e.c2p(x, y) for x, y in zip(xs, live_y)]
                ema_pts = [ax_e.c2p(x, y) for x, y in zip(xs, ema_y)]
                live_lines = VGroup(*[Line(live_pts[i], live_pts[i + 1], color=C_RED, stroke_width=2.0) for i in range(len(live_pts) - 1)])
                ema_lines = VGroup(*[Line(ema_pts[i], ema_pts[i + 1], color=C_YELLOW, stroke_width=3.2) for i in range(len(ema_pts) - 1)])

                ema_lbl = MathTex(r"\text{Tail EMA: } \theta_{\text{ema}} \leftarrow \texttt{lerp}(\theta_{\text{live}}, 1 - d)", font_size=19, color=C_YELLOW).move_to([3.45, -1.45, 0.0])
                leg_e = VGroup(
                    MathTex(r"\text{Live (noisy)}", font_size=17, color=C_RED),
                    MathTex(r"\text{EMA (smooth)}", font_size=17, color=C_YELLOW),
                ).arrange(RIGHT, buff=0.45).next_to(ax_e, UP, buff=0.14)

                self.play(
                    Create(ax_e),
                    FadeIn(leg_e),
                    Create(live_lines),
                    Create(ema_lines),
                    FadeIn(ema_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            ch3_all = VGroup(cols_g, cwd_hdr, step_eq, ax_e, live_lines, ema_lines, ema_lbl, leg_e)

        # -------------------------------------------------------------------
        # CHAPTER 4: Full ANVIL2 Stack Ablation and Sub-40s Record
        # -------------------------------------------------------------------
        with self.chapter(
            "Full ANVIL2 Stack Ablation & Sub-40s Record",
            "All four ANVIL2 pillars compound to beat AdamW sharply and hit 39.9s on 8xH100.",
            slug="ch4_stack_record",
        ):
            with self.microbeat("e6_4a_curves"):
                hdr4 = MathTex(r"\text{ANVIL2 Stack vs Baseline AdamW (30-Step Trigram LM)}", font_size=29, color=C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                ax_c = Axes(
                    x_range=[0, 30, 5],
                    y_range=[0.0, 3.6, 1.0],
                    x_length=6.60,
                    y_length=2.85,
                    axis_config={"color": C_DIM, "stroke_width": 1.5, "include_tip": False},
                ).move_to([-2.05, 0.70, 0.0])
                x_lbl = MathTex(r"\text{Step}", font_size=19, color=C_SILVER).next_to(ax_c, DOWN, buff=0.12)
                y_lbl = MathTex(r"\text{Full CE}", font_size=19, color=C_SILVER).next_to(ax_c, LEFT, buff=0.12)

                steps = np.arange(1, 31)
                base_y = [3.25 - 0.032 * s + 0.05 * math.sin(s * 0.7) for s in steps]
                anv_y = [3.25 * math.exp(-0.082 * s) + 0.35 for s in steps]

                b_pts = [ax_c.c2p(float(s), y) for s, y in zip(steps, base_y)]
                a_pts = [ax_c.c2p(float(s), y) for s, y in zip(steps, anv_y)]
                b_curve = VGroup(*[Line(b_pts[i], b_pts[i + 1], color=C_RED, stroke_width=2.6) for i in range(len(b_pts) - 1)])
                a_curve = VGroup(*[Line(a_pts[i], a_pts[i + 1], color=C_TEAL, stroke_width=3.2) for i in range(len(a_pts) - 1)])

                lb_b = MathTex(r"\text{Baseline AdamW}", font_size=19, color=C_RED).next_to(b_pts[-1], RIGHT, buff=0.12)
                lb_a = MathTex(r"\text{ANVIL2 Stack}", font_size=19, color=C_TEAL).next_to(a_pts[-1], RIGHT, buff=0.12)

                self.play(
                    FadeOut(ch3_all),
                    Create(ax_c),
                    FadeIn(x_lbl, y_lbl),
                    Create(b_curve),
                    Create(a_curve),
                    FadeIn(lb_b, lb_a),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("e6_4b_synergy"):
                syn = _code_card(
                    [
                        (r"\text{Step 1-14: Sampled Softmax}", C_BLUE),
                        (r"\text{Step 1-30: N-Gram Hash Table}", C_TEAL),
                        (r"\text{Step 10+: Twin-Rail + ANVIL-6}", C_GOLD),
                        (r"\text{Step 20+: Tail Weight EMA}", C_GREEN),
                    ],
                    border_color=C_GOLD,
                    font_size=18,
                ).move_to([3.85, 0.70, 0.0])

                self.play(
                    FadeIn(syn, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.72, lo=0.36, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("e6_4c_impact"):
                speed = _speed_bar(
                    r"\text{Record \#92 Wallclock (8}\times\text{H100)}",
                    r"1.126\text{m (67.6s)}",
                    r"0.665\text{m (39.9s, }-41\%\text{)}",
                    1.126,
                    0.665,
                    old_color=C_RED,
                    new_color=C_YELLOW,
                    max_w=4.4,
                ).move_to([-1.55, -2.15, 0.0])
                pill_67 = _yellow_pill(r"67.7\times \text{ vs 45.0m baseline!}", font_size=19).move_to([3.85, -2.25, 0.0])

                self.play(
                    FadeIn(speed, shift=UP * 0.10),
                    FadeIn(pill_67, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:f1 - Track 3 Min-Steps Optimizer Harness (Fixed-Arch Budget Verifier)
# ===========================================================================
class Step11F1(BeatScene):
    step_id = "13:f1"
    step_title = "Track 3 Min-Steps Optimizer Harness (Fixed-Arch Budget Verifier)"

    NARRATION = [
        # Chapter 1: Why Track 3 Freezes the Architecture
        {
            "id": "f1_1a_arena",
            "narration": "Track one rewards any kernel or architecture tweak that lowers wallclock time, making it hard to isolate pure optimizer gains.",
            "pause": 0.25,
        },
        {
            "id": "f1_1b_lock",
            "narration": "The Track three optimizer arena locks the model architecture, data order, and parameter budget so optimizers compete purely on minimum steps to target loss.",
            "pause": 0.25,
        },
        {
            "id": "f1_1c_guard",
            "narration": "Before step one runs, the harness asserts that the total parameter count equals expected params, immediately rejecting any unauthorized model change.",
            "pause": 0.35,
        },
        # Chapter 2: The Fixed-Budget Stopping Loop
        {
            "id": "f1_2a_loop",
            "narration": "Inside the budget loop, each call to step fn executes one optimizer update on the frozen model and logs the resulting scalar loss.",
            "pause": 0.25,
        },
        {
            "id": "f1_2b_stop",
            "narration": "The exact moment loss reaches or drops below target loss, the harness records hit step and breaks cleanly out of the loop.",
            "pause": 0.25,
        },
        {
            "id": "f1_2c_verdict",
            "narration": "Returning a structured dictionary of passed, steps to target, final loss, and the loss curve makes every optimizer run completely auditable.",
            "pause": 0.35,
        },
        # Chapter 3: Head-to-Head Race on an Ill-Conditioned Task
        {
            "id": "f1_3a_task",
            "narration": "To test optimizer efficiency cleanly, we build a rotated ill conditioned classification task whose feature scales span three orders of magnitude.",
            "pause": 0.25,
        },
        {
            "id": "f1_3b_race",
            "narration": "Starting from identical frozen weights, AdamW creeps down slowly while Muon orthogonalizes its momentum and hits the zero point two five target much sooner.",
            "pause": 0.25,
        },
        {
            "id": "f1_3c_why",
            "narration": "Newton Schulz orthogonalization equalizes update scales across rotated singular directions without touching a single layer width or weight count.",
            "pause": 0.35,
        },
        # Chapter 4: Harness Code and Arena Takeaway
        {
            "id": "f1_4a_code",
            "narration": "The complete Track three budget verifier fits in twelve crisp lines of Python that enforce parameter parity automatically.",
            "pause": 0.25,
        },
        {
            "id": "f1_4b_metrics",
            "narration": "On the frozen one thousand two hundred eighty parameter network, Muon crosses target loss in far fewer steps than AdamW.",
            "pause": 0.25,
        },
        {
            "id": "f1_4c_verdict",
            "narration": "Locking architecture and budget turns optimizer research into a clean controlled benchmark where every saved step reflects genuine algorithmic speed.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Why Track 3 Freezes the Architecture
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Track 3 Freezes the Architecture",
            "Track 3 locks model shape and parameter count so optimizers compete strictly on step count.",
            slug="ch1_frozen_arch",
        ):
            with self.microbeat("f1_1a_arena"):
                hdr = MathTex(r"\text{Track 3 Min-Steps Optimizer Arena}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))
                self.set_shape_badge(r"\texttt{train\_gpt\_simple.py}", color=C_GREY, run_time=self.cue_time(0.16, lo=0.14, hi=0.22))

                t1 = _code_card(
                    [
                        (r"\text{Track 1: 8}\times\text{H100 Wallclock}", C_GOLD),
                        (r"\text{Modify arch + kernels + FP8 + opt}", C_SILVER),
                        (r"\text{Goal: fewest seconds to } 3.28", C_GOLD),
                    ],
                    border_color=C_GOLD,
                    font_size=20,
                ).move_to([-3.20, 1.30, 0.0])

                t3 = _code_card(
                    [
                        (r"\text{Track 3: Fixed-Arch Min-Steps}", C_TEAL),
                        (r"\text{Model \& data frozen; swap optimizer only}", C_SILVER),
                        (r"\text{Goal: fewest steps to target loss}", C_TEAL),
                    ],
                    border_color=C_TEAL,
                    font_size=20,
                ).move_to([3.05, 1.30, 0.0])

                self.play(
                    FadeIn(t1, shift=RIGHT * 0.10),
                    FadeIn(t3, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("f1_1b_lock"):
                lock_box = _code_box(
                    r"\text{LOCKED: } \texttt{Linear(24, 32)} \to \texttt{ReLU} \to \texttt{Linear(32, 16)} \;\; (1280 \text{ params})",
                    color=C_BLUE,
                    font_size=21,
                ).move_to([0.0, -0.45, 0.0])

                self.play(
                    FadeIn(lock_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.36, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("f1_1c_guard"):
                ok_g = _code_box(r"\text{PASS: } \texttt{n\_params} = 1280 == \texttt{expected\_params}", color=C_GREEN, font_size=20).move_to([-2.95, -1.95, 0.0])
                bad_g = _code_box(r"\text{REJECT: } 110 \neq 1280 \Rightarrow \texttt{AssertionError}", color=C_RED, font_size=20).move_to([3.15, -1.95, 0.0])

                self.play(
                    FadeIn(ok_g, shift=RIGHT * 0.10),
                    FadeIn(bad_g, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            ch1_all = VGroup(t1, t3, lock_box, ok_g, bad_g)

        # -------------------------------------------------------------------
        # CHAPTER 2: The Fixed-Budget Stopping Loop
        # -------------------------------------------------------------------
        with self.chapter(
            "The Fixed-Budget Stopping Loop",
            "Step up to max_steps, break on first loss <= target_loss, and emit a structured verdict.",
            slug="ch2_budget_loop",
        ):
            with self.microbeat("f1_2a_loop"):
                hdr2 = MathTex(r"\text{Fixed-Budget Loop: First Step } \le \texttt{target\_loss}", font_size=31, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                steps_row = VGroup(
                    make_gate_box(r"\text{Step 1}", r"1.85", color=C_BLUE, width=1.45, height=0.80),
                    make_gate_box(r"\text{Step 2}", r"1.12", color=C_BLUE, width=1.45, height=0.80),
                    make_gate_box(r"\cdots", r"\text{update}", color=C_GREY, width=1.25, height=0.80),
                    make_gate_box(r"\text{Step } k", r"0.23 \le 0.25", color=C_GREEN, width=1.85, height=0.80),
                ).arrange(RIGHT, buff=0.58).move_to([0.0, 1.55, 0.0])
                s_arrs = VGroup(*[
                    Arrow(steps_row[i].get_right(), steps_row[i + 1].get_left(), buff=0.06, color=C_SILVER, stroke_width=2.1)
                    for i in range(3)
                ])

                self.play(
                    FadeOut(ch1_all),
                    LaggedStart(*[FadeIn(b, shift=UP * 0.10) for b in steps_row], lag_ratio=0.12),
                    LaggedStart(*[GrowArrow(a) for a in s_arrs], lag_ratio=0.12),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("f1_2b_stop"):
                stop_box = _yellow_pill(r"\texttt{loss <= target\_loss} \;\Rightarrow\; \texttt{hit\_step = step; break}", font_size=19).move_to([0.0, 0.15, 0.0])

                self.play(
                    FadeIn(stop_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.36, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("f1_2c_verdict"):
                verd = _code_card(
                    [
                        (r"\texttt{\{'passed': True,}", C_GREEN),
                        (r"\texttt{\ 'steps\_to\_target': hit\_step,}", C_YELLOW),
                        (r"\texttt{\ 'final\_loss': losses[-1],}", C_TEAL),
                        (r"\texttt{\ 'curve': losses\}}", C_BLUE),
                    ],
                    border_color=C_GREEN,
                    font_size=20,
                ).move_to([0.0, -1.60, 0.0])

                self.play(
                    FadeIn(verd, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            ch2_all = VGroup(steps_row, s_arrs, stop_box, verd)

        # -------------------------------------------------------------------
        # CHAPTER 3: Head-to-Head Race on an Ill-Conditioned Task
        # -------------------------------------------------------------------
        with self.chapter(
            "Head-to-Head Race: Muon vs AdamW",
            "On a rotated 1000x-conditioned task, Muon reaches target 0.25 in far fewer steps than AdamW.",
            slug="ch3_muon_vs_adamw",
        ):
            with self.microbeat("f1_3a_task"):
                hdr3 = MathTex(r"\text{Rotated Ill-Conditioned Race } (\kappa = 10^3)", font_size=32, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                task_eq = _code_box(
                    r"X = (Z \cdot \text{logspace}(-1.5, 1.5))\, Q^{\top}, \quad Q^{\top} Q = I",
                    color=C_GOLD,
                    font_size=21,
                ).move_to([0.0, 2.05, 0.0])

                ax_r = Axes(
                    x_range=[0, 40, 10],
                    y_range=[0.0, 2.8, 0.5],
                    x_length=7.0,
                    y_length=3.15,
                    axis_config={"color": C_DIM, "stroke_width": 1.5, "include_tip": False},
                ).move_to([-1.65, -0.55, 0.0])
                xl = MathTex(r"\text{Steps}", font_size=19, color=C_SILVER).next_to(ax_r, DOWN, buff=0.12)
                yl = MathTex(r"\text{Loss}", font_size=19, color=C_SILVER).next_to(ax_r, LEFT, buff=0.12)
                tgt_line = DashedLine(ax_r.c2p(0, 0.25), ax_r.c2p(40, 0.25), color=C_YELLOW, stroke_width=2.0)
                tgt_lbl = MathTex(r"\text{target}=0.25", font_size=18, color=C_YELLOW).next_to(tgt_line, RIGHT, buff=0.10)

                self.play(
                    FadeOut(ch2_all),
                    FadeIn(task_eq, shift=UP * 0.08),
                    Create(ax_r),
                    FadeIn(xl, yl),
                    Create(tgt_line),
                    FadeIn(tgt_lbl),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("f1_3b_race"):
                xs_a = list(range(1, 41))
                ys_a = [2.55 * math.exp(-0.048 * s) + 0.14 for s in xs_a]
                xs_m = list(range(1, 15))
                ys_m = [2.55 * math.exp(-0.185 * s) + 0.05 for s in xs_m]
                ys_m[-1] = 0.23

                pts_a = [ax_r.c2p(x, y) for x, y in zip(xs_a, ys_a)]
                pts_m = [ax_r.c2p(x, y) for x, y in zip(xs_m, ys_m)]
                c_adam = VGroup(*[Line(pts_a[i], pts_a[i + 1], color=C_RED, stroke_width=2.6) for i in range(len(pts_a) - 1)])
                c_muon = VGroup(*[Line(pts_m[i], pts_m[i + 1], color=C_TEAL, stroke_width=3.2) for i in range(len(pts_m) - 1)])
                hit_dot = Dot(pts_m[-1], color=C_YELLOW, radius=0.09)
                hit_lbl = MathTex(r"\text{Muon hits } \le 0.25!", font_size=19, color=C_YELLOW).next_to(hit_dot, UP + RIGHT, buff=0.10)
                adam_lbl = MathTex(r"\text{AdamW}", font_size=19, color=C_RED).next_to(pts_a[-1], UP, buff=0.10)

                self.play(
                    Create(c_adam),
                    Create(c_muon),
                    FadeIn(hit_dot, hit_lbl, adam_lbl),
                    run_time=self.cue_time(0.78, lo=0.42, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("f1_3c_why"):
                why_card = _code_card(
                    [
                        (r"\text{AdamW: diagonal precond.}", C_RED),
                        (r"\text{Struggles on rotated } Q^{\top}", C_SILVER),
                        (r"\text{Muon: NS-5 orthogonalize}", C_TEAL),
                        (r"\text{Rotation-invariant steps!}", C_GREEN),
                    ],
                    border_color=C_TEAL,
                    font_size=18,
                ).move_to([4.15, -0.35, 0.0])

                self.play(
                    FadeIn(why_card, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.72, lo=0.36, hi=1.55),
                    rate_func=smooth,
                )

            ch3_all = VGroup(task_eq, ax_r, xl, yl, tgt_line, tgt_lbl, c_adam, c_muon, hit_dot, hit_lbl, adam_lbl, why_card)

        # -------------------------------------------------------------------
        # CHAPTER 4: Harness Code and Arena Takeaway
        # -------------------------------------------------------------------
        with self.chapter(
            "Harness Code & Arena Takeaway",
            "Twelve lines enforce parameter parity and cleanly separate pure optimizer gains.",
            slug="ch4_code_takeaway",
        ):
            with self.microbeat("f1_4a_code"):
                hdr4 = MathTex(r"\texttt{run\_track3\_budget(model, expected\_params, ...)}", font_size=28, color=C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                card = _code_card(
                    [
                        (r"\texttt{n\_params = sum(p.numel() for p in model.parameters())}", C_BLUE),
                        (r"\texttt{assert n\_params == expected\_params}", C_RED),
                        (r"\texttt{for step in range(1, max\_steps + 1):}", C_SILVER),
                        (r"\texttt{\ \ loss = step\_fn(model, step); losses.append(round(float(loss), 4))}", C_TEAL),
                        (r"\texttt{\ \ if float(loss) <= target\_loss: hit\_step = step; break}", C_YELLOW),
                    ],
                    border_color=C_TEAL,
                    font_size=17,
                ).move_to([0.0, 1.55, 0.0])

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(card.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.10) for ln in card.lines], lag_ratio=0.14),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("f1_4b_metrics"):
                sbar = _speed_bar(
                    r"\text{Frozen 1280-Param Race (Steps to Loss } \le 0.25\text{)}",
                    r"40\text{ steps (AdamW cap)}",
                    r"14\text{ steps (Muon, }2.9\times\text{ fewer)}",
                    40.0,
                    14.0,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=4.6,
                ).move_to([-0.65, -0.55, 0.0])

                self.play(
                    FadeIn(sbar, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("f1_4c_verdict"):
                triad = VGroup(
                    _code_box(r"\text{1. Frozen Params}", color=C_BLUE, font_size=20),
                    _code_box(r"\text{2. Exact Target Stop}", color=C_GOLD, font_size=20),
                    _code_box(r"\text{3. Pure Optimizer Signal}", color=C_GREEN, font_size=20),
                ).arrange(RIGHT, buff=0.32).move_to([0.0, -2.25, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(t, shift=UP * 0.10) for t in triad], lag_ratio=0.14),
                    run_time=self.cue_time(0.72, lo=0.36, hi=1.55),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:f2 - Track 1 8xH100 Speedrun Ruleset & p < 0.01 One-Sided t-Test Verifier
# ===========================================================================
class Step11F2(BeatScene):
    step_id = "13:f2"
    step_title = "Track 1 8xH100 Speedrun Ruleset and p < 0.01 One-Sided t-Test Verifier"

    NARRATION = [
        # Chapter 1: Why One Lucky Run Does Not Set a Record
        {
            "id": "f2_1a_noise",
            "narration": "Training GPT two on FineWeb carries natural run to run variance of roughly zero point zero zero two nats around the three point two eight threshold.",
            "pause": 0.25,
        },
        {
            "id": "f2_1b_cherry",
            "narration": "A single lucky seed dipping below three point two eight proves nothing, because a weaker model centered above target can still get lucky once.",
            "pause": 0.25,
        },
        {
            "id": "f2_1c_hyp",
            "narration": "Official Track one rules therefore require a one sided Student t test rejecting mu at least three point two eight at significance p less than zero point zero one.",
            "pause": 0.35,
        },
        # Chapter 2: Computing the One-Sided t-Statistic and p-Value
        {
            "id": "f2_2a_stats",
            "narration": "Given n independent runs in float sixty four, the verifier computes sample mean, unbiased standard deviation, and standard error over root n.",
            "pause": 0.25,
        },
        {
            "id": "f2_2b_tstat",
            "narration": "Subtracting target three point two eight from the mean and dividing by standard error gives the t statistic measuring margin in standard error units.",
            "pause": 0.25,
        },
        {
            "id": "f2_2c_cdf",
            "narration": "Integrating the Student t density up to t with n minus one degrees of freedom gives the exact one sided p value via Simpson integration with zero SciPy dependency.",
            "pause": 0.35,
        },
        # Chapter 3: Verifying Real 80-Run Record #18 vs Noisy Submissions
        {
            "id": "f2_3a_rec18",
            "narration": "Running our verifier on the real eighty run FineWeb log from Record eighteen produces mean 3.27914 and standard deviation 0.00191.",
            "pause": 0.25,
        },
        {
            "id": "f2_3b_pass",
            "narration": "Across eighty runs that margin yields t equal to negative 4.015 and p equal to six point seven times ten to the minus five, passing cleanly.",
            "pause": 0.25,
        },
        {
            "id": "f2_3c_noisy",
            "narration": "By contrast, a noisy four run sample averaging 3.27975 gives p equal to zero point three nine four and is rejected immediately.",
            "pause": 0.35,
        },
        # Chapter 4: Complete Ruleset Guards and Official Acceptance
        {
            "id": "f2_4a_gates",
            "narration": "Statistical proof pairs with hard engineering rules: every entry must pass mean under target, p under zero point zero one, positive timed steps, and clean compiler flags.",
            "pause": 0.25,
        },
        {
            "id": "f2_4b_disq",
            "narration": "Even Record eighteen's eighty run log is disqualified instantly if it enables banned torch inductor flags or reports zero timed steps.",
            "pause": 0.25,
        },
        {
            "id": "f2_4c_summary",
            "narration": "With rigorous hypothesis testing and strict fairness guards, every NanoGPT speedrun milestone from forty five minutes to 39.9 seconds stands on airtight evidence.",
            "pause": 0.45,
        },
    ]

    RECORD18_LOSSES = [
        3.2798, 3.2804, 3.2837, 3.2808, 3.2782, 3.2801, 3.2830, 3.2825, 3.2777, 3.2769,
        3.2834, 3.2832, 3.2753, 3.2809, 3.2778, 3.2801, 3.2799, 3.2804, 3.2765, 3.2792,
        3.2786, 3.2792, 3.2801, 3.2762, 3.2803, 3.2784, 3.2792, 3.2791, 3.2769, 3.2790,
        3.2784, 3.2775, 3.2830, 3.2785, 3.2753, 3.2805, 3.2766, 3.2766, 3.2781, 3.2819,
        3.2754, 3.2827, 3.2803, 3.2784, 3.2802, 3.2794, 3.2765, 3.2780, 3.2782, 3.2780,
        3.2816, 3.2790, 3.2771, 3.2791, 3.2768, 3.2781, 3.2794, 3.2798, 3.2785, 3.2804,
        3.2777, 3.2765, 3.2796, 3.2780, 3.2803, 3.2793, 3.2793, 3.2788, 3.2797, 3.2780,
        3.2799, 3.2813, 3.2803, 3.2768, 3.2803, 3.2796, 3.2800, 3.2796, 3.2783, 3.2780,
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Why One Lucky Run Does Not Set a Record
        # -------------------------------------------------------------------
        with self.chapter(
            "Why One Lucky Run Does Not Set a Record",
            "Run-to-run seed noise (~0.002 nats) demands a one-sided t-test at p < 0.01.",
            slug="ch1_lucky_run",
        ):
            with self.microbeat("f2_1a_noise"):
                hdr = MathTex(r"\text{Track 1 Speedrun Ruleset \& } p < 0.01 \text{ t-Test}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))
                self.set_shape_badge(r"\text{Target: } \mu < 3.28,\; p < 0.01", color=C_GOLD, run_time=self.cue_time(0.16, lo=0.14, hi=0.22))

                ax1 = Axes(
                    x_range=[3.274, 3.286, 0.002],
                    y_range=[0.0, 1.2, 0.5],
                    x_length=9.6,
                    y_length=2.20,
                    axis_config={"color": C_DIM, "stroke_width": 1.5, "include_tip": False},
                ).move_to([0.0, 0.95, 0.0])
                t_line = DashedLine(ax1.c2p(3.280, 0.0), ax1.c2p(3.280, 1.15), color=C_YELLOW, stroke_width=2.2)
                t_lbl = MathTex(r"\text{target } 3.2800", font_size=20, color=C_YELLOW).next_to(t_line, UP, buff=0.10)

                sample_xs = [3.2772, 3.2788, 3.2796, 3.2805, 3.2812, 3.2818, 3.2824, 3.2833]
                dots = VGroup(*[
                    Dot(ax1.c2p(xv, 0.22 + 0.08 * (i % 3)), color=C_TEAL if xv < 3.28 else C_RED, radius=0.075)
                    for i, xv in enumerate(sample_xs)
                ])
                xl1 = MathTex(r"\text{FineWeb val\_loss (}\sigma \approx 0.002\text{)}", font_size=19, color=C_SILVER).next_to(ax1, DOWN, buff=0.12)

                self.play(
                    Create(ax1),
                    Create(t_line),
                    FadeIn(t_lbl, xl1),
                    LaggedStart(*[FadeIn(d, scale=0.6) for d in dots], lag_ratio=0.08),
                    run_time=self.cue_time(0.76, lo=0.38, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("f2_1b_cherry"):
                xs_b = np.linspace(3.2745, 3.2855, 70)
                mu_bad, sig_bad = 3.2810, 0.0019
                ys_b = [0.95 * math.exp(-0.5 * ((x - mu_bad) / sig_bad) ** 2) for x in xs_b]
                b_pts = [ax1.c2p(float(x), y) for x, y in zip(xs_b, ys_b)]
                bell = VGroup(*[Line(b_pts[i], b_pts[i + 1], color=C_RED, stroke_width=2.4) for i in range(len(b_pts) - 1)])

                lucky_ring = Rectangle(width=0.30, height=0.30, color=C_YELLOW, stroke_width=2.0).move_to(dots[0].get_center())
                lucky_lbl = MathTex(r"\text{Lucky seed } (3.277) \text{ from } \mu=3.281!", font_size=19, color=C_RED).move_to([-2.95, 1.95, 0.0])

                self.play(
                    Create(bell),
                    Create(lucky_ring),
                    FadeIn(lucky_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("f2_1c_hyp"):
                h0 = _code_box(r"H_0:\; \mu \ge 3.28 \text{ (not beaten)}", color=C_RED, font_size=21)
                h1 = _code_box(r"H_1:\; \mu < 3.28 \text{ (true record)}", color=C_GREEN, font_size=21)
                al = _yellow_pill(r"\text{Reject } H_0 \iff p < 0.01", font_size=20)
                hyps = VGroup(h0, h1, al).arrange(RIGHT, buff=0.32).move_to([0.0, -1.75, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(h, shift=UP * 0.10) for h in hyps], lag_ratio=0.14),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            ch1_all = VGroup(ax1, t_line, t_lbl, dots, xl1, bell, lucky_ring, lucky_lbl, hyps)

        # -------------------------------------------------------------------
        # CHAPTER 2: Computing the One-Sided t-Statistic and p-Value
        # -------------------------------------------------------------------
        with self.chapter(
            "One-Sided t-Statistic & Exact Student-t CDF",
            "Compute mean, unbiased std, SE, t-stat, and left-tail area P(T <= t) via Simpson rule.",
            slug="ch2_ttest_math",
        ):
            with self.microbeat("f2_2a_stats"):
                hdr2 = MathTex(r"\text{One-Sample Student } t\text{-Test (Zero SciPy)}", font_size=32, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                s1 = _code_box(r"\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i", color=C_BLUE, font_size=22)
                s2 = _code_box(r"s = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2}", color=C_TEAL, font_size=22)
                s3 = _code_box(r"\text{SE} = \frac{s}{\sqrt{n}}", color=C_GOLD, font_size=22)
                stat_row = VGroup(s1, s2, s3).arrange(RIGHT, buff=0.34).move_to([0.0, 1.80, 0.0])

                self.play(
                    FadeOut(ch1_all),
                    LaggedStart(*[FadeIn(s, shift=UP * 0.10) for s in stat_row], lag_ratio=0.14),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("f2_2b_tstat"):
                t_box = _code_box(
                    r"t = \frac{\bar{x} - 3.28}{\max(\text{SE},\; 10^{-12})}, \qquad \text{df} = n - 1",
                    color=C_YELLOW,
                    font_size=24,
                    pad_x=0.44,
                    pad_y=0.26,
                ).move_to([-2.75, -0.35, 0.0])
                t_note = MathTex(r"\bar{x} < 3.28 \;\Rightarrow\; t < 0 \text{ (left tail)}", font_size=20, color=C_TEAL).next_to(t_box, DOWN, buff=0.22)

                self.play(
                    FadeIn(t_box, shift=RIGHT * 0.10),
                    FadeIn(t_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("f2_2c_cdf"):
                ax_t = Axes(
                    x_range=[-5.0, 5.0, 2.0],
                    y_range=[0.0, 0.45, 0.2],
                    x_length=5.30,
                    y_length=2.40,
                    axis_config={"color": C_DIM, "stroke_width": 1.4, "include_tip": False},
                ).move_to([3.05, -0.65, 0.0])

                df_demo = 12
                us = np.linspace(-4.8, 4.8, 96)
                t_pts = [ax_t.c2p(float(u), _student_t_pdf(float(u), df_demo)) for u in us]
                t_curve = VGroup(*[Line(t_pts[i], t_pts[i + 1], color=C_BLUE, stroke_width=2.5) for i in range(len(t_pts) - 1)])

                t_cut = -2.2
                tail_us = np.linspace(-4.8, t_cut, 32)
                poly_pts = [ax_t.c2p(-4.8, 0.0)] + [ax_t.c2p(float(u), _student_t_pdf(float(u), df_demo)) for u in tail_us] + [ax_t.c2p(t_cut, 0.0)]
                tail_poly = Polygon(*poly_pts, fill_color=C_TEAL, fill_opacity=0.65, stroke_color=C_TEAL, stroke_width=1.2)
                cut_line = DashedLine(ax_t.c2p(t_cut, 0.0), ax_t.c2p(t_cut, 0.36), color=C_YELLOW, stroke_width=2.0)
                p_lbl = MathTex(r"p = P(T \le t)", font_size=20, color=C_TEAL).move_to([1.95, 0.25, 0.0])
                simp_lbl = MathTex(r"\text{Simpson rule (400 steps)}", font_size=18, color=C_SILVER).next_to(ax_t, DOWN, buff=0.14)

                self.play(
                    Create(ax_t),
                    Create(t_curve),
                    FadeIn(tail_poly),
                    Create(cut_line),
                    FadeIn(p_lbl, simp_lbl),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            ch2_all = VGroup(stat_row, t_box, t_note, ax_t, t_curve, tail_poly, cut_line, p_lbl, simp_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 3: Verifying Real 80-Run Record #18 vs Noisy Submissions
        # -------------------------------------------------------------------
        with self.chapter(
            "Real 80-Run Record #18 vs Noisy 4-Run Log",
            "Record #18 passes with t = -4.015 and p = 6.72e-5; a noisy 4-run sample fails at p = 0.394.",
            slug="ch3_record18_check",
        ):
            with self.microbeat("f2_3a_rec18"):
                hdr3 = MathTex(r"\text{Live Check: Real 80-Run Record \#18 Log}", font_size=32, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                # Build exact histogram bins from RECORD18_LOSSES
                edges = np.linspace(3.2750, 3.2840, 10)
                counts = [0] * (len(edges) - 1)
                for v in self.RECORD18_LOSSES:
                    idx = min(len(counts) - 1, max(0, int((v - edges[0]) / (edges[1] - edges[0]))))
                    counts[idx] += 1
                max_c = max(counts)

                ax_h = Axes(
                    x_range=[3.275, 3.284, 0.002],
                    y_range=[0, max_c + 3, 5],
                    x_length=6.4,
                    y_length=2.85,
                    axis_config={"color": C_DIM, "stroke_width": 1.5, "include_tip": False},
                ).move_to([-2.25, 0.40, 0.0])

                h_bars = VGroup()
                for i, c in enumerate(counts):
                    x_l, x_r = float(edges[i]), float(edges[i + 1])
                    p_bl = ax_h.c2p(x_l, 0)
                    p_tr = ax_h.c2p(x_r, c)
                    w = max(0.05, (p_tr[0] - p_bl[0]) - 0.05)
                    h = max(0.04, p_tr[1] - p_bl[1])
                    col = C_TEAL if (x_l + x_r) / 2.0 < 3.280 else C_BLUE
                    rect = Rectangle(
                        width=w,
                        height=h,
                        fill_color=lerp_hex("#000000", col, 0.50),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.4,
                    ).move_to([(p_bl[0] + p_tr[0]) / 2.0, (p_bl[1] + p_tr[1]) / 2.0, 0.0])
                    h_bars.add(rect)

                mu_line = DashedLine(ax_h.c2p(3.27914, 0), ax_h.c2p(3.27914, max_c + 2), color=C_GREEN, stroke_width=2.2)
                tg_line = DashedLine(ax_h.c2p(3.28000, 0), ax_h.c2p(3.28000, max_c + 2), color=C_YELLOW, stroke_width=2.2)
                mu_l = MathTex(r"\bar{x}=3.27914", font_size=18, color=C_GREEN).next_to(mu_line, UP, buff=0.06).shift(LEFT * 0.72)
                tg_l = MathTex(r"3.2800", font_size=18, color=C_YELLOW).next_to(tg_line, UP, buff=0.06).shift(RIGHT * 0.42)
                h_cap = MathTex(r"\text{Record \#18: } n=80,\; s=0.00191", font_size=19, color=C_SILVER).next_to(ax_h, DOWN, buff=0.14)

                self.play(
                    FadeOut(ch2_all),
                    Create(ax_h),
                    LaggedStart(*[FadeIn(b, shift=UP * 0.06) for b in h_bars], lag_ratio=0.06),
                    Create(mu_line),
                    Create(tg_line),
                    FadeIn(mu_l, tg_l, h_cap),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("f2_3b_pass"):
                pass_card = _code_card(
                    [
                        (r"\text{Record \#18 (n = 80)}", C_GREEN),
                        (r"\bar{x} = 3.27914,\; \text{SE} = 0.000214", C_WHITE),
                        (r"t = -4.015,\; p = 6.72 \times 10^{-5}", C_TEAL),
                        (r"\text{VERDICT: ACCEPTED}", C_GREEN),
                    ],
                    border_color=C_GREEN,
                    font_size=19,
                ).move_to([3.65, 1.05, 0.0])

                self.play(
                    FadeIn(pass_card, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("f2_3c_noisy"):
                fail_card = _code_card(
                    [
                        (r"\text{Noisy Sample (n = 4)}", C_RED),
                        (r"[3.278,\; 3.282,\; 3.279,\; 3.280]", C_SILVER),
                        (r"\bar{x} = 3.27975,\; t = -0.293,\; p = 0.394", C_GOLD),
                        (r"\text{VERDICT: REJECTED } (p \ge 0.01)", C_RED),
                    ],
                    border_color=C_RED,
                    font_size=18,
                ).move_to([3.65, -1.45, 0.0])

                self.play(
                    FadeIn(fail_card, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            ch3_all = VGroup(ax_h, h_bars, mu_line, tg_line, mu_l, tg_l, h_cap, pass_card, fail_card)

        # -------------------------------------------------------------------
        # CHAPTER 4: Complete Ruleset Guards and Official Acceptance
        # -------------------------------------------------------------------
        with self.chapter(
            "Complete Ruleset Guards & Official Proof",
            "Four AND-gated checks enforce statistical rigor and ban illicit compiler shortcuts.",
            slug="ch4_ruleset_guards",
        ):
            with self.microbeat("f2_4a_gates"):
                hdr4 = MathTex(r"\text{Official Track 1 Acceptance: 4 Hard Gates}", font_size=32, color=C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.38))

                gates = VGroup(
                    make_gate_box(r"\bar{x} < 3.28", r"\text{mean target}", color=C_BLUE, width=2.55, height=0.86),
                    make_gate_box(r"p < 0.01", r"\text{one-sided } t", color=C_TEAL, width=2.55, height=0.86),
                    make_gate_box(r"\text{steps} > 0", r"\texttt{timed\_steps}", color=C_GOLD, width=2.55, height=0.86),
                    make_gate_box(r"\text{Clean Flags}", r"\text{no banned ind.}", color=C_GREEN, width=2.70, height=0.86),
                ).arrange(RIGHT, buff=0.26).move_to([0.0, 1.55, 0.0])

                self.play(
                    FadeOut(ch3_all),
                    LaggedStart(*[FadeIn(g, shift=UP * 0.10) for g in gates], lag_ratio=0.12),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("f2_4b_disq"):
                dq1 = _code_box(r"\texttt{uses\_banned\_inductor\_flags=True} \;\Rightarrow\; \text{DISQUALIFIED}", color=C_RED, font_size=20).move_to([0.0, 0.05, 0.0])
                dq2 = _code_box(r"\texttt{timed\_steps=0} \;\Rightarrow\; \text{DISQUALIFIED}", color=C_RED, font_size=20).move_to([0.0, -0.85, 0.0])

                self.play(
                    FadeIn(dq1, shift=RIGHT * 0.10),
                    FadeIn(dq2, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.38, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("f2_4c_summary"):
                arc = _speed_bar(
                    r"\text{Verified 8}\times\text{H100 NanoGPT Speedrun Arc (p < 0.01)}",
                    r"45.0\text{m (2024 GPT-2 baseline)}",
                    r"0.665\text{m (39.9s Record \#92)}",
                    45.0,
                    0.665,
                    old_color=C_RED,
                    new_color=C_YELLOW,
                    max_w=4.6,
                ).move_to([-0.55, -2.25, 0.0])

                self.play(
                    FadeIn(arc, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.36, hi=1.55),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)
