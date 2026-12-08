"""Video 7 (Let's build GPT) — Grant Sanderson x Karpathy 3b1b Manim CE 0.22.1 scenes.

Polished pilot scenes with 4 player chapters + 1-sentence TTS-synced microbeats:
  - Step7C4 (7:c4): BeatMovingCameraScene — 17 one-sentence cues in 4 chapters on
    tokens ['s', 'p', 'e', 'a'] with Grant's attention colors (Q=Yellow, K=Teal, V=Red),
    exact seed=1337 PyTorch numbers, unified Computer Modern MathTex numerals,
    live rotating dot-product physics, unclipped MovingCameraScene zoom-in,
    largest-remainder softmax weights summing to 1.00 identically, private x -> W_V -> V,
    and Row 3 of W visibly feeding the weighted Value arcs into out_3.
  - Step7D1 (7:d1): Beat3DScene — 13 one-sentence cues in 4 chapters on tokens
    ['s', 'e', 'e', 'k'] (ids 57, 43, 43, 49), live permuting unordered set -> ordered
    sequence snap, lookup arrows from token & position tables, x_1 != x_2 preview,
    exact-coordinate 3D ThreeDAxes split with live ambient orbit & camera-facing labels,
    gridded (T, C) 3D batch broadcast slabs, and all 65 sharp-corner vocab logit bars.
"""
from __future__ import annotations

import numpy as np
from manim import (
    DEGREES,
    DOWN,
    LEFT,
    RIGHT,
    UL,
    UP,
    UR,
    Arrow,
    Arrow3D,
    Axes,
    Create,
    CurvedArrow,
    DashedLine,
    DashedVMobject,
    DecimalNumber,
    Dot,
    FadeIn,
    FadeOut,
    GrowArrow,
    GrowFromEdge,
    Indicate,
    LaggedStart,
    Line,
    MathTex,
    Prism,
    Rectangle,
    ShowPassingFlash,
    Succession,
    SurroundingRectangle,
    Text,
    ThreeDAxes,
    TransformFromCopy,
    VGroup,
    ValueTracker,
    Write,
    always_redraw,
    smooth,
)

from style_3b1b import (
    AttentionGrid,
    Beat3DScene,
    BeatMovingCameraScene,
    C_BLUE,
    C_DIM,
    C_GOLD,
    C_GREEN,
    C_GREEN_D,
    C_GREY,
    C_RED,
    C_SILVER,
    C_TEAL,
    C_WHITE,
    C_YELLOW,
    FONT_SANS,
    heatmap_color,
    largest_remainder_round,
    lerp_hex,
    make_gate_box,
    make_numeric_vector,
    make_token_chip,
    make_vector_column,
)


# ===========================================================================
# 7:c4 — Self-Attention: Q (Yellow), K (Teal), V (Red), Zoom, Mask, Softmax
# ===========================================================================
class Step7C4(BeatMovingCameraScene):
    step_id = "7:c4"
    step_title = "Version 4: affinities from queries and keys"

    NARRATION = [
        # Chapter 1: Why Q & K
        {
            "id": "b1a_uniform",
            "narration": "So far, every token averaged its past uniformly.",
            "pause": 0.25,
        },
        {
            "id": "b1b_vowel",
            "narration": "But a vowel might specifically care about the consonants before it.",
            "pause": 0.35,
        },
        {
            "id": "b2a_data_dep",
            "narration": "We want those weights to depend on the data itself.",
            "pause": 0.20,
        },
        {
            "id": "b2b_query",
            "narration": "So each token emits two vectors: first, a query, which asks what am I looking for?",
            "pause": 0.22,
        },
        {
            "id": "b2c_key",
            "narration": "And second, a key, which advertises what I contain.",
            "pause": 0.40,
        },
        # Chapter 2: Dot Product
        {
            "id": "b3a_dot_intro",
            "narration": "To score how well a query matches a key, we take their dot product.",
            "pause": 0.20,
        },
        {
            "id": "b3b_rotate",
            "narration": "Point them together and the score climbs, point them apart and it drops negative.",
            "pause": 0.35,
        },
        {
            "id": "b4a_grid",
            "narration": "Doing this for every pair gives a square grid of raw affinities.",
            "pause": 0.25,
        },
        {
            "id": "b4b_zoom",
            "narration": "Zooming into one entry shows those element by element products adding up.",
            "pause": 0.45,
        },
        # Chapter 3: Mask & Softmax
        {
            "id": "b5a_no_peek",
            "narration": "Of course, tokens still cannot peek ahead into the future.",
            "pause": 0.20,
        },
        {
            "id": "b5b_mask_inf",
            "narration": "So we mask every future entry to minus infinity.",
            "pause": 0.35,
        },
        {
            "id": "b6a_exp_zero",
            "narration": "Softmax across each row turns minus infinity to zero.",
            "pause": 0.20,
        },
        {
            "id": "b6b_norm_one",
            "narration": "And it normalizes the past into positive weights that sum to one.",
            "pause": 0.45,
        },
        # Chapter 4: Value Blend
        {
            "id": "b7a_private_x",
            "narration": "One last piece: think of x as a token's private internal state.",
            "pause": 0.20,
        },
        {
            "id": "b7b_shared_v",
            "narration": "While v, its value vector, is what it actually shares if you find it interesting.",
            "pause": 0.35,
        },
        {
            "id": "b8a_gather",
            "narration": "Multiplying those attention weights by the value vectors gathers a custom blend of the past.",
            "pause": 0.20,
        },
        {
            "id": "b8b_result",
            "narration": "Every token now chooses what to pull forward, shaped purely by the data.",
            "pause": 0.50,
        },
    ]

    def construct(self) -> None:
        # Exact torch.manual_seed(1337) 4-dim slices from steps/v07.py c4
        tokens = ["'s'", "'p'", "'e'", "'a'"]
        roles = ["consonant", "consonant", "vowel", "vowel"]
        q_vals = np.array(
            [
                [-0.66, 0.03, 0.01, -0.70],
                [-0.39, 0.82, -0.70, 0.10],
                [0.22, -0.35, 0.00, 0.42],
                [0.90, -0.13, 0.55, 0.43],
            ],
            dtype=float,
        )
        k_vals = np.array(
            [
                [0.12, -0.30, 0.36, 1.18],
                [-0.54, -0.56, -0.08, 1.29],
                [-0.37, -0.47, -0.22, -0.80],
                [-0.31, 0.08, -0.12, -0.71],
            ],
            dtype=float,
        )
        v_vals = np.array(
            [
                [-0.16, 0.88, 0.16, -0.78],
                [0.83, -0.81, -0.32, 0.52],
                [0.60, -0.25, -0.62, 0.41],
                [0.67, -0.71, -0.61, 0.43],
            ],
            dtype=float,
        )

        # Exact matrix math: wei = Q @ K.T, causal softmax along dim=-1
        raw_scores = q_vals @ k_vals.T
        probs = np.zeros_like(raw_scores)
        disp_probs: list[list[float]] = []
        for r in range(4):
            valid = raw_scores[r, : r + 1]
            ex = np.exp(valid - np.max(valid))
            row_p = ex / ex.sum()
            probs[r, : r + 1] = row_p
            # Largest-remainder 2-decimal rounding so every row sums to 1.00 identically
            disp_probs.append(largest_remainder_round(row_p.tolist(), decimals=2, target_sum=1.0))
        out3 = probs[3] @ v_vals

        # -------------------------------------------------------------------
        # CHAPTER 1: Why Q & K
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Q & K",
            "Uniform past averaging ignores what a token wants, so each token emits a Query and a Key.",
            slug="ch1_why_qk",
        ):
            # Cue 1a: Uniform 0.25 baseline
            with self.microbeat("b1a_uniform"):
                hdr1a = MathTex(
                    r"\text{out}_3",
                    r"=",
                    r"0.25\,x_0 + 0.25\,x_1 + 0.25\,x_2 + 0.25\,x_3",
                    font_size=33,
                )
                hdr1a[0].set_color(C_WHITE)
                hdr1a[1].set_color(C_GREY)
                hdr1a[2].set_color(C_SILVER)
                self.set_header(hdr1a, y=3.36, run_time=self.cue_time(0.24, lo=0.35, hi=0.60))
                self.set_shape_badge(
                    r"\text{uniform } \tfrac{1}{t+1}",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.25, hi=0.45),
                )

                x_spread = [-3.90, -1.30, 1.30, 3.90]
                tok_chips = VGroup()
                role_tags = VGroup()
                uni_bars = VGroup()
                uni_lbls = VGroup()
                base_y = -0.95

                for i, tok in enumerate(tokens):
                    chip = make_token_chip(tok, rf"t_{i}", color=C_SILVER, width=0.92, height=0.48)
                    chip.move_to([x_spread[i], 1.32, 0])
                    tok_chips.add(chip)

                    bar = Rectangle(
                        width=0.92,
                        height=0.82,
                        fill_color=lerp_hex("#0E141E", C_SILVER, 0.26),
                        fill_opacity=1.0,
                        stroke_color=C_SILVER,
                        stroke_width=1.4,
                    )
                    bar.move_to([x_spread[i], base_y + 0.41, 0])
                    uni_bars.add(bar)

                    ul = MathTex("0.25", font_size=23, color=C_SILVER)
                    ul.next_to(bar, UP, buff=0.12)
                    uni_lbls.add(ul)

                    r_col = C_TEAL if roles[i] == "consonant" else (C_YELLOW if i == 3 else C_GREY)
                    rt = Text(roles[i], font=FONT_SANS, font_size=16, color=r_col)
                    rt.move_to([x_spread[i], base_y - 0.36, 0])
                    role_tags.add(rt)

                uni_base = Line([-4.80, base_y, 0], [4.80, base_y, 0], color=C_DIM, stroke_width=1.6)

                self.play(
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.14) for c in tok_chips], lag_ratio=0.14),
                    Create(uni_base),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in uni_bars], lag_ratio=0.16),
                    LaggedStart(*[FadeIn(l, shift=UP * 0.08) for l in uni_lbls], lag_ratio=0.16),
                    run_time=self.cue_time(0.94, lo=1.40, hi=3.60, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 1b: Vowel 'a' specifically cares about preceding consonants
            with self.microbeat("b1b_vowel"):
                a_frame = SurroundingRectangle(tok_chips[3], color=C_YELLOW, buff=0.07, stroke_width=2.2)
                c0_frame = SurroundingRectangle(tok_chips[0], color=C_TEAL, buff=0.06, stroke_width=1.9)
                c1_frame = SurroundingRectangle(tok_chips[1], color=C_TEAL, buff=0.06, stroke_width=1.9)

                seek_arc_0 = CurvedArrow(
                    tok_chips[3].box.get_top() + UP * 0.34,
                    tok_chips[0].box.get_top() + UP * 0.34,
                    angle=0.42,
                    color=C_YELLOW,
                    stroke_width=2.8,
                    tip_length=0.18,
                )
                seek_arc_1 = CurvedArrow(
                    tok_chips[3].box.get_top() + UP * 0.32 + LEFT * 0.12,
                    tok_chips[1].box.get_top() + UP * 0.32 + RIGHT * 0.08,
                    angle=0.38,
                    color=C_TEAL,
                    stroke_width=2.5,
                    tip_length=0.17,
                )
                gap_note = Text(
                    "Vowel 'a' wants preceding consonants, not a flat 0.25 average",
                    font=FONT_SANS,
                    font_size=19,
                    color=C_YELLOW,
                )
                gap_note.move_to([0.0, -2.20, 0])

                self.play(
                    Create(a_frame),
                    FadeIn(role_tags),
                    uni_bars.animate.set_opacity(0.24),
                    uni_lbls.animate.set_opacity(0.30),
                    run_time=self.cue_time(0.42, lo=0.90, hi=2.00, leave=0.35),
                    rate_func=smooth,
                )
                self.play(
                    Create(seek_arc_0),
                    Create(seek_arc_1),
                    Create(c0_frame),
                    Create(c1_frame),
                    FadeIn(gap_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.94, lo=1.30, hi=3.10, leave=0.35),
                    rate_func=smooth,
                )

            # Cue 2a: Weights should depend on data -> glide chips left & reveal x -> W_Q, W_K
            with self.microbeat("b2a_data_dep"):
                hdr1b = MathTex(r"q", r"=", r"W_Q x", r",\qquad", r"k", r"=", r"W_K x", font_size=36)
                hdr1b[0].set_color(C_YELLOW)
                hdr1b[1].set_color(C_GREY)
                hdr1b[2].set_color(C_YELLOW)
                hdr1b[3].set_color(C_GREY)
                hdr1b[4].set_color(C_TEAL)
                hdr1b[5].set_color(C_GREY)
                hdr1b[6].set_color(C_TEAL)
                self.set_header(hdr1b, y=3.36, run_time=self.cue_time(0.22, lo=0.32, hi=0.50))
                self.set_shape_badge(
                    r"x\,(B,T,32) \to q, k\,(B,T,16)",
                    color=C_SILVER,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.38),
                )

                y_rows = [1.62, 0.54, -0.54, -1.62]
                self.play(
                    FadeOut(uni_base),
                    FadeOut(uni_bars),
                    FadeOut(uni_lbls),
                    FadeOut(role_tags),
                    FadeOut(a_frame),
                    FadeOut(c0_frame),
                    FadeOut(c1_frame),
                    FadeOut(seek_arc_0),
                    FadeOut(seek_arc_1),
                    FadeOut(gap_note),
                    *[tok_chips[i].animate.scale(0.90).move_to([-5.65, y_rows[i], 0]) for i in range(4)],
                    run_time=self.cue_time(0.46, lo=0.70, hi=1.20, leave=0.25),
                    rate_func=smooth,
                )

                x_bars = VGroup()
                for i in range(4):
                    bar = make_vector_column(
                        (q_vals[i] + k_vals[i]).tolist(),
                        color=C_SILVER,
                        cell_w=0.22,
                        cell_h=0.24,
                        gap=0.03,
                        horizontal=True,
                    )
                    bar.next_to(tok_chips[i].box, RIGHT, buff=0.18)
                    x_bars.add(bar)

                gate_q = make_gate_box(r"W_Q", r"32 \to 16", color=C_YELLOW, width=1.42, height=0.86)
                gate_q.move_to([-1.60, 1.15, 0])
                gate_k = make_gate_box(r"W_K", r"32 \to 16", color=C_TEAL, width=1.42, height=0.86)
                gate_k.move_to([-1.60, -1.15, 0])

                in_q = VGroup(
                    *[
                        Line(
                            x_bars[i].get_right() + RIGHT * 0.05,
                            gate_q.box.get_left() + LEFT * 0.04,
                            color=C_YELLOW,
                            stroke_width=1.4,
                            stroke_opacity=0.48,
                        )
                        for i in range(4)
                    ]
                )
                in_k = VGroup(
                    *[
                        Line(
                            x_bars[i].get_right() + RIGHT * 0.05,
                            gate_k.box.get_left() + LEFT * 0.04,
                            color=C_TEAL,
                            stroke_width=1.4,
                            stroke_opacity=0.48,
                        )
                        for i in range(4)
                    ]
                )

                self.play(
                    LaggedStart(*[FadeIn(b, shift=RIGHT * 0.14) for b in x_bars], lag_ratio=0.08),
                    FadeIn(gate_q, scale=0.92),
                    FadeIn(gate_k, scale=0.92),
                    Create(in_q),
                    Create(in_k),
                    run_time=self.cue_time(0.92, lo=0.90, hi=1.80, leave=0.20),
                    rate_func=smooth,
                )

            # Cue 2b: Emit Queries (Yellow)
            with self.microbeat("b2b_query"):
                q_y = [2.10, 1.48, 0.86, 0.24]
                q_num_vecs = VGroup()
                out_q = VGroup()
                for i in range(4):
                    qv = make_numeric_vector(
                        q_vals[i].tolist(),
                        color=C_YELLOW,
                        cell_w=0.68,
                        cell_h=0.34,
                        gap=0.04,
                        font_size=21,
                        label_tex=rf"q_{i}",
                        label_dir=RIGHT,
                        horizontal=True,
                    )
                    qv.move_to([2.90, q_y[i], 0])
                    q_num_vecs.add(qv)
                    out_q.add(
                        Arrow(
                            gate_q.box.get_right() + RIGHT * 0.04,
                            qv.get_left() + LEFT * 0.06,
                            buff=0,
                            color=C_YELLOW,
                            stroke_width=1.6,
                            max_tip_length_to_length_ratio=0.08,
                            stroke_opacity=0.70,
                        )
                    )

                q_tag = Text("Queries: what I look for", font=FONT_SANS, font_size=17, color=C_YELLOW)
                q_tag.next_to(q_num_vecs, UP, buff=0.14).align_to(q_num_vecs, LEFT)

                self.play(
                    LaggedStart(
                        *[ShowPassingFlash(l.copy().set_color(C_YELLOW).set_stroke(width=3.2), time_width=0.55) for l in in_q],
                        lag_ratio=0.14,
                    ),
                    ShowPassingFlash(
                        SurroundingRectangle(gate_q.box, color=C_YELLOW, buff=0.02, stroke_width=3.6),
                        time_width=0.70,
                    ),
                    run_time=self.cue_time(0.38, lo=1.00, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    LaggedStart(*[GrowArrow(a) for a in out_q], lag_ratio=0.16),
                    LaggedStart(*[FadeIn(q, shift=RIGHT * 0.18) for q in q_num_vecs], lag_ratio=0.18),
                    FadeIn(q_tag, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.94, lo=1.60, hi=4.60, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 2c: Emit Keys (Teal)
            with self.microbeat("b2c_key"):
                k_y = [-0.48, -1.10, -1.72, -2.34]
                k_num_vecs = VGroup()
                out_k = VGroup()
                for i in range(4):
                    kv = make_numeric_vector(
                        k_vals[i].tolist(),
                        color=C_TEAL,
                        cell_w=0.68,
                        cell_h=0.34,
                        gap=0.04,
                        font_size=21,
                        label_tex=rf"k_{i}",
                        label_dir=RIGHT,
                        horizontal=True,
                    )
                    kv.move_to([2.90, k_y[i], 0])
                    k_num_vecs.add(kv)
                    out_k.add(
                        Arrow(
                            gate_k.box.get_right() + RIGHT * 0.04,
                            kv.get_left() + LEFT * 0.06,
                            buff=0,
                            color=C_TEAL,
                            stroke_width=1.6,
                            max_tip_length_to_length_ratio=0.08,
                            stroke_opacity=0.70,
                        )
                    )

                k_tag = Text("Keys: what I contain", font=FONT_SANS, font_size=17, color=C_TEAL)
                k_tag.next_to(k_num_vecs, DOWN, buff=0.14).align_to(k_num_vecs, LEFT)

                self.play(
                    LaggedStart(
                        *[ShowPassingFlash(l.copy().set_color(C_TEAL).set_stroke(width=3.2), time_width=0.55) for l in in_k],
                        lag_ratio=0.14,
                    ),
                    ShowPassingFlash(
                        SurroundingRectangle(gate_k.box, color=C_TEAL, buff=0.02, stroke_width=3.6),
                        time_width=0.70,
                    ),
                    run_time=self.cue_time(0.38, lo=0.85, hi=1.90, leave=0.35),
                    rate_func=smooth,
                )
                self.play(
                    LaggedStart(*[GrowArrow(a) for a in out_k], lag_ratio=0.16),
                    LaggedStart(*[FadeIn(k, shift=RIGHT * 0.18) for k in k_num_vecs], lag_ratio=0.18),
                    FadeIn(k_tag, shift=UP * 0.08),
                    run_time=self.cue_time(0.94, lo=1.40, hi=3.20, leave=0.35),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Dot Product
        # -------------------------------------------------------------------
        with self.chapter(
            "Dot Product",
            "Dot products score Q–K alignment across every pair, filling the T × T affinity grid.",
            slug="ch2_dot_product",
        ):
            # Cue 3a: Introduce dot product geometry & live bar panel
            with self.microbeat("b3a_dot_intro"):
                hdr2 = MathTex(r"q", r"\cdot", r"k", r"=", r"\|q\|\,\|k\|\cos\theta", font_size=36)
                hdr2[0].set_color(C_YELLOW)
                hdr2[1].set_color(C_SILVER)
                hdr2[2].set_color(C_TEAL)
                hdr2[3].set_color(C_GREY)
                hdr2[4].set_color(C_WHITE)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.35, hi=0.55), morph=True)
                self.set_shape_badge(
                    r"q \cdot k \in \mathbb{R}",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.14, lo=0.22, hi=0.35),
                )

                self.play(
                    FadeOut(tok_chips),
                    FadeOut(x_bars),
                    FadeOut(gate_q),
                    FadeOut(gate_k),
                    FadeOut(in_q),
                    FadeOut(in_k),
                    FadeOut(out_q),
                    FadeOut(out_k),
                    FadeOut(q_num_vecs),
                    FadeOut(k_num_vecs),
                    FadeOut(q_tag),
                    FadeOut(k_tag),
                    run_time=self.cue_time(0.24, lo=0.35, hi=0.55, leave=0.25),
                    rate_func=smooth,
                )

                axes = Axes(
                    x_range=[-2.2, 2.2, 1],
                    y_range=[-2.2, 2.2, 1],
                    x_length=4.7,
                    y_length=4.7,
                    axis_config={
                        "color": "#384354",
                        "stroke_width": 1.4,
                        "include_tip": True,
                        "tip_width": 0.11,
                        "tip_height": 0.13,
                    },
                )
                axes.move_to([-3.25, -0.25, 0])
                origin_pt = axes.c2p(0, 0)

                key_dirs = [
                    ("k_0", np.array([1.55, 0.85]), C_TEAL),
                    ("k_1", np.array([-0.55, 1.55]), C_TEAL),
                    ("k_2", np.array([-1.40, -0.90]), C_TEAL),
                ]
                k_arrows = VGroup()
                k_lbls = VGroup()
                for kname, kv, col in key_dirs:
                    arr = Arrow(origin_pt, axes.c2p(kv[0], kv[1]), buff=0, color=col, stroke_width=3.2, tip_length=0.16)
                    lbl = MathTex(kname, font_size=24, color=col)
                    lbl.next_to(axes.c2p(kv[0], kv[1]), UR if kv[1] >= 0 else (DOWN + RIGHT * 0.35), buff=0.12)
                    k_arrows.add(arr)
                    k_lbls.add(lbl)

                # Start q at an intermediate angle (1.28 rad) so b3b rotates directly onto k_0 then opposite
                angle_tr = ValueTracker(1.28)
                q_len = 1.65

                def _q_vec2() -> np.ndarray:
                    a = angle_tr.get_value()
                    return np.array([q_len * np.cos(a), q_len * np.sin(a)])

                q_arrow = always_redraw(
                    lambda: Arrow(
                        origin_pt,
                        axes.c2p(*_q_vec2()),
                        buff=0,
                        color=C_YELLOW,
                        stroke_width=4.4,
                        tip_length=0.18,
                    )
                )
                q_lbl = always_redraw(
                    lambda: MathTex(r"q", font_size=28, color=C_YELLOW).move_to(axes.c2p(*(1.26 * _q_vec2())))
                )
                proj_shadow = always_redraw(
                    lambda: _make_proj_group(axes, origin_pt, _q_vec2(), key_dirs[0][1])
                )

                bar_title = Text("Live dot products as q rotates", font=FONT_SANS, font_size=18, color=C_SILVER)
                bar_title.move_to([3.15, 2.05, 0])

                zero_x = 3.25
                bar_ys = [0.95, -0.25, -1.45]
                zero_axis = DashedLine([zero_x, 1.55, 0], [zero_x, -2.05, 0], color=C_GREY, stroke_width=1.4, dash_length=0.10)
                zero_lbl = MathTex("0", font_size=21, color=C_GREY).next_to(zero_axis, DOWN, buff=0.10)

                def _score_color(val: float) -> str:
                    if val > 1.3:
                        return C_YELLOW
                    if val > 0.15:
                        return C_GREEN
                    if val > -0.15:
                        return C_GREY
                    return C_RED

                live_bars = VGroup()
                live_nums = VGroup()
                for idx_k, (kname, kv, _) in enumerate(key_dirs):
                    y_pos = bar_ys[idx_k]
                    row_lbl = MathTex(r"q", r"\cdot", kname, font_size=26)
                    row_lbl[0].set_color(C_YELLOW)
                    row_lbl[1].set_color(C_SILVER)
                    row_lbl[2].set_color(C_TEAL)
                    row_lbl.move_to([0.75, y_pos, 0])

                    def _make_bar(vec=kv, y=y_pos):
                        val = float(np.dot(_q_vec2(), vec))
                        col = _score_color(val)
                        w = max(0.04, abs(val) * 0.70)
                        rect = Rectangle(
                            width=w,
                            height=0.44,
                            fill_color=col,
                            fill_opacity=0.84,
                            stroke_color=col,
                            stroke_width=1.2,
                        )
                        rect.move_to([zero_x + (w / 2.0 if val >= 0 else -w / 2.0), y, 0])
                        return rect

                    init_val = float(np.dot(_q_vec2(), kv))
                    dec = DecimalNumber(
                        init_val,
                        num_decimal_places=2,
                        include_sign=True,
                        font_size=23,
                        color=_score_color(init_val),
                    )
                    dec.move_to([5.72, y_pos, 0])

                    def _upd_dec(mob: DecimalNumber, vec=kv, y=y_pos):
                        val = float(np.dot(_q_vec2(), vec))
                        mob.set_value(val)
                        mob.set_color(_score_color(val))
                        mob.move_to([5.72, y, 0])

                    dec.add_updater(_upd_dec)
                    live_bars.add(row_lbl, always_redraw(_make_bar))
                    live_nums.add(dec)

                self.play(
                    Create(axes),
                    LaggedStart(*[GrowArrow(a) for a in k_arrows], lag_ratio=0.12),
                    FadeIn(k_lbls),
                    FadeIn(bar_title),
                    Create(zero_axis),
                    FadeIn(zero_lbl),
                    FadeIn(q_arrow),
                    FadeIn(q_lbl),
                    FadeIn(proj_shadow),
                    FadeIn(live_bars),
                    FadeIn(live_nums),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.40, leave=0.20),
                    rate_func=smooth,
                )

            # Cue 3b: Rotate q onto k_0 ("Point them together...") then opposite ("point them apart...")
            with self.microbeat("b3b_rotate"):
                # Align directly onto k_0 (angle = atan2(0.85, 1.55) ≈ 0.502 rad) -> peak positive score!
                self.play(
                    angle_tr.animate.set_value(0.50),
                    run_time=self.cue_time(0.42, lo=1.30, hi=3.10, leave=0.35),
                    rate_func=smooth,
                )
                # Sweep all the way opposite k_0 (angle ≈ 3.64 rad) -> score plunges deeply negative!
                self.play(
                    angle_tr.animate.set_value(3.64),
                    run_time=self.cue_time(0.95, lo=1.60, hi=4.20, leave=0.35),
                    rate_func=smooth,
                )

                for dec in live_nums:
                    dec.clear_updaters()
                q_arrow.clear_updaters()
                q_lbl.clear_updaters()
                proj_shadow.clear_updaters()
                for mob in live_bars:
                    mob.clear_updaters()

                geo_cluster = VGroup(
                    axes, k_arrows, k_lbls, bar_title, zero_axis, zero_lbl, q_arrow, q_lbl, proj_shadow, live_bars, live_nums
                )

            # Cue 4a: Build and populate the full 4x4 grid of raw affinities
            with self.microbeat("b4a_grid"):
                hdr3 = MathTex(r"\text{wei}", r"=", r"Q", r"\,", r"K^{\top}", font_size=38)
                hdr3[0].set_color(C_WHITE)
                hdr3[1].set_color(C_GREY)
                hdr3[2].set_color(C_YELLOW)
                hdr3[4].set_color(C_TEAL)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.18, lo=0.30, hi=0.48), morph=True)
                self.set_shape_badge(
                    r"(B,T,16)\cdot(B,16,T) \to (B,T,T)",
                    color=C_SILVER,
                    run_time=self.cue_time(0.14, lo=0.22, hi=0.35),
                )

                self.play(FadeOut(geo_cluster), run_time=self.cue_time(0.18, lo=0.30, hi=0.45, leave=0.25))

                grid = AttentionGrid(n=4, cell_w=1.06, cell_h=0.58, gap=0.06)
                grid.move_to([0.55, -0.55, 0])

                q_rows = VGroup()
                for r in range(4):
                    qv = make_numeric_vector(
                        q_vals[r].tolist(),
                        color=C_YELLOW,
                        cell_w=0.58,
                        cell_h=0.30,
                        gap=0.03,
                        font_size=19,
                        label_tex=rf"q_{r}",
                        label_dir=LEFT,
                        horizontal=True,
                    )
                    qv.next_to(grid.rects[r][0], LEFT, buff=0.28)
                    q_rows.add(qv)

                k_cols = VGroup()
                for c in range(4):
                    kv = make_numeric_vector(
                        k_vals[c].tolist(),
                        color=C_TEAL,
                        cell_w=0.62,
                        cell_h=0.25,
                        gap=0.025,
                        font_size=19,
                        label_tex=rf"k_{c}",
                        label_dir=UP,
                        horizontal=False,
                    )
                    kv.next_to(grid.rects[0][c], UP, buff=0.20)
                    k_cols.add(kv)

                self.play(
                    FadeIn(grid),
                    LaggedStart(*[FadeIn(q, shift=RIGHT * 0.14) for q in q_rows], lag_ratio=0.08),
                    LaggedStart(*[FadeIn(k, shift=DOWN * 0.14) for k in k_cols], lag_ratio=0.08),
                    run_time=self.cue_time(0.45, lo=0.65, hi=1.20, leave=0.25),
                    rate_func=smooth,
                )

                cell_labels: list[list[MathTex | None]] = [[None] * 4 for _ in range(4)]
                fill_anims, fade_anims = [], []
                for r in range(4):
                    for c in range(4):
                        val = raw_scores[r, c]
                        fc = heatmap_color(val, vmin=-1.0, vmax=1.0, low="#131B29", high="#2E6B8A")
                        lb = grid.make_cell_label(r, c, f"{val:+.2f}", color=C_WHITE, font_size=22)
                        cell_labels[r][c] = lb
                        fill_anims.append(grid.rects[r][c].animate.set_fill(fc, opacity=1.0).set_stroke(C_BLUE, width=1.2))
                        fade_anims.append(FadeIn(lb, scale=0.92))

                self.play(
                    LaggedStart(*fill_anims, lag_ratio=0.06),
                    LaggedStart(*fade_anims, lag_ratio=0.06),
                    run_time=self.cue_time(0.94, lo=1.20, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 4b: Zoom cleanly into cell (3, 0) with zero top clipping and zero badge overlap
            with self.microbeat("b4b_zoom"):
                # Remove corner badge completely before camera zooms and zoom_card enters
                self.clear_shape_badge(run_time=self.cue_time(0.10, lo=0.18, hi=0.25, leave=0.45))

                r_hi = SurroundingRectangle(q_rows[3], color=C_YELLOW, buff=0.05, stroke_width=2.0)
                c_hi = SurroundingRectangle(k_cols[0], color=C_TEAL, buff=0.05, stroke_width=2.0)

                s30 = raw_scores[3, 0]
                terms = [q_vals[3, d] * k_vals[0, d] for d in range(4)]
                zoom_card_bg = Rectangle(
                    width=6.35,
                    height=1.34,
                    fill_color="#070B11",
                    fill_opacity=0.96,
                    stroke_color=C_YELLOW,
                    stroke_width=1.5,
                )
                zoom_card_bg.move_to([-0.55, -2.74, 0])
                z_line1 = MathTex(
                    r"q_3 \cdot k_0 = (+0.90)(+0.12) + (-0.13)(-0.30)",
                    font_size=21,
                    color=C_SILVER,
                )
                z_line2 = MathTex(
                    r"\qquad\quad + (+0.55)(+0.36) + (+0.43)(+1.18)",
                    font_size=21,
                    color=C_SILVER,
                )
                # 3-decimal intermediate products sum to +0.852 ≈ +0.85 (airtight arithmetic)
                z_line3 = MathTex(
                    rf"= {terms[0]:+.3f} {terms[1]:+.3f} {terms[2]:+.3f} {terms[3]:+.3f} \approx ",
                    rf"{s30:+.2f}",
                    font_size=22,
                )
                z_line3[0].set_color(C_GREY)
                z_line3[1].set_color(C_YELLOW)
                z_lines = VGroup(z_line1, z_line2, z_line3).arrange(DOWN, buff=0.10, aligned_edge=LEFT)
                z_lines.move_to(zoom_card_bg.get_center())
                # Ensure text lines render strictly ABOVE zoom_card_bg!
                zoom_card_bg.set_z_index(10)
                for zl in (z_line1, z_line2, z_line3):
                    zl.set_z_index(15)
                zoom_card = VGroup(zoom_card_bg, z_lines)

                # Scale 0.80 centered at [-0.85, -0.45]: viewport y in [-3.65, +2.75], k_cols top at +2.46 -> ZERO clipping!
                self.camera.frame.save_state()
                self.play(
                    Create(r_hi),
                    Create(c_hi),
                    self.camera.frame.animate.scale(0.80).move_to([-0.85, -0.45, 0]),
                    grid.rects[3][0].animate.set_stroke(C_YELLOW, width=2.4),
                    cell_labels[3][0].animate.set_color(C_YELLOW),
                    run_time=self.cue_time(0.32, lo=0.80, hi=1.40, leave=0.35),
                    rate_func=smooth,
                )
                self.play(
                    FadeIn(zoom_card_bg),
                    Write(z_line1),
                    Write(z_line2),
                    ShowPassingFlash(SurroundingRectangle(q_rows[3], color=C_YELLOW, buff=0.05, stroke_width=3.2), time_width=0.6),
                    ShowPassingFlash(SurroundingRectangle(k_cols[0], color=C_TEAL, buff=0.05, stroke_width=3.2), time_width=0.6),
                    run_time=self.cue_time(0.55, lo=1.00, hi=1.80, leave=0.35),
                    rate_func=smooth,
                )
                self.play(
                    Write(z_line3),
                    ShowPassingFlash(SurroundingRectangle(grid.rects[3][0], color=C_YELLOW, buff=0.03, stroke_width=3.6), time_width=0.6),
                    run_time=self.cue_time(0.94, lo=0.95, hi=1.70, leave=0.35),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Mask & Softmax
        # -------------------------------------------------------------------
        with self.chapter(
            "Mask & Softmax",
            "Future entries are masked to −∞, then row softmax turns past affinities into weights summing to 1.",
            slug="ch3_mask_softmax",
        ):
            # Cue 5a: FadeOut zoom_card completely BEFORE restoring camera & badge, then draw causal wall
            with self.microbeat("b5a_no_peek"):
                # 1) Completely remove zoom_card BEFORE restoring camera & shape badge (never concurrent!)
                self.play(
                    FadeOut(zoom_card),
                    FadeOut(r_hi),
                    FadeOut(c_hi),
                    grid.rects[3][0].animate.set_stroke(C_BLUE, width=1.2),
                    cell_labels[3][0].animate.set_color(C_WHITE),
                    run_time=self.cue_time(0.22, lo=0.30, hi=0.48, leave=0.20),
                    rate_func=smooth,
                )
                self.play(
                    self.camera.frame.animate.restore(),
                    run_time=self.cue_time(0.28, lo=0.45, hi=0.75, leave=0.20),
                    rate_func=smooth,
                )

                hdr4a = MathTex(
                    r"\text{wei}",
                    r"=",
                    r"\text{masked\_fill}(\text{tril}{=}0,\;",
                    r"-\infty",
                    r")",
                    font_size=32,
                )
                hdr4a[0].set_color(C_WHITE)
                hdr4a[1].set_color(C_GREY)
                hdr4a[2].set_color(C_SILVER)
                hdr4a[3].set_color(C_RED)
                hdr4a[4].set_color(C_SILVER)
                self.set_header(hdr4a, y=3.36, run_time=self.cue_time(0.26, lo=0.32, hi=0.50, leave=0.20), morph=True)
                self.set_shape_badge(
                    r"j > i \to -\infty",
                    color=C_RED,
                    run_time=self.cue_time(0.18, lo=0.20, hi=0.32, leave=0.20),
                )

                pts = []
                for k in range(4):
                    rect = grid.rects[k][k]
                    top_r = rect.get_corner(UR) + RIGHT * 0.03 + UP * 0.03
                    bot_r = rect.get_corner(DOWN + RIGHT) + RIGHT * 0.03 + DOWN * 0.03
                    if k == 0:
                        pts.append(rect.get_corner(UR) + RIGHT * 0.03 + UP * 0.08)
                    pts.append(top_r)
                    pts.append(bot_r)
                    if k < 3:
                        nxt = grid.rects[k + 1][k + 1]
                        pts.append(nxt.get_corner(UR) + RIGHT * 0.03 + UP * 0.03)
                stair = VGroup(
                    *[
                        DashedLine(pts[i], pts[i + 1], color=C_RED, stroke_width=2.4, dash_length=0.10)
                        for i in range(len(pts) - 1)
                        if np.linalg.norm(pts[i + 1] - pts[i]) > 1e-3
                    ]
                )

                warn_rects = [
                    grid.rects[r][c].animate.set_stroke(C_RED, width=1.6)
                    for r in range(4)
                    for c in range(r + 1, 4)
                ]
                self.play(
                    Create(stair),
                    LaggedStart(*warn_rects, lag_ratio=0.06),
                    run_time=self.cue_time(0.92, lo=0.75, hi=1.55, leave=0.20),
                    rate_func=smooth,
                )

            # Cue 5b: Mask all 6 future entries to -inf
            with self.microbeat("b5b_mask_inf"):
                mask_rects, mask_lbls = [], []
                for r in range(4):
                    for c in range(r + 1, 4):
                        inf_l = grid.make_cell_label(r, c, r"-\infty", color=C_RED, font_size=23)
                        mask_rects.append(
                            grid.rects[r][c].animate.set_fill("#260C0D", opacity=1.0).set_stroke(C_RED, width=1.6)
                        )
                        mask_lbls.append(Succession(FadeOut(cell_labels[r][c]), FadeIn(inf_l)))
                        cell_labels[r][c] = inf_l

                self.play(
                    LaggedStart(*mask_rects, lag_ratio=0.18),
                    LaggedStart(*mask_lbls, lag_ratio=0.18),
                    run_time=self.cue_time(0.94, lo=1.50, hi=4.10, leave=0.30),
                    rate_func=smooth,
                )

            # Cue 6a: Softmax turns -inf to 0
            with self.microbeat("b6a_exp_zero"):
                hdr4b = MathTex(
                    r"W",
                    r"=",
                    r"\text{softmax}(",
                    r"\text{wei}",
                    r",\;\text{dim}{=}-1)",
                    font_size=34,
                )
                hdr4b[0].set_color(C_GREEN)
                hdr4b[1].set_color(C_GREY)
                hdr4b[2].set_color(C_SILVER)
                hdr4b[3].set_color(C_WHITE)
                hdr4b[4].set_color(C_SILVER)
                self.set_header(hdr4b, y=3.36, run_time=self.cue_time(0.22, lo=0.35, hi=0.55), morph=True)
                self.set_shape_badge(
                    r"e^{-\infty}=0,\;\sum_j W_{ij}=1",
                    color=C_GREEN,
                    run_time=self.cue_time(0.14, lo=0.22, hi=0.35),
                )

                z_rects, z_lbls = [], []
                for r in range(4):
                    for c in range(r + 1, 4):
                        zl = grid.make_cell_label(r, c, "0", color="#4A5568", font_size=22)
                        z_rects.append(
                            grid.rects[r][c].animate.set_fill("#090C11", opacity=1.0).set_stroke("#1E2530", width=1.0)
                        )
                        z_lbls.append(Succession(FadeOut(cell_labels[r][c]), FadeIn(zl)))
                        cell_labels[r][c] = zl

                self.play(
                    FadeOut(stair),
                    LaggedStart(*z_rects, lag_ratio=0.16),
                    LaggedStart(*z_lbls, lag_ratio=0.16),
                    run_time=self.cue_time(0.94, lo=1.50, hi=4.20, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 6b: Normalize past weights summing to 1.00 identically + label ALL 4 stacked bar segments
            with self.microbeat("b6b_norm_one"):
                p_rects, p_lbls = [], []
                for r in range(4):
                    for c in range(r + 1):
                        p = disp_probs[r][c]
                        fc = lerp_hex("#0D1C14", C_GREEN_D, 0.15 + 0.85 * p)
                        tc = C_YELLOW if p >= 0.45 else C_WHITE
                        pl = grid.make_cell_label(r, c, f"{p:.2f}", color=tc, font_size=22)
                        p_rects.append(grid.rects[r][c].animate.set_fill(fc, opacity=1.0).set_stroke(C_GREEN, width=1.5))
                        p_lbls.append(Succession(FadeOut(cell_labels[r][c]), FadeIn(pl)))
                        cell_labels[r][c] = pl

                self.play(
                    LaggedStart(*p_rects, lag_ratio=0.06),
                    LaggedStart(*p_lbls, lag_ratio=0.06),
                    run_time=self.cue_time(0.46, lo=0.95, hi=1.80, leave=0.45),
                    rate_func=smooth,
                )

                row3_frame = SurroundingRectangle(VGroup(*grid.rects[3]), color=C_YELLOW, buff=0.05, stroke_width=2.2)

                bar_cx = 4.95
                bar_y = -0.58
                tot_w = 2.96
                seg_cols = [C_YELLOW, C_TEAL, C_BLUE, C_GOLD]
                bar_segs = VGroup()
                bar_nums = VGroup()
                bar_ticks = VGroup()
                xc = bar_cx - tot_w / 2.0
                for c in range(4):
                    p = disp_probs[3][c]
                    w = tot_w * p
                    seg = Rectangle(
                        width=w,
                        height=0.44,
                        fill_color=seg_cols[c],
                        fill_opacity=0.88,
                        stroke_color="#000000",
                        stroke_width=1.4,
                    )
                    seg.move_to([xc + w / 2.0, bar_y, 0])
                    bar_segs.add(seg)
                    if p >= 0.20:
                        bt = MathTex(f"{p:.2f}", font_size=20, color="#000000").move_to(seg.get_center())
                        bar_nums.add(bt)
                    else:
                        # Narrow segments (0.11, 0.11): crisp MathTex labels above with thin vertical/angled ticks
                        top_pt = seg.get_top()
                        x_off = -0.14 if c == 2 else 0.16
                        lbl_pt = np.array([top_pt[0] + x_off, top_pt[1] + 0.34, 0.0])
                        tick = Line(top_pt + UP * 0.02, lbl_pt + DOWN * 0.12, color=seg_cols[c], stroke_width=1.3)
                        bt = MathTex(f"{p:.2f}", font_size=18, color=seg_cols[c]).move_to(lbl_pt)
                        bar_ticks.add(tick)
                        bar_nums.add(bt)
                    xc += w

                bar_title = Text("Row 3 ('a') sums to 1.00", font=FONT_SANS, font_size=16, color=C_GREEN)
                bar_title.move_to([bar_cx, bar_y + 0.88, 0])

                p3_s = [f"{disp_probs[3][c]:.2f}" for c in range(4)]
                sum_eq = MathTex(rf"{p3_s[0]} + {p3_s[1]} + {p3_s[2]} + {p3_s[3]} = 1.00", font_size=20, color=C_SILVER)
                sum_eq.next_to(bar_segs, DOWN, buff=0.22)

                self.play(
                    Create(row3_frame),
                    FadeIn(bar_title),
                    LaggedStart(*[GrowFromEdge(s, LEFT) for s in bar_segs], lag_ratio=0.12),
                    FadeIn(bar_ticks),
                    FadeIn(bar_nums),
                    FadeIn(sum_eq),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.10, leave=0.45),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Value Blend
        # -------------------------------------------------------------------
        with self.chapter(
            "Value Blend",
            "Weights multiply each token's Value vector v to gather a custom, data-dependent blend.",
            slug="ch4_value_blend",
        ):
            # Cue 7a: Show compact private x state column entering W_V
            with self.microbeat("b7a_private_x"):
                hdr5a = MathTex(r"V", r"=", r"W_V", r"\,x", font_size=36)
                hdr5a[0].set_color(C_RED)
                hdr5a[1].set_color(C_GREY)
                hdr5a[2].set_color(C_RED)
                hdr5a[3].set_color(C_SILVER)
                self.set_header(hdr5a, y=3.36, run_time=self.cue_time(0.20, lo=0.32, hi=0.50))
                self.set_shape_badge(
                    r"x_{\text{private}} \xrightarrow{W_V} V\,(B,T,16)",
                    color=C_RED,
                    run_time=self.cue_time(0.14, lo=0.22, hi=0.35),
                )

                all_lbls = VGroup(*[cell_labels[r][c] for r in range(4) for c in range(4)])
                mat_cluster = VGroup(grid, all_lbls, row3_frame)

                self.play(
                    FadeOut(q_rows),
                    FadeOut(k_cols),
                    FadeOut(bar_title),
                    FadeOut(bar_segs),
                    FadeOut(bar_ticks),
                    FadeOut(bar_nums),
                    FadeOut(sum_eq),
                    mat_cluster.animate.scale(0.58).move_to([-5.15, -0.08, 0]),
                    run_time=self.cue_time(0.42, lo=0.65, hi=1.10, leave=0.20),
                    rate_func=smooth,
                )
                w_lbl = MathTex(r"W", font_size=26, color=C_GREEN).next_to(mat_cluster, UP, buff=0.14)

                v_ys = [1.30, 0.38, -0.54, -1.46]
                x_priv_vecs = VGroup()
                for i in range(4):
                    xv = make_vector_column(
                        (q_vals[i] - v_vals[i]).tolist(),
                        color=C_SILVER,
                        cell_w=0.22,
                        cell_h=0.26,
                        gap=0.03,
                        label_tex=rf"x_{i}",
                        label_dir=LEFT,
                        label_color=C_SILVER,
                        horizontal=True,
                    )
                    xv.move_to([-2.55, v_ys[i], 0])
                    x_priv_vecs.add(xv)

                x_hdr = MathTex(r"x", font_size=26, color=C_SILVER).move_to([-2.40, 2.24, 0])
                x_sub = Text("private state", font=FONT_SANS, font_size=15, color=C_GREY).next_to(x_hdr, DOWN, buff=0.08)

                gate_v = make_gate_box(r"W_V", r"32 \to 16", color=C_RED, width=1.22, height=0.84)
                gate_v.move_to([-0.68, -0.08, 0])
                in_v = VGroup(
                    *[
                        Line(
                            x_priv_vecs[i].get_right() + RIGHT * 0.05,
                            gate_v.box.get_left() + LEFT * 0.04,
                            color=C_RED,
                            stroke_width=1.4,
                            stroke_opacity=0.50,
                        )
                        for i in range(4)
                    ]
                )

                self.play(
                    FadeIn(w_lbl),
                    FadeIn(x_hdr),
                    FadeIn(x_sub),
                    LaggedStart(*[FadeIn(xv, shift=RIGHT * 0.14) for xv in x_priv_vecs], lag_ratio=0.14),
                    FadeIn(gate_v, scale=0.92),
                    Create(in_v),
                    run_time=self.cue_time(0.94, lo=1.20, hi=3.40, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 7b: Project private x through W_V -> shared Value vectors V (Red)
            with self.microbeat("b7b_shared_v"):
                v_vecs = VGroup()
                out_v = VGroup()
                for i in range(4):
                    vv = make_numeric_vector(
                        v_vals[i].tolist(),
                        color=C_RED,
                        cell_w=0.58,
                        cell_h=0.33,
                        gap=0.035,
                        font_size=19,
                        label_tex=rf"v_{i}",
                        label_dir=RIGHT,
                        horizontal=True,
                    )
                    vv.move_to([2.45, v_ys[i], 0])
                    v_vecs.add(vv)
                    out_v.add(
                        Arrow(
                            gate_v.box.get_right() + RIGHT * 0.04,
                            vv.get_left() + LEFT * 0.06,
                            buff=0,
                            color=C_RED,
                            stroke_width=1.6,
                            max_tip_length_to_length_ratio=0.08,
                            stroke_opacity=0.72,
                        )
                    )

                v_hdr = MathTex(r"V = W_V x", font_size=25, color=C_RED).move_to([2.35, 2.24, 0])
                v_sub = Text("what each token shares", font=FONT_SANS, font_size=15, color=C_SILVER).next_to(
                    v_hdr, DOWN, buff=0.08
                )

                self.play(
                    LaggedStart(
                        *[ShowPassingFlash(l.copy().set_color(C_RED).set_stroke(width=3.2), time_width=0.50) for l in in_v],
                        lag_ratio=0.10,
                    ),
                    ShowPassingFlash(
                        SurroundingRectangle(gate_v.box, color=C_RED, buff=0.02, stroke_width=3.6),
                        time_width=0.65,
                    ),
                    run_time=self.cue_time(0.38, lo=0.90, hi=1.75, leave=0.30),
                    rate_func=smooth,
                )
                self.play(
                    LaggedStart(*[GrowArrow(a) for a in out_v], lag_ratio=0.12),
                    FadeIn(v_hdr),
                    FadeIn(v_sub),
                    LaggedStart(*[FadeIn(vv, shift=RIGHT * 0.16) for vv in v_vecs], lag_ratio=0.14),
                    run_time=self.cue_time(0.94, lo=1.40, hi=3.10, leave=0.30),
                    rate_func=smooth,
                )

            # Cue 8a: Visually connect Row 3 of W onto weighted arcs gathering v_0..v_3 -> out_3
            with self.microbeat("b8a_gather"):
                hdr5b = MathTex(r"\text{out}", r"=", r"W", r"\,", r"V", font_size=38)
                hdr5b[0].set_color(C_GOLD)
                hdr5b[1].set_color(C_GREY)
                hdr5b[2].set_color(C_GREEN)
                hdr5b[4].set_color(C_RED)
                self.set_header(hdr5b, y=3.36, run_time=self.cue_time(0.18, lo=0.32, hi=0.50), morph=True)
                self.set_shape_badge(
                    r"(B,T,T)\cdot(B,T,16) \to (B,T,16)",
                    color=C_GOLD,
                    run_time=self.cue_time(0.12, lo=0.20, hi=0.32),
                )

                v_group = VGroup(v_vecs, v_hdr, v_sub)
                self.play(
                    FadeOut(x_priv_vecs),
                    FadeOut(x_hdr),
                    FadeOut(x_sub),
                    FadeOut(gate_v),
                    FadeOut(in_v),
                    FadeOut(out_v),
                    v_group.animate.shift(LEFT * 3.10),
                    run_time=self.cue_time(0.32, lo=0.55, hi=0.95, leave=0.20),
                    rate_func=smooth,
                )

                out3_vec = make_numeric_vector(
                    out3.tolist(),
                    color=C_GOLD,
                    cell_w=0.64,
                    cell_h=0.38,
                    gap=0.04,
                    font_size=20,
                    label_tex=r"\text{out}_3",
                    label_dir=UP,
                    horizontal=True,
                )
                out3_vec.move_to([4.70, -0.08, 0])

                arcs = VGroup()
                arc_lbls = VGroup()
                angles = [-0.24, -0.08, 0.08, 0.24]
                for i in range(4):
                    p = disp_probs[3][i]
                    sw = 1.3 + 7.0 * p
                    op = 0.36 + 0.64 * p
                    col = C_GREEN
                    arc = CurvedArrow(
                        v_vecs[i].get_right() + RIGHT * 0.12,
                        out3_vec.get_left() + LEFT * 0.12 + UP * (0.18 * (1.5 - i)),
                        angle=angles[i],
                        color=col,
                        stroke_width=sw,
                        stroke_opacity=op,
                        tip_length=0.14 + 0.07 * p,
                    )
                    arcs.add(arc)
                    al = MathTex(f"{p:.2f}", font_size=21 if p >= 0.20 else 18, color=C_GREEN)
                    al.move_to(arc.point_from_proportion(0.45) + UP * (0.24 if i < 2 else -0.24))
                    arc_lbls.add(al)

                # Subtle dashed connector from Row 3 of W to the v_0..v_3 bundle, plus flying copies of Row 3 weights!
                row3_bridge = DashedLine(
                    row3_frame.get_right() + RIGHT * 0.06,
                    [v_vecs.get_left()[0] - 0.14, row3_frame.get_center()[1], 0],
                    color=C_GREEN,
                    stroke_width=1.7,
                    dash_length=0.09,
                )
                row3_note = MathTex(r"\text{Row } 3 \text{ weights}", font_size=18, color=C_GREEN)
                row3_note.next_to(row3_bridge, DOWN, buff=0.10)

                self.play(
                    row3_frame.animate.set_stroke(C_GREEN, width=2.4),
                    Create(row3_bridge),
                    FadeIn(row3_note),
                    LaggedStart(*[Create(a) for a in arcs], lag_ratio=0.12),
                    LaggedStart(
                        *[TransformFromCopy(cell_labels[3][i], arc_lbls[i]) for i in range(4)],
                        lag_ratio=0.12,
                    ),
                    FadeIn(out3_vec, scale=0.92),
                    run_time=self.cue_time(0.94, lo=1.60, hi=3.40, leave=0.20),
                    rate_func=smooth,
                )

            # Cue 8b: Pulses travel down weighted arcs into out_3 + color-consistent mix_eq (W=Green, V=Red)
            with self.microbeat("b8b_result"):
                mix_eq = MathTex(
                    r"\text{out}_3",
                    r"=",
                    rf"{p3_s[0]}",
                    r"\,v_0",
                    r"+",
                    rf"{p3_s[1]}",
                    r"\,v_1",
                    r"+",
                    rf"{p3_s[2]}",
                    r"\,v_2",
                    r"+",
                    rf"{p3_s[3]}",
                    r"\,v_3",
                    font_size=24,
                )
                mix_eq[0].set_color(C_GOLD)
                for idx_op in (1, 4, 7, 10):
                    mix_eq[idx_op].set_color(C_GREY)
                for idx_w in (2, 5, 8, 11):
                    mix_eq[idx_w].set_color(C_GREEN)
                for idx_v in (3, 6, 9, 12):
                    mix_eq[idx_v].set_color(C_RED)
                mix_eq.move_to([1.35, -2.62, 0])

                self.play(
                    ShowPassingFlash(arcs[0].copy().set_color(C_YELLOW).set_stroke(width=6.0), time_width=0.60),
                    ShowPassingFlash(arcs[1].copy().set_color(C_GREEN).set_stroke(width=4.0), time_width=0.60),
                    ShowPassingFlash(arcs[2].copy().set_color(C_GREEN).set_stroke(width=2.6), time_width=0.60),
                    ShowPassingFlash(arcs[3].copy().set_color(C_GREEN).set_stroke(width=2.6), time_width=0.60),
                    ShowPassingFlash(
                        SurroundingRectangle(out3_vec.brackets, color=C_GOLD, buff=0.04, stroke_width=3.4),
                        time_width=0.65,
                    ),
                    run_time=self.cue_time(0.45, lo=1.15, hi=2.70, leave=0.45),
                    rate_func=smooth,
                )
                self.play(
                    Write(mix_eq),
                    run_time=self.cue_time(0.94, lo=1.40, hi=3.70, leave=0.45),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


def _make_proj_group(axes: Axes, origin_pt: np.ndarray, qv: np.ndarray, kv: np.ndarray) -> VGroup:
    """Return perpendicular drop line + projection segment of q onto k_0."""
    k_norm2 = float(np.dot(kv, kv)) + 1e-9
    proj = (float(np.dot(qv, kv)) / k_norm2) * kv
    q_pt = axes.c2p(qv[0], qv[1])
    p_pt = axes.c2p(proj[0], proj[1])
    dot_val = float(np.dot(qv, kv))
    col = C_YELLOW if dot_val >= 0 else C_RED
    drop = DashedLine(q_pt, p_pt, color=col, stroke_width=1.6, dash_length=0.08, stroke_opacity=0.75)
    seg = Line(origin_pt, p_pt, color=col, stroke_width=4.2, stroke_opacity=0.85)
    pt = Dot(p_pt, color=col, radius=0.055)
    return VGroup(drop, seg, pt)


def _make_tensor_prism(
    dims: tuple[float, float, float] = (2.4, 1.4, 0.34),
    color: str = C_BLUE,
    fill_opacity: float = 0.34,
    stroke_width: float = 1.4,
    n_rows: int = 4,
    n_cols: int = 6,
) -> VGroup:
    """3D (T, C) tensor slab with subtle (T x C) matrix grid lines etched on its top face."""
    w, h, d = dims
    slab = Prism(dimensions=[w, h, d])
    slab.set_fill(color, opacity=fill_opacity)
    slab.set_stroke(color, width=stroke_width)

    z_top = d / 2.0 + 0.004
    grid_lines = VGroup()
    for r in range(1, n_rows):
        y = -h / 2.0 + r * (h / n_rows)
        grid_lines.add(
            Line([-w / 2.0, y, z_top], [w / 2.0, y, z_top], color=color, stroke_width=0.9, stroke_opacity=0.52)
        )
    for c in range(1, n_cols):
        x = -w / 2.0 + c * (w / n_cols)
        grid_lines.add(
            Line([x, -h / 2.0, z_top], [x, h / 2.0, z_top], color=color, stroke_width=0.9, stroke_opacity=0.52)
        )

    grp = VGroup(slab, grid_lines)
    grp.slab = slab
    grp.grid_lines = grid_lines
    return grp


# ===========================================================================
# 7:d1 — Token + Position Embeddings (Set Problem, 3D Split, Broadcast, lm_head)
# ===========================================================================
class Step7D1(Beat3DScene):
    step_id = "7:d1"
    step_title = "Token embeddings plus position embeddings"

    NARRATION = [
        # Chapter 1: No Sense of Space
        {
            "id": "b1a_catch",
            "narration": "Here is a subtle catch with self-attention.",
            "pause": 0.20,
        },
        {
            "id": "b1b_set_permute",
            "narration": "Unlike a convolution, attention acts over a set, with no built-in sense of where anything sits.",
            "pause": 0.35,
        },
        {
            "id": "b2a_tok_lookup",
            "narration": "When we look up each character in the token embedding table, both letter e's pull the exact same vector.",
            "pause": 0.20,
        },
        {
            "id": "b2b_indistinguishable",
            "narration": "To the network, those two slots are completely indistinguishable.",
            "pause": 0.45,
        },
        # Chapter 2: Position Table
        {
            "id": "b3a_pos_table",
            "narration": "So we add a second table, with one row for each slot from zero up to block size minus one.",
            "pause": 0.20,
        },
        {
            "id": "b3b_pos_distinct",
            "narration": "Now position one and position two carry their own distinct vectors.",
            "pause": 0.45,
        },
        # Chapter 3: Splitting in 3D
        {
            "id": "b4a_geo_nudge",
            "narration": "Geometrically, adding them nudges each token in embedding space.",
            "pause": 0.20,
        },
        {
            "id": "b4b_start_same",
            "narration": "Both letter e's start at the exact same point.",
            "pause": 0.20,
        },
        {
            "id": "b4c_push_apart",
            "narration": "Then their position offsets push them apart into distinct locations.",
            "pause": 0.40,
        },
        {
            "id": "b5a_batch_share",
            "narration": "Because every sequence in a batch shares the same slot positions,",
            "pause": 0.15,
        },
        {
            "id": "b5b_broadcast",
            "narration": "PyTorch broadcasts that single position matrix across every batch slice at once.",
            "pause": 0.45,
        },
        # Chapter 4: Next-Token Logits
        {
            "id": "b6a_knows_both",
            "narration": "Now every vector knows both what character it is, and where it stands.",
            "pause": 0.20,
        },
        {
            "id": "b6b_vocab_scores",
            "narration": "Passing it through the language model head produces a score for every character in the vocabulary.",
            "pause": 0.50,
        },
    ]

    def construct(self) -> None:
        # Crisp 2D orthographic view for unordered set + table lookups
        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)

        chars = ["s", "e", "e", "k"]
        ids = [57, 43, 43, 49]
        tok_3d = [
            [0.72, -0.54, 0.31],
            [0.84, 0.52, -0.41],  # 'e'
            [0.84, 0.52, -0.41],  # identical 'e'
            [-0.62, 0.78, 0.44],
        ]
        pos_3d = [
            [0.65, 0.22, -0.45],
            [-0.42, 0.85, 0.92],  # p_1 lifts +Y/+Z
            [0.76, -0.78, 0.85],  # p_2 pushes +X/-Y/+Z
            [-0.50, -0.35, 0.68],
        ]
        # Exact 3D coordinates shared consistently between b2/b3 tables, b4 3D axes, and b6 lm_head
        x1_3d = [round(tok_3d[1][d] + pos_3d[1][d], 2) for d in range(3)]  # [+0.42, +1.37, +0.51]
        x2_3d = [round(tok_3d[2][d] + pos_3d[2][d], 2) for d in range(3)]  # [+1.60, -0.26, +0.44]
        x_cols = [-1.40, 0.68, 2.76, 4.84]

        # -------------------------------------------------------------------
        # CHAPTER 1: No Sense of Space
        # -------------------------------------------------------------------
        with self.chapter(
            "No Sense of Space",
            "Self-attention acts on a set, so without position embeddings both 'e' tokens are indistinguishable.",
            slug="ch1_no_space",
        ):
            # Cue 1a: Introduce the unordered set of tokens
            with self.microbeat("b1a_catch"):
                hdr1a = MathTex(
                    r"\text{Self-Attention}(\{",
                    r"\text{'s'},\;\text{'e'},\;\text{'e'},\;\text{'k'}",
                    r"\})",
                    font_size=34,
                )
                hdr1a[0].set_color(C_WHITE)
                hdr1a[1].set_color(C_BLUE)
                hdr1a[2].set_color(C_WHITE)
                self.set_header(hdr1a, y=3.36, run_time=self.cue_time(0.24, lo=0.32, hi=0.50), fixed_3d=True)
                self.set_shape_badge(
                    r"\text{unordered set}",
                    color=C_GREY,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.32),
                    fixed_3d=True,
                )

                set_pos_a = [
                    np.array([-2.35, 0.65, 0.0]),
                    np.array([0.25, 1.35, 0.0]),
                    np.array([2.35, 0.25, 0.0]),
                    np.array([-0.35, -0.95, 0.0]),
                ]
                set_ring = DashedVMobject(
                    Rectangle(
                        width=7.1,
                        height=3.60,
                        stroke_color=C_DIM,
                        stroke_width=1.7,
                    ),
                    num_dashes=48,
                ).move_to([0.0, 0.15, 0.0])
                set_lbl = Text("unordered set: pairwise links only", font=FONT_SANS, font_size=16, color=C_GREY)
                set_lbl.next_to(set_ring, DOWN, buff=0.20)

                chips = VGroup()
                for i in range(4):
                    ch = make_token_chip(f"'{chars[i]}'", rf"t={i}", color=C_BLUE, width=0.90, height=0.48)
                    ch.move_to(set_pos_a[i])
                    ch.idx.set_opacity(0.0)
                    chips.add(ch)

                pair_links = always_redraw(
                    lambda: VGroup(
                        *[
                            Line(
                                chips[i].box.get_center(),
                                chips[j].box.get_center(),
                                color=C_TEAL,
                                stroke_width=1.6,
                                stroke_opacity=0.45,
                            )
                            for i in range(4)
                            for j in range(i + 1, 4)
                        ]
                    )
                )

                self.play(
                    Create(set_ring),
                    FadeIn(set_lbl),
                    FadeIn(pair_links),
                    LaggedStart(*[FadeIn(c, scale=0.88) for c in chips], lag_ratio=0.10),
                    run_time=self.cue_time(0.92, lo=1.00, hi=2.00, leave=0.20),
                    rate_func=smooth,
                )

            # Cue 1b: Keep tokens floating & permuting as an unordered set across the ENTIRE sentence!
            with self.microbeat("b1b_set_permute"):
                set_pos_b = [
                    np.array([-0.15, -0.95, 0.0]),
                    np.array([-2.25, 0.72, 0.0]),
                    np.array([0.35, 1.32, 0.0]),
                    np.array([2.25, 0.18, 0.0]),
                ]
                set_pos_c = [
                    np.array([2.15, 0.55, 0.0]),
                    np.array([0.10, -0.90, 0.0]),
                    np.array([-2.25, 0.50, 0.0]),
                    np.array([-0.10, 1.35, 0.0]),
                ]
                set_pos_d = [
                    np.array([-1.95, -0.55, 0.0]),
                    np.array([1.95, 0.90, 0.0]),
                    np.array([0.15, -0.85, 0.0]),
                    np.array([-0.40, 1.28, 0.0]),
                ]
                self.play(
                    *[chips[i].animate.move_to(set_pos_b[i]) for i in range(4)],
                    run_time=self.cue_time(0.32, lo=1.40, hi=2.85, leave=0.35),
                    rate_func=smooth,
                )
                self.play(
                    *[chips[i].animate.move_to(set_pos_c[i]) for i in range(4)],
                    run_time=self.cue_time(0.48, lo=1.40, hi=2.85, leave=0.35),
                    rate_func=smooth,
                )
                self.play(
                    *[chips[i].animate.move_to(set_pos_d[i]) for i in range(4)],
                    run_time=self.cue_time(0.95, lo=1.40, hi=3.10, leave=0.35),
                    rate_func=smooth,
                )

            # Cue 2a: Snap unordered set into sequence t=0..3 at start of b2, then lookup token embeddings!
            with self.microbeat("b2a_tok_lookup"):
                pair_links.clear_updaters()

                hdr1b = MathTex(r"\text{tok\_emb}", r"=", r"E_{\text{tok}}[\text{idx}]", font_size=36)
                hdr1b[0].set_color(C_BLUE)
                hdr1b[1].set_color(C_GREY)
                hdr1b[2].set_color(C_BLUE)
                self.set_header(hdr1b, y=3.36, run_time=self.cue_time(0.14, lo=0.28, hi=0.45), fixed_3d=True)
                self.set_shape_badge(
                    r"(B,T) \to (B,T,32)",
                    color=C_BLUE,
                    run_time=self.cue_time(0.10, lo=0.18, hi=0.30),
                    fixed_3d=True,
                )

                # Snap unordered set cleanly into sequence t=0..3 FIRST (never animate parent + child idx together!)
                self.play(
                    FadeOut(set_ring),
                    FadeOut(set_lbl),
                    FadeOut(pair_links),
                    *[chips[i].animate.move_to([x_cols[i], 1.88, 0]) for i in range(4)],
                    run_time=self.cue_time(0.28, lo=0.65, hi=1.15, leave=0.20),
                    rate_func=smooth,
                )

                tbl_specs = [
                    (r"0", False),
                    (r"\vdots", False),
                    (r"43\;(\text{'e'})", True),
                    (r"\vdots", False),
                    (r"49\;(\text{'k'})", False),
                    (r"\vdots", False),
                    (r"57\;(\text{'s'})", False),
                    (r"64", False),
                ]
                tbl_rows = VGroup()
                row_e_idx = 2
                for tex_lbl, is_e in tbl_specs:
                    r_bg = Rectangle(
                        width=2.12,
                        height=0.34,
                        fill_color=lerp_hex("#000000", C_BLUE, 0.28 if is_e else 0.08),
                        fill_opacity=1.0,
                        stroke_color=C_BLUE if is_e else C_DIM,
                        stroke_width=1.7 if is_e else 0.9,
                    )
                    r_txt = MathTex(tex_lbl, font_size=20, color=C_YELLOW if is_e else C_SILVER)
                    r_txt.move_to(r_bg.get_center())
                    tbl_rows.add(VGroup(r_bg, r_txt))
                tbl_rows.arrange(DOWN, buff=0.04).move_to([-4.68, -0.32, 0])
                tbl_frame = SurroundingRectangle(tbl_rows, color=C_BLUE, buff=0.09, stroke_width=1.5)
                tbl_title = MathTex(r"E_{\text{tok}}\;(65 \times 32)", font_size=21, color=C_BLUE).next_to(
                    tbl_frame, UP, buff=0.10
                )
                tok_table = VGroup(tbl_frame, tbl_rows, tbl_title)

                id_tags, tok_vecs = VGroup(), VGroup()
                for i in range(4):
                    it = MathTex(rf"\text{{id}}\;{ids[i]}", font_size=19, color=C_GREY).next_to(
                        chips[i].box, DOWN, buff=0.08
                    )
                    id_tags.add(it)
                    tv = make_numeric_vector(
                        tok_3d[i],
                        color=C_BLUE,
                        cell_w=0.84,
                        cell_h=0.33,
                        gap=0.035,
                        font_size=21,
                        label_tex=rf"e_{{{chars[i]}}}",
                        label_dir=DOWN,
                        horizontal=False,
                        ellipsis=True,
                    )
                    tv.move_to([x_cols[i], -0.30, 0])
                    tok_vecs.add(tv)

                # Thin lookup arrows arching cleanly ABOVE e_s through the open corridor to top of both e_e vectors!
                row_e_anchor = tbl_rows[row_e_idx].get_right() + RIGHT * 0.08
                tok_lookup_1 = CurvedArrow(
                    row_e_anchor,
                    tok_vecs[1].brackets.get_top() + UP * 0.06,
                    angle=-0.34,
                    color=C_YELLOW,
                    stroke_width=1.7,
                    stroke_opacity=0.85,
                    tip_length=0.14,
                )
                tok_lookup_2 = CurvedArrow(
                    row_e_anchor,
                    tok_vecs[2].brackets.get_top() + UP * 0.06,
                    angle=-0.26,
                    color=C_YELLOW,
                    stroke_width=1.7,
                    stroke_opacity=0.85,
                    tip_length=0.14,
                )

                self.play(
                    *[chips[i].idx.animate.set_opacity(1.0) for i in range(4)],
                    FadeIn(tok_table, shift=RIGHT * 0.16),
                    FadeIn(id_tags),
                    LaggedStart(*[FadeIn(v, shift=DOWN * 0.18) for v in tok_vecs], lag_ratio=0.16),
                    run_time=self.cue_time(0.55, lo=1.30, hi=3.40, leave=0.20),
                    rate_func=smooth,
                )
                self.play(
                    Create(tok_lookup_1),
                    Create(tok_lookup_2),
                    run_time=self.cue_time(0.94, lo=1.10, hi=2.85, leave=0.20),
                    rate_func=smooth,
                )

            # Cue 2b: Highlight both identical 'e' slots as indistinguishable
            with self.microbeat("b2b_indistinguishable"):
                eq_b1 = SurroundingRectangle(tok_vecs[1], color=C_YELLOW, buff=0.07, stroke_width=2.0)
                eq_b2 = SurroundingRectangle(tok_vecs[2], color=C_YELLOW, buff=0.07, stroke_width=2.0)
                eq_sym = MathTex(r"=", font_size=38, color=C_RED).move_to([(x_cols[1] + x_cols[2]) / 2.0, -0.18, 0])
                warn = Text("identical vectors: slots indistinguishable", font=FONT_SANS, font_size=18, color=C_RED).move_to(
                    [(x_cols[1] + x_cols[2]) / 2.0, -2.26, 0]
                )

                self.play(
                    Create(eq_b1),
                    Create(eq_b2),
                    FadeIn(eq_sym, scale=1.22),
                    FadeIn(warn, shift=UP * 0.10),
                    run_time=self.cue_time(0.50, lo=0.95, hi=1.65, leave=0.40),
                    rate_func=smooth,
                )
                self.play(
                    ShowPassingFlash(tok_lookup_1.copy().set_color(C_YELLOW).set_stroke(width=3.6), time_width=0.55),
                    ShowPassingFlash(tok_lookup_2.copy().set_color(C_YELLOW).set_stroke(width=3.6), time_width=0.55),
                    ShowPassingFlash(eq_b1.copy().set_color(C_WHITE).set_stroke(width=3.8), time_width=0.55),
                    ShowPassingFlash(eq_b2.copy().set_color(C_WHITE).set_stroke(width=3.8), time_width=0.55),
                    run_time=self.cue_time(0.94, lo=0.95, hi=1.75, leave=0.40),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Position Table
        # -------------------------------------------------------------------
        with self.chapter(
            "Position Table",
            "A second table embeds each slot 0..block_size−1 so position 1 and position 2 differ.",
            slug="ch2_pos_table",
        ):
            # Cue 3a: Position embedding table + vectors (keep top_cluster crisp at scale 0.86!)
            with self.microbeat("b3a_pos_table"):
                hdr2 = MathTex(r"\text{pos\_emb}", r"=", r"E_{\text{pos}}[0\ldots T{-}1]", font_size=34)
                hdr2[0].set_color(C_TEAL)
                hdr2[1].set_color(C_GREY)
                hdr2[2].set_color(C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.16, lo=0.30, hi=0.48), fixed_3d=True, morph=True)
                self.set_shape_badge(
                    r"(T,) \to (T,32)",
                    color=C_TEAL,
                    run_time=self.cue_time(0.12, lo=0.18, hi=0.30),
                    fixed_3d=True,
                )

                top_cluster = VGroup(chips, id_tags, tok_vecs)
                self.play(
                    FadeOut(eq_b1),
                    FadeOut(eq_b2),
                    FadeOut(eq_sym),
                    FadeOut(warn),
                    FadeOut(tok_lookup_1),
                    FadeOut(tok_lookup_2),
                    FadeOut(tok_table),
                    # Gentle 0.86 scale keeps t=0..3 crisp & readable (never shrunk below 14px!)
                    top_cluster.animate.scale(0.86).shift(UP * 0.72),
                    run_time=self.cue_time(0.36, lo=0.60, hi=1.05, leave=0.20),
                    rate_func=smooth,
                )

                ptbl_specs = [
                    (r"\text{pos}\;0", False),
                    (r"\text{pos}\;1", True),
                    (r"\text{pos}\;2", True),
                    (r"\text{pos}\;3", False),
                    (r"\vdots", False),
                    (r"\text{pos}\;7", False),
                ]
                ptbl_rows = VGroup()
                for tex_p, hi in ptbl_specs:
                    r_bg = Rectangle(
                        width=1.96,
                        height=0.34,
                        fill_color=lerp_hex("#000000", C_TEAL, 0.28 if hi else 0.08),
                        fill_opacity=1.0,
                        stroke_color=C_TEAL if hi else C_DIM,
                        stroke_width=1.7 if hi else 0.9,
                    )
                    r_txt = MathTex(tex_p, font_size=20, color=C_YELLOW if hi else C_SILVER).move_to(r_bg.get_center())
                    ptbl_rows.add(VGroup(r_bg, r_txt))
                ptbl_rows.arrange(DOWN, buff=0.04).move_to([-4.68, -1.35, 0])
                ptbl_frame = SurroundingRectangle(ptbl_rows, color=C_TEAL, buff=0.09, stroke_width=1.5)
                ptbl_title = MathTex(r"E_{\text{pos}}\;(8 \times 32)", font_size=21, color=C_TEAL).next_to(
                    ptbl_frame, UP, buff=0.10
                )
                pos_table = VGroup(ptbl_frame, ptbl_rows, ptbl_title)

                pos_vecs, pluses = VGroup(), VGroup()
                for i in range(4):
                    cx = tok_vecs[i].get_center()[0]
                    pluses.add(MathTex("+", font_size=25, color=C_GOLD).move_to([cx, -0.44, 0]))
                    pv = make_numeric_vector(
                        pos_3d[i],
                        color=C_TEAL,
                        cell_w=0.76,
                        cell_h=0.29,
                        gap=0.03,
                        font_size=19,
                        label_tex=rf"p_{i}",
                        label_dir=DOWN,
                        horizontal=False,
                    )
                    pv.move_to([cx, -1.44, 0])
                    pos_vecs.add(pv)

                self.play(
                    FadeIn(pos_table, shift=RIGHT * 0.16),
                    FadeIn(pluses),
                    LaggedStart(*[FadeIn(p, shift=UP * 0.16) for p in pos_vecs], lag_ratio=0.20),
                    run_time=self.cue_time(0.95, lo=1.80, hi=5.40, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 3b: Lookup arrows arching cleanly ABOVE/BELOW p_0 -> distinct p_1 != p_2 -> explicit x_1 != x_2!
            with self.microbeat("b3b_pos_distinct"):
                pos_lookup_1 = CurvedArrow(
                    ptbl_rows[1].get_right() + RIGHT * 0.08,
                    pos_vecs[1].brackets.get_top() + UP * 0.05 + LEFT * 0.16,
                    angle=-0.26,
                    color=C_TEAL,
                    stroke_width=1.7,
                    stroke_opacity=0.85,
                    tip_length=0.14,
                )
                pos_lookup_2 = CurvedArrow(
                    ptbl_rows[2].get_right() + RIGHT * 0.08,
                    pos_vecs[2].get_bottom() + DOWN * 0.14,
                    angle=0.34,
                    color=C_TEAL,
                    stroke_width=1.7,
                    stroke_opacity=0.85,
                    tip_length=0.14,
                )
                neq = MathTex(r"\neq", font_size=34, color=C_TEAL).move_to(
                    [(pos_vecs[1].get_center()[0] + pos_vecs[2].get_center()[0]) / 2.0, -1.32, 0]
                )
                x_split_eq = MathTex(
                    r"x_1",
                    r"=",
                    r"e_e",
                    r"+",
                    r"p_1",
                    r"\;\neq\;",
                    r"e_e",
                    r"+",
                    r"p_2",
                    r"=",
                    r"x_2",
                    font_size=26,
                )
                x_split_eq[0].set_color(C_GOLD)
                x_split_eq[2].set_color(C_BLUE)
                x_split_eq[4].set_color(C_TEAL)
                x_split_eq[5].set_color(C_YELLOW)
                x_split_eq[6].set_color(C_BLUE)
                x_split_eq[8].set_color(C_TEAL)
                x_split_eq[10].set_color(C_GOLD)
                for idx_op in (1, 3, 7, 9):
                    x_split_eq[idx_op].set_color(C_GREY)
                x_split_eq.move_to([(pos_vecs[1].get_center()[0] + pos_vecs[2].get_center()[0]) / 2.0, -2.92, 0])

                self.play(
                    Create(pos_lookup_1),
                    ShowPassingFlash(
                        SurroundingRectangle(pos_vecs[1].brackets, color=C_YELLOW, buff=0.04, stroke_width=3.2),
                        time_width=0.65,
                    ),
                    run_time=self.cue_time(0.28, lo=0.85, hi=1.90, leave=0.40),
                    rate_func=smooth,
                )
                self.play(
                    Create(pos_lookup_2),
                    ShowPassingFlash(
                        SurroundingRectangle(pos_vecs[2].brackets, color=C_YELLOW, buff=0.04, stroke_width=3.2),
                        time_width=0.65,
                    ),
                    FadeIn(neq, scale=1.22),
                    run_time=self.cue_time(0.44, lo=0.95, hi=2.10, leave=0.40),
                    rate_func=smooth,
                )
                self.play(
                    Write(x_split_eq),
                    run_time=self.cue_time(0.95, lo=1.20, hi=2.85, leave=0.40),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Splitting in 3D
        # -------------------------------------------------------------------
        with self.chapter(
            "Splitting in 3D",
            "Position offsets push both 'e' vectors apart in 3D space and broadcast across every batch slice.",
            slug="ch3_3d_split",
        ):
            # Cue 4a: Enter 3D embedding space with exact coordinates from b2/b3
            with self.microbeat("b4a_geo_nudge"):
                hdr3 = MathTex(r"x", r"=", r"\text{tok\_emb}", r"+", r"\text{pos\_emb}", font_size=36)
                hdr3[0].set_color(C_GOLD)
                hdr3[1].set_color(C_GREY)
                hdr3[2].set_color(C_BLUE)
                hdr3[3].set_color(C_GREY)
                hdr3[4].set_color(C_TEAL)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.18, lo=0.30, hi=0.48), fixed_3d=True, morph=True)
                self.set_shape_badge(
                    r"\mathbb{R}^3 \text{ slice of } \mathbb{R}^{32}",
                    color=C_GOLD,
                    run_time=self.cue_time(0.12, lo=0.18, hi=0.30),
                    fixed_3d=True,
                )

                self.play(
                    FadeOut(top_cluster),
                    FadeOut(pos_table),
                    FadeOut(pos_vecs),
                    FadeOut(pluses),
                    FadeOut(pos_lookup_1),
                    FadeOut(pos_lookup_2),
                    FadeOut(neq),
                    FadeOut(x_split_eq),
                    run_time=self.cue_time(0.28, lo=0.38, hi=0.60, leave=0.20),
                    rate_func=smooth,
                )

                # Tight axes matching exact tok_3d[1], x1_3d, x2_3d coordinates from b2/b3!
                axes3d = ThreeDAxes(
                    x_range=[-0.6, 2.0, 0.5],
                    y_range=[-0.8, 1.8, 0.5],
                    z_range=[-0.8, 1.0, 0.5],
                    x_length=6.4,
                    y_length=6.4,
                    z_length=4.6,
                    axis_config={"color": "#455064", "stroke_width": 1.6},
                )
                axes3d.move_to([0.35, -0.15, -0.20])

                o3 = axes3d.c2p(0.0, 0.0, 0.0)
                e3 = axes3d.c2p(*tok_3d[1])  # (0.84, 0.52, -0.41)
                x1_3 = axes3d.c2p(*x1_3d)    # (0.42, 1.37, 0.51)
                x2_3 = axes3d.c2p(*x2_3d)    # (1.60, -0.26, 0.44)

                # Crisp Arrow3D with resolution=(14, 14) and NO awkward sphere bulbs over arrow cones
                arr_e = Arrow3D(o3, e3, color=C_BLUE, thickness=0.032, height=0.24, base_radius=0.085, resolution=(14, 14))
                arr_p1 = Arrow3D(e3, x1_3, color=C_TEAL, thickness=0.025, height=0.20, base_radius=0.072, resolution=(14, 14))
                arr_p2 = Arrow3D(e3, x2_3, color=C_TEAL, thickness=0.025, height=0.20, base_radius=0.072, resolution=(14, 14))
                arr_x1 = Arrow3D(o3, x1_3, color=C_GOLD, thickness=0.036, height=0.25, base_radius=0.09, resolution=(14, 14))
                arr_x2 = Arrow3D(o3, x2_3, color=C_GOLD, thickness=0.036, height=0.25, base_radius=0.09, resolution=(14, 14))

                drop1 = DashedLine(x1_3, axes3d.c2p(x1_3d[0], x1_3d[1], 0.0), color=C_GOLD, stroke_width=1.4, stroke_opacity=0.62)
                drop2 = DashedLine(x2_3, axes3d.c2p(x2_3d[0], x2_3d[1], 0.0), color=C_GOLD, stroke_width=1.4, stroke_opacity=0.62)

                # Direct 3D camera-facing labels cleanly offset around the symmetric theta=22 deg Y-fork
                # Register each label right before its FadeIn (add_fixed_orientation_mobjects calls self.add!)
                lbl_e3 = MathTex(r"e_e", font_size=28, color=C_BLUE).move_to(e3 + np.array([0.05, 0.25, -0.40]))
                lbl_p1 = MathTex(r"+p_1", font_size=24, color=C_TEAL).move_to((e3 + x1_3) / 2.0 + np.array([0.10, 0.45, -0.05]))
                lbl_p2 = MathTex(r"+p_2", font_size=24, color=C_TEAL).move_to((e3 + x2_3) / 2.0 + np.array([0.42, -0.64, -0.44]))
                lbl_x1 = MathTex(r"x_1", font_size=29, color=C_GOLD).move_to(x1_3 + np.array([0.0, 0.35, 0.32]))
                lbl_x2 = MathTex(r"x_2", font_size=29, color=C_GOLD).move_to(x2_3 + np.array([0.18, -0.35, 0.32]))
                labels_3d = [lbl_e3, lbl_p1, lbl_p2, lbl_x1, lbl_x2]

                legend_3d = (
                    VGroup(
                        MathTex(r"e_e = (+0.84, +0.52, -0.41)", font_size=20, color=C_BLUE),
                        MathTex(r"+p_1,\; +p_2 \;\text{(slot offsets)}", font_size=20, color=C_TEAL),
                        MathTex(r"x_1 = (+0.42, +1.37, +0.51)", font_size=20, color=C_GOLD),
                        MathTex(r"x_2 = (+1.60, -0.26, +0.44)", font_size=20, color=C_GOLD),
                    )
                    .arrange(DOWN, buff=0.14, aligned_edge=LEFT)
                    .to_corner(UL, buff=0.38)
                    .shift(DOWN * 0.68)
                )
                self.add_fixed_in_frame_mobjects(legend_3d[0])

                # Optimal azimuth theta=18 deg separates o, e_e, x_1, x_2 into a clean wide Y-fork!
                self.move_camera(
                    phi=66 * DEGREES,
                    theta=18 * DEGREES,
                    run_time=self.cue_time(0.85, lo=1.20, hi=3.20, leave=0.20),
                    added_anims=[Create(axes3d), FadeIn(legend_3d[0])],
                )
                self.begin_ambient_camera_rotation(rate=0.06)

            # Cue 4b: Both letter e's start at the exact same point e_e (ambient orbit already alive!)
            with self.microbeat("b4b_start_same"):
                e_pulse = Dot(e3, color=C_YELLOW, radius=0.09)
                self.add_fixed_orientation_mobjects(lbl_e3)
                self.play(
                    FadeIn(arr_e),
                    FadeIn(lbl_e3),
                    FadeIn(e_pulse),
                    run_time=self.cue_time(0.58, lo=0.75, hi=1.40, leave=0.20),
                    rate_func=smooth,
                )
                self.play(
                    Indicate(e_pulse, color=C_YELLOW, scale_factor=1.6),
                    run_time=self.cue_time(0.88, lo=0.55, hi=1.10, leave=0.20),
                    rate_func=smooth,
                )

            # Cue 4c: Position offsets +p_1, +p_2 push them apart into x_1 and x_2 while camera orbits!
            with self.microbeat("b4c_push_apart"):
                self.add_fixed_orientation_mobjects(lbl_p1, lbl_p2)
                self.add_fixed_in_frame_mobjects(legend_3d[1])
                self.play(
                    FadeOut(e_pulse),
                    FadeIn(arr_p1),
                    FadeIn(arr_p2),
                    FadeIn(lbl_p1),
                    FadeIn(lbl_p2),
                    FadeIn(legend_3d[1]),
                    run_time=self.cue_time(0.45, lo=0.90, hi=1.70, leave=0.40),
                    rate_func=smooth,
                )
                self.add_fixed_orientation_mobjects(lbl_x1, lbl_x2)
                self.add_fixed_in_frame_mobjects(legend_3d[2], legend_3d[3])
                self.play(
                    FadeIn(arr_x1),
                    FadeIn(arr_x2),
                    FadeIn(lbl_x1),
                    FadeIn(lbl_x2),
                    Create(drop1),
                    Create(drop2),
                    FadeIn(legend_3d[2]),
                    FadeIn(legend_3d[3]),
                    run_time=self.cue_time(0.92, lo=1.05, hi=2.00, leave=0.40),
                    rate_func=smooth,
                )

                vec3d_group = VGroup(axes3d, arr_e, arr_p1, arr_p2, arr_x1, arr_x2, drop1, drop2, *labels_3d)

            # Cue 5a: Show 4 gridded Blue (T, C) batch slabs + 1 gridded Teal (T, C) position prism
            with self.microbeat("b5a_batch_share"):
                self.stop_ambient_camera_rotation()

                hdr4 = MathTex(r"(B, T, C)", r"+", r"(T, C)", r"\;\longrightarrow\;", r"(B, T, C)", font_size=34)
                hdr4[0].set_color(C_BLUE)
                hdr4[1].set_color(C_GREY)
                hdr4[2].set_color(C_TEAL)
                hdr4[3].set_color(C_GREY)
                hdr4[4].set_color(C_GOLD)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.18, lo=0.28, hi=0.45), fixed_3d=True)
                self.set_shape_badge(
                    r"B=4 \text{ slices share } (T,C)",
                    color=C_GOLD,
                    run_time=self.cue_time(0.12, lo=0.18, hi=0.28),
                    fixed_3d=True,
                )

                self.play(
                    FadeOut(vec3d_group),
                    *[FadeOut(m) for m in legend_3d],
                    run_time=self.cue_time(0.22, lo=0.32, hi=0.50, leave=0.15),
                )
                self.remove_fixed_in_frame_mobjects(*legend_3d)
                self.remove_fixed_orientation_mobjects(*labels_3d)
                self.move_camera(phi=62 * DEGREES, theta=-42 * DEGREES, run_time=self.cue_time(0.24, lo=0.35, hi=0.55, leave=0.15))

                z_levels = [1.35, 0.45, -0.45, -1.35]
                batch_slabs = VGroup()
                for z in z_levels:
                    slab = _make_tensor_prism(
                        dims=(2.4, 1.4, 0.34),
                        color=C_BLUE,
                        fill_opacity=0.34,
                        stroke_width=1.4,
                        n_rows=4,
                        n_cols=6,
                    )
                    slab.move_to([-2.05, 0.0, z])
                    batch_slabs.add(slab)

                pos_prism = _make_tensor_prism(
                    dims=(2.4, 1.4, 0.34),
                    color=C_TEAL,
                    fill_opacity=0.46,
                    stroke_width=1.8,
                    n_rows=4,
                    n_cols=6,
                )
                pos_prism.move_to([2.95, 0.0, 0.35])

                left_tag = MathTex(r"\text{tok\_emb}\;(B{=}4, T, C)", font_size=22, color=C_BLUE).move_to([-2.65, -2.55, 0])
                right_tag = MathTex(r"\text{pos\_emb}\;(T, C)", font_size=22, color=C_TEAL).move_to([3.75, -2.55, 0])
                self.add_fixed_in_frame_mobjects(left_tag, right_tag)

                self.play(
                    LaggedStart(*[FadeIn(s) for s in batch_slabs], lag_ratio=0.14),
                    FadeIn(pos_prism),
                    FadeIn(left_tag),
                    FadeIn(right_tag),
                    run_time=self.cue_time(0.90, lo=1.10, hi=2.60, leave=0.15),
                    rate_func=smooth,
                )
                self.begin_ambient_camera_rotation(rate=0.06)

            # Cue 5b: Broadcast Teal copies across all 4 slabs -> Gold fusion -> FadeOut pos_prism + live orbit!
            with self.microbeat("b5b_broadcast"):

                ghosts = VGroup()
                for _ in range(4):
                    g = pos_prism.copy()
                    g.slab.set_fill(C_TEAL, opacity=0.34)
                    ghosts.add(g)

                self.play(
                    *[ghosts[i].animate.move_to(batch_slabs[i].get_center()) for i in range(4)],
                    FadeOut(left_tag),
                    FadeOut(right_tag),
                    run_time=self.cue_time(0.48, lo=1.15, hi=2.10, leave=0.45),
                    rate_func=smooth,
                )
                self.remove_fixed_in_frame_mobjects(left_tag, right_tag)

                fused_tag = MathTex(
                    r"x = \text{tok\_emb} + \text{pos\_emb}\;(B{=}4, T, C)",
                    font_size=23,
                    color=C_GOLD,
                ).move_to([0.0, -2.55, 0])
                self.add_fixed_in_frame_mobjects(fused_tag)

                # Fuse into Gold stack AND cleanly fade out pos_prism & recenter stack (zero tag overlap)!
                # Animate disjoint leaf children (s.slab, s.grid_lines) — never parent batch_slabs concurrently!
                self.play(
                    FadeOut(ghosts),
                    FadeOut(pos_prism),
                    FadeIn(fused_tag),
                    *[
                        s.slab.animate.shift(RIGHT * 1.45).set_fill(C_GOLD, opacity=0.46).set_stroke(C_GOLD, width=1.6)
                        for s in batch_slabs
                    ],
                    *[
                        s.grid_lines.animate.shift(RIGHT * 1.45).set_stroke(C_GOLD, opacity=0.68)
                        for s in batch_slabs
                    ],
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.10, leave=0.45),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Next-Token Logits
        # -------------------------------------------------------------------
        with self.chapter(
            "Next-Token Logits",
            "Passing each combined vector through lm_head scores every character in the 65-token vocabulary.",
            slug="ch4_lm_head",
        ):
            # Cue 6a: Return to crisp 2D and show x_2 = e_e + p_2 entering lm_head
            with self.microbeat("b6a_knows_both"):
                self.stop_ambient_camera_rotation()

                hdr5 = MathTex(r"\text{logits}", r"=", r"\text{lm\_head}(x)", font_size=36)
                hdr5[0].set_color(C_YELLOW)
                hdr5[1].set_color(C_GREY)
                hdr5[2].set_color(C_GOLD)
                self.set_header(hdr5, y=3.36, run_time=self.cue_time(0.16, lo=0.28, hi=0.45), fixed_3d=True)
                self.set_shape_badge(
                    r"(B,T,32) \to (B,T,65)",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.12, lo=0.18, hi=0.28),
                    fixed_3d=True,
                )

                self.play(
                    FadeOut(batch_slabs),
                    FadeOut(fused_tag),
                    run_time=self.cue_time(0.20, lo=0.30, hi=0.48, leave=0.20),
                )
                self.remove_fixed_in_frame_mobjects(fused_tag)
                self.move_camera(phi=0 * DEGREES, theta=-90 * DEGREES, run_time=self.cue_time(0.24, lo=0.38, hi=0.60, leave=0.20))

                x2_col = make_numeric_vector(
                    x2_3d,
                    color=C_GOLD,
                    cell_w=0.92,
                    cell_h=0.38,
                    gap=0.05,
                    font_size=22,
                    label_tex=r"x_2 = e_e + p_2",
                    label_dir=DOWN,
                    horizontal=False,
                    ellipsis=True,
                )
                x2_col.move_to([-4.70, -0.08, 0])
                mid_y = x2_col.cells.get_center()[1]

                both_tag = Text("char 'e' + slot 2", font=FONT_SANS, font_size=16, color=C_SILVER).next_to(
                    x2_col, UP, buff=0.16
                )

                lm_gate = make_gate_box(r"\text{lm\_head}", r"\text{Linear}(32 \to 65)", color=C_GOLD, width=2.35, height=1.10)
                lm_gate.move_to([-1.25, mid_y, 0])

                arr_in = Arrow(
                    [x2_col.brackets.get_right()[0] + 0.14, mid_y, 0],
                    [lm_gate.box.get_left()[0] - 0.10, mid_y, 0],
                    buff=0,
                    color=C_GOLD,
                    stroke_width=2.6,
                )

                self.play(
                    FadeIn(x2_col, shift=RIGHT * 0.18),
                    FadeIn(both_tag),
                    GrowArrow(arr_in),
                    FadeIn(lm_gate, scale=0.92),
                    run_time=self.cue_time(0.94, lo=1.30, hi=3.60, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 6b: Render ALL 65 sharp-corner vocab logit bars, highlighting id 49 ('k')
            with self.microbeat("b6b_vocab_scores"):
                rng = np.random.default_rng(1337)
                bar_vals = rng.uniform(0.12, 0.56, size=65)
                # Give a couple realistic runner-up logits and a clear peak at id 49 ('k')
                bar_vals[43] = 0.48
                bar_vals[57] = 0.54
                bar_vals[49] = 0.96
                peak_idx = 49

                base_y = -1.35
                x_start = 1.15
                bar_w = 0.056
                bar_gap = 0.018
                pitch = bar_w + bar_gap
                total_span = 65 * pitch - bar_gap

                baseline = Line(
                    [x_start - 0.14, base_y, 0],
                    [x_start + total_span + 0.14, base_y, 0],
                    color=C_GREY,
                    stroke_width=1.6,
                )
                tick_0 = MathTex("0", font_size=18, color=C_GREY).next_to([x_start, base_y, 0], DOWN, buff=0.10)
                tick_64 = MathTex("64", font_size=18, color=C_GREY).next_to(
                    [x_start + total_span, base_y, 0], DOWN, buff=0.10
                )

                bars = VGroup()
                for i, h_norm in enumerate(bar_vals):
                    h = 2.68 * float(h_norm)
                    is_peak = i == peak_idx
                    bar = Rectangle(
                        width=bar_w,
                        height=h,
                        fill_color=C_YELLOW if is_peak else lerp_hex("#1B2432", C_BLUE, 0.30 + 0.55 * float(h_norm)),
                        fill_opacity=1.0,
                        stroke_color=C_YELLOW if is_peak else C_BLUE,
                        stroke_width=1.4 if is_peak else 0.4,
                    )
                    bar.move_to([x_start + i * pitch + bar_w / 2.0, base_y + h / 2.0, 0])
                    bars.add(bar)

                spec_lbl = Text("65 vocab logits (next-char scores)", font=FONT_SANS, font_size=16, color=C_SILVER).next_to(
                    baseline, DOWN, buff=0.40
                )
                peak_tag = MathTex(r"\text{id } 49:\;\text{'k'}", font_size=23, color=C_YELLOW).next_to(
                    bars[peak_idx], UP, buff=0.16
                )
                arr_out = Arrow(
                    [lm_gate.box.get_right()[0] + 0.10, mid_y, 0],
                    [x_start - 0.22, mid_y, 0],
                    buff=0,
                    color=C_YELLOW,
                    stroke_width=2.6,
                )

                self.play(
                    ShowPassingFlash(arr_in.copy().set_color(C_YELLOW).set_stroke(width=4.5), time_width=0.55),
                    ShowPassingFlash(
                        SurroundingRectangle(lm_gate.box, color=C_YELLOW, buff=0.02, stroke_width=3.6),
                        time_width=0.65,
                    ),
                    GrowArrow(arr_out),
                    Create(baseline),
                    FadeIn(tick_0),
                    FadeIn(tick_64),
                    FadeIn(spec_lbl),
                    run_time=self.cue_time(0.32, lo=0.85, hi=1.50, leave=0.45),
                    rate_func=smooth,
                )
                self.play(
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.020),
                    run_time=self.cue_time(0.68, lo=1.60, hi=3.10, leave=0.45),
                    rate_func=smooth,
                )
                peak_glow = SurroundingRectangle(bars[peak_idx], color=C_YELLOW, buff=0.05, stroke_width=2.0)
                self.play(
                    Create(peak_glow),
                    FadeIn(peak_tag, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.94, lo=0.90, hi=1.70, leave=0.45),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
