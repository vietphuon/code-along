"""Video 7 (Let's build GPT) Training Ladder Part 1 (Parts D-G): 3b1b Manim CE 0.22.1 scenes.

Four scenes matching the full Grant Sanderson 3b1b craft bar:
  - Step7D4 (7:d4): BeatMovingCameraScene, 12 one-sentence cues in 4 chapters:
    Train 1-head self-attention and beat the 2.49 bigram floor down to 2.41.
  - Step7E2 (7:e2): BeatMovingCameraScene, 12 one-sentence cues in 4 chapters:
    Train 4-head MultiHeadAttention (head_size = 32 // 4 = 8) and drop val loss from 2.41 to 2.28.
  - Step7F2 (7:f2): BeatMovingCameraScene, 12 one-sentence cues in 4 chapters:
    Add per-token FeedForward MLP after MultiHeadAttention, dropping val loss from 2.28 to 2.25.
  - Step7G2 (7:g2): BeatMovingCameraScene, 13 one-sentence cues in 4 chapters:
    Stack 3 Residual Blocks with skip highways, output projections, and 4x FFWD for the big jump
    from 2.25 down to 2.07.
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
    MoveAlongPath,
    Rectangle,
    ShowPassingFlash,
    SurroundingRectangle,
    VGroup,
    VMobject,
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


def _make_loss_axes(
    origin: tuple[float, float] = (-4.5, -2.05),
    width: float = 9.0,
    height: float = 4.0,
    x_max: float = 5000.0,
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
    for xv in (0, 1000, 2000, 3000, 4000, 5000):
        p = to_pt(xv, y_min)
        ticks.add(Line(p + DOWN * 0.06, p + UP * 0.06, color=C_GREY, stroke_width=1.2))
        lbl = MathTex(f"{xv // 1000}k" if xv > 0 else "0", font_size=18, color=C_GREY)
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


def _make_curve(points: list[tuple[float, float]], to_pt: callable, color: str, stroke_width: float = 3.0) -> VMobject:
    pts = [to_pt(s, v) for s, v in points]
    curve = VMobject(color=color, stroke_width=stroke_width)
    curve.set_points_smoothly(pts)
    return curve


def _make_ladder_bars(
    items: list[tuple[str, float, str]],
    y_base: float = -1.85,
    max_bar_h: float = 3.25,
    v_min: float = 1.90,
    v_max: float = 2.60,
    bar_w: float = 1.30,
    spacing: float = 2.15,
    highlight_last: bool = True,
) -> tuple[VGroup, list[Rectangle], VGroup]:
    """Sharp-corner validation-loss comparison ladder (lower bar = better loss)."""
    n = len(items)
    xs = [((i - (n - 1) / 2.0) * spacing) for i in range(n)]
    span = max(3.6, (n - 1) * spacing + bar_w + 1.1)
    base = Line([-span / 2.0, y_base, 0.0], [span / 2.0, y_base, 0.0], color=C_DIM, stroke_width=1.6)
    bars: list[Rectangle] = []
    labels = VGroup()
    for i, (name_tex, val, col) in enumerate(items):
        frac = max(0.12, min(1.0, (val - v_min) / (v_max - v_min)))
        h = frac * max_bar_h
        is_hi = highlight_last and (i == n - 1)
        b = _sharp_bar(bar_w, h, col, stroke_width=2.4 if is_hi else 1.5)
        b.move_to([xs[i], y_base + h / 2.0, 0.0])
        bars.append(b)
        val_txt = MathTex(f"{val:.2f}", font_size=26 if is_hi else 23, color=C_YELLOW if is_hi else col)
        val_txt.next_to(b, UP, buff=0.14)
        name_txt = MathTex(name_tex, font_size=21, color=C_WHITE if is_hi else C_SILVER)
        name_txt.next_to(b, DOWN, buff=0.18)
        labels.add(val_txt, name_txt)
    grp = VGroup(base, *bars, labels)
    return grp, bars, labels


# ===========================================================================
# 7:d4 — Train the 1-head self-attention model and beat bigram
# ===========================================================================
class Step7D4(BeatMovingCameraScene):
    step_id = "7:d4"
    step_title = "Train the 1-head self-attention model and beat bigram"

    NARRATION = [
        # Chapter 1: Breaking the Bigram Ceiling
        {
            "id": "d4_1a_bigram_floor",
            "narration": "Our bigram baseline hit a hard validation floor at 2.49 because each character only ever saw itself.",
            "pause": 0.28,
        },
        {
            "id": "d4_1b_blind_context",
            "narration": "Even with an eight token window, the bigram lookup table ignores all seven earlier characters completely.",
            "pause": 0.28,
        },
        {
            "id": "d4_1c_single_head_pipe",
            "narration": "Now we wire one causal self attention head of size 32 between the embeddings and the language model head.",
            "pause": 0.32,
        },
        # Chapter 2: Inside One Causal Head
        {
            "id": "d4_2a_qkv_proj",
            "narration": "Token and position embeddings sum into a 32 channel vector that projects into queries, keys, and values.",
            "pause": 0.28,
        },
        {
            "id": "d4_2b_causal_grid",
            "narration": "Through the lower triangular mask, every token can finally query earlier characters without peeking into the future.",
            "pause": 0.30,
        },
        {
            "id": "d4_2c_value_blend",
            "narration": "The softmax weights blend those past value vectors into a context aware state right before predicting the next character.",
            "pause": 0.32,
        },
        # Chapter 3: The 5,000-Step Loss Curve
        {
            "id": "d4_3a_train_setup",
            "narration": "We train this single head model for 5,000 steps with batch size 32, block size 8, and learning rate 0.001.",
            "pause": 0.28,
        },
        {
            "id": "d4_3b_curve_drop",
            "narration": "Validation loss drops steadily from above 4.2, crosses the 2.49 bigram floor, and settles around 2.41.",
            "pause": 0.32,
        },
        {
            "id": "d4_3c_bar_compare",
            "narration": "That 0.08 improvement proves that letting tokens look back at history immediately beats pure character statistics.",
            "pause": 0.32,
        },
        # Chapter 4: The Single-Head Bottleneck
        {
            "id": "d4_4a_one_channel",
            "narration": "Yet a single head must squeeze every pattern, from spelling to spacing and punctuation, through one weight vector.",
            "pause": 0.28,
        },
        {
            "id": "d4_4b_one_softmax",
            "narration": "Because one softmax can only focus strongly on one kind of relationship at a time, its representation hits a limit.",
            "pause": 0.30,
        },
        {
            "id": "d4_4c_next_multihead",
            "narration": "Next in Part E, we split those 32 channels into four parallel heads so tokens can track multiple patterns at once.",
            "pause": 0.42,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Breaking the Bigram Ceiling
        # -------------------------------------------------------------------
        with self.chapter(
            "Breaking the Bigram Ceiling",
            "Bigram plateaus at 2.49 because tokens never look back; wiring one causal Head opens the window.",
            slug="ch1_bigram_ceiling",
        ):
            with self.microbeat("d4_1a_bigram_floor"):
                hdr1 = MathTex(
                    r"\text{Bigram Floor: } 2.49 \quad\longrightarrow\quad \text{Add 1 Self-Attention Head}",
                    font_size=30,
                )
                hdr1.set_color(C_BLUE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.24, lo=0.25, hi=0.45))
                self.set_shape_badge(
                    r"T=8,\; C=32,\; V=65",
                    color=C_BLUE,
                    run_time=self.cue_time(0.14, lo=0.18, hi=0.30),
                )

                toks8 = ["F", "i", "r", "s", "t", r"\textvisiblespace", "C", "i"]
                xs8 = np.linspace(-4.2, 4.2, 8)
                tok_boxes = VGroup()
                for i, ch in enumerate(toks8):
                    is_last = i == 7
                    b = Rectangle(
                        width=0.92,
                        height=0.68,
                        fill_color=lerp_hex("#060A10", C_GOLD if is_last else C_DIM, 0.28 if is_last else 0.35),
                        fill_opacity=1.0,
                        stroke_color=C_GOLD if is_last else C_GREY,
                        stroke_width=2.0 if is_last else 1.2,
                    ).move_to([xs8[i], 0.95, 0.0])
                    t = MathTex(rf"\text{{{ch}}}" if not ch.startswith("\\") else rf"\text{{{ch}}}", font_size=24, color=C_WHITE if is_last else C_SILVER).move_to(b)
                    idx = MathTex(rf"t={i}", font_size=16, color=C_GREY).next_to(b, UP, buff=0.10)
                    tok_boxes.add(VGroup(b, t, idx))

                floor_tag = VGroup(
                    Rectangle(width=3.8, height=0.66, fill_color=C_RED_D, fill_opacity=0.85, stroke_color=C_RED, stroke_width=1.6),
                    MathTex(r"\text{Bigram Val Loss} \approx 2.49", font_size=24, color=C_WHITE),
                ).move_to([0.0, -1.35, 0.0])
                floor_tag[1].move_to(floor_tag[0])

                self.play(
                    FadeIn(tok_boxes),
                    FadeIn(floor_tag, shift=UP * 0.12),
                    run_time=self.cue_time(0.84, lo=0.70, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("d4_1b_blind_context"):
                # Show X marks over t=0..6 and lone downward arrow from t=7
                blind_frame = SurroundingRectangle(VGroup(*[tok_boxes[i][0] for i in range(7)]), color=C_RED, buff=0.12, stroke_width=1.6)
                blind_lbl = MathTex(r"\text{Ignored by Bigram (7 past tokens unseen)}", font_size=21, color=C_RED)
                blind_lbl.next_to(blind_frame, DOWN, buff=0.18)

                lone_arr = Arrow(
                    tok_boxes[7][0].get_bottom() + DOWN * 0.04,
                    [xs8[7], -0.45, 0.0],
                    buff=0.04,
                    color=C_GOLD,
                    stroke_width=2.6,
                )
                lone_lbl = MathTex(r"\text{logits}", font_size=22, color=C_GOLD).next_to(lone_arr, DOWN, buff=0.10)

                self.play(
                    Create(blind_frame),
                    FadeIn(blind_lbl, shift=UP * 0.08),
                    GrowArrow(lone_arr),
                    FadeIn(lone_lbl),
                    run_time=self.cue_time(0.86, lo=0.75, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch1_blind = VGroup(tok_boxes, floor_tag, blind_frame, blind_lbl, lone_arr, lone_lbl)

            with self.microbeat("d4_1c_single_head_pipe"):
                self.play(
                    FadeOut(ch1_blind),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                g_emb = make_gate_box(r"\text{Tok} + \text{Pos}", r"(B,\,8,\,32)", color=C_BLUE, width=2.55, height=1.05).move_to([-4.2, 0.10, 0.0])
                g_head = make_gate_box(r"\text{Head}(32)", r"\text{causal self-attn}", color=C_YELLOW, width=2.80, height=1.12).move_to([0.0, 0.10, 0.0])
                # Crisp dark text on yellow highlight border, dark fill inside make_gate_box is already high contrast
                g_lm = make_gate_box(r"\text{LM Head}", r"32 \to 65", color=C_TEAL, width=2.35, height=1.05).move_to([4.2, 0.10, 0.0])
                a1 = Arrow(g_emb.get_right(), g_head.get_left(), buff=0.14, color=C_SILVER, stroke_width=2.4)
                a2 = Arrow(g_head.get_right(), g_lm.get_left(), buff=0.14, color=C_SILVER, stroke_width=2.4)
                pipe_cap = MathTex(r"\text{SingleHeadLM: first time } x_t \text{ reads } x_{0..t}", font_size=24, color=C_SILVER).move_to([0.0, -1.55, 0.0])

                self.play(
                    FadeIn(g_emb), GrowArrow(a1), FadeIn(g_head), GrowArrow(a2), FadeIn(g_lm),
                    FadeIn(pipe_cap, shift=UP * 0.10),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch1_pipe = VGroup(g_emb, g_head, g_lm, a1, a2, pipe_cap)

        # -------------------------------------------------------------------
        # CHAPTER 2: Inside One Causal Head
        # -------------------------------------------------------------------
        with self.chapter(
            "Inside One Causal Head",
            "Token plus position embeddings project into Q, K, V, and causal tril blends past values.",
            slug="ch2_inside_head",
        ):
            with self.microbeat("d4_2a_qkv_proj"):
                self.play(
                    FadeOut(ch1_pipe),
                    run_time=self.cue_time(0.20, lo=0.20, hi=0.35, leave=0.35),
                    rate_func=smooth,
                )
                hdr2 = MathTex(r"\text{Inside } \text{Head}(n_{\text{embd}}=32):\; Q,\,K,\,V \text{ + Causal Mask}", font_size=30, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.22, hi=0.40))
                self.set_shape_badge(r"Q,K,V:\;(B,8,32)", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                x_in = make_gate_box(r"x = e_{\text{tok}} + e_{\text{pos}}", r"32\text{ channels}", color=C_BLUE, width=2.95, height=1.00).move_to([-4.35, 0.0, 0.0])
                q_box = make_gate_box(r"Q = W_Q x", r"32 \to 32", color=C_GOLD, width=2.25, height=0.84).move_to([-0.35, 1.35, 0.0])
                k_box = make_gate_box(r"K = W_K x", r"32 \to 32", color=C_TEAL, width=2.25, height=0.84).move_to([-0.35, 0.0, 0.0])
                v_box = make_gate_box(r"V = W_V x", r"32 \to 32", color=C_PURPLE, width=2.25, height=0.84).move_to([-0.35, -1.35, 0.0])
                aq = Arrow(x_in.get_right(), q_box.get_left(), buff=0.14, color=C_GOLD, stroke_width=2.2)
                ak = Arrow(x_in.get_right(), k_box.get_left(), buff=0.14, color=C_TEAL, stroke_width=2.2)
                av = Arrow(x_in.get_right(), v_box.get_left(), buff=0.14, color=C_PURPLE, stroke_width=2.2)

                self.play(
                    FadeIn(x_in),
                    LaggedStart(
                        FadeIn(VGroup(aq, q_box)),
                        FadeIn(VGroup(ak, k_box)),
                        FadeIn(VGroup(av, v_box)),
                        lag_ratio=0.18,
                    ),
                    run_time=self.cue_time(0.86, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("d4_2b_causal_grid"):
                w_mat = [
                    [1.00, 0.00, 0.00, 0.00, 0.00],
                    [0.38, 0.62, 0.00, 0.00, 0.00],
                    [0.21, 0.34, 0.45, 0.00, 0.00],
                    [0.14, 0.22, 0.28, 0.36, 0.00],
                    [0.09, 0.16, 0.24, 0.31, 0.20],
                ]
                grid = AttentionGrid(5, cell_w=0.62, cell_h=0.46, gap=0.04).move_to([3.45, 0.25, 0.0])
                g_lbls = VGroup()
                for r in range(5):
                    for c in range(5):
                        if c > r:
                            grid.rects[r][c].set_fill("#1A0B0B", opacity=1.0).set_stroke(C_RED_D, width=0.9)
                            t = grid.make_cell_label(r, c, r"-\infty", color=C_RED, font_size=15)
                        else:
                            v = w_mat[r][c]
                            grid.rects[r][c].set_fill(lerp_hex("#08131E", C_BLUE, 0.20 + 0.72 * v), opacity=1.0).set_stroke(C_BLUE_D, width=0.9)
                            t = grid.make_cell_label(r, c, f"{v:.2f}", color=C_WHITE, font_size=15)
                        g_lbls.add(t)
                g_title = MathTex(r"\text{wei} = \text{softmax}\!\left(\frac{QK^{\top}}{\sqrt{32}}\right)", font_size=22, color=C_BLUE).next_to(grid, UP, buff=0.18)
                a_qk = Arrow(k_box.get_right(), grid.get_left(), buff=0.14, color=C_BLUE, stroke_width=2.2)

                self.play(
                    GrowArrow(a_qk),
                    FadeIn(g_title),
                    FadeIn(grid),
                    FadeIn(g_lbls),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("d4_2c_value_blend"):
                out_eq = MathTex(
                    r"\text{out} = \text{wei} \cdot V \;\longrightarrow\; \text{context-aware } (B,\,8,\,32)",
                    font_size=24,
                    color=C_GREEN,
                ).move_to([1.35, -2.05, 0.0])
                v_arc = CurvedArrow(
                    v_box.get_right() + RIGHT * 0.04,
                    grid.get_bottom() + DOWN * 0.08,
                    angle=0.28,
                    color=C_PURPLE,
                    stroke_width=2.2,
                    tip_length=0.14,
                )
                self.play(
                    Create(v_arc),
                    FadeIn(out_eq, shift=UP * 0.10),
                    ShowPassingFlash(grid.brackets.copy().set_color(C_YELLOW), time_width=0.5),
                    run_time=self.cue_time(0.86, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )
                ch2_all = VGroup(x_in, q_box, k_box, v_box, aq, ak, av, grid, g_lbls, g_title, a_qk, v_arc, out_eq)

        # -------------------------------------------------------------------
        # CHAPTER 3: The 5,000-Step Loss Curve
        # -------------------------------------------------------------------
        with self.chapter(
            "The 5,000-Step Loss Curve",
            "Training 1-Head for 5,000 steps crosses Bigram's 2.49 floor and lands at 2.41.",
            slug="ch3_loss_curve",
        ):
            with self.microbeat("d4_3a_train_setup"):
                self.play(FadeOut(ch2_all), run_time=self.cue_time(0.20, lo=0.20, hi=0.35, leave=0.35), rate_func=smooth)
                hdr3 = MathTex(r"\text{Training 1-Head Self-Attention (5,000 Steps)}", font_size=30, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.22, hi=0.40))
                self.set_shape_badge(r"B=32,\; T=8,\; \text{lr}=10^{-3}", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                axes, to_pt = _make_loss_axes(y_min=2.0, y_max=4.3, y_ticks=(2.0, 2.5, 3.0, 3.5, 4.0))
                bigram_line = DashedLine(to_pt(0, 2.49), to_pt(5000, 2.49), color=C_RED, stroke_width=2.0, dash_length=0.14)
                bigram_lbl = MathTex(r"\text{Bigram floor: } 2.49", font_size=21, color=C_RED).next_to(to_pt(4900, 2.49), UP, buff=0.10).shift(LEFT * 1.1)

                self.play(
                    FadeIn(axes),
                    Create(bigram_line),
                    FadeIn(bigram_lbl),
                    run_time=self.cue_time(0.86, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("d4_3b_curve_drop"):
                h1_pts = [
                    (0, 4.22), (500, 2.86), (1000, 2.63), (1500, 2.54),
                    (2000, 2.49), (2500, 2.46), (3000, 2.44), (3500, 2.43),
                    (4000, 2.42), (4500, 2.415), (5000, 2.41),
                ]
                h1_curve = _make_curve(h1_pts, to_pt, color=C_BLUE, stroke_width=3.4)
                end_dot = Dot(to_pt(5000, 2.41), radius=0.08, color=C_YELLOW)
                pill_bg = Rectangle(width=2.35, height=0.46, fill_color=C_YELLOW, fill_opacity=1.0, stroke_width=0)
                pill_txt = MathTex(r"\text{1-Head: } 2.41", font_size=22, color=BLACK)
                pill = VGroup(pill_bg, pill_txt)
                pill_txt.move_to(pill_bg)
                pill.next_to(end_dot, DOWN + LEFT, buff=0.16)

                self.play(
                    Create(h1_curve),
                    FadeIn(end_dot),
                    FadeIn(pill, shift=UP * 0.08),
                    run_time=self.cue_time(0.88, lo=0.90, hi=2.30, leave=0.25),
                    rate_func=smooth,
                )
                ch3_curve = VGroup(axes, bigram_line, bigram_lbl, h1_curve, end_dot, pill)

            with self.microbeat("d4_3c_bar_compare"):
                self.play(FadeOut(ch3_curve), run_time=self.cue_time(0.20, lo=0.20, hi=0.35, leave=0.35), rate_func=smooth)
                bars_grp, bars, b_lbls = _make_ladder_bars(
                    [
                        (r"\text{Bigram}", 2.49, C_RED),
                        (r"\text{1-Head}", 2.41, C_BLUE),
                    ],
                    v_min=2.00,
                    v_max=2.60,
                    bar_w=1.55,
                    spacing=2.9,
                )
                delta = MathTex(r"-0.08 \text{ val loss (context unlocked)}", font_size=25, color=C_GREEN).move_to([0.0, 2.20, 0.0])

                self.play(
                    FadeIn(bars_grp[0]),
                    GrowFromEdge(bars[0], DOWN),
                    GrowFromEdge(bars[1], DOWN),
                    FadeIn(b_lbls),
                    FadeIn(delta, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch3_bars = VGroup(bars_grp, delta)

        # -------------------------------------------------------------------
        # CHAPTER 4: The Single-Head Bottleneck
        # -------------------------------------------------------------------
        with self.chapter(
            "The Single-Head Bottleneck",
            "One softmax weight vector can only attend to one pattern at a time; Part E splits into 4 heads.",
            slug="ch4_bottleneck",
        ):
            with self.microbeat("d4_4a_one_channel"):
                self.play(FadeOut(ch3_bars), run_time=self.cue_time(0.20, lo=0.20, hi=0.35, leave=0.35), rate_func=smooth)
                hdr4 = MathTex(r"\text{Why 1 Head Plateaus at } 2.41", font_size=30, color=C_PURPLE)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.22, hi=0.40))
                self.set_shape_badge(r"1 \times 32 \to 4 \times 8", color=C_PURPLE, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                cues_left = VGroup(
                    make_gate_box(r"\text{Spelling}", "", color=C_BLUE, width=2.2, height=0.66),
                    make_gate_box(r"\text{Spacing}", "", color=C_TEAL, width=2.2, height=0.66),
                    make_gate_box(r"\text{Punctuation}", "", color=C_GOLD, width=2.2, height=0.66),
                ).arrange(DOWN, buff=0.34).move_to([-3.6, 0.10, 0.0])

                funnel = make_gate_box(r"\text{1 Head}", r"1\text{ softmax}", color=C_RED, width=2.4, height=1.25).move_to([0.4, 0.10, 0.0])
                f_arrs = VGroup(*[
                    Arrow(
                        cues_left[i].get_right(),
                        funnel.get_left() + UP * (0.36 - 0.36 * i),
                        buff=0.14,
                        color=C_SILVER,
                        stroke_width=2.0,
                    )
                    for i in range(3)
                ])

                self.play(
                    FadeIn(cues_left),
                    LaggedStart(*[GrowArrow(a) for a in f_arrs], lag_ratio=0.15),
                    FadeIn(funnel),
                    run_time=self.cue_time(0.86, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("d4_4b_one_softmax"):
                bottleneck_txt = MathTex(
                    r"\text{One weight vector must average competing signals}",
                    font_size=24,
                    color=C_RED,
                ).move_to([0.0, -2.05, 0.0])
                warn_box = SurroundingRectangle(funnel, color=C_RED, buff=0.12, stroke_width=2.0)

                self.play(
                    Create(warn_box),
                    FadeIn(bottleneck_txt, shift=UP * 0.10),
                    run_time=self.cue_time(0.85, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("d4_4c_next_multihead"):
                next_box = VGroup(
                    Rectangle(width=3.35, height=1.25, fill_color=lerp_hex("#060A10", C_TEAL, 0.20), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=2.0),
                    VGroup(
                        MathTex(r"\text{Next: Part E}", font_size=24, color=C_TEAL),
                        MathTex(r"4 \text{ Heads} \times 8 = 32", font_size=22, color=C_WHITE),
                    ).arrange(DOWN, buff=0.10),
                ).move_to([4.15, 0.10, 0.0])
                next_box[1].move_to(next_box[0])
                n_arr = Arrow(funnel.get_right(), next_box.get_left(), buff=0.14, color=C_TEAL, stroke_width=2.4)

                self.play(
                    GrowArrow(n_arr),
                    FadeIn(next_box, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.85, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 7:e2 — Train 4-head MultiHeadAttention and compare
# ===========================================================================
class Step7E2(BeatMovingCameraScene):
    step_id = "7:e2"
    step_title = "Train 4-head MultiHeadAttention and compare"

    NARRATION = [
        # Chapter 1: Splitting the Embedding
        {
            "id": "e2_1a_one_head_start",
            "narration": "With one self attention head of size 32, our model reached 2.41 validation loss.",
            "pause": 0.28,
        },
        {
            "id": "e2_1b_slice_four",
            "narration": "Instead of one wide head, we divide the 32 channels evenly into four subspaces of head size 8.",
            "pause": 0.28,
        },
        {
            "id": "e2_1c_parallel_heads",
            "narration": "MultiHeadAttention runs all four smaller heads in parallel on the exact same input embeddings.",
            "pause": 0.30,
        },
        # Chapter 2: Four Specialized Attention Patterns
        {
            "id": "e2_2a_four_grids",
            "narration": "Each head learns its own query, key, and value projections, creating four independent causal attention maps.",
            "pause": 0.30,
        },
        {
            "id": "e2_2b_specialize",
            "narration": "One head can lock onto the immediately preceding letter while others track word starts, vowels, or punctuation.",
            "pause": 0.32,
        },
        {
            "id": "e2_2c_concat_back",
            "narration": "Concatenating the four eight channel outputs along the last dimension restores the full 32 channel vector.",
            "pause": 0.32,
        },
        # Chapter 3: Pulling Below 1-Head
        {
            "id": "e2_3a_ladder_axes",
            "narration": "We keep every training knob identical: 5,000 steps, batch size 32, block size 8, and embedding size 32.",
            "pause": 0.28,
        },
        {
            "id": "e2_3b_curve_228",
            "narration": "Even with the same channel budget, four parallel heads pull validation loss down from 2.41 to 2.28.",
            "pause": 0.32,
        },
        {
            "id": "e2_3c_three_bars",
            "narration": "That 0.13 drop is even larger than the first leap from bigram to a single head.",
            "pause": 0.32,
        },
        # Chapter 4: Communication Without Computation
        {
            "id": "e2_4a_straight_logits",
            "narration": "Look closely at our forward pass: multi head attention still feeds straight into the final logit projection.",
            "pause": 0.28,
        },
        {
            "id": "e2_4b_no_think",
            "narration": "Tokens now gather rich context across four channels, but they have no private compute to digest what they gathered.",
            "pause": 0.30,
        },
        {
            "id": "e2_4c_next_ffwd",
            "narration": "Next in Part F, we add a per token feed forward network so every token can think on its gathered information.",
            "pause": 0.42,
        },
    ]

    def construct(self) -> None:
        h_cols = [C_BLUE, C_TEAL, C_GOLD, C_PURPLE]

        # -------------------------------------------------------------------
        # CHAPTER 1: Splitting the Embedding
        # -------------------------------------------------------------------
        with self.chapter(
            "Splitting the Embedding",
            "Divide n_embd = 32 into 4 parallel heads of head_size = 8 for simultaneous attention channels.",
            slug="ch1_split_embd",
        ):
            with self.microbeat("e2_1a_one_head_start"):
                hdr1 = MathTex(r"\text{MultiHeadAttention: } 4 \text{ Heads} \times 8 = 32", font_size=31, color=C_TEAL)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.24, lo=0.25, hi=0.45))
                self.set_shape_badge(r"n_{\text{embd}}=32,\; n_{\text{head}}=4", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                full_bar = Rectangle(
                    width=8.4, height=0.82,
                    fill_color=lerp_hex("#060A10", C_BLUE, 0.32), fill_opacity=1.0,
                    stroke_color=C_BLUE, stroke_width=2.0,
                ).move_to([0.0, 0.75, 0.0])
                full_lbl = MathTex(r"\text{1 Head: } \text{head\_size} = 32 \quad (\text{val } 2.41)", font_size=24, color=C_WHITE).move_to(full_bar)

                self.play(
                    FadeIn(full_bar), FadeIn(full_lbl),
                    run_time=self.cue_time(0.84, lo=0.65, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e2_1b_slice_four"):
                slices = VGroup()
                xs4 = np.linspace(-3.30, 3.30, 4)
                for i, col in enumerate(h_cols):
                    r = Rectangle(
                        width=1.88, height=0.82,
                        fill_color=lerp_hex("#060A10", col, 0.34), fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.8,
                    ).move_to([xs4[i], -0.75, 0.0])
                    t = MathTex(rf"\text{{H}}_{i+1}\;(8)", font_size=22, color=C_WHITE).move_to(r)
                    slices.add(VGroup(r, t))
                split_arrs = VGroup(*[
                    Arrow([xs4[i], 0.30, 0.0], [xs4[i], -0.30, 0.0], buff=0.04, color=h_cols[i], stroke_width=2.2)
                    for i in range(4)
                ])
                eq_split = MathTex(r"\text{head\_size} = 32 \mathbin{//} 4 = 8", font_size=24, color=C_YELLOW).move_to([0.0, -1.90, 0.0])

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in split_arrs], lag_ratio=0.12),
                    LaggedStart(*[FadeIn(s, shift=DOWN * 0.12) for s in slices], lag_ratio=0.12),
                    FadeIn(eq_split, shift=UP * 0.08),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e2_1c_parallel_heads"):
                frame4 = SurroundingRectangle(slices, color=C_TEAL, buff=0.16, stroke_width=1.8)
                par_lbl = MathTex(r"\text{nn.ModuleList: 4 heads run in parallel on } x", font_size=22, color=C_TEAL).next_to(frame4, UP, buff=0.14)
                self.play(
                    FadeOut(full_bar), FadeOut(full_lbl), FadeOut(split_arrs),
                    Create(frame4),
                    FadeIn(par_lbl),
                    run_time=self.cue_time(0.86, lo=0.70, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )
                ch1_all = VGroup(slices, eq_split, frame4, par_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: Four Specialized Attention Patterns
        # -------------------------------------------------------------------
        with self.chapter(
            "Four Specialized Attention Patterns",
            "Distinct heads attend to distinct causal relationships, then concatenate back to 32 channels.",
            slug="ch2_four_patterns",
        ):
            with self.microbeat("e2_2a_four_grids"):
                self.play(FadeOut(ch1_all), run_time=self.cue_time(0.20, lo=0.20, hi=0.35, leave=0.35), rate_func=smooth)
                hdr2 = MathTex(r"\text{Four Parallel Causal Heads } \longrightarrow \text{Concat } (B,\,8,\,32)", font_size=30, color=C_BLUE)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.22, hi=0.40))
                self.set_shape_badge(r"4 \times (B,8,8) \to (B,8,32)", color=C_BLUE, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                # 4 compact 4x4 causal grids side by side
                patterns = [
                    # Head 1: previous token (sub-diagonal)
                    [[1.0, 0, 0, 0], [0.85, 0.15, 0, 0], [0.10, 0.80, 0.10, 0], [0.05, 0.10, 0.78, 0.07]],
                    # Head 2: word start (col 0)
                    [[1.0, 0, 0, 0], [0.78, 0.22, 0, 0], [0.74, 0.14, 0.12, 0], [0.72, 0.10, 0.10, 0.08]],
                    # Head 3: vowels / self + mid
                    [[1.0, 0, 0, 0], [0.25, 0.75, 0, 0], [0.15, 0.65, 0.20, 0], [0.12, 0.52, 0.16, 0.20]],
                    # Head 4: broad context / punctuation
                    [[1.0, 0, 0, 0], [0.50, 0.50, 0, 0], [0.33, 0.33, 0.34, 0], [0.26, 0.24, 0.25, 0.25]],
                ]
                titles = [r"\text{Head 1}", r"\text{Head 2}", r"\text{Head 3}", r"\text{Head 4}"]
                roles = [r"\text{prev char}", r"\text{word start}", r"\text{vowels}", r"\text{broad ctx}"]
                xs_g = np.linspace(-4.55, 4.55, 4)

                grids_grp = VGroup()
                role_lbls = VGroup()
                for i in range(4):
                    g = AttentionGrid(4, cell_w=0.46, cell_h=0.40, gap=0.03).move_to([xs_g[i], 0.55, 0.0])
                    col = h_cols[i]
                    for r in range(4):
                        for c in range(4):
                            if c > r:
                                g.rects[r][c].set_fill("#160A0A", opacity=1.0).set_stroke(C_RED_D, width=0.7)
                            else:
                                v = patterns[i][r][c]
                                g.rects[r][c].set_fill(lerp_hex("#070D14", col, 0.12 + 0.85 * v), opacity=1.0).set_stroke(col, width=0.8)
                    gt = MathTex(titles[i], font_size=22, color=col).next_to(g, UP, buff=0.14)
                    rl = MathTex(roles[i], font_size=19, color=C_SILVER).next_to(g, DOWN, buff=0.14)
                    grids_grp.add(VGroup(gt, g))
                    role_lbls.add(rl)

                self.play(
                    LaggedStart(*[FadeIn(g) for g in grids_grp], lag_ratio=0.14),
                    run_time=self.cue_time(0.86, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e2_2b_specialize"):
                self.play(
                    LaggedStart(*[FadeIn(rl, shift=UP * 0.08) for rl in role_lbls], lag_ratio=0.15),
                    LaggedStart(*[ShowPassingFlash(grids_grp[i][1].brackets.copy().set_color(h_cols[i]), time_width=0.45) for i in range(4)], lag_ratio=0.15),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e2_2c_concat_back"):
                cat_bar = VGroup()
                for i, col in enumerate(h_cols):
                    seg = Rectangle(
                        width=1.45, height=0.56,
                        fill_color=lerp_hex("#060A10", col, 0.52), fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.5,
                    )
                    txt = MathTex("8", font_size=20, color=C_WHITE).move_to(seg)
                    cat_bar.add(VGroup(seg, txt))
                cat_bar.arrange(RIGHT, buff=0.04).move_to([0.0, -2.05, 0.0])
                cat_lbl = MathTex(r"\text{torch.cat}(\text{dim}=-1) \;\Rightarrow\; 32 \text{ channels}", font_size=22, color=C_YELLOW).next_to(cat_bar, DOWN, buff=0.12)
                c_arrs = VGroup(*[
                    Arrow(role_lbls[i].get_bottom() + DOWN * 0.04, cat_bar[i].get_top() + UP * 0.04, buff=0.06, color=h_cols[i], stroke_width=1.8)
                    for i in range(4)
                ])

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in c_arrs], lag_ratio=0.10),
                    FadeIn(cat_bar, shift=UP * 0.10),
                    FadeIn(cat_lbl),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch2_all = VGroup(grids_grp, role_lbls, c_arrs, cat_bar, cat_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 3: Pulling Below 1-Head
        # -------------------------------------------------------------------
        with self.chapter(
            "Pulling Below 1-Head",
            "With the exact same 32-channel width, 4 parallel heads drop val loss from 2.41 to 2.28.",
            slug="ch3_curve_228",
        ):
            with self.microbeat("e2_3a_ladder_axes"):
                self.play(FadeOut(ch2_all), run_time=self.cue_time(0.20, lo=0.20, hi=0.35, leave=0.35), rate_func=smooth)
                hdr3 = MathTex(r"\text{Training 4-Head Attention: } 2.41 \longrightarrow 2.28", font_size=30, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.22, hi=0.40))
                self.set_shape_badge(r"5000\text{ steps},\; C=32", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                axes, to_pt = _make_loss_axes(y_min=2.0, y_max=4.3, y_ticks=(2.0, 2.5, 3.0, 3.5, 4.0))
                bigram_line = DashedLine(to_pt(0, 2.49), to_pt(5000, 2.49), color=C_RED, stroke_width=1.8, dash_length=0.14)
                bigram_lbl = MathTex(r"\text{Bigram } 2.49", font_size=19, color=C_RED).next_to(to_pt(4900, 2.49), UP, buff=0.08).shift(LEFT * 0.75)

                h1_pts = [
                    (0, 4.22), (500, 2.86), (1000, 2.63), (1500, 2.54),
                    (2000, 2.49), (2500, 2.46), (3000, 2.44), (3500, 2.43),
                    (4000, 2.42), (4500, 2.415), (5000, 2.41),
                ]
                h1_curve = _make_curve(h1_pts, to_pt, color=C_BLUE_D, stroke_width=2.4)
                h1_lbl = MathTex(r"\text{1-Head } 2.41", font_size=19, color=C_BLUE).next_to(to_pt(5000, 2.41), RIGHT, buff=0.12)

                self.play(
                    FadeIn(axes), Create(bigram_line), FadeIn(bigram_lbl),
                    Create(h1_curve), FadeIn(h1_lbl),
                    run_time=self.cue_time(0.86, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e2_3b_curve_228"):
                h4_pts = [
                    (0, 4.20), (500, 2.72), (1000, 2.50), (1500, 2.41),
                    (2000, 2.36), (2500, 2.33), (3000, 2.31), (3500, 2.30),
                    (4000, 2.29), (4500, 2.285), (5000, 2.28),
                ]
                h4_curve = _make_curve(h4_pts, to_pt, color=C_TEAL, stroke_width=3.5)
                dot4 = Dot(to_pt(5000, 2.28), radius=0.08, color=C_YELLOW)
                pill_bg = Rectangle(width=2.40, height=0.46, fill_color=C_YELLOW, fill_opacity=1.0, stroke_width=0)
                pill_txt = MathTex(r"\text{4-Head: } 2.28", font_size=22, color=BLACK)
                pill_txt.move_to(pill_bg)
                pill = VGroup(pill_bg, pill_txt).move_to(to_pt(3850, 3.08))
                pill_arr = Arrow(pill.get_bottom() + RIGHT * 0.45, dot4.get_top() + UP * 0.04, buff=0.06, color=C_YELLOW, stroke_width=2.0)

                self.play(
                    Create(h4_curve),
                    FadeIn(dot4),
                    FadeIn(pill, shift=DOWN * 0.08),
                    GrowArrow(pill_arr),
                    run_time=self.cue_time(0.88, lo=0.85, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )
                ch3_curve = VGroup(axes, bigram_line, bigram_lbl, h1_curve, h1_lbl, h4_curve, dot4, pill, pill_arr)

            with self.microbeat("e2_3c_three_bars"):
                self.play(FadeOut(ch3_curve), run_time=self.cue_time(0.20, lo=0.20, hi=0.35, leave=0.35), rate_func=smooth)
                bars_grp, bars, b_lbls = _make_ladder_bars(
                    [
                        (r"\text{Bigram}", 2.49, C_RED),
                        (r"\text{1-Head}", 2.41, C_BLUE),
                        (r"\text{4-Head}", 2.28, C_TEAL),
                    ],
                    v_min=2.00,
                    v_max=2.60,
                    bar_w=1.40,
                    spacing=2.55,
                )
                delta = MathTex(r"-0.13 \text{ vs 1-Head} \quad (-0.21 \text{ vs Bigram})", font_size=24, color=C_GREEN).move_to([0.0, 2.20, 0.0])

                self.play(
                    FadeIn(bars_grp[0]),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.16),
                    FadeIn(b_lbls),
                    FadeIn(delta, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch3_bars = VGroup(bars_grp, delta)

        # -------------------------------------------------------------------
        # CHAPTER 4: Communication Without Computation
        # -------------------------------------------------------------------
        with self.chapter(
            "Communication Without Computation",
            "Multi-head attention gathers context across time, but tokens still need private per-token compute.",
            slug="ch4_missing_ffwd",
        ):
            with self.microbeat("e2_4a_straight_logits"):
                self.play(FadeOut(ch3_bars), run_time=self.cue_time(0.20, lo=0.20, hi=0.35, leave=0.35), rate_func=smooth)
                hdr4 = MathTex(r"\text{What Is Still Missing After Multi-Head Attention?}", font_size=30, color=C_GOLD)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.22, hi=0.40))
                self.set_shape_badge(r"\text{Next: FeedForward}", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                b_emb = make_gate_box(r"\text{Tok} + \text{Pos}", r"(B,8,32)", color=C_BLUE, width=2.25, height=0.95).move_to([-4.6, 0.25, 0.0])
                b_mha = make_gate_box(r"\text{4-Head SA}", r"\text{gather}", color=C_TEAL, width=2.45, height=0.95).move_to([-1.25, 0.25, 0.0])
                b_lm = make_gate_box(r"\text{LM Head}", r"32 \to 65", color=C_SILVER, width=2.25, height=0.95).move_to([4.55, 0.25, 0.0])
                arr_1 = Arrow(b_emb.get_right(), b_mha.get_left(), buff=0.12, color=C_SILVER, stroke_width=2.2)
                arr_gap = Arrow(b_mha.get_right(), b_lm.get_left(), buff=0.12, color=C_RED, stroke_width=2.4)

                self.play(
                    FadeIn(b_emb), GrowArrow(arr_1), FadeIn(b_mha), GrowArrow(arr_gap), FadeIn(b_lm),
                    run_time=self.cue_time(0.86, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e2_4b_no_think"):
                gap_lbl = MathTex(r"\text{No per-token thinking step!}", font_size=23, color=C_RED).move_to([1.70, 1.05, 0.0])
                sub_note = MathTex(
                    r"\text{Attention blends values linearly across } t \text{, then predicts immediately}",
                    font_size=22,
                    color=C_SILVER,
                ).move_to([0.0, -1.55, 0.0])
                self.play(
                    FadeIn(gap_lbl, shift=DOWN * 0.10),
                    FadeIn(sub_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.85, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e2_4c_next_ffwd"):
                ff_slot = make_gate_box(r"\text{FeedForward}", r"\text{Linear} + \text{ReLU}", color=C_GOLD, width=2.45, height=0.95).move_to([1.68, 0.25, 0.0])
                a_left = Arrow(b_mha.get_right(), ff_slot.get_left(), buff=0.10, color=C_GOLD, stroke_width=2.2)
                a_right = Arrow(ff_slot.get_right(), b_lm.get_left(), buff=0.10, color=C_GOLD, stroke_width=2.2)
                self.play(
                    FadeOut(arr_gap), FadeOut(gap_lbl),
                    FadeIn(ff_slot, shift=DOWN * 0.14),
                    GrowArrow(a_left), GrowArrow(a_right),
                    run_time=self.cue_time(0.85, lo=0.70, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 7:f2 — Train Multi-Head + Feed-Forward and compare
# ===========================================================================
class Step7F2(BeatMovingCameraScene):
    step_id = "7:f2"
    step_title = "Train Multi-Head + Feed-Forward and compare"

    NARRATION = [
        # Chapter 1: Gathering vs Thinking
        {
            "id": "f2_1a_comm_only",
            "narration": "Multi head attention is pure communication, letting tokens pass and blend value vectors across time.",
            "pause": 0.28,
        },
        {
            "id": "f2_1b_linear_blend",
            "narration": "Because attention only forms weighted linear sums, tokens never apply nonlinear compute to what they gathered.",
            "pause": 0.28,
        },
        {
            "id": "f2_1c_add_ffwd",
            "narration": "Adding a feed forward layer right after attention gives every token its own private compute step.",
            "pause": 0.30,
        },
        # Chapter 2: Inside Per-Token FeedForward
        {
            "id": "f2_2a_linear_mix",
            "narration": "For each token independently, a linear layer mixes all 32 concatenated channels from the four attention heads.",
            "pause": 0.30,
        },
        {
            "id": "f2_2b_relu_gate",
            "narration": "Then ReLU zeros out negative activations while keeping positive feature combinations alive.",
            "pause": 0.30,
        },
        {
            "id": "f2_2c_parallel_tokens",
            "narration": "Every position runs these exact same weights independently in parallel with zero crosstalk across time.",
            "pause": 0.32,
        },
        # Chapter 3: The Communication + Computation Gain
        {
            "id": "f2_3a_model_pipe",
            "narration": "We wire attention followed by feed forward into the model and train for 5,000 steps with the same knobs.",
            "pause": 0.28,
        },
        {
            "id": "f2_3b_four_bars",
            "narration": "Validation loss drops again from 2.28 down to 2.25, extending our clean four step ladder from 2.49.",
            "pause": 0.32,
        },
        {
            "id": "f2_3c_why_modest",
            "narration": "One single round of communication and computation helps, but a shallow one layer network soon saturates.",
            "pause": 0.32,
        },
        # Chapter 4: Why Naive Stacking Hits a Wall
        {
            "id": "f2_4a_stack_deep",
            "narration": "The natural next move is to stack multiple attention and feed forward blocks on top of each other.",
            "pause": 0.28,
        },
        {
            "id": "f2_4b_vanishing_grad",
            "narration": "However, naive deep stacks suffer from vanishing gradients that shrink as they travel back through many layers.",
            "pause": 0.30,
        },
        {
            "id": "f2_4c_next_residual",
            "narration": "Next in Part G, residual skip connections and a four times wider feed forward unlock deep three block training.",
            "pause": 0.42,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Gathering vs Thinking
        # -------------------------------------------------------------------
        with self.chapter(
            "Gathering vs Thinking",
            "Attention communicates across time; FeedForward computes privately per token.",
            slug="ch1_gather_vs_think",
        ):
            with self.microbeat("f2_1a_comm_only"):
                hdr1 = MathTex(r"\text{Communication (Attention)} \;+\; \text{Computation (FeedForward)}", font_size=29, color=C_GOLD)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.24, lo=0.25, hi=0.45))
                self.set_shape_badge(r"(B,\,8,\,32) \to (B,\,8,\,32)", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                xs4 = np.linspace(-3.6, 3.6, 4)
                tok_row = VGroup()
                for i in range(4):
                    b = Rectangle(
                        width=1.25, height=0.66,
                        fill_color=lerp_hex("#060A10", C_BLUE, 0.24), fill_opacity=1.0,
                        stroke_color=C_BLUE, stroke_width=1.6,
                    ).move_to([xs4[i], 1.15, 0.0])
                    t = MathTex(rf"x_{i}", font_size=24, color=C_WHITE).move_to(b)
                    tok_row.add(VGroup(b, t))

                comm_arcs = VGroup()
                for src in range(3):
                    comm_arcs.add(
                        CurvedArrow(
                            tok_row[src][0].get_top() + UP * 0.04,
                            tok_row[3][0].get_top() + UP * 0.04,
                            angle=-0.42,
                            color=C_TEAL,
                            stroke_width=2.1,
                            tip_length=0.13,
                        )
                    )
                comm_tag = MathTex(r"\text{MultiHeadAttention: cross-token communication}", font_size=22, color=C_TEAL).move_to([0.0, 2.30, 0.0])

                self.play(
                    FadeIn(tok_row),
                    FadeIn(comm_tag),
                    LaggedStart(*[Create(a) for a in comm_arcs], lag_ratio=0.14),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f2_1b_linear_blend"):
                blend_note = MathTex(
                    r"\text{Weighted average of } V \text{ only — no per-token nonlinearity yet}",
                    font_size=22,
                    color=C_SILVER,
                ).move_to([0.0, 0.18, 0.0])
                self.play(
                    FadeIn(blend_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.84, lo=0.60, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f2_1c_add_ffwd"):
                ff_towers = VGroup()
                down_arrs = VGroup()
                for i in range(4):
                    fb = Rectangle(
                        width=1.25, height=0.72,
                        fill_color=lerp_hex("#090704", C_GOLD, 0.24), fill_opacity=1.0,
                        stroke_color=C_GOLD, stroke_width=1.8,
                    ).move_to([xs4[i], -1.25, 0.0])
                    ft = MathTex(r"\text{FFWD}", font_size=20, color=C_GOLD).move_to(fb)
                    ff_towers.add(VGroup(fb, ft))
                    down_arrs.add(Arrow(tok_row[i][0].get_bottom() + DOWN * 0.04, fb.get_top() + UP * 0.04, buff=0.06, color=C_GOLD, stroke_width=2.0))
                ff_tag = MathTex(r"\text{Per-token FeedForward: private vertical compute}", font_size=22, color=C_GOLD).move_to([0.0, -2.18, 0.0])

                self.play(
                    FadeOut(blend_note),
                    LaggedStart(*[GrowArrow(a) for a in down_arrs], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(f, shift=DOWN * 0.10) for f in ff_towers], lag_ratio=0.10),
                    FadeIn(ff_tag, shift=UP * 0.08),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch1_all = VGroup(tok_row, comm_arcs, comm_tag, down_arrs, ff_towers, ff_tag)

        # -------------------------------------------------------------------
        # CHAPTER 2: Inside Per-Token FeedForward
        # -------------------------------------------------------------------
        with self.chapter(
            "Inside Per-Token FeedForward",
            "Linear(32, 32) mixes the 4 heads' channels, then ReLU gates negative activations per token.",
            slug="ch2_inside_ffwd",
        ):
            with self.microbeat("f2_2a_linear_mix"):
                self.play(FadeOut(ch1_all), run_time=self.cue_time(0.20, lo=0.20, hi=0.35, leave=0.35), rate_func=smooth)
                hdr2 = MathTex(r"\text{FeedForward}(x) = \text{ReLU}(W x + b)", font_size=31, color=C_GOLD)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.22, hi=0.40))
                self.set_shape_badge(r"32 \to 32 \text{ per token}", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                # Show 4-head input vector -> Linear(32, 32)
                in_segs = VGroup()
                for col in (C_BLUE, C_TEAL, C_GOLD, C_PURPLE):
                    in_segs.add(Rectangle(width=0.66, height=0.58, fill_color=lerp_hex("#060A10", col, 0.55), fill_opacity=1.0, stroke_color=col, stroke_width=1.4))
                in_segs.arrange(DOWN, buff=0.05).move_to([-4.45, 0.15, 0.0])
                in_lbl = MathTex(r"x_t\;(32)", font_size=22, color=C_SILVER).next_to(in_segs, DOWN, buff=0.16)

                lin_box = make_gate_box(r"\text{Linear}", r"32 \to 32", color=C_BLUE, width=2.35, height=1.15).move_to([-1.45, 0.15, 0.0])
                a_in = Arrow(in_segs.get_right(), lin_box.get_left(), buff=0.14, color=C_SILVER, stroke_width=2.2)

                self.play(
                    FadeIn(in_segs), FadeIn(in_lbl),
                    GrowArrow(a_in), FadeIn(lin_box),
                    run_time=self.cue_time(0.86, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f2_2b_relu_gate"):
                # Sharp-corner activation bars before and after ReLU
                raw_vals = [0.92, -0.64, 0.48, -0.85, 0.76, -0.35]
                zero_y = 0.15
                bar_xs = np.linspace(1.35, 4.75, 6)
                zero_line = Line([0.95, zero_y, 0.0], [5.15, zero_y, 0.0], color=C_SILVER, stroke_width=1.3)
                raw_bars = VGroup()
                relu_bars = VGroup()
                for i, v in enumerate(raw_vals):
                    h = abs(v) * 1.15
                    col = C_GREEN if v >= 0 else C_RED
                    rb = _sharp_bar(0.40, h, col, stroke_width=1.3)
                    rb.move_to([bar_xs[i], zero_y + (h / 2.0 if v >= 0 else -h / 2.0), 0.0])
                    raw_bars.add(rb)

                    if v >= 0:
                        ab = _sharp_bar(0.40, h, C_GREEN, stroke_width=1.5)
                        ab.move_to([bar_xs[i], zero_y + h / 2.0, 0.0])
                    else:
                        ab = Rectangle(width=0.40, height=0.05, fill_color=C_DIM, fill_opacity=1.0, stroke_color=C_GREY, stroke_width=0.8)
                        ab.move_to([bar_xs[i], zero_y + 0.025, 0.0])
                    relu_bars.add(ab)

                relu_lbl = MathTex(r"\text{ReLU}(z) = \max(0,\, z)", font_size=22, color=C_GREEN).move_to([3.05, 1.75, 0.0])
                a_mid = Arrow(lin_box.get_right(), [0.90, 0.15, 0.0], buff=0.10, color=C_GOLD, stroke_width=2.2)

                self.play(
                    GrowArrow(a_mid), FadeIn(zero_line), FadeIn(raw_bars), FadeIn(relu_lbl),
                    run_time=self.cue_time(0.42, lo=0.40, hi=0.90, leave=0.35),
                    rate_func=smooth,
                )
                self.play(
                    FadeOut(raw_bars), FadeIn(relu_bars),
                    run_time=self.cue_time(0.84, lo=0.55, hi=1.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f2_2c_parallel_tokens"):
                par_note = MathTex(
                    r"\text{Applied identically across all } T=8 \text{ tokens (no cross-time mixing)}",
                    font_size=22,
                    color=C_SILVER,
                ).move_to([0.0, -2.05, 0.0])
                self.play(
                    FadeIn(par_note, shift=UP * 0.10),
                    ShowPassingFlash(lin_box.box.copy().set_color(C_YELLOW), time_width=0.5),
                    run_time=self.cue_time(0.85, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )
                ch2_all = VGroup(in_segs, in_lbl, lin_box, a_in, a_mid, zero_line, relu_bars, relu_lbl, par_note)

        # -------------------------------------------------------------------
        # CHAPTER 3: The Communication + Computation Gain
        # -------------------------------------------------------------------
        with self.chapter(
            "The Communication + Computation Gain",
            "Adding FeedForward after 4-Head Attention lowers val loss from 2.28 to 2.25.",
            slug="ch3_gain_225",
        ):
            with self.microbeat("f2_3a_model_pipe"):
                self.play(FadeOut(ch2_all), run_time=self.cue_time(0.20, lo=0.20, hi=0.35, leave=0.35), rate_func=smooth)
                hdr3 = MathTex(r"\text{Training Attn + FeedForward: } 2.28 \longrightarrow 2.25", font_size=30, color=C_GREEN)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.22, hi=0.40))
                self.set_shape_badge(r"5000\text{ steps},\; \text{val } 2.25", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                p1 = make_gate_box(r"\text{Tok}+\text{Pos}", r"32", color=C_BLUE, width=2.05, height=0.88).move_to([-4.65, 0.20, 0.0])
                p2 = make_gate_box(r"\text{4-Head SA}", r"\text{gather}", color=C_TEAL, width=2.25, height=0.88).move_to([-1.55, 0.20, 0.0])
                p3 = make_gate_box(r"\text{FFWD}", r"\text{think}", color=C_GOLD, width=2.15, height=0.88).move_to([1.55, 0.20, 0.0])
                p4 = make_gate_box(r"\text{LM Head}", r"65", color=C_GREEN, width=2.05, height=0.88).move_to([4.65, 0.20, 0.0])
                pa = VGroup(
                    Arrow(p1.get_right(), p2.get_left(), buff=0.10, color=C_SILVER, stroke_width=2.0),
                    Arrow(p2.get_right(), p3.get_left(), buff=0.10, color=C_SILVER, stroke_width=2.0),
                    Arrow(p3.get_right(), p4.get_left(), buff=0.10, color=C_SILVER, stroke_width=2.0),
                )
                self.play(
                    LaggedStart(FadeIn(p1), GrowArrow(pa[0]), FadeIn(p2), GrowArrow(pa[1]), FadeIn(p3), GrowArrow(pa[2]), FadeIn(p4), lag_ratio=0.10),
                    run_time=self.cue_time(0.86, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )
                ch3_pipe = VGroup(p1, p2, p3, p4, pa)

            with self.microbeat("f2_3b_four_bars"):
                self.play(FadeOut(ch3_pipe), run_time=self.cue_time(0.20, lo=0.20, hi=0.35, leave=0.35), rate_func=smooth)
                bars_grp, bars, b_lbls = _make_ladder_bars(
                    [
                        (r"\text{Bigram}", 2.49, C_RED),
                        (r"\text{1-Head}", 2.41, C_BLUE),
                        (r"\text{4-Head}", 2.28, C_TEAL),
                        (r"\text{+FFWD}", 2.25, C_GOLD),
                    ],
                    v_min=2.00,
                    v_max=2.60,
                    bar_w=1.32,
                    spacing=2.35,
                )
                self.play(
                    FadeIn(bars_grp[0]),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.14),
                    FadeIn(b_lbls),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f2_3c_why_modest"):
                note_225 = MathTex(
                    r"\text{1 layer: } 2.28 \to 2.25 \quad (\text{shallow capacity saturates})",
                    font_size=24,
                    color=C_SILVER,
                ).move_to([0.0, 2.20, 0.0])
                hi_rect = SurroundingRectangle(bars[3], color=C_YELLOW, buff=0.08, stroke_width=2.0)
                self.play(
                    Create(hi_rect),
                    FadeIn(note_225, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.84, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )
                ch3_bars = VGroup(bars_grp, note_225, hi_rect)

        # -------------------------------------------------------------------
        # CHAPTER 4: Why Naive Stacking Hits a Wall
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Naive Stacking Hits a Wall",
            "Deep un-skipped stacks suffer from vanishing gradients; Part G adds residual skip highways.",
            slug="ch4_naive_wall",
        ):
            with self.microbeat("f2_4a_stack_deep"):
                self.play(FadeOut(ch3_bars), run_time=self.cue_time(0.20, lo=0.20, hi=0.35, leave=0.35), rate_func=smooth)
                hdr4 = MathTex(r"\text{Why Naive Deep Stacking Fails Without Residuals}", font_size=30, color=C_RED)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.22, hi=0.40))
                self.set_shape_badge(r"\text{Next: } x = x + F(x)", color=C_YELLOW, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                blks = VGroup(*[
                    make_gate_box(rf"\text{{Layer }}{i+1}", r"\text{SA} \to \text{FFWD}", color=C_BLUE, width=2.25, height=0.95).move_to([-3.3 + i * 3.3, 0.55, 0.0])
                    for i in range(3)
                ])
                f_arrs = VGroup(
                    Arrow(blks[0].get_right(), blks[1].get_left(), buff=0.10, color=C_SILVER, stroke_width=2.0),
                    Arrow(blks[1].get_right(), blks[2].get_left(), buff=0.10, color=C_SILVER, stroke_width=2.0),
                )
                self.play(
                    FadeIn(blks), GrowArrow(f_arrs[0]), GrowArrow(f_arrs[1]),
                    run_time=self.cue_time(0.86, lo=0.70, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f2_4b_vanishing_grad"):
                # Backward shrinking gradient arrows beneath the 3 layers
                g_vals = [("1.00", 3.6, 1.0), ("0.28", 2.4, 0.72), ("0.07", 1.5, 0.48), ("0.02", 1.0, 0.30)]
                g_xs = [4.7, 1.65, -1.65, -4.7]
                grad_grp = VGroup()
                for i in range(3):
                    a = Arrow(
                        [g_xs[i] - 0.15, -0.75, 0.0],
                        [g_xs[i + 1] + 0.15, -0.75, 0.0],
                        buff=0.06,
                        color=C_RED,
                        stroke_width=g_vals[i][1],
                        stroke_opacity=g_vals[i][2],
                    )
                    grad_grp.add(a)
                for i, (s, _, op) in enumerate(g_vals):
                    t = MathTex(rf"\nabla={s}", font_size=20, color=C_RED).set_opacity(max(0.45, op)).move_to([g_xs[i], -1.25, 0.0])
                    grad_grp.add(t)
                van_lbl = MathTex(r"\text{Gradients shrink exponentially through un-skipped layers}", font_size=22, color=C_RED).move_to([0.0, -2.05, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(m) for m in grad_grp], lag_ratio=0.12),
                    FadeIn(van_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f2_4c_next_residual"):
                res_arc = CurvedArrow(
                    blks[0].get_left() + LEFT * 0.35 + UP * 0.55,
                    blks[2].get_right() + RIGHT * 0.35 + UP * 0.55,
                    angle=-0.24,
                    color=C_YELLOW,
                    stroke_width=3.0,
                    tip_length=0.16,
                )
                res_lbl = MathTex(r"\text{Part G: Residual Skip Highway } x = x + F(x)", font_size=23, color=C_YELLOW).next_to(res_arc, UP, buff=0.12)
                self.play(
                    Create(res_arc),
                    FadeIn(res_lbl, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.85, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 7:g2 — Train 3 Residual Blocks and see the big jump
# ===========================================================================
class Step7G2(BeatMovingCameraScene):
    step_id = "7:g2"
    step_title = "Train 3 Residual Blocks and see the big jump"

    NARRATION = [
        # Chapter 1: The Residual Skip Highway
        {
            "id": "g2_1a_skip_highway",
            "narration": "A residual Transformer block runs a direct highway for x, adding attention and feed forward back onto the stream.",
            "pause": 0.28,
        },
        {
            "id": "g2_1b_grad_highway",
            "narration": "During backpropagation, every addition node passes gradients straight through unimpeded all the way to the embeddings.",
            "pause": 0.30,
        },
        {
            "id": "g2_1c_proj_4x",
            "narration": "We also add an output projection after multi head attention and widen feed forward four times from 32 to 128 channels.",
            "pause": 0.32,
        },
        # Chapter 2: Stacking 3 Transformer Blocks
        {
            "id": "g2_2a_stack_three",
            "narration": "With skip highways in place, we stack three full Transformer blocks in sequence along one continuous residual stream.",
            "pause": 0.28,
        },
        {
            "id": "g2_2b_signal_pulse",
            "narration": "As tokens flow from block one to block three, they repeatedly communicate across time and compute privately in depth.",
            "pause": 0.32,
        },
        {
            "id": "g2_2c_small_deltas",
            "narration": "Because each block only needs to learn a clean residual update, deep optimization stays smooth from the very first step.",
            "pause": 0.32,
        },
        # Chapter 3: The Steepest Drop Yet
        {
            "id": "g2_3a_prev_milestones",
            "narration": "Across our ladder so far, validation loss stepped from 2.49 to 2.41, then 2.28, then 2.25.",
            "pause": 0.28,
        },
        {
            "id": "g2_3b_curve_207",
            "narration": "Now watch three residual blocks train for 5,000 steps: validation loss plunges past every earlier curve down to 2.07.",
            "pause": 0.32,
        },
        {
            "id": "g2_3c_five_bars",
            "narration": "On the five rung comparison ladder, three residual blocks carve out the steepest single jump yet.",
            "pause": 0.30,
        },
        {
            "id": "g2_3d_deltas",
            "narration": "That 0.18 drop in one step beats every earlier gain, proving that depth plus residual highways unlocks real language structure.",
            "pause": 0.32,
        },
        # Chapter 4: Ready for Pre-Norm LayerNorm
        {
            "id": "g2_4a_scale_drift",
            "narration": "As we keep adding sublayer updates onto the residual stream, activation magnitudes can drift in deeper models.",
            "pause": 0.28,
        },
        {
            "id": "g2_4b_next_layernorm",
            "narration": "Next in Part H, pre norm LayerNorm before every sublayer stabilizes scales while keeping the residual highway clean.",
            "pause": 0.30,
        },
        {
            "id": "g2_4c_part1_summary",
            "narration": "In four clean upgrades, we have already dropped validation loss from 2.49 down to 2.07 on Tiny Shakespeare.",
            "pause": 0.42,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The Residual Skip Highway
        # -------------------------------------------------------------------
        with self.chapter(
            "The Residual Skip Highway",
            "x = x + sa(x) and x = x + ffwd(x) create an unimpeded gradient highway plus 4x wider MLP.",
            slug="ch1_residual_highway",
        ):
            with self.microbeat("g2_1a_skip_highway"):
                hdr1 = MathTex(r"\text{Residual Block: } x = x + \text{SA}(x),\quad x = x + \text{FFWD}(x)", font_size=29, color=C_YELLOW)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.24, lo=0.25, hi=0.45))
                self.set_shape_badge(r"n_{\text{layer}}=3,\; C=32", color=C_YELLOW, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                # Straight top residual highway at y = 1.05
                hw = Line([-5.2, 1.05, 0.0], [5.2, 1.05, 0.0], color=C_YELLOW, stroke_width=3.6)
                x_in_lbl = MathTex(r"x", font_size=26, color=C_YELLOW).next_to(hw.get_start(), LEFT, buff=0.18)
                x_out_lbl = MathTex(r"x'", font_size=26, color=C_YELLOW).next_to(hw.get_end(), RIGHT, buff=0.18)

                plus1 = VGroup(
                    Circle(radius=0.24, fill_color=C_YELLOW, fill_opacity=1.0, stroke_color=C_WHITE, stroke_width=1.4),
                    MathTex(r"+", font_size=24, color=BLACK),
                ).move_to([-0.75, 1.05, 0.0])
                plus1[1].move_to(plus1[0])

                plus2 = VGroup(
                    Circle(radius=0.24, fill_color=C_YELLOW, fill_opacity=1.0, stroke_color=C_WHITE, stroke_width=1.4),
                    MathTex(r"+", font_size=24, color=BLACK),
                ).move_to([3.65, 1.05, 0.0])
                plus2[1].move_to(plus2[0])

                sa_box = make_gate_box(r"\text{4-Head SA}", r"+ \text{proj}", color=C_TEAL, width=2.45, height=0.92).move_to([-2.45, -0.65, 0.0])
                ff_box = make_gate_box(r"\text{FFWD } 4\times", r"32 \to 128 \to 32", color=C_GOLD, width=2.65, height=0.92).move_to([1.85, -0.65, 0.0])

                sa_in = Arrow([-4.15, 1.05, 0.0], sa_box.get_left() + LEFT * 0.02, buff=0.06, color=C_TEAL, stroke_width=2.0)
                sa_out = Arrow(sa_box.get_right() + RIGHT * 0.02, plus1.get_bottom(), buff=0.06, color=C_TEAL, stroke_width=2.0)
                ff_in = Arrow([0.15, 1.05, 0.0], ff_box.get_left() + LEFT * 0.02, buff=0.06, color=C_GOLD, stroke_width=2.0)
                ff_out = Arrow(ff_box.get_right() + RIGHT * 0.02, plus2.get_bottom(), buff=0.06, color=C_GOLD, stroke_width=2.0)

                self.play(
                    Create(hw), FadeIn(x_in_lbl), FadeIn(x_out_lbl),
                    FadeIn(sa_box), GrowArrow(sa_in), GrowArrow(sa_out), FadeIn(plus1),
                    FadeIn(ff_box), GrowArrow(ff_in), GrowArrow(ff_out), FadeIn(plus2),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g2_1b_grad_highway"):
                grad_line = Arrow([5.0, 1.62, 0.0], [-5.0, 1.62, 0.0], buff=0.0, color=C_GREEN, stroke_width=3.2)
                grad_lbl = MathTex(
                    r"\frac{\partial(x + F(x))}{\partial x} = 1 + \frac{\partial F}{\partial x}\quad\text{(unimpeded gradient highway)}",
                    font_size=22,
                    color=C_GREEN,
                ).next_to(grad_line, UP, buff=0.12)
                self.play(
                    GrowArrow(grad_line),
                    FadeIn(grad_lbl, shift=DOWN * 0.08),
                    ShowPassingFlash(hw.copy().set_color(C_GREEN), time_width=0.55),
                    run_time=self.cue_time(0.86, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g2_1c_proj_4x"):
                hi_sa = SurroundingRectangle(sa_box, color=C_TEAL, buff=0.10, stroke_width=2.0)
                hi_ff = SurroundingRectangle(ff_box, color=C_GOLD, buff=0.10, stroke_width=2.0)
                proj_note = MathTex(
                    r"\text{Output projections map both branches cleanly back into the 32-ch stream}",
                    font_size=22,
                    color=C_SILVER,
                ).move_to([0.0, -2.00, 0.0])
                self.play(
                    Create(hi_sa), Create(hi_ff),
                    FadeIn(proj_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.86, lo=0.70, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )
                ch1_all = VGroup(hw, x_in_lbl, x_out_lbl, plus1, plus2, sa_box, ff_box, sa_in, sa_out, ff_in, ff_out, grad_line, grad_lbl, hi_sa, hi_ff, proj_note)

        # -------------------------------------------------------------------
        # CHAPTER 2: Stacking 3 Transformer Blocks
        # -------------------------------------------------------------------
        with self.chapter(
            "Stacking 3 Transformer Blocks",
            "Three residual Blocks in nn.Sequential refine representations across repeated rounds of attention and compute.",
            slug="ch2_stack_three",
        ):
            with self.microbeat("g2_2a_stack_three"):
                self.play(FadeOut(ch1_all), run_time=self.cue_time(0.20, lo=0.20, hi=0.35, leave=0.35), rate_func=smooth)
                hdr2 = MathTex(r"\text{ResidualBlocksLM: } 3 \text{ Stacked Blocks } (n_{\text{head}}=4,\; C=32)", font_size=29, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.22, hi=0.40))
                self.set_shape_badge(r"3 \times \text{Block}(32,\,4)", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                stream = Line([-5.4, 0.45, 0.0], [5.4, 0.45, 0.0], color=C_YELLOW, stroke_width=3.2)
                e_box = make_gate_box(r"\text{Emb}", r"32", color=C_BLUE, width=1.45, height=0.82).move_to([-5.35, 0.45, 0.0])
                lm_box = make_gate_box(r"\text{LM}", r"65", color=C_GREEN, width=1.45, height=0.82).move_to([5.35, 0.45, 0.0])

                blk_xs = [-2.55, 0.0, 2.55]
                blk_cols = [C_BLUE, C_TEAL, C_GOLD]
                blk_boxes = VGroup()
                for i in range(3):
                    b = make_gate_box(rf"\text{{Block }}{i+1}", r"\text{SA}+\text{FFWD}", color=blk_cols[i], width=2.05, height=1.18).move_to([blk_xs[i], 0.45, 0.0])
                    blk_boxes.add(b)

                self.play(
                    Create(stream),
                    FadeIn(e_box), FadeIn(lm_box),
                    LaggedStart(*[FadeIn(b, shift=UP * 0.12) for b in blk_boxes], lag_ratio=0.15),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g2_2b_signal_pulse"):
                pulse = Dot([-4.6, 0.45, 0.0], radius=0.12, color=C_YELLOW)
                pulse_path = Line([-4.6, 0.45, 0.0], [4.6, 0.45, 0.0])
                stage_lbls = VGroup(
                    MathTex(r"\text{local pairs}", font_size=19, color=C_BLUE).next_to(blk_boxes[0], DOWN, buff=0.26),
                    MathTex(r"\text{word chunks}", font_size=19, color=C_TEAL).next_to(blk_boxes[1], DOWN, buff=0.26),
                    MathTex(r"\text{phrase context}", font_size=19, color=C_GOLD).next_to(blk_boxes[2], DOWN, buff=0.26),
                )
                self.play(
                    MoveAlongPath(pulse, pulse_path),
                    LaggedStart(*[FadeIn(l, shift=UP * 0.08) for l in stage_lbls], lag_ratio=0.24),
                    run_time=self.cue_time(0.88, lo=0.90, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )
                self.remove(pulse)

            with self.microbeat("g2_2c_small_deltas"):
                delta_note = MathTex(
                    r"x_3 = x_0 + \Delta_1 + \Delta_2 + \Delta_3 \quad (\text{each block refines the stream})",
                    font_size=23,
                    color=C_SILVER,
                ).move_to([0.0, -1.95, 0.0])
                self.play(
                    FadeIn(delta_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.84, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )
                ch2_all = VGroup(stream, e_box, lm_box, blk_boxes, stage_lbls, delta_note)

        # -------------------------------------------------------------------
        # CHAPTER 3: The Steepest Drop Yet
        # -------------------------------------------------------------------
        with self.chapter(
            "The Steepest Drop Yet",
            "3 Residual Blocks plunge val loss from 2.25 down to 2.07 — a -0.18 single-step jump.",
            slug="ch3_big_jump",
        ):
            with self.microbeat("g2_3a_prev_milestones"):
                self.play(FadeOut(ch2_all), run_time=self.cue_time(0.20, lo=0.20, hi=0.35, leave=0.35), rate_func=smooth)
                hdr3 = MathTex(r"\text{Training 3 Residual Blocks: } 2.25 \longrightarrow 2.07", font_size=30, color=C_GREEN)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.22, hi=0.40))
                self.set_shape_badge(r"\text{val } 2.07\;(-0.18)", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                axes, to_pt = _make_loss_axes(y_min=1.9, y_max=4.3, y_ticks=(2.0, 2.5, 3.0, 3.5, 4.0))
                ref_lines = VGroup()
                for val, col, name in [(2.49, C_RED, "2.49"), (2.41, C_BLUE, "2.41"), (2.28, C_TEAL, "2.28"), (2.25, C_GOLD, "2.25")]:
                    dl = DashedLine(to_pt(0, val), to_pt(5000, val), color=col, stroke_width=1.3, stroke_opacity=0.65, dash_length=0.12)
                    ref_lines.add(dl)
                prev_tag = MathTex(r"\text{Prior best (+FFWD): } 2.25", font_size=20, color=C_GOLD).next_to(to_pt(4900, 2.52), UP, buff=0.10).shift(LEFT * 1.45)

                self.play(
                    FadeIn(axes), FadeIn(ref_lines), FadeIn(prev_tag),
                    run_time=self.cue_time(0.86, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g2_3b_curve_207"):
                res_pts = [
                    (0, 4.18), (500, 2.52), (1000, 2.31), (1500, 2.22),
                    (2000, 2.17), (2500, 2.13), (3000, 2.11), (3500, 2.095),
                    (4000, 2.085), (4500, 2.076), (5000, 2.07),
                ]
                res_curve = _make_curve(res_pts, to_pt, color=C_GREEN, stroke_width=3.6)
                dot_r = Dot(to_pt(5000, 2.07), radius=0.09, color=C_YELLOW)
                pill_bg = Rectangle(width=2.85, height=0.46, fill_color=C_YELLOW, fill_opacity=1.0, stroke_width=0)
                pill_txt = MathTex(r"\text{3-Block Res: } 2.07", font_size=22, color=BLACK)
                pill_txt.move_to(pill_bg)
                pill = VGroup(pill_bg, pill_txt).move_to(to_pt(3550, 3.22))
                pill_arr = Arrow(pill.get_bottom() + RIGHT * 0.75, dot_r.get_top() + UP * 0.04, buff=0.06, color=C_YELLOW, stroke_width=2.0)

                self.play(
                    Create(res_curve),
                    FadeIn(dot_r),
                    FadeIn(pill, shift=DOWN * 0.08),
                    GrowArrow(pill_arr),
                    run_time=self.cue_time(0.88, lo=0.85, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )
                ch3_curve = VGroup(axes, ref_lines, prev_tag, res_curve, dot_r, pill, pill_arr)

            with self.microbeat("g2_3c_five_bars"):
                self.play(FadeOut(ch3_curve), run_time=self.cue_time(0.20, lo=0.20, hi=0.35, leave=0.35), rate_func=smooth)
                bars_grp, bars, b_lbls = _make_ladder_bars(
                    [
                        (r"\text{Bigram}", 2.49, C_RED),
                        (r"\text{1-Head}", 2.41, C_BLUE),
                        (r"\text{4-Head}", 2.28, C_TEAL),
                        (r"\text{+FFWD}", 2.25, C_GOLD),
                        (r"\text{3-Blk Res}", 2.07, C_GREEN),
                    ],
                    v_min=1.90,
                    v_max=2.60,
                    bar_w=1.22,
                    spacing=2.12,
                )
                self.play(
                    FadeIn(bars_grp[0]),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.12),
                    FadeIn(b_lbls),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g2_3d_deltas"):
                deltas = [
                    (r"-0.08", bars[1], C_BLUE),
                    (r"-0.13", bars[2], C_TEAL),
                    (r"-0.03", bars[3], C_GOLD),
                    (r"-0.18\;\star", bars[4], C_YELLOW),
                ]
                d_lbls = VGroup()
                for txt, b, col in deltas:
                    m = MathTex(txt, font_size=22, color=col).next_to(b, UP, buff=0.56)
                    d_lbls.add(m)
                hi_b = SurroundingRectangle(bars[4], color=C_YELLOW, buff=0.08, stroke_width=2.2)

                self.play(
                    LaggedStart(*[FadeIn(m, shift=DOWN * 0.08) for m in d_lbls], lag_ratio=0.14),
                    Create(hi_b),
                    run_time=self.cue_time(0.86, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )
                ch3_bars = VGroup(bars_grp, d_lbls, hi_b)

        # -------------------------------------------------------------------
        # CHAPTER 4: Ready for Pre-Norm LayerNorm
        # -------------------------------------------------------------------
        with self.chapter(
            "Ready for Pre-Norm LayerNorm",
            "Repeated additions can drift activation scales; Part H adds Pre-Norm LayerNorm before each sublayer.",
            slug="ch4_pre_norm_preview",
        ):
            with self.microbeat("g2_4a_scale_drift"):
                self.play(FadeOut(ch3_bars), run_time=self.cue_time(0.20, lo=0.20, hi=0.35, leave=0.35), rate_func=smooth)
                hdr4 = MathTex(r"\text{Next Step (Part H): Pre-Norm LayerNorm}", font_size=30, color=C_PURPLE)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.22, hi=0.40))
                self.set_shape_badge(r"2.49 \to 2.07 \text{ done}", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                # Show growing variance bars across deeper blocks
                drift_bars = VGroup()
                drift_h = [0.70, 1.15, 1.75, 2.35]
                drift_xs = np.linspace(-3.0, 3.0, 4)
                base_d = Line([-4.2, -1.25, 0.0], [4.2, -1.25, 0.0], color=C_DIM, stroke_width=1.4)
                for i, h in enumerate(drift_h):
                    col = C_BLUE if i < 2 else (C_GOLD if i == 2 else C_RED)
                    b = _sharp_bar(1.05, h, col).move_to([drift_xs[i], -1.25 + h / 2.0, 0.0])
                    l = MathTex(rf"\text{{Block }}{i+1}", font_size=20, color=C_SILVER).next_to(b, DOWN, buff=0.14)
                    drift_bars.add(VGroup(b, l))
                drift_t = MathTex(r"\text{Without LayerNorm, residual variance grows with depth}", font_size=22, color=C_RED).move_to([0.0, 1.75, 0.0])

                self.play(
                    FadeIn(base_d), FadeIn(drift_t),
                    LaggedStart(*[FadeIn(db, shift=UP * 0.10) for db in drift_bars], lag_ratio=0.14),
                    run_time=self.cue_time(0.86, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g2_4b_next_layernorm"):
                eq_ln = MathTex(
                    r"x = x + \text{SA}(\text{LN}_1(x)), \qquad x = x + \text{FFWD}(\text{LN}_2(x))",
                    font_size=27,
                    color=C_TEAL,
                ).move_to([0.0, -2.15, 0.0])
                self.play(
                    FadeIn(eq_ln, shift=UP * 0.12),
                    run_time=self.cue_time(0.85, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g2_4c_part1_summary"):
                sum_bg = Rectangle(width=8.6, height=0.68, fill_color=C_YELLOW, fill_opacity=1.0, stroke_width=0).move_to([0.0, 2.45, 0.0])
                sum_txt = MathTex(
                    r"\text{Ladder Part 1: } 2.49 \to 2.41 \to 2.28 \to 2.25 \to 2.07",
                    font_size=25,
                    color=BLACK,
                ).move_to(sum_bg)
                self.play(
                    FadeOut(drift_t),
                    FadeIn(VGroup(sum_bg, sum_txt), shift=DOWN * 0.10),
                    run_time=self.cue_time(0.85, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)
