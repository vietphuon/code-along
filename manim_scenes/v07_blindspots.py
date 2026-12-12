"""Video 7 (Let's build GPT) Queue B Blindspots: 3b1b Manim CE 0.22.1 scenes.

Two scenes matching the full Grant Sanderson 3b1b craft bar:
  - Step7C4B (7:c4b): BeatMovingCameraScene, 13 one-sentence cues in 4 chapters:
    Encoder vs Decoder (deleting the tril mask), bidirectional vs causal attention graphs,
    masked-character restoration winning with right-context edges on Tiny Shakespeare,
    next-token LM peeking at t+1 leaking val loss to 0.17 and collapsing at generation.
  - Step7D3B (7:d3b): BeatMovingCameraScene, 13 one-sentence cues in 4 chapters:
    Self-attention square (T, T) vs Cross-attention rectangular (T_tgt=10, T_src=14)
    where Decoder Q queries Encoder K and V with no tril mask, 1-block Decoder wiring
    (causal self-attn -> unmasked cross-attn -> ffwd), diagonal alignment heatmap on
    vowel-dropped Tiny Shakespeare, and x_enc=0 ablation proof (5.39 -> 0.41).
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
    CurvedArrow,
    DashedVMobject,
    FadeIn,
    FadeOut,
    GrowArrow,
    GrowFromEdge,
    Indicate,
    LaggedStart,
    Line,
    MathTex,
    Rectangle,
    ShowPassingFlash,
    SurroundingRectangle,
    VGroup,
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
    heatmap_color,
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


# ===========================================================================
# 7:c4b — Encoder vs Decoder: deleting the tril mask
# ===========================================================================
class Step7C4B(BeatMovingCameraScene):
    step_id = "7:c4b"
    step_title = "Encoder vs Decoder: deleting the tril mask"

    NARRATION = [
        # Chapter 1: One Line of Code
        {
            "id": "b1a_one_line",
            "narration": "In a causal decoder, the lower-triangular tril mask blocks every token from reading anything to its right.",
            "pause": 0.25,
        },
        {
            "id": "b1b_delete_tril",
            "narration": "Delete that single masked fill line, and every upper-triangular cell opens up into a full bidirectional encoder.",
            "pause": 0.30,
        },
        {
            "id": "b1c_two_graphs",
            "narration": "A decoder only passes information forward in time, while an encoder lets every token talk to both its past and its future.",
            "pause": 0.35,
        },
        # Chapter 2: Why Encoders Delete tril
        {
            "id": "b2a_masked_char",
            "narration": "Consider BERT style masked character prediction on Tiny Shakespeare, where the middle character of Citizen is hidden.",
            "pause": 0.28,
        },
        {
            "id": "b2b_left_vs_both",
            "narration": "A causal decoder can only read the left prefix, but an encoder attends to both the left and right letters to lock onto the missing i.",
            "pause": 0.32,
        },
        {
            "id": "b2c_mlm_bars",
            "narration": "On real Tiny Shakespeare validation chunks, deleting tril drops masked loss from 2.52 to 2.14 and jumps accuracy from 29 to 40 percent.",
            "pause": 0.35,
        },
        # Chapter 3: Why Decoders Keep tril
        {
            "id": "b3a_next_token",
            "narration": "Now flip to next-token language modeling, where each position t must predict the next character at t plus one.",
            "pause": 0.28,
        },
        {
            "id": "b3b_peek_ahead",
            "narration": "Without the tril mask, position t simply looks one step ahead to position t plus one and copies the answer straight from the input.",
            "pause": 0.32,
        },
        {
            "id": "b3c_cheated_loss",
            "narration": "Validation loss cheats all the way down to 0.17, while an honest causal decoder stays around 2.32.",
            "pause": 0.30,
        },
        {
            "id": "b3d_gen_collapse",
            "narration": "At generation time there is no t plus one token to peek at, so the leaked model's last-token loss spikes to 2.71 and its text collapses.",
            "pause": 0.38,
        },
        # Chapter 4: The Architecture Rule
        {
            "id": "b4a_split_rule",
            "narration": "That gives the clean rule: encoders delete tril for bidirectional understanding, while decoders keep tril for honest generation.",
            "pause": 0.30,
        },
        {
            "id": "b4b_same_math",
            "narration": "Queries, keys, values, and scaled dot products stay completely identical between the two architectures.",
            "pause": 0.28,
        },
        {
            "id": "b4c_ready",
            "narration": "One boolean flag around masked fill is the entire structural divide between BERT style encoders and GPT style decoders.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        toks = ["C", "i", "t", "i", "z"]
        causal_w = [
            [1.00, 0.00, 0.00, 0.00, 0.00],
            [0.42, 0.58, 0.00, 0.00, 0.00],
            [0.24, 0.36, 0.40, 0.00, 0.00],
            [0.16, 0.28, 0.31, 0.25, 0.00],
            [0.12, 0.19, 0.24, 0.27, 0.18],
        ]
        full_w = [
            [0.34, 0.26, 0.18, 0.12, 0.10],
            [0.25, 0.30, 0.22, 0.13, 0.10],
            [0.16, 0.24, 0.28, 0.20, 0.12],
            [0.11, 0.18, 0.26, 0.27, 0.18],
            [0.10, 0.14, 0.19, 0.26, 0.31],
        ]

        # -------------------------------------------------------------------
        # CHAPTER 1: One Line of Code
        # -------------------------------------------------------------------
        with self.chapter(
            "One Line of Code",
            "Deleting masked_fill(tril == 0, -inf) turns a causal Decoder into a bidirectional Encoder.",
            slug="ch1_one_line",
        ):
            with self.microbeat("b1a_one_line"):
                hdr1 = MathTex(
                    r"\text{Decoder } (\text{causal}=\text{True}):\quad",
                    r"\text{masked\_fill}(\text{tril} = 0,\, -\infty)",
                    font_size=31,
                )
                hdr1[0].set_color(C_BLUE)
                hdr1[1].set_color(C_YELLOW)
                self.set_header(hdr1, y=3.35, run_time=self.cue_time(0.24, lo=0.30, hi=0.55))
                self.set_shape_badge(
                    r"\text{wei}:\;(T,\,T)",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )

                grid = AttentionGrid(5, cell_w=0.86, cell_h=0.56, gap=0.05)
                grid.move_to([0.0, -0.15, 0.0])

                row_lbls = VGroup()
                col_lbls = VGroup()
                for i, ch in enumerate(toks):
                    rl = MathTex(rf"\text{{{ch}}}_{i}", font_size=22, color=C_SILVER)
                    rl.next_to(grid.rects[i][0], LEFT, buff=0.28)
                    row_lbls.add(rl)
                    cl = MathTex(rf"\text{{{ch}}}_{i}", font_size=22, color=C_SILVER)
                    cl.next_to(grid.rects[0][i], UP, buff=0.24)
                    col_lbls.add(cl)

                cell_lbls = VGroup()
                upper_lbls = VGroup()
                lower_lbls = VGroup()
                for r in range(5):
                    for c in range(5):
                        if c > r:
                            grid.rects[r][c].set_fill("#1A0B0B", opacity=1.0)
                            grid.rects[r][c].set_stroke(C_RED_D, width=1.0)
                            t = grid.make_cell_label(r, c, r"-\infty", color=C_RED, font_size=19)
                            upper_lbls.add(t)
                        else:
                            v = causal_w[r][c]
                            grid.rects[r][c].set_fill(
                                lerp_hex("#09131F", C_BLUE, 0.18 + 0.72 * v), opacity=1.0
                            )
                            grid.rects[r][c].set_stroke(C_BLUE_D, width=1.0)
                            t = grid.make_cell_label(r, c, f"{v:.2f}", color=C_WHITE, font_size=19)
                            lower_lbls.add(t)
                        grid.texts[r][c] = t
                        cell_lbls.add(t)

                self.play(
                    FadeIn(grid),
                    FadeIn(row_lbls),
                    FadeIn(col_lbls),
                    FadeIn(cell_lbls),
                    run_time=self.cue_time(0.85, lo=0.90, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_delete_tril"):
                hdr2 = MathTex(
                    r"\text{Encoder } (\text{causal}=\text{False}):\quad",
                    r"\text{no }\text{tril}\text{ mask (full } T \times T\text{)}",
                    font_size=31,
                )
                hdr2[0].set_color(C_TEAL)
                hdr2[1].set_color(C_GREEN)
                self.set_header(hdr2, y=3.35, run_time=self.cue_time(0.24, lo=0.30, hi=0.55))

                new_labels = VGroup()
                rect_anims = []
                for r in range(5):
                    for c in range(5):
                        v = full_w[r][c]
                        col = C_TEAL if c > r else C_BLUE
                        rect_anims.append(
                            grid.rects[r][c].animate.set_fill(
                                lerp_hex("#081418", col, 0.22 + 0.78 * v), opacity=1.0
                            ).set_stroke(col, width=1.1)
                        )
                        nl = grid.make_cell_label(r, c, f"{v:.2f}", color=C_WHITE, font_size=19)
                        new_labels.add(nl)

                self.play(
                    *rect_anims,
                    FadeOut(cell_lbls),
                    FadeIn(new_labels),
                    run_time=self.cue_time(0.85, lo=0.90, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )
                cell_lbls = new_labels

            with self.microbeat("b1c_two_graphs"):
                self.play(
                    FadeOut(VGroup(grid, row_lbls, col_lbls, cell_lbls)),
                    run_time=self.cue_time(0.25, lo=0.25, hi=0.45, leave=0.35),
                    rate_func=smooth,
                )

                def _make_graph(x_center: float, title_tex: str, color: str, bidirectional: bool) -> VGroup:
                    title = MathTex(title_tex, font_size=26, color=color)
                    title.move_to([x_center, 2.05, 0.0])
                    nodes = VGroup()
                    xs = np.linspace(x_center - 2.1, x_center + 2.1, 5)
                    for i, ch in enumerate(toks):
                        box = Rectangle(
                            width=0.68,
                            height=0.54,
                            fill_color=lerp_hex("#05090E", color, 0.22),
                            fill_opacity=1.0,
                            stroke_color=color,
                            stroke_width=1.6,
                        ).move_to([xs[i], -0.15, 0.0])
                        lbl = MathTex(rf"\text{{{ch}}}_{i}", font_size=22, color=C_WHITE).move_to(box)
                        nodes.add(VGroup(box, lbl))
                    edges = VGroup()
                    # Focus on middle token t=2 receiving edges
                    target_box = nodes[2][0]
                    for src_i in range(5):
                        if src_i == 2:
                            continue
                        if not bidirectional and src_i > 2:
                            continue
                        src_box = nodes[src_i][0]
                        if src_i < 2:
                            arr = CurvedArrow(
                                src_box.get_top() + UP * 0.05,
                                target_box.get_top() + UP * 0.05 + LEFT * 0.06,
                                angle=-0.55 if src_i == 0 else -0.45,
                                color=C_BLUE,
                                stroke_width=2.2,
                                tip_length=0.14,
                            )
                        else:
                            arr = CurvedArrow(
                                src_box.get_bottom() + DOWN * 0.05,
                                target_box.get_bottom() + DOWN * 0.05 + RIGHT * 0.06,
                                angle=-0.55 if src_i == 4 else -0.45,
                                color=C_TEAL,
                                stroke_width=2.2,
                                tip_length=0.14,
                            )
                        edges.add(arr)
                    sub = MathTex(
                        r"\text{reads } j \le t \text{ only}" if not bidirectional else r"\text{reads } j < t \text{ and } j > t",
                        font_size=21,
                        color=C_SILVER,
                    ).move_to([x_center, -1.95, 0.0])
                    return VGroup(title, nodes, edges, sub)

                g_dec = _make_graph(-3.25, r"\text{Decoder (tril)}", C_BLUE, bidirectional=False)
                g_enc = _make_graph(3.25, r"\text{Encoder (full)}", C_TEAL, bidirectional=True)
                div = Line([0.0, 2.35, 0.0], [0.0, -2.35, 0.0], color=C_DIM, stroke_width=1.4)

                self.play(
                    FadeIn(div),
                    FadeIn(g_dec[0]),
                    FadeIn(g_dec[1]),
                    FadeIn(g_enc[0]),
                    FadeIn(g_enc[1]),
                    run_time=self.cue_time(0.38, lo=0.40, hi=0.90, leave=0.35),
                    rate_func=smooth,
                )
                self.play(
                    LaggedStart(*[Create(a) for a in g_dec[2]], lag_ratio=0.18),
                    LaggedStart(*[Create(a) for a in g_enc[2]], lag_ratio=0.14),
                    FadeIn(g_dec[3]),
                    FadeIn(g_enc[3]),
                    run_time=self.cue_time(0.85, lo=0.70, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

                ch1_group = VGroup(div, g_dec, g_enc)

        # -------------------------------------------------------------------
        # CHAPTER 2: Why Encoders Delete tril
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Encoders Delete tril",
            "On masked-character restoration, reading right context beats causal attention on loss and accuracy.",
            slug="ch2_encoder_wins",
        ):
            with self.microbeat("b2a_masked_char"):
                hdr3 = MathTex(
                    r"\text{Part A: Masked-Character Restoration (Tiny Shakespeare)}",
                    font_size=30,
                    color=C_TEAL,
                )
                self.play(
                    FadeOut(ch1_group),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.40, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr3, y=3.35, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(
                    r"T=16,\;\text{mid}=8",
                    color=C_TEAL,
                    run_time=self.cue_time(0.15, lo=0.18, hi=0.30),
                )

                word = ["C", "i", "t", "?", "z", "e", "n"]
                top_row = VGroup()
                bot_row = VGroup()
                xs7 = np.linspace(-3.95, 2.05, 7)
                for row_grp, y_pos, tag_tex, tag_col in [
                    (top_row, 1.35, r"\text{Causal}", C_BLUE),
                    (bot_row, -1.05, r"\text{Encoder}", C_TEAL),
                ]:
                    tag = MathTex(tag_tex, font_size=24, color=tag_col)
                    tag.move_to([-5.45, y_pos, 0.0])
                    row_grp.add(tag)
                    for i, ch in enumerate(word):
                        is_mask = i == 3
                        box = Rectangle(
                            width=0.78,
                            height=0.62,
                            fill_color=C_YELLOW if is_mask else lerp_hex("#070B10", tag_col, 0.16),
                            fill_opacity=1.0,
                            stroke_color=C_YELLOW if is_mask else tag_col,
                            stroke_width=2.0 if is_mask else 1.4,
                        ).move_to([xs7[i], y_pos, 0.0])
                        txt = MathTex(
                            r"\text{[M]}" if is_mask else rf"\text{{{ch}}}",
                            font_size=24,
                            color=BLACK if is_mask else C_WHITE,
                        ).move_to(box)
                        row_grp.add(VGroup(box, txt))

                self.play(
                    FadeIn(top_row),
                    FadeIn(bot_row),
                    run_time=self.cue_time(0.85, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_left_vs_both"):
                # Top causal arcs: only indices 0,1,2 -> 3
                c_arcs = VGroup()
                for idx in (0, 1, 2):
                    c_arcs.add(
                        CurvedArrow(
                            top_row[1 + idx][0].get_top() + UP * 0.04,
                            top_row[4][0].get_top() + UP * 0.04,
                            angle=-0.42,
                            color=C_BLUE,
                            stroke_width=2.0,
                            tip_length=0.13,
                        )
                    )
                c_guess = MathTex(r"\hat{y}=\text{`y'}?\;(\text{left only})", font_size=22, color=C_RED)
                c_guess.next_to(top_row[-1], RIGHT, buff=0.40)

                # Bottom encoder arcs: 0,1,2 AND 4,5,6 -> 3
                e_arcs = VGroup()
                for idx in (0, 1, 2):
                    e_arcs.add(
                        CurvedArrow(
                            bot_row[1 + idx][0].get_top() + UP * 0.04,
                            bot_row[4][0].get_top() + UP * 0.04,
                            angle=-0.42,
                            color=C_BLUE,
                            stroke_width=2.0,
                            tip_length=0.13,
                        )
                    )
                for idx in (4, 5, 6):
                    e_arcs.add(
                        CurvedArrow(
                            bot_row[1 + idx][0].get_bottom() + DOWN * 0.04,
                            bot_row[4][0].get_bottom() + DOWN * 0.04,
                            angle=-0.42,
                            color=C_TEAL,
                            stroke_width=2.2,
                            tip_length=0.13,
                        )
                    )
                e_guess = MathTex(r"\hat{y}=\text{`i'}\;\checkmark", font_size=24, color=C_GREEN)
                e_guess.next_to(bot_row[-1], RIGHT, buff=0.40)

                self.play(
                    LaggedStart(*[Create(a) for a in c_arcs], lag_ratio=0.14),
                    FadeIn(c_guess, shift=LEFT * 0.10),
                    LaggedStart(*[Create(a) for a in e_arcs], lag_ratio=0.10),
                    FadeIn(e_guess, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.88, lo=0.90, hi=2.30, leave=0.25),
                    rate_func=smooth,
                )

                ch2_lanes = VGroup(top_row, bot_row, c_arcs, c_guess, e_arcs, e_guess)

            with self.microbeat("b2c_mlm_bars"):
                self.play(
                    FadeOut(ch2_lanes),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.40, leave=0.35),
                    rate_func=smooth,
                )

                # Two sharp-corner bar panels: Loss (left) and Accuracy (right)
                def _bar_pair(cx: float, title: str, v1: float, v2: float, vmax: float, s1: str, s2: str, c1: str, c2: str) -> VGroup:
                    t = MathTex(title, font_size=24, color=C_SILVER).move_to([cx, 2.15, 0.0])
                    base = Line([cx - 2.1, -1.55, 0.0], [cx + 2.1, -1.55, 0.0], color=C_DIM, stroke_width=1.5)
                    h1 = 2.85 * (v1 / vmax)
                    h2 = 2.85 * (v2 / vmax)
                    b1 = _sharp_bar(1.15, h1, c1).move_to([cx - 0.85, -1.55 + h1 / 2.0, 0.0])
                    b2 = _sharp_bar(1.15, h2, c2).move_to([cx + 0.85, -1.55 + h2 / 2.0, 0.0])
                    n1 = MathTex(s1, font_size=24, color=c1).next_to(b1, UP, buff=0.14)
                    n2 = MathTex(s2, font_size=24, color=c2).next_to(b2, UP, buff=0.14)
                    l1 = MathTex(r"\text{Causal}", font_size=20, color=C_SILVER).next_to(b1, DOWN, buff=0.18)
                    l2 = MathTex(r"\text{Encoder}", font_size=20, color=C_TEAL).next_to(b2, DOWN, buff=0.18)
                    return VGroup(t, base, b1, b2, n1, n2, l1, l2)

                p_loss = _bar_pair(-3.1, r"\text{Masked-Char Val Loss }(\downarrow)", 2.52, 2.14, 3.0, "2.52", "2.14", C_BLUE, C_GREEN)
                p_acc = _bar_pair(3.1, r"\text{Masked-Char Accuracy }(\uparrow)", 28.9, 39.8, 46.0, r"28.9\%", r"39.8\%", C_BLUE, C_TEAL)

                self.play(
                    FadeIn(VGroup(p_loss[0], p_loss[1], p_acc[0], p_acc[1])),
                    GrowFromEdge(p_loss[2], DOWN),
                    GrowFromEdge(p_loss[3], DOWN),
                    GrowFromEdge(p_acc[2], DOWN),
                    GrowFromEdge(p_acc[3], DOWN),
                    FadeIn(VGroup(p_loss[4], p_loss[5], p_loss[6], p_loss[7], p_acc[4], p_acc[5], p_acc[6], p_acc[7])),
                    run_time=self.cue_time(0.88, lo=0.90, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )
                ch2_bars = VGroup(p_loss, p_acc)

        # -------------------------------------------------------------------
        # CHAPTER 3: Why Decoders Keep tril
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Decoders Keep tril",
            "Without tril, next-token LM cheats by copying x[t+1], then collapses during generation.",
            slug="ch3_decoder_leak",
        ):
            with self.microbeat("b3a_next_token"):
                hdr4 = MathTex(
                    r"\text{Part B: Next-Token LM }(y_t = x_{t+1})",
                    font_size=31,
                    color=C_GOLD,
                )
                self.play(
                    FadeOut(ch2_bars),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.40, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr4, y=3.35, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(
                    r"y_t = x_{t+1}",
                    color=C_GOLD,
                    run_time=self.cue_time(0.15, lo=0.18, hi=0.30),
                )

                in_toks = ["F", "i", "r", "s", "t"]
                tgt_toks = ["i", "r", "s", "t", " "]
                xs5 = np.linspace(-3.0, 3.0, 5)
                x_row = VGroup()
                y_row = VGroup()
                x_tag = MathTex(r"x_t", font_size=26, color=C_BLUE).move_to([-4.65, 1.15, 0.0])
                y_tag = MathTex(r"y_t", font_size=26, color=C_GOLD).move_to([-4.65, -0.85, 0.0])
                for i in range(5):
                    xb = Rectangle(
                        width=0.88, height=0.64,
                        fill_color=lerp_hex("#060A10", C_BLUE, 0.22), fill_opacity=1.0,
                        stroke_color=C_BLUE, stroke_width=1.6,
                    ).move_to([xs5[i], 1.15, 0.0])
                    xt = MathTex(rf"\text{{{in_toks[i]}}}", font_size=26, color=C_WHITE).move_to(xb)
                    xi = MathTex(rf"t={i}", font_size=18, color=C_GREY).next_to(xb, UP, buff=0.10)
                    x_row.add(VGroup(xb, xt, xi))

                    yb = Rectangle(
                        width=0.88, height=0.64,
                        fill_color=lerp_hex("#0B0905", C_GOLD, 0.20), fill_opacity=1.0,
                        stroke_color=C_GOLD, stroke_width=1.6,
                    ).move_to([xs5[i], -0.85, 0.0])
                    yt = MathTex(r"\text{\textvisiblespace}" if tgt_toks[i] == " " else rf"\text{{{tgt_toks[i]}}}", font_size=26, color=C_WHITE).move_to(yb)
                    y_row.add(VGroup(yb, yt))

                self.play(
                    FadeIn(x_tag), FadeIn(y_tag), FadeIn(x_row), FadeIn(y_row),
                    run_time=self.cue_time(0.85, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_peek_ahead"):
                leak_arrows = VGroup()
                for i in range(4):
                    arr = Arrow(
                        x_row[i + 1][0].get_bottom() + DOWN * 0.04,
                        y_row[i][0].get_top() + UP * 0.04,
                        buff=0.06,
                        color=C_RED,
                        stroke_width=2.8,
                        max_tip_length_to_length_ratio=0.16,
                    )
                    leak_arrows.add(arr)
                leak_lbl = MathTex(
                    r"\text{No }\text{tril}:\text{ position } t \text{ copies } x_{t+1} \text{ directly!}",
                    font_size=24,
                    color=C_RED,
                ).move_to([0.0, -2.10, 0.0])

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in leak_arrows], lag_ratio=0.16),
                    FadeIn(leak_lbl, shift=UP * 0.10),
                    run_time=self.cue_time(0.88, lo=0.85, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )
                ch3_leak_scene = VGroup(x_tag, y_tag, x_row, y_row, leak_arrows, leak_lbl)

            with self.microbeat("b3c_cheated_loss"):
                self.play(
                    FadeOut(ch3_leak_scene),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.40, leave=0.35),
                    rate_func=smooth,
                )
                base_lm = Line([-3.4, -1.55, 0.0], [3.4, -1.55, 0.0], color=C_DIM, stroke_width=1.5)
                h_leak = 2.9 * (0.17 / 3.0)
                h_hon = 2.9 * (2.32 / 3.0)
                b_leak = _sharp_bar(1.5, h_leak, C_RED).move_to([-1.55, -1.55 + h_leak / 2.0, 0.0])
                b_hon = _sharp_bar(1.5, h_hon, C_BLUE).move_to([1.55, -1.55 + h_hon / 2.0, 0.0])
                n_leak = MathTex(r"0.17\;\text{(leaked!)}", font_size=25, color=C_RED).next_to(b_leak, UP, buff=0.16)
                n_hon = MathTex(r"2.32\;\text{(honest)}", font_size=25, color=C_BLUE).next_to(b_hon, UP, buff=0.16)
                l_leak = MathTex(r"\text{No tril}", font_size=22, color=C_RED).next_to(b_leak, DOWN, buff=0.18)
                l_hon = MathTex(r"\text{Causal (tril)}", font_size=22, color=C_BLUE).next_to(b_hon, DOWN, buff=0.18)
                t_lm = MathTex(r"\text{Next-Token LM Val Loss (All Positions)}", font_size=25, color=C_SILVER).move_to([0.0, 2.25, 0.0])

                self.play(
                    FadeIn(t_lm), FadeIn(base_lm),
                    GrowFromEdge(b_leak, DOWN), GrowFromEdge(b_hon, DOWN),
                    FadeIn(VGroup(n_leak, n_hon, l_leak, l_hon)),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )
                ch3_bars = VGroup(t_lm, base_lm, b_leak, b_hon, n_leak, n_hon, l_leak, l_hon)

            with self.microbeat("b3d_gen_collapse"):
                self.play(
                    FadeOut(ch3_bars),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.40, leave=0.35),
                    rate_func=smooth,
                )
                # Autoregressive last-token box + missing t+1
                prompt_toks = ["F", "i", "r", "s", "t"]
                p_grp = VGroup()
                xp = np.linspace(-3.6, 1.2, 5)
                for i, ch in enumerate(prompt_toks):
                    b = Rectangle(
                        width=0.82, height=0.62,
                        fill_color=lerp_hex("#060A10", C_BLUE, 0.22), fill_opacity=1.0,
                        stroke_color=C_BLUE, stroke_width=1.5,
                    ).move_to([xp[i], 1.20, 0.0])
                    t = MathTex(rf"\text{{{ch}}}", font_size=24, color=C_WHITE).move_to(b)
                    p_grp.add(VGroup(b, t))

                ghost = DashedVMobject(
                    Rectangle(width=0.92, height=0.62, stroke_color=C_RED, stroke_width=2.0),
                    num_dashes=18,
                ).move_to([2.65, 1.20, 0.0])
                ghost_q = MathTex(r"\text{no } x_{t+1}", font_size=21, color=C_RED).move_to(ghost)
                peek_fail = Arrow(
                    p_grp[-1][0].get_right() + RIGHT * 0.06,
                    ghost.get_left() + LEFT * 0.06,
                    buff=0.04, color=C_RED, stroke_width=2.4,
                )

                # Last-token loss comparison + collapsed sample
                stat_leak = MathTex(
                    r"\text{Leaked last-token loss: } 0.17 \to 2.71\quad\Rightarrow\quad\text{``Eosooyoodooeooooo''}",
                    font_size=23,
                    color=C_RED,
                ).move_to([0.0, -0.45, 0.0])
                stat_hon = MathTex(
                    r"\text{Causal last-token loss: } 2.32 \to 2.23\quad\Rightarrow\quad\text{honest generalization}",
                    font_size=23,
                    color=C_GREEN,
                ).move_to([0.0, -1.45, 0.0])

                self.play(
                    FadeIn(p_grp),
                    Create(ghost), FadeIn(ghost_q), GrowArrow(peek_fail),
                    run_time=self.cue_time(0.45, lo=0.45, hi=1.00, leave=0.35),
                    rate_func=smooth,
                )
                self.play(
                    FadeIn(stat_leak, shift=UP * 0.10),
                    FadeIn(stat_hon, shift=UP * 0.10),
                    run_time=self.cue_time(0.85, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )
                ch3_gen = VGroup(p_grp, ghost, ghost_q, peek_fail, stat_leak, stat_hon)

        # -------------------------------------------------------------------
        # CHAPTER 4: The Architecture Rule
        # -------------------------------------------------------------------
        with self.chapter(
            "The Architecture Rule",
            "Same Q, K, V math; one tril switch separates Encoders from Decoders.",
            slug="ch4_rule",
        ):
            with self.microbeat("b4a_split_rule"):
                hdr5 = MathTex(
                    r"\text{Encoder } (\text{causal}=\text{False})\quad\text{vs}\quad\text{Decoder } (\text{causal}=\text{True})",
                    font_size=30,
                )
                hdr5.set_color(C_WHITE)
                self.play(
                    FadeOut(ch3_gen),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.40, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr5, y=3.35, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(
                    r"\text{1 line: }\text{tril}",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.15, lo=0.18, hi=0.30),
                )

                # Mini 4x4 Encoder grid (left) and Decoder grid (right)
                g_e = AttentionGrid(4, cell_w=0.56, cell_h=0.46, gap=0.04).move_to([-3.2, 0.35, 0.0])
                g_d = AttentionGrid(4, cell_w=0.56, cell_h=0.46, gap=0.04).move_to([3.2, 0.35, 0.0])
                for r in range(4):
                    for c in range(4):
                        g_e.rects[r][c].set_fill(lerp_hex("#081418", C_TEAL, 0.55), opacity=1.0).set_stroke(C_TEAL, width=1.0)
                        if c > r:
                            g_d.rects[r][c].set_fill("#1A0B0B", opacity=1.0).set_stroke(C_RED_D, width=0.9)
                        else:
                            g_d.rects[r][c].set_fill(lerp_hex("#08111E", C_BLUE, 0.60), opacity=1.0).set_stroke(C_BLUE, width=1.0)

                e_cap = VGroup(
                    MathTex(r"\text{Encoder (BERT)}", font_size=26, color=C_TEAL),
                    MathTex(r"\text{No }\text{tril}\;\Rightarrow\;\text{full context}", font_size=21, color=C_SILVER),
                ).arrange(DOWN, buff=0.12).next_to(g_e, DOWN, buff=0.30)

                d_cap = VGroup(
                    MathTex(r"\text{Decoder (GPT)}", font_size=26, color=C_BLUE),
                    MathTex(r"\text{Keep }\text{tril}\;\Rightarrow\;\text{causal generation}", font_size=21, color=C_SILVER),
                ).arrange(DOWN, buff=0.12).next_to(g_d, DOWN, buff=0.30)

                self.play(
                    FadeIn(g_e), FadeIn(g_d), FadeIn(e_cap), FadeIn(d_cap),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_same_math"):
                eq_shared = MathTex(
                    r"\text{wei} = \text{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_k}} + M\right)",
                    font_size=28,
                    color=C_GOLD,
                ).move_to([0.0, -2.55, 0.0])
                self.play(
                    FadeIn(eq_shared, shift=UP * 0.12),
                    ShowPassingFlash(g_e.brackets.copy().set_color(C_YELLOW), time_width=0.5),
                    ShowPassingFlash(g_d.brackets.copy().set_color(C_YELLOW), time_width=0.5),
                    run_time=self.cue_time(0.85, lo=0.70, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_ready"):
                m_box = SurroundingRectangle(eq_shared, color=C_YELLOW, buff=0.14, stroke_width=1.8)
                self.play(
                    Create(m_box),
                    run_time=self.cue_time(0.75, lo=0.55, hi=1.60, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 7:d3b — Cross-Attention: rectangular (B, T_tgt, T_src)
# ===========================================================================
class Step7D3B(BeatMovingCameraScene):
    step_id = "7:d3b"
    step_title = "Cross-Attention: rectangular (B, T_tgt, T_src)"

    NARRATION = [
        # Chapter 1: Square vs Rectangular
        {
            "id": "b1a_self_square",
            "narration": "In self-attention, queries, keys, and values all come from the same sequence x, producing a square T by T weight matrix.",
            "pause": 0.28,
        },
        {
            "id": "b1b_two_streams",
            "narration": "In an encoder-decoder model, two separate sequences interact: an encoder sequence of length 14 and a decoder sequence of length 10.",
            "pause": 0.30,
        },
        {
            "id": "b1c_rect_shape",
            "narration": "Cross-attention projects queries from the decoder and keys and values from the encoder, yielding a rectangular 10 by 14 attention matrix.",
            "pause": 0.35,
        },
        # Chapter 2: No tril Mask in Cross-Attention
        {
            "id": "b2a_no_tril",
            "narration": "Because the entire source sequence is already encoded before decoding begins, cross-attention uses no tril mask at all.",
            "pause": 0.28,
        },
        {
            "id": "b2b_row_softmax",
            "narration": "Each decoder query row applies softmax across all 14 source keys, so every row sums cleanly to 1.0.",
            "pause": 0.30,
        },
        {
            "id": "b2c_weighted_v",
            "narration": "Multiplying those rectangular weights by the encoder values pulls the exact source context needed at each target step.",
            "pause": 0.35,
        },
        # Chapter 3: Decoder Block Wiring
        {
            "id": "b3a_block_flow",
            "narration": "Inside a decoder block, causal self-attention runs first, followed by unmasked cross-attention, and then the feed-forward layer.",
            "pause": 0.30,
        },
        {
            "id": "b3b_two_masks",
            "narration": "So inside the very same block, self-attention stays strictly lower-triangular while cross-attention reads freely past the diagonal.",
            "pause": 0.32,
        },
        {
            "id": "b3c_shakespeare_task",
            "narration": "We test this on vowel-dropped Tiny Shakespeare, restoring a clean 10 character target from a corrupted 14 character source.",
            "pause": 0.35,
        },
        # Chapter 4: Diagonal Alignment and Ablation
        {
            "id": "b4a_heatmap",
            "narration": "After 300 steps of training, the 10 by 14 cross-attention matrix forms a sharp glowing diagonal across the source.",
            "pause": 0.28,
        },
        {
            "id": "b4b_trace_diag",
            "narration": "Each target step i locks onto source position i plus 2, reading surrounding consonants to restore missing vowels.",
            "pause": 0.32,
        },
        {
            "id": "b4c_ablation",
            "narration": "Zeroing out the encoder stream spikes validation loss from 0.41 to 5.39, proving the decoder relies directly on cross-attention.",
            "pause": 0.35,
        },
        {
            "id": "b4d_summary",
            "narration": "Queries from the decoder, keys and values from the encoder, and no tril mask: that is the complete geometry of cross-attention.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Square vs Rectangular
        # -------------------------------------------------------------------
        with self.chapter(
            "Square vs Rectangular",
            "Self-attention is square (T, T); Cross-attention is rectangular (T_tgt, T_src).",
            slug="ch1_shapes",
        ):
            with self.microbeat("b1a_self_square"):
                hdr1 = MathTex(
                    r"\text{Self-Attention: } Q, K, V \leftarrow x \;\Rightarrow\; (T,\,T)",
                    font_size=30,
                )
                hdr1.set_color(C_BLUE)
                self.set_header(hdr1, y=3.35, run_time=self.cue_time(0.24, lo=0.28, hi=0.50))
                self.set_shape_badge(
                    r"\text{wei}:\;(B,\,T,\,T)",
                    color=C_BLUE,
                    run_time=self.cue_time(0.15, lo=0.18, hi=0.32),
                )

                sq_grid = AttentionGrid(5, cell_w=0.62, cell_h=0.52, gap=0.04).move_to([0.0, -0.10, 0.0])
                for r in range(5):
                    for c in range(5):
                        if c > r:
                            sq_grid.rects[r][c].set_fill("#180B0B", opacity=1.0).set_stroke(C_RED_D, width=0.9)
                        else:
                            sq_grid.rects[r][c].set_fill(lerp_hex("#08121E", C_BLUE, 0.52), opacity=1.0).set_stroke(C_BLUE, width=1.0)
                sq_lbl = MathTex(r"\text{Square }(T \times T)\text{ with tril}", font_size=24, color=C_SILVER).next_to(sq_grid, DOWN, buff=0.28)

                self.play(
                    FadeIn(sq_grid), FadeIn(sq_lbl),
                    run_time=self.cue_time(0.85, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_two_streams"):
                self.play(
                    FadeOut(VGroup(sq_grid, sq_lbl)),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.40, leave=0.35),
                    rate_func=smooth,
                )
                hdr2 = MathTex(
                    r"\text{Cross-Attention: } Q \leftarrow x_{\text{dec}}\;(T_{\text{tgt}}=10),\quad K,V \leftarrow x_{\text{enc}}\;(T_{\text{src}}=14)",
                    font_size=26,
                )
                hdr2.set_color(C_WHITE)
                self.set_header(hdr2, y=3.35, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))

                dec_box = make_gate_box(r"x_{\text{dec}}", r"(B,\,10,\,32)", color=C_YELLOW, width=2.45, height=1.05).move_to([-3.65, 1.05, 0.0])
                enc_box = make_gate_box(r"x_{\text{enc}}", r"(B,\,14,\,32)", color=C_TEAL, width=2.45, height=1.05).move_to([-3.65, -1.15, 0.0])

                q_gate = make_gate_box(r"Q = W_Q x_{\text{dec}}", r"(B,\,10,\,hs)", color=C_YELLOW, width=2.65, height=0.95).move_to([0.35, 1.05, 0.0])
                kv_gate = make_gate_box(r"K,V = W_{K,V} x_{\text{enc}}", r"(B,\,14,\,hs)", color=C_TEAL, width=2.65, height=0.95).move_to([0.35, -1.15, 0.0])

                a_q = Arrow(dec_box.get_right(), q_gate.get_left(), buff=0.10, color=C_YELLOW, stroke_width=2.4)
                a_kv = Arrow(enc_box.get_right(), kv_gate.get_left(), buff=0.10, color=C_TEAL, stroke_width=2.4)

                self.play(
                    FadeIn(dec_box), FadeIn(enc_box),
                    GrowArrow(a_q), GrowArrow(a_kv),
                    FadeIn(q_gate), FadeIn(kv_gate),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_rect_shape"):
                self.set_shape_badge(
                    r"\text{wei}:\;(B,\,10,\,14)",
                    color=C_GOLD,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.32),
                )
                rect_out = make_gate_box(
                    r"Q K^{\top} / \sqrt{d_k}",
                    r"(B,\,10,\,14)\;\text{rectangular!}",
                    color=C_GOLD,
                    width=3.05,
                    height=1.25,
                ).move_to([4.15, -0.05, 0.0])
                a_to_r1 = Arrow(q_gate.get_right(), rect_out.get_left() + UP * 0.25, buff=0.10, color=C_YELLOW, stroke_width=2.2)
                a_to_r2 = Arrow(kv_gate.get_right(), rect_out.get_left() + DOWN * 0.25, buff=0.10, color=C_TEAL, stroke_width=2.2)

                self.play(
                    GrowArrow(a_to_r1), GrowArrow(a_to_r2),
                    FadeIn(rect_out, shift=RIGHT * 0.12),
                    run_time=self.cue_time(0.88, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )
                ch1_flow = VGroup(dec_box, enc_box, q_gate, kv_gate, a_q, a_kv, a_to_r1, a_to_r2, rect_out)

        # -------------------------------------------------------------------
        # CHAPTER 2: No tril Mask in Cross-Attention
        # -------------------------------------------------------------------
        with self.chapter(
            "No tril Mask",
            "Every decoder query attends across all 14 encoder keys; rows sum to 1.0.",
            slug="ch2_no_tril",
        ):
            with self.microbeat("b2a_no_tril"):
                hdr3 = MathTex(
                    r"\text{Cross-Attention Matrix }(10 \times 14):\;\text{No }\text{tril}\text{ Mask}",
                    font_size=29,
                    color=C_TEAL,
                )
                self.play(
                    FadeOut(ch1_flow),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.40, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr3, y=3.35, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))

                # Compact 5x7 representative rectangular grid (scaled cleanly)
                rgrid = AttentionGrid(5, n_cols=7, cell_w=0.78, cell_h=0.50, gap=0.045)
                rgrid.move_to([-0.4, -0.05, 0.0])
                for r in range(5):
                    for c in range(7):
                        # Highlight shifted diagonal c = r + 1
                        dist = abs(c - (r + 1))
                        t = max(0.08, 0.92 - 0.32 * dist)
                        rgrid.rects[r][c].set_fill(
                            lerp_hex("#081218", C_TEAL if c > r else C_BLUE, t), opacity=1.0
                        ).set_stroke(C_TEAL if c > r else C_BLUE_D, width=1.0)

                y_lbl = MathTex(r"T_{\text{tgt}}=10\;(Q)", font_size=22, color=C_YELLOW).next_to(rgrid, LEFT, buff=0.30)
                x_lbl = MathTex(r"T_{\text{src}}=14\;(K,\,V)\quad\text{all columns open, including } j > i", font_size=22, color=C_TEAL).next_to(rgrid, UP, buff=0.24)

                self.play(
                    FadeIn(rgrid), FadeIn(y_lbl), FadeIn(x_lbl),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_row_softmax"):
                row_hi = SurroundingRectangle(
                    VGroup(*rgrid.rects[2]), color=C_YELLOW, buff=0.05, stroke_width=2.2
                )
                row_vals = [0.03, 0.06, 0.14, 0.52, 0.15, 0.06, 0.04]
                row_nums = VGroup()
                for c, val in enumerate(row_vals):
                    txt = rgrid.make_cell_label(
                        2, c, f"{val:.2f}",
                        color=BLACK if val >= 0.45 else C_WHITE,
                        font_size=17,
                    )
                    row_nums.add(txt)
                sum_tag = MathTex(r"\sum = 1.00", font_size=24, color=C_YELLOW).next_to(rgrid.rects[2][-1], RIGHT, buff=0.35)

                self.play(
                    Create(row_hi),
                    rgrid.rects[2][3].animate.set_fill(C_YELLOW, opacity=1.0),
                    FadeIn(row_nums),
                    FadeIn(sum_tag, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_weighted_v"):
                v_eq = MathTex(
                    r"\text{out} = \text{wei}_{(B,10,14)} \;\cdot\; V_{(B,14,hs)} \;=\; (B,\,10,\,hs)",
                    font_size=25,
                    color=C_GOLD,
                ).move_to([0.0, -2.55, 0.0])
                self.play(
                    FadeIn(v_eq, shift=UP * 0.12),
                    ShowPassingFlash(row_hi.copy().set_color(C_WHITE), time_width=0.5),
                    run_time=self.cue_time(0.85, lo=0.70, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )
                ch2_grp = VGroup(rgrid, y_lbl, x_lbl, row_hi, row_nums, sum_tag, v_eq)

        # -------------------------------------------------------------------
        # CHAPTER 3: Decoder Block Wiring
        # -------------------------------------------------------------------
        with self.chapter(
            "Decoder Block Wiring",
            "Causal self-attention -> unmasked cross-attention -> feed-forward on Tiny Shakespeare.",
            slug="ch3_wiring",
        ):
            with self.microbeat("b3a_block_flow"):
                hdr4 = MathTex(
                    r"\text{1-Block Decoder: Causal Self-Attn} \to \text{Cross-Attn} \to \text{FFWD}",
                    font_size=28,
                    color=C_WHITE,
                )
                self.play(
                    FadeOut(ch2_grp),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.40, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr4, y=3.35, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))

                b_sa = make_gate_box(r"\text{Causal Self-Attn}", r"(10 \times 10,\;\text{tril})", color=C_BLUE, width=2.75, height=1.05).move_to([-4.05, 0.35, 0.0])
                b_ca = make_gate_box(r"\text{Cross-Attn}", r"(10 \times 14,\;\text{no tril})", color=C_TEAL, width=2.75, height=1.05).move_to([0.0, 0.35, 0.0])
                b_ff = make_gate_box(r"\text{Feed-Forward}", r"(10 \times 32)", color=C_PURPLE, width=2.55, height=1.05).move_to([4.05, 0.35, 0.0])

                a1 = Arrow(b_sa.get_right(), b_ca.get_left(), buff=0.10, color=C_SILVER, stroke_width=2.4)
                a2 = Arrow(b_ca.get_right(), b_ff.get_left(), buff=0.10, color=C_SILVER, stroke_width=2.4)

                enc_in = make_gate_box(r"x_{\text{enc}}\;(14 \times 32)", r"K,\;V", color=C_GOLD, width=2.65, height=0.85).move_to([0.0, -1.85, 0.0])
                a_enc = Arrow(enc_in.get_top(), b_ca.get_bottom(), buff=0.10, color=C_GOLD, stroke_width=2.6)

                self.play(
                    FadeIn(b_sa), GrowArrow(a1), FadeIn(b_ca), GrowArrow(a2), FadeIn(b_ff),
                    FadeIn(enc_in), GrowArrow(a_enc),
                    run_time=self.cue_time(0.88, lo=0.85, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )
                ch3_block = VGroup(b_sa, b_ca, b_ff, a1, a2, enc_in, a_enc)

            with self.microbeat("b3b_two_masks"):
                self.play(
                    FadeOut(ch3_block),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.40, leave=0.35),
                    rate_func=smooth,
                )
                g_sa = AttentionGrid(4, cell_w=0.52, cell_h=0.44, gap=0.04).move_to([-3.25, 0.25, 0.0])
                for r in range(4):
                    for c in range(4):
                        if c > r:
                            g_sa.rects[r][c].set_fill("#1A0B0B", opacity=1.0).set_stroke(C_RED_D, width=0.9)
                        else:
                            g_sa.rects[r][c].set_fill(lerp_hex("#08111E", C_BLUE, 0.62), opacity=1.0).set_stroke(C_BLUE, width=1.0)
                t_sa = MathTex(r"\text{self.sa: upper} = 0.00", font_size=24, color=C_BLUE).next_to(g_sa, DOWN, buff=0.30)

                g_ca = AttentionGrid(4, n_cols=6, cell_w=0.52, cell_h=0.44, gap=0.04).move_to([2.95, 0.25, 0.0])
                for r in range(4):
                    for c in range(6):
                        d = abs(c - (r + 1))
                        g_ca.rects[r][c].set_fill(lerp_hex("#081418", C_TEAL, max(0.12, 0.90 - 0.34 * d)), opacity=1.0).set_stroke(C_TEAL, width=1.0)
                t_ca = MathTex(r"\text{self.ca: future } j > i \text{ active!}", font_size=24, color=C_TEAL).next_to(g_ca, DOWN, buff=0.30)

                self.play(
                    FadeIn(g_sa), FadeIn(t_sa), FadeIn(g_ca), FadeIn(t_ca),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch3_masks = VGroup(g_sa, t_sa, g_ca, t_ca)

            with self.microbeat("b3c_shakespeare_task"):
                self.play(
                    FadeOut(ch3_masks),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.40, leave=0.35),
                    rate_func=smooth,
                )
                src_str = list("F_rst C_t_z_n:")
                tgt_str = list("rst Citize")
                xs_s = np.linspace(-5.2, 5.2, 14)
                xs_t = xs_s[2:12]

                s_grp = VGroup()
                for i, ch in enumerate(src_str):
                    is_v = ch == "_"
                    b = Rectangle(
                        width=0.68, height=0.58,
                        fill_color=lerp_hex("#140B06", C_RED, 0.35) if is_v else lerp_hex("#061014", C_TEAL, 0.22),
                        fill_opacity=1.0,
                        stroke_color=C_RED if is_v else C_TEAL,
                        stroke_width=1.5,
                    ).move_to([xs_s[i], 1.10, 0.0])
                    t = MathTex(r"\text{\_}" if is_v else (r"\text{\textvisiblespace}" if ch == " " else rf"\text{{{ch}}}"), font_size=22, color=C_WHITE).move_to(b)
                    s_grp.add(VGroup(b, t))

                t_grp = VGroup()
                align_arrows = VGroup()
                for i, ch in enumerate(tgt_str):
                    b = Rectangle(
                        width=0.68, height=0.58,
                        fill_color=lerp_hex("#141206", C_YELLOW, 0.22),
                        fill_opacity=1.0,
                        stroke_color=C_YELLOW,
                        stroke_width=1.5,
                    ).move_to([xs_t[i], -1.05, 0.0])
                    t = MathTex(r"\text{\textvisiblespace}" if ch == " " else rf"\text{{{ch}}}", font_size=22, color=C_WHITE).move_to(b)
                    t_grp.add(VGroup(b, t))
                    align_arrows.add(
                        Arrow(
                            s_grp[i + 2][0].get_bottom() + DOWN * 0.04,
                            b.get_top() + UP * 0.04,
                            buff=0.06, color=C_GOLD, stroke_width=1.8, max_tip_length_to_length_ratio=0.22,
                        )
                    )

                s_lbl = MathTex(r"\text{Source } x_{\text{enc}}\;(T_{\text{src}}=14,\;\text{vowels dropped})", font_size=22, color=C_TEAL).move_to([0.0, 2.05, 0.0])
                t_lbl = MathTex(r"\text{Target } y\;(T_{\text{tgt}}=10,\;\text{aligned at } j = i + 2)", font_size=22, color=C_YELLOW).move_to([0.0, -2.00, 0.0])

                self.play(
                    FadeIn(s_lbl), FadeIn(s_grp),
                    FadeIn(t_lbl), FadeIn(t_grp),
                    LaggedStart(*[GrowArrow(a) for a in align_arrows], lag_ratio=0.06),
                    run_time=self.cue_time(0.88, lo=0.85, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )
                ch3_task = VGroup(s_lbl, s_grp, t_lbl, t_grp, align_arrows)

        # -------------------------------------------------------------------
        # CHAPTER 4: Diagonal Alignment and Ablation
        # -------------------------------------------------------------------
        with self.chapter(
            "Diagonal Alignment",
            "Trained 10x14 cross-attention locks onto j = i + 2 and drops val loss from 5.39 to 0.41.",
            slug="ch4_heatmap",
        ):
            with self.microbeat("b4a_heatmap"):
                hdr5 = MathTex(
                    r"\text{Learned Cross-Attention Heatmap }(10 \times 14)\text{ on Tiny Shakespeare}",
                    font_size=28,
                    color=C_TEAL,
                )
                self.play(
                    FadeOut(ch3_task),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.40, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr5, y=3.35, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(
                    r"10 \times 14\;\text{diagonal}",
                    color=C_TEAL,
                    run_time=self.cue_time(0.15, lo=0.18, hi=0.32),
                )

                hm = AttentionGrid(10, n_cols=14, cell_w=0.42, cell_h=0.34, gap=0.03)
                hm.move_to([-1.65, -0.15, 0.0])
                for r in range(10):
                    for c in range(14):
                        d = abs(c - (r + 2))
                        if d == 0:
                            col = C_YELLOW
                            fill = lerp_hex("#081418", C_YELLOW, 0.88)
                        elif d == 1:
                            col = C_TEAL
                            fill = lerp_hex("#081418", C_TEAL, 0.45)
                        else:
                            col = C_DIM
                            fill = "#090F16"
                        hm.rects[r][c].set_fill(fill, opacity=1.0).set_stroke(col, width=0.8)

                hm_y = MathTex(r"i=0\dots 9", font_size=20, color=C_YELLOW).next_to(hm, LEFT, buff=0.22)
                hm_x = MathTex(r"j=0\dots 13\;\;(\text{peak at } j = i + 2)", font_size=20, color=C_TEAL).next_to(hm, UP, buff=0.20)

                self.play(
                    FadeIn(hm), FadeIn(hm_y), FadeIn(hm_x),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_trace_diag"):
                diag_boxes = VGroup(
                    *[
                        SurroundingRectangle(hm.rects[r][r + 2], color=C_WHITE, buff=0.02, stroke_width=1.6)
                        for r in range(10)
                    ]
                )
                self.play(
                    LaggedStart(*[Create(b) for b in diag_boxes], lag_ratio=0.09),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_ablation"):
                # Right-side ablation bars: 5.39 (Ablated x_enc=0) vs 0.41 (Cross-Attn)
                cx = 4.25
                ab_title = MathTex(r"\text{Val Loss Ablation}", font_size=23, color=C_SILVER).move_to([cx, 2.05, 0.0])
                ab_base = Line([cx - 1.75, -1.65, 0.0], [cx + 1.75, -1.65, 0.0], color=C_DIM, stroke_width=1.5)
                h_ab = 2.95
                h_tr = 2.95 * (0.41 / 5.39)
                b_ab = _sharp_bar(1.05, h_ab, C_RED).move_to([cx - 0.72, -1.65 + h_ab / 2.0, 0.0])
                b_tr = _sharp_bar(1.05, h_tr, C_GREEN).move_to([cx + 0.72, -1.65 + h_tr / 2.0, 0.0])
                n_ab = MathTex("5.39", font_size=24, color=C_RED).next_to(b_ab, UP, buff=0.14)
                n_tr = MathTex("0.41", font_size=24, color=C_GREEN).next_to(b_tr, UP, buff=0.14)
                l_ab = MathTex(r"x_{\text{enc}}=0", font_size=19, color=C_RED).next_to(b_ab, DOWN, buff=0.18)
                l_tr = MathTex(r"\text{Cross-Attn}", font_size=19, color=C_GREEN).next_to(b_tr, DOWN, buff=0.18)

                self.play(
                    FadeIn(ab_title), FadeIn(ab_base),
                    GrowFromEdge(b_ab, DOWN), GrowFromEdge(b_tr, DOWN),
                    FadeIn(VGroup(n_ab, n_tr, l_ab, l_tr)),
                    run_time=self.cue_time(0.88, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4d_summary"):
                sum_eq = MathTex(
                    r"\text{CrossAttn}(x_{\text{dec}}, x_{\text{enc}}) = \text{softmax}\!\left(\frac{Q_{\text{dec}} K_{\text{enc}}^{\top}}{\sqrt{d_k}}\right) V_{\text{enc}}",
                    font_size=24,
                    color=C_GOLD,
                ).move_to([0.0, -2.85, 0.0])
                self.play(
                    FadeIn(sum_eq, shift=UP * 0.10),
                    Indicate(b_tr, color=C_GREEN),
                    run_time=self.cue_time(0.82, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)
