"""Video 9 Part A (First Half) — Grant Sanderson x Karpathy 3b1b Manim CE 0.22.1 scenes.

Four scenes covering Karpathy's "Let's reproduce GPT-2 (124M)" steps a1 through a4:
  - Step9A1 (9:a1): The module layout: wte, wpe, h, ln_f
  - Step9A2 (9:a2): Block: two residual branches, pre-norm
  - Step9A3 (9:a3): MLP: grow 4 times, tanh GELU, shrink back
  - Step9A4 (9:a4): Attention: split q, k, v into heads
"""
from __future__ import annotations

import math
import numpy as np
from manim import (
    BLACK,
    DOWN,
    LEFT,
    RIGHT,
    UL,
    UP,
    UR,
    Arrow,
    Axes,
    Brace,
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
    Rectangle,
    ShowPassingFlash,
    SurroundingRectangle,
    VGroup,
    Write,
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
    make_brackets,
    make_embedding_table,
    make_gate_box,
)


def _bar_row(
    label_tex: str,
    val_tex: str,
    bar_w: float,
    color: str,
    bar_h: float = 0.46,
    label_x: float = -1.35,
    font_size: int = 23,
) -> VGroup:
    """Sharp-corner horizontal bar with unified Computer Modern MathTex label and value."""
    lbl = MathTex(label_tex, font_size=font_size, color=C_SILVER)
    lbl.move_to([label_x, 0.0, 0.0])
    lbl.align_to([label_x, 0.0, 0.0], RIGHT)

    bar_x0 = label_x + 0.28
    w = max(0.10, float(bar_w))
    bar = Rectangle(
        width=w,
        height=bar_h,
        fill_color=lerp_hex("#000000", color, 0.72),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    bar.move_to([bar_x0 + w / 2.0, 0.0, 0.0])

    val = MathTex(val_tex, font_size=font_size, color=color)
    val.next_to(bar, RIGHT, buff=0.20)

    g = VGroup(lbl, bar, val)
    g.lbl = lbl
    g.bar = bar
    g.val = val
    return g


def _gelu_tanh(x: float) -> float:
    inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x**3))
    return 0.5 * x * (1.0 + math.tanh(inner))


def _gelu_tanh_deriv(x: float) -> float:
    c = math.sqrt(2.0 / math.pi)
    u = c * (x + 0.044715 * (x**3))
    du = c * (1.0 + 3.0 * 0.044715 * (x**2))
    t = math.tanh(u)
    sech2 = 1.0 - t * t
    return 0.5 * (1.0 + t) + 0.5 * x * sech2 * du


# ===========================================================================
# 9:a1 — The module layout: wte, wpe, h, ln_f
# ===========================================================================
class Step9A1(BeatMovingCameraScene):
    step_id = "9:a1"
    step_title = "The module layout: wte, wpe, h, ln_f"

    NARRATION = [
        # Chapter 1: Matching HuggingFace Names
        {
            "id": "a1_1a_goal",
            "narration": "To load pretrained GPT two weights directly from HuggingFace, every attribute name in our module must match their state dictionary.",
            "pause": 0.25,
        },
        {
            "id": "a1_1b_dict",
            "narration": "Wrapping the core layers inside an nn ModuleDict named transformer creates the exact dot separated key prefix.",
            "pause": 0.25,
        },
        {
            "id": "a1_1c_head",
            "narration": "Outside that dictionary sits lm head, a bias free linear layer projecting seven hundred sixty eight channels to fifty thousand two hundred fifty seven logits.",
            "pause": 0.35,
        },
        # Chapter 2: Inside the Four Parts
        {
            "id": "a1_2a_emb",
            "narration": "First, wte embeds every vocabulary token into seven hundred sixty eight dimensions, while wpe gives each position up to one thousand twenty four its own vector.",
            "pause": 0.25,
        },
        {
            "id": "a1_2b_blocks",
            "narration": "Next, h is an nn ModuleList holding twelve identical Transformer blocks indexed from zero through eleven.",
            "pause": 0.25,
        },
        {
            "id": "a1_2c_lnf",
            "narration": "Finally, ln f applies one last layer normalization right before lm head scores the entire vocabulary.",
            "pause": 0.35,
        },
        # Chapter 3: One-to-One State Dict Alignment
        {
            "id": "a1_3a_keys",
            "narration": "Because we mirror this layout, our PyTorch state dict keys line up character for character with HuggingFace GPT two checkpoints.",
            "pause": 0.25,
        },
        {
            "id": "a1_3b_match",
            "narration": "Every weight tensor matches in both name and shape, letting us load pretrained parameters one to one without fragile renaming.",
            "pause": 0.25,
        },
        {
            "id": "a1_3c_mismatch",
            "narration": "Even a single renamed attribute like blocks instead of h breaks loading and leaves layers uninitialized.",
            "pause": 0.35,
        },
        # Chapter 4: Where the 124M Parameters Live
        {
            "id": "a1_4a_bars",
            "narration": "Counting every weight tensor reveals where GPT two spends its one hundred twenty four point four million unique parameters.",
            "pause": 0.25,
        },
        {
            "id": "a1_4b_dominant",
            "narration": "The twelve Transformer blocks hold eighty five point one million weights, over two thirds of the entire model.",
            "pause": 0.25,
        },
        {
            "id": "a1_4c_total",
            "narration": "Token embeddings add thirty eight point six million more, while wpe and ln f are tiny, totaling one hundred twenty four point four million parameters.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Matching HuggingFace Names
        # -------------------------------------------------------------------
        with self.chapter(
            "Matching HuggingFace Names",
            "self.transformer = nn.ModuleDict(wte, wpe, h, ln_f) plus self.lm_head.",
            slug="ch1_names",
        ):
            with self.microbeat("a1_1a_goal"):
                hdr = MathTex(r"\text{GPT-2 (124M): Exact Module Hierarchy}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.28, lo=0.22, hi=0.55))
                self.set_shape_badge(
                    r"V=50257,\; T_{\max}=1024,\; L=12,\; C=768",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.18, hi=0.32),
                )

                root = make_gate_box(r"\text{GPT}", r"\text{nn.Module}", color=C_BLUE, width=2.05, height=0.92)
                root.move_to([-4.75, 0.20, 0.0])

                tr_box = make_gate_box(
                    r"\text{transformer}",
                    r"\text{nn.ModuleDict}",
                    color=C_TEAL,
                    width=2.55,
                    height=0.95,
                )
                tr_box.move_to([-1.45, 0.95, 0.0])

                head_box = make_gate_box(
                    r"\text{lm\_head}",
                    r"\text{Linear}(768, 50257)",
                    color=C_GOLD,
                    width=2.55,
                    height=0.95,
                )
                head_box.move_to([-1.45, -1.35, 0.0])

                e_tr = Arrow(
                    root.get_right() + UP * 0.14,
                    tr_box.get_left(),
                    buff=0.08,
                    color=C_TEAL,
                    stroke_width=2.2,
                    max_tip_length_to_length_ratio=0.14,
                )
                e_hd = Arrow(
                    root.get_right() + DOWN * 0.14,
                    head_box.get_left(),
                    buff=0.08,
                    color=C_GOLD,
                    stroke_width=2.2,
                    max_tip_length_to_length_ratio=0.14,
                )
                self.play(
                    FadeIn(root, shift=RIGHT * 0.14),
                    GrowArrow(e_tr),
                    FadeIn(tr_box, shift=RIGHT * 0.14),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a1_1b_dict"):
                specs = [
                    (r"\text{wte}", r"\text{Embedding}(50257, 768)", C_BLUE),
                    (r"\text{wpe}", r"\text{Embedding}(1024, 768)", C_TEAL),
                    (r"\text{h}", r"\text{ModuleList}(12 \times \text{Block})", C_PURPLE),
                    (r"\text{ln\_f}", r"\text{LayerNorm}(768)", C_GREEN),
                ]
                leaves = VGroup()
                for name_t, sub_t, col in specs:
                    b = make_gate_box(name_t, sub_t, color=col, width=3.25, height=0.84)
                    leaves.add(b)
                leaves.arrange(DOWN, buff=0.22).move_to([3.35, 0.85, 0.0])

                leaf_arrows = VGroup(
                    *[
                        Arrow(
                            tr_box.get_right(),
                            lf.get_left(),
                            buff=0.08,
                            color=specs[i][2],
                            stroke_width=1.8,
                            max_tip_length_to_length_ratio=0.12,
                        )
                        for i, lf in enumerate(leaves)
                    ]
                )
                prefix_note = MathTex(
                    r"\text{prefix: }\texttt{transformer.}\langle\text{key}\rangle",
                    font_size=22,
                    color=C_TEAL,
                )
                prefix_note.next_to(tr_box, UP, buff=0.22)

                self.play(
                    FadeIn(prefix_note, shift=DOWN * 0.08),
                    LaggedStart(
                        *[
                            VGroup(a, lf)
                            for a, lf in zip(leaf_arrows, leaves)
                        ],
                        lag_ratio=0.14,
                    )
                    if False
                    else LaggedStart(
                        *[FadeIn(lf, shift=RIGHT * 0.16) for lf in leaves],
                        lag_ratio=0.14,
                    ),
                    LaggedStart(*[GrowArrow(a) for a in leaf_arrows], lag_ratio=0.14),
                    run_time=self.cue_time(0.80, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("a1_1c_head"):
                no_bias = MathTex(r"\text{bias}=\text{False}", font_size=21, color=C_GOLD)
                no_bias.next_to(head_box, DOWN, buff=0.18)

                head_note = MathTex(
                    r"\text{key: }\texttt{lm\_head.weight}\;(50257 \times 768)",
                    font_size=22,
                    color=C_GOLD,
                )
                head_note.move_to([3.35, -1.65, 0.0])

                tie_line = DashedLine(
                    head_box.get_right() + RIGHT * 0.06,
                    head_note.get_left() + LEFT * 0.06,
                    color=C_GOLD,
                    stroke_width=1.6,
                )

                self.play(
                    GrowArrow(e_hd),
                    FadeIn(head_box, shift=RIGHT * 0.14),
                    FadeIn(no_bias),
                    Create(tie_line),
                    FadeIn(head_note, shift=RIGHT * 0.10),
                    run_time=self.cue_time(0.80, lo=0.35, hi=2.00),
                    rate_func=smooth,
                )

            ch1_all = VGroup(root, tr_box, head_box, e_tr, e_hd, leaves, leaf_arrows, prefix_note, no_bias, head_note, tie_line)

        # -------------------------------------------------------------------
        # CHAPTER 2: Inside the Four Parts
        # -------------------------------------------------------------------
        with self.chapter(
            "Inside the Four Parts",
            "Forward pass: wte + wpe -> 12 Blocks in h -> ln_f -> lm_head.",
            slug="ch2_parts",
        ):
            with self.microbeat("a1_2a_emb"):
                hdr2 = MathTex(r"\text{Forward Pass: } wte + wpe \to h \to ln\_f \to lm\_head", font_size=31, color=C_TEAL)
                self.play(
                    FadeOut(ch1_all),
                    run_time=self.cue_time(0.22, lo=0.18, hi=0.35),
                )
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                wte_tbl = make_embedding_table(
                    r"\text{wte}\;(50257 \times 768)",
                    [r"\text{tok } 0", r"\text{tok } 15496", r"\vdots", r"\text{tok } 50256"],
                    highlight_indices=[1],
                    color=C_BLUE,
                    width=1.95,
                    row_h=0.36,
                    font_size=17,
                )
                wte_tbl.move_to([-4.65, 1.05, 0.0])

                wpe_tbl = make_embedding_table(
                    r"\text{wpe}\;(1024 \times 768)",
                    [r"\text{pos } 0", r"\text{pos } 1", r"\vdots", r"\text{pos } 1023"],
                    highlight_indices=[0, 1],
                    color=C_TEAL,
                    width=1.95,
                    row_h=0.36,
                    font_size=17,
                )
                wpe_tbl.move_to([-4.65, -1.55, 0.0])

                plus_c = Circle(radius=0.24, color=C_YELLOW, fill_color=C_YELLOW, fill_opacity=1.0, stroke_width=0)
                plus_t = MathTex(r"+", font_size=28, color=BLACK).move_to(plus_c)
                plus_node = VGroup(plus_c, plus_t).move_to([-2.45, -0.25, 0.0])

                a_wte = Arrow(wte_tbl.frame.get_right(), plus_node.get_left() + UP * 0.08, buff=0.08, color=C_BLUE, stroke_width=2.0)
                a_wpe = Arrow(wpe_tbl.frame.get_right(), plus_node.get_left() + DOWN * 0.08, buff=0.08, color=C_TEAL, stroke_width=2.0)

                x_lbl = MathTex(r"x\;(B, T, 768)", font_size=21, color=C_WHITE)
                x_lbl.move_to([-1.65, 0.35, 0.0])

                self.play(
                    FadeIn(wte_tbl, shift=RIGHT * 0.14),
                    FadeIn(wpe_tbl, shift=RIGHT * 0.14),
                    GrowArrow(a_wte),
                    GrowArrow(a_wpe),
                    FadeIn(plus_node),
                    FadeIn(x_lbl),
                    run_time=self.cue_time(0.80, lo=0.38, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("a1_2b_blocks"):
                blk_specs = [r"\text{h.0: Block}", r"\text{h.1: Block}", r"\vdots", r"\text{h.11: Block}"]
                blk_stack = VGroup()
                for s in blk_specs:
                    if s == r"\vdots":
                        blk_stack.add(MathTex(r"\vdots", font_size=28, color=C_PURPLE))
                    else:
                        b = Rectangle(
                            width=2.05,
                            height=0.58,
                            fill_color=lerp_hex("#000000", C_PURPLE, 0.18),
                            fill_opacity=1.0,
                            stroke_color=C_PURPLE,
                            stroke_width=1.6,
                        )
                        t = MathTex(s, font_size=22, color=C_WHITE).move_to(b)
                        blk_stack.add(VGroup(b, t))
                blk_stack.arrange(DOWN, buff=0.14).move_to([0.25, -0.25, 0.0])

                h_frame = Rectangle(
                    width=blk_stack.width + 0.34,
                    height=blk_stack.height + 0.34,
                    fill_opacity=0.0,
                    stroke_color=C_PURPLE,
                    stroke_width=1.5,
                ).move_to(blk_stack)
                h_title = MathTex(r"\text{h: ModuleList }[12]", font_size=22, color=C_PURPLE)
                h_title.next_to(h_frame, UP, buff=0.14)

                a_to_h = Arrow(plus_node.get_right(), h_frame.get_left(), buff=0.08, color=C_YELLOW, stroke_width=2.2)

                self.play(
                    GrowArrow(a_to_h),
                    Create(h_frame),
                    FadeIn(h_title),
                    LaggedStart(*[FadeIn(item, shift=UP * 0.10) for item in blk_stack], lag_ratio=0.14),
                    run_time=self.cue_time(0.82, lo=0.38, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("a1_2c_lnf"):
                lnf_box = make_gate_box(r"\text{ln\_f}", r"\text{LN}(768)", color=C_GREEN, width=1.65, height=0.88)
                lnf_box.move_to([2.95, -0.25, 0.0])

                lm_box = make_gate_box(r"\text{lm\_head}", r"768 \to 50257", color=C_GOLD, width=1.95, height=0.88)
                lm_box.move_to([5.15, -0.25, 0.0])

                a_h_lnf = Arrow(h_frame.get_right(), lnf_box.get_left(), buff=0.06, color=C_GREEN, stroke_width=2.0)
                a_lnf_lm = Arrow(lnf_box.get_right(), lm_box.get_left(), buff=0.06, color=C_GOLD, stroke_width=2.0)

                logits_lbl = MathTex(r"\text{logits}\;(B, T, 50257)", font_size=21, color=C_GOLD)
                logits_lbl.next_to(lm_box, DOWN, buff=0.26)

                self.play(
                    GrowArrow(a_h_lnf),
                    FadeIn(lnf_box, shift=RIGHT * 0.12),
                    GrowArrow(a_lnf_lm),
                    FadeIn(lm_box, shift=RIGHT * 0.12),
                    FadeIn(logits_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.82, lo=0.38, hi=2.10),
                    rate_func=smooth,
                )

            ch2_all = VGroup(
                wte_tbl, wpe_tbl, plus_node, a_wte, a_wpe, x_lbl,
                blk_stack, h_frame, h_title, a_to_h,
                lnf_box, lm_box, a_h_lnf, a_lnf_lm, logits_lbl,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: One-to-One State Dict Alignment
        # -------------------------------------------------------------------
        with self.chapter(
            "One-to-One State Dict Alignment",
            "Identical attribute names make our state_dict match HuggingFace gpt2 1-to-1.",
            slug="ch3_keys",
        ):
            with self.microbeat("a1_3a_keys"):
                hdr3 = MathTex(r"\text{1-to-1 State Dict Key Alignment}", font_size=34, color=C_GOLD)
                self.play(
                    FadeOut(ch2_all),
                    run_time=self.cue_time(0.22, lo=0.18, hi=0.35),
                )
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                col_l_hdr = MathTex(r"\text{Our } \texttt{GPT.state\_dict()}", font_size=24, color=C_BLUE)
                col_l_hdr.move_to([-3.35, 2.35, 0.0])
                col_r_hdr = MathTex(r"\text{HuggingFace } \texttt{gpt2}", font_size=24, color=C_GOLD)
                col_r_hdr.move_to([3.15, 2.35, 0.0])

                key_rows = [
                    (r"\texttt{transformer.wte.weight}", r"(50257,\,768)"),
                    (r"\texttt{transformer.wpe.weight}", r"(1024,\,768)"),
                    (r"\texttt{transformer.h.0.ln\_1.weight}", r"(768,)"),
                    (r"\texttt{transformer.h.11.mlp.c\_proj.weight}", r"(768,\,3072)"),
                    (r"\texttt{transformer.ln\_f.weight}", r"(768,)"),
                ]

                left_cards = VGroup()
                right_cards = VGroup()
                eq_marks = VGroup()
                y_positions = [1.50, 0.65, -0.20, -1.05, -1.90]

                for (k_tex, shp_tex), y_pos in zip(key_rows, y_positions):
                    lb = Rectangle(
                        width=5.10,
                        height=0.62,
                        fill_color=lerp_hex("#000000", C_BLUE, 0.12),
                        fill_opacity=1.0,
                        stroke_color=C_BLUE_D,
                        stroke_width=1.4,
                    ).move_to([-3.35, y_pos, 0.0])
                    lt = MathTex(k_tex, font_size=20, color=C_WHITE).move_to(lb)
                    left_cards.add(VGroup(lb, lt))

                    rb = Rectangle(
                        width=5.35,
                        height=0.62,
                        fill_color=lerp_hex("#000000", C_GOLD, 0.10),
                        fill_opacity=1.0,
                        stroke_color=C_GOLD_D,
                        stroke_width=1.4,
                    ).move_to([3.15, y_pos, 0.0])
                    rt = MathTex(k_tex + r"\;\;" + shp_tex, font_size=18, color=C_SILVER).move_to(rb)
                    right_cards.add(VGroup(rb, rt))

                    eq = MathTex(r"=", font_size=28, color=C_GREEN).move_to([-0.15, y_pos, 0.0])
                    eq_marks.add(eq)

                self.play(
                    FadeIn(col_l_hdr),
                    FadeIn(col_r_hdr),
                    LaggedStart(*[FadeIn(lc, shift=RIGHT * 0.12) for lc in left_cards], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(rc, shift=LEFT * 0.12) for rc in right_cards], lag_ratio=0.10),
                    run_time=self.cue_time(0.80, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("a1_3b_match"):
                match_note = MathTex(
                    r"\text{Exact name + shape match} \;\Rightarrow\; \texttt{copy\_()}\text{ directly}",
                    font_size=23,
                    color=C_GREEN,
                ).move_to([0.0, -2.72, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(eq, scale=1.25) for eq in eq_marks], lag_ratio=0.10),
                    *[lc[0].animate.set_stroke(C_GREEN, width=1.8) for lc in left_cards],
                    *[rc[0].animate.set_stroke(C_GREEN, width=1.8) for rc in right_cards],
                    FadeIn(match_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.82, lo=0.38, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("a1_3c_mismatch"):
                bad_box = Rectangle(
                    width=5.10,
                    height=0.62,
                    fill_color=lerp_hex("#000000", C_RED, 0.22),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=2.2,
                ).move_to(left_cards[2][0].get_center())
                bad_txt = MathTex(
                    r"\texttt{transformer.blocks.0.ln\_1.weight}",
                    font_size=20,
                    color=C_RED,
                ).move_to(bad_box)
                bad_card = VGroup(bad_box, bad_txt)
                neq = MathTex(r"\neq", font_size=30, color=C_RED).move_to(eq_marks[2].get_center())
                err_lbl = MathTex(
                    r"\text{KeyError: }\texttt{blocks}\text{ not in pretrained checkpoint}",
                    font_size=22,
                    color=C_RED,
                ).move_to([0.0, -2.72, 0.0])

                self.play(
                    FadeOut(left_cards[2]),
                    FadeIn(bad_card),
                    FadeOut(eq_marks[2]),
                    FadeIn(neq),
                    FadeOut(match_note),
                    FadeIn(err_lbl),
                    run_time=self.cue_time(0.45, lo=0.25, hi=0.95),
                    rate_func=smooth,
                )
                self.play(
                    FadeOut(bad_card),
                    FadeIn(left_cards[2]),
                    FadeOut(neq),
                    FadeIn(eq_marks[2]),
                    FadeOut(err_lbl),
                    FadeIn(match_note),
                    run_time=self.cue_time(0.75, lo=0.25, hi=0.95),
                    rate_func=smooth,
                )

            ch3_all = VGroup(col_l_hdr, col_r_hdr, left_cards, right_cards, eq_marks, match_note)

        # -------------------------------------------------------------------
        # CHAPTER 4: Where the 124M Parameters Live
        # -------------------------------------------------------------------
        with self.chapter(
            "Where the 124M Parameters Live",
            "85.1M in 12 blocks (68.3%), 38.6M in wte (31.0%), 0.79M in wpe, 1.5K in ln_f.",
            slug="ch4_params",
        ):
            with self.microbeat("a1_4a_bars"):
                hdr4 = MathTex(r"\text{GPT-2 (124M) Parameter Breakdown}", font_size=34, color=C_PURPLE)
                self.play(
                    FadeOut(ch3_all),
                    run_time=self.cue_time(0.22, lo=0.18, hi=0.35),
                )
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                # Max width = 4.70 corresponds to 85.05M
                scale_w = 4.70 / 85.05
                row_h = _bar_row(r"\texttt{h}\text{ (12 blocks)}", r"85.1\text{M}\;(68.3\%)", 85.05 * scale_w, C_PURPLE, label_x=-1.55)
                row_wte = _bar_row(r"\texttt{wte}\text{ (tied } lm\_head\text{)}", r"38.6\text{M}\;(31.0\%)", 38.60 * scale_w, C_BLUE, label_x=-1.55)
                row_wpe = _bar_row(r"\texttt{wpe}\text{ (1024 pos)}", r"0.79\text{M}\;(0.6\%)", 0.79 * scale_w, C_TEAL, label_x=-1.55)
                row_lnf = _bar_row(r"\texttt{ln\_f}\text{ (final LN)}", r"1.5\text{K}\;(<0.01\%)", 0.10, C_GREEN, label_x=-1.55)

                rows = VGroup(row_h, row_wte, row_wpe, row_lnf)
                for idx_r, r_mob in enumerate(rows):
                    r_mob.shift(UP * (1.80 - idx_r * 0.84))

                axis_line = Line(
                    [row_h.bar.get_left()[0], row_h.bar.get_top()[1] + 0.18, 0.0],
                    [row_h.bar.get_left()[0], row_lnf.bar.get_bottom()[1] - 0.18, 0.0],
                    color=C_DIM,
                    stroke_width=1.6,
                )

                self.play(
                    Create(axis_line),
                    LaggedStart(*[FadeIn(r.lbl, shift=RIGHT * 0.10) for r in rows], lag_ratio=0.10),
                    LaggedStart(*[GrowFromEdge(r.bar, LEFT) for r in rows], lag_ratio=0.12),
                    LaggedStart(*[FadeIn(r.val, shift=RIGHT * 0.08) for r in rows], lag_ratio=0.12),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("a1_4b_dominant"):
                hi_box = SurroundingRectangle(row_h, color=C_YELLOW, buff=0.12, stroke_width=2.0)
                blk_eq = MathTex(
                    r"12 \text{ blocks} \times 7.09\text{M per block} = 85{,}054{,}464 \approx 85.1\text{M}",
                    font_size=24,
                    color=C_YELLOW,
                ).move_to([0.0, -1.78, 0.0])

                self.play(
                    Create(hi_box),
                    Write(blk_eq),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a1_4c_total"):
                tot_box = Rectangle(
                    width=9.20,
                    height=0.72,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.8,
                ).move_to([0.0, -2.68, 0.0])
                tot_eq = MathTex(
                    r"\text{Total Unique Parameters} = 85.1\text{M} + 38.6\text{M} + 0.79\text{M} + 1.5\text{K} = 124.4\text{M}",
                    font_size=24,
                    color=C_GOLD,
                ).move_to(tot_box)

                self.play(
                    FadeOut(hi_box),
                    FadeIn(tot_box),
                    Write(tot_eq),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.20),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 9:a2 — Block: two residual branches, pre-norm
# ===========================================================================
class Step9A2(BeatMovingCameraScene):
    step_id = "9:a2"
    step_title = "Block: two residual branches, pre-norm"

    NARRATION = [
        # Chapter 1: Two Residual Branches
        {
            "id": "a2_1a_stream",
            "narration": "Every GPT two Transformer block takes a hidden state tensor x and updates it through two additive residual branches.",
            "pause": 0.25,
        },
        {
            "id": "a2_1b_attn",
            "narration": "First, a side branch normalizes x with ln one, runs causal self attention, and adds the delta straight back onto the residual stream.",
            "pause": 0.25,
        },
        {
            "id": "a2_1c_mlp",
            "narration": "Second, another branch normalizes the updated stream with ln two, passes it through the MLP, and adds that result back onto x.",
            "pause": 0.35,
        },
        # Chapter 2: Communication vs Computation
        {
            "id": "a2_2a_comm",
            "narration": "These two residual sublayers play completely complementary roles inside every block.",
            "pause": 0.25,
        },
        {
            "id": "a2_2b_reduce",
            "narration": "Attention is a communication step, a weighted reduction where tokens exchange information across the sequence dimension T.",
            "pause": 0.25,
        },
        {
            "id": "a2_2c_map",
            "narration": "The MLP is pure computation, a map operation where every token thinks independently without talking to its neighbors.",
            "pause": 0.35,
        },
        # Chapter 3: Pre-Norm vs Post-Norm
        {
            "id": "a2_3a_compare",
            "narration": "GPT two introduced a subtle but decisive change compared to the original two thousand seventeen Transformer paper.",
            "pause": 0.25,
        },
        {
            "id": "a2_3b_post",
            "narration": "In the original Post Norm design, LayerNorm sat directly on the main highway after each addition, rescaling the residual stream at every block.",
            "pause": 0.25,
        },
        {
            "id": "a2_3c_pre",
            "narration": "GPT two moved LayerNorm inside each side branch so the main residual highway stays completely clean from embeddings to output.",
            "pause": 0.35,
        },
        # Chapter 4: The Gradient Superhighway
        {
            "id": "a2_4a_backprop",
            "narration": "During backpropagation, every addition node acts as a pure gradient distributor that copies upstream gradients straight down both paths.",
            "pause": 0.25,
        },
        {
            "id": "a2_4b_highway",
            "narration": "On the Pre Norm highway, gradients flow unobstructed straight from the loss to the token embeddings without passing through any LayerNorm.",
            "pause": 0.25,
        },
        {
            "id": "a2_4c_stable",
            "narration": "That clean gradient superhighway stabilizes deep training across all twelve blocks and removes fragile warmup sensitivity.",
            "pause": 0.45,
        },
    ]

    def _make_plus(self, pos: list[float], color: str = C_YELLOW) -> VGroup:
        c = Circle(radius=0.22, color=color, fill_color=color, fill_opacity=1.0, stroke_width=0)
        t = MathTex(r"+", font_size=26, color=BLACK).move_to(c)
        return VGroup(c, t).move_to(pos)

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Two Residual Branches
        # -------------------------------------------------------------------
        with self.chapter(
            "Two Residual Branches",
            "x = x + attn(ln_1(x)), then x = x + mlp(ln_2(x)).",
            slug="ch1_branches",
        ):
            with self.microbeat("a2_1a_stream"):
                hdr = MathTex(r"\text{Block.forward: Two Pre-Norm Residual Branches}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.28, lo=0.22, hi=0.55))
                self.set_shape_badge(
                    r"x \in \mathbb{R}^{B \times T \times 768}",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.18, hi=0.32),
                )

                hx = -3.40
                trunk = Arrow(
                    [hx, -2.80, 0.0],
                    [hx, 2.55, 0.0],
                    buff=0.0,
                    color=C_BLUE,
                    stroke_width=4.0,
                    max_tip_length_to_length_ratio=0.06,
                )
                x_in = MathTex(r"x_{\text{in}}", font_size=26, color=C_BLUE).move_to([hx, -3.05, 0.0])
                x_out = MathTex(r"x_{\text{out}}", font_size=26, color=C_BLUE).move_to([hx, 2.82, 0.0])
                highway_lbl = MathTex(r"\text{Residual Stream}", font_size=21, color=C_BLUE)
                highway_lbl.rotate(math.pi / 2).move_to([hx - 0.55, -0.10, 0.0])

                plus1 = self._make_plus([hx, -0.35, 0.0])
                plus2 = self._make_plus([hx, 1.85, 0.0])

                self.play(
                    GrowArrow(trunk),
                    FadeIn(x_in),
                    FadeIn(x_out),
                    FadeIn(highway_lbl),
                    FadeIn(plus1),
                    FadeIn(plus2),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a2_1b_attn"):
                # Branch 1: y from -2.15 up to -0.35
                ln1 = make_gate_box(r"\text{ln\_1}", r"\text{LN}", color=C_TEAL, width=1.45, height=0.66).move_to([-1.15, -1.78, 0.0])
                attn = make_gate_box(r"\text{attn}", r"\text{MHA}", color=C_GOLD, width=1.45, height=0.66).move_to([-1.15, -0.82, 0.0])

                b1_in = Line([hx, -2.28, 0.0], [-1.15, -2.28, 0.0], color=C_TEAL, stroke_width=2.0)
                b1_up0 = Arrow([-1.15, -2.28, 0.0], ln1.get_bottom(), buff=0.04, color=C_TEAL, stroke_width=2.0, max_tip_length_to_length_ratio=0.30)
                b1_mid = Arrow(ln1.get_top(), attn.get_bottom(), buff=0.04, color=C_GOLD, stroke_width=2.0, max_tip_length_to_length_ratio=0.35)
                b1_up1 = Line(attn.get_top(), [-1.15, -0.35, 0.0], color=C_GOLD, stroke_width=2.0)
                b1_back = Arrow([-1.15, -0.35, 0.0], plus1.get_right(), buff=0.06, color=C_GOLD, stroke_width=2.2, max_tip_length_to_length_ratio=0.14)

                eq1 = MathTex(
                    r"x = x + \text{attn}(\text{ln\_1}(x))",
                    font_size=28,
                    color=C_GOLD,
                ).move_to([3.05, -1.25, 0.0])

                self.play(
                    Create(b1_in),
                    GrowArrow(b1_up0),
                    FadeIn(ln1, shift=UP * 0.10),
                    GrowArrow(b1_mid),
                    FadeIn(attn, shift=UP * 0.10),
                    Create(b1_up1),
                    GrowArrow(b1_back),
                    Write(eq1),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("a2_1c_mlp"):
                # Branch 2: y from +0.20 up to +1.85
                ln2 = make_gate_box(r"\text{ln\_2}", r"\text{LN}", color=C_TEAL, width=1.45, height=0.66).move_to([-1.15, 0.48, 0.0])
                mlp = make_gate_box(r"\text{mlp}", r"4\times\text{FFN}", color=C_PURPLE, width=1.45, height=0.66).move_to([-1.15, 1.40, 0.0])

                b2_in = Line([hx, 0.05, 0.0], [-1.15, 0.05, 0.0], color=C_TEAL, stroke_width=2.0)
                b2_up0 = Arrow([-1.15, 0.05, 0.0], ln2.get_bottom(), buff=0.04, color=C_TEAL, stroke_width=2.0, max_tip_length_to_length_ratio=0.35)
                b2_mid = Arrow(ln2.get_top(), mlp.get_bottom(), buff=0.04, color=C_PURPLE, stroke_width=2.0, max_tip_length_to_length_ratio=0.35)
                b2_up1 = Line(mlp.get_top(), [-1.15, 1.85, 0.0], color=C_PURPLE, stroke_width=2.0)
                b2_back = Arrow([-1.15, 1.85, 0.0], plus2.get_right(), buff=0.06, color=C_PURPLE, stroke_width=2.2, max_tip_length_to_length_ratio=0.14)

                eq2 = MathTex(
                    r"x = x + \text{mlp}(\text{ln\_2}(x))",
                    font_size=28,
                    color=C_PURPLE,
                ).move_to([3.05, 0.95, 0.0])

                self.play(
                    Create(b2_in),
                    GrowArrow(b2_up0),
                    FadeIn(ln2, shift=UP * 0.10),
                    GrowArrow(b2_mid),
                    FadeIn(mlp, shift=UP * 0.10),
                    Create(b2_up1),
                    GrowArrow(b2_back),
                    Write(eq2),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

            ch1_block = VGroup(
                trunk, x_in, x_out, highway_lbl, plus1, plus2,
                ln1, attn, b1_in, b1_up0, b1_mid, b1_up1, b1_back,
                ln2, mlp, b2_in, b2_up0, b2_mid, b2_up1, b2_back,
            )
            ch1_eqs = VGroup(eq1, eq2)

        # -------------------------------------------------------------------
        # CHAPTER 2: Communication vs Computation
        # -------------------------------------------------------------------
        with self.chapter(
            "Communication vs Computation",
            "Attention communicates across tokens (reduce); MLP computes per token (map).",
            slug="ch2_roles",
        ):
            with self.microbeat("a2_2a_comm"):
                hdr2 = MathTex(r"\text{Attention (Reduce) vs MLP (Map)}", font_size=34, color=C_GOLD)
                self.play(
                    FadeOut(ch1_block),
                    FadeOut(ch1_eqs),
                    run_time=self.cue_time(0.24, lo=0.18, hi=0.36),
                )
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                # Two side-by-side panels
                sep = DashedLine([0.0, -2.75, 0.0], [0.0, 2.55, 0.0], color=C_DIM, stroke_width=1.4)
                l_title = MathTex(r"\text{Attention: Communication}", font_size=26, color=C_GOLD).move_to([-3.20, 2.30, 0.0])
                r_title = MathTex(r"\text{MLP: Computation}", font_size=26, color=C_PURPLE).move_to([3.20, 2.30, 0.0])

                self.play(
                    Create(sep),
                    FadeIn(l_title, shift=DOWN * 0.08),
                    FadeIn(r_title, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.75, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("a2_2b_reduce"):
                # Left panel: 4 tokens bottom -> 4 tokens top with causal cross-links
                l_xs = [-4.85, -3.75, -2.65, -1.55]
                l_bot = VGroup()
                l_top = VGroup()
                for i, x0 in enumerate(l_xs):
                    b_r = Rectangle(width=0.72, height=0.44, fill_color=lerp_hex("#000000", C_BLUE, 0.22), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.5).move_to([x0, -1.35, 0.0])
                    b_t = MathTex(rf"t_{{{i}}}", font_size=21, color=C_WHITE).move_to(b_r)
                    l_bot.add(VGroup(b_r, b_t))

                    u_r = Rectangle(width=0.72, height=0.44, fill_color=lerp_hex("#000000", C_GOLD, 0.22), fill_opacity=1.0, stroke_color=C_GOLD, stroke_width=1.5).move_to([x0, 1.15, 0.0])
                    u_t = MathTex(rf"t'_{{{i}}}", font_size=21, color=C_WHITE).move_to(u_r)
                    l_top.add(VGroup(u_r, u_t))

                attn_edges = VGroup()
                for j in range(4):
                    for i in range(j + 1):
                        edge = Arrow(
                            l_bot[i][0].get_top(),
                            l_top[j][0].get_bottom(),
                            buff=0.06,
                            color=C_GOLD if i < j else C_YELLOW,
                            stroke_width=1.7 if i < j else 2.2,
                            stroke_opacity=0.78 if i < j else 1.0,
                            max_tip_length_to_length_ratio=0.10,
                        )
                        attn_edges.add(edge)

                l_cap = MathTex(r"\text{Weighted reduction across } T", font_size=22, color=C_SILVER).move_to([-3.20, -2.25, 0.0])

                self.play(
                    FadeIn(l_bot, shift=UP * 0.08),
                    FadeIn(l_top, shift=DOWN * 0.08),
                    LaggedStart(*[GrowArrow(e) for e in attn_edges], lag_ratio=0.06),
                    FadeIn(l_cap),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("a2_2c_map"):
                # Right panel: 4 tokens bottom -> 4 tokens top strictly parallel vertical arrows
                r_xs = [1.55, 2.65, 3.75, 4.85]
                r_bot = VGroup()
                r_top = VGroup()
                mlp_edges = VGroup()
                for i, x0 in enumerate(r_xs):
                    b_r = Rectangle(width=0.72, height=0.44, fill_color=lerp_hex("#000000", C_GOLD, 0.22), fill_opacity=1.0, stroke_color=C_GOLD, stroke_width=1.5).move_to([x0, -1.35, 0.0])
                    b_t = MathTex(rf"t'_{{{i}}}", font_size=21, color=C_WHITE).move_to(b_r)
                    r_bot.add(VGroup(b_r, b_t))

                    u_r = Rectangle(width=0.72, height=0.44, fill_color=lerp_hex("#000000", C_PURPLE, 0.24), fill_opacity=1.0, stroke_color=C_PURPLE, stroke_width=1.5).move_to([x0, 1.15, 0.0])
                    u_t = MathTex(rf"t''_{{{i}}}", font_size=21, color=C_WHITE).move_to(u_r)
                    r_top.add(VGroup(u_r, u_t))

                    edge = Arrow(
                        b_r.get_top(),
                        u_r.get_bottom(),
                        buff=0.06,
                        color=C_PURPLE,
                        stroke_width=2.6,
                        max_tip_length_to_length_ratio=0.10,
                    )
                    mlp_edges.add(edge)

                r_cap = MathTex(r"\text{Independent per-token map (zero cross-talk)}", font_size=21, color=C_SILVER).move_to([3.20, -2.25, 0.0])

                self.play(
                    FadeIn(r_bot, shift=UP * 0.08),
                    FadeIn(r_top, shift=DOWN * 0.08),
                    LaggedStart(*[GrowArrow(e) for e in mlp_edges], lag_ratio=0.10),
                    FadeIn(r_cap),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

            ch2_all = VGroup(sep, l_title, r_title, l_bot, l_top, attn_edges, l_cap, r_bot, r_top, mlp_edges, r_cap)

        # -------------------------------------------------------------------
        # CHAPTER 3: Pre-Norm vs Post-Norm
        # -------------------------------------------------------------------
        with self.chapter(
            "Pre-Norm vs Post-Norm",
            "Post-Norm puts LayerNorm on the main highway; GPT-2 Pre-Norm keeps it clean.",
            slug="ch3_prenorm",
        ):
            with self.microbeat("a2_3a_compare"):
                hdr3 = MathTex(r"\text{Original Post-Norm (2017) vs GPT-2 Pre-Norm (2019)}", font_size=31, color=C_TEAL)
                self.play(
                    FadeOut(ch2_all),
                    run_time=self.cue_time(0.22, lo=0.18, hi=0.35),
                )
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                mid_sep = DashedLine([0.0, -2.45, 0.0], [0.0, 2.55, 0.0], color=C_DIM, stroke_width=1.4)
                post_hdr = MathTex(r"\text{Post-Norm: } \text{LN}(x + f(x))", font_size=25, color=C_RED).move_to([-3.25, 2.58, 0.0])
                pre_hdr = MathTex(r"\text{Pre-Norm: } x + f(\text{LN}(x))", font_size=25, color=C_GREEN).move_to([3.25, 2.58, 0.0])

                self.play(
                    Create(mid_sep),
                    FadeIn(post_hdr, shift=DOWN * 0.08),
                    FadeIn(pre_hdr, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("a2_3b_post"):
                # Post-Norm diagram on left (trunk at x = -4.20)
                px = -4.20
                p_seg0 = Line([px, -2.15, 0.0], [px, -0.60, 0.0], color=C_RED, stroke_width=3.2)
                p_plus1 = self._make_plus([px, -0.60, 0.0], color=C_SILVER)
                p_ln1 = make_gate_box(r"\text{LN}", color=C_RED, width=0.98, height=0.46).move_to([px, 0.15, 0.0])
                p_seg1 = Line([px, 0.38, 0.0], [px, 1.05, 0.0], color=C_RED, stroke_width=3.2)
                p_plus2 = self._make_plus([px, 1.05, 0.0], color=C_SILVER)
                p_ln2 = make_gate_box(r"\text{LN}", color=C_RED, width=0.98, height=0.46).move_to([px, 1.78, 0.0])

                # Side branches on right of px
                p_f1 = make_gate_box(r"\text{attn}", color=C_GOLD, width=1.18, height=0.52).move_to([-2.25, -1.25, 0.0])
                p_b1 = VGroup(
                    Line([px, -1.85, 0.0], [-2.25, -1.85, 0.0], color=C_GREY, stroke_width=1.6),
                    Arrow([-2.25, -1.85, 0.0], p_f1.get_bottom(), buff=0.03, color=C_GREY, stroke_width=1.6, max_tip_length_to_length_ratio=0.35),
                    Line(p_f1.get_top(), [-2.25, -0.60, 0.0], color=C_GOLD, stroke_width=1.6),
                    Arrow([-2.25, -0.60, 0.0], p_plus1.get_right(), buff=0.05, color=C_GOLD, stroke_width=1.6, max_tip_length_to_length_ratio=0.14),
                )
                p_f2 = make_gate_box(r"\text{mlp}", color=C_PURPLE, width=1.18, height=0.52).move_to([-2.25, 0.65, 0.0])
                p_b2 = VGroup(
                    Arrow([px, 0.65, 0.0], p_f2.get_left(), buff=0.04, color=C_GREY, stroke_width=1.6, max_tip_length_to_length_ratio=0.14),
                    Line(p_f2.get_top(), [-2.25, 1.05, 0.0], color=C_PURPLE, stroke_width=1.6),
                    Arrow([-2.25, 1.05, 0.0], p_plus2.get_right(), buff=0.05, color=C_PURPLE, stroke_width=1.6, max_tip_length_to_length_ratio=0.14),
                )
                post_tag = MathTex(r"\text{LN blocks main highway}", font_size=21, color=C_RED).move_to([-3.25, -2.55, 0.0])

                post_grp = VGroup(p_seg0, p_plus1, p_ln1, p_seg1, p_plus2, p_ln2, p_f1, p_b1, p_f2, p_b2, post_tag)
                self.play(
                    FadeIn(post_grp, shift=UP * 0.10),
                    run_time=self.cue_time(0.82, lo=0.38, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("a2_3c_pre"):
                # Pre-Norm diagram on right (trunk at x = +2.15)
                gx = 2.15
                g_trunk = Arrow(
                    [gx, -2.15, 0.0],
                    [gx, 2.02, 0.0],
                    buff=0.0,
                    color=C_GREEN,
                    stroke_width=4.2,
                    max_tip_length_to_length_ratio=0.06,
                )
                g_plus1 = self._make_plus([gx, -0.35, 0.0], color=C_YELLOW)
                g_plus2 = self._make_plus([gx, 1.55, 0.0], color=C_YELLOW)

                g_ln1 = make_gate_box(r"\text{LN}", color=C_TEAL, width=0.92, height=0.42).move_to([4.15, -1.55, 0.0])
                g_f1 = make_gate_box(r"\text{attn}", color=C_GOLD, width=1.08, height=0.46).move_to([4.15, -0.82, 0.0])
                g_b1 = VGroup(
                    Line([gx, -1.95, 0.0], [4.15, -1.95, 0.0], color=C_TEAL, stroke_width=1.6),
                    Arrow([4.15, -1.95, 0.0], g_ln1.get_bottom(), buff=0.02, color=C_TEAL, stroke_width=1.6, max_tip_length_to_length_ratio=0.40),
                    Arrow(g_ln1.get_top(), g_f1.get_bottom(), buff=0.02, color=C_GOLD, stroke_width=1.6, max_tip_length_to_length_ratio=0.45),
                    Line(g_f1.get_top(), [4.15, -0.35, 0.0], color=C_GOLD, stroke_width=1.6),
                    Arrow([4.15, -0.35, 0.0], g_plus1.get_right(), buff=0.05, color=C_GOLD, stroke_width=1.6, max_tip_length_to_length_ratio=0.14),
                )

                g_ln2 = make_gate_box(r"\text{LN}", color=C_TEAL, width=0.92, height=0.42).move_to([4.15, 0.35, 0.0])
                g_f2 = make_gate_box(r"\text{mlp}", color=C_PURPLE, width=1.08, height=0.46).move_to([4.15, 1.08, 0.0])
                g_b2 = VGroup(
                    Line([gx, -0.05, 0.0], [4.15, -0.05, 0.0], color=C_TEAL, stroke_width=1.6),
                    Arrow([4.15, -0.05, 0.0], g_ln2.get_bottom(), buff=0.02, color=C_TEAL, stroke_width=1.6, max_tip_length_to_length_ratio=0.40),
                    Arrow(g_ln2.get_top(), g_f2.get_bottom(), buff=0.02, color=C_PURPLE, stroke_width=1.6, max_tip_length_to_length_ratio=0.45),
                    Line(g_f2.get_top(), [4.15, 1.55, 0.0], color=C_PURPLE, stroke_width=1.6),
                    Arrow([4.15, 1.55, 0.0], g_plus2.get_right(), buff=0.05, color=C_PURPLE, stroke_width=1.6, max_tip_length_to_length_ratio=0.14),
                )
                pre_tag = MathTex(r"\text{Clean unobstructed highway}", font_size=21, color=C_GREEN).move_to([3.25, -2.55, 0.0])

                pre_grp = VGroup(g_trunk, g_plus1, g_plus2, g_ln1, g_f1, g_b1, g_ln2, g_f2, g_b2, pre_tag)
                self.play(
                    FadeIn(pre_grp, shift=UP * 0.10),
                    run_time=self.cue_time(0.82, lo=0.38, hi=2.00),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: The Gradient Superhighway
        # -------------------------------------------------------------------
        with self.chapter(
            "The Gradient Superhighway",
            "Backprop gradients flow straight from loss to embeddings on the Pre-Norm trunk.",
            slug="ch4_grad",
        ):
            with self.microbeat("a2_4a_backprop"):
                hdr4 = MathTex(r"\text{Backprop: Unobstructed Gradient Superhighway}", font_size=33, color=C_YELLOW)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                grad_top_l = MathTex(r"\nabla\mathcal{L}", font_size=23, color=C_RED).move_to([px - 0.85, 1.85, 0.0])
                grad_top_r = MathTex(r"\nabla\mathcal{L}", font_size=23, color=C_YELLOW).move_to([gx - 0.85, 1.98, 0.0])

                pulse_l = Line([px, 2.00, 0.0], [px, -2.15, 0.0], color=C_RED, stroke_width=5.5)
                pulse_r = Line([gx, 2.00, 0.0], [gx, -2.15, 0.0], color=C_YELLOW, stroke_width=6.0)

                self.play(
                    FadeIn(grad_top_l),
                    FadeIn(grad_top_r),
                    ShowPassingFlash(pulse_r, time_width=0.45),
                    ShowPassingFlash(pulse_l, time_width=0.35),
                    run_time=self.cue_time(0.80, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a2_4b_highway"):
                # Highlight the Pre-Norm straight gradient arrow running top-to-bottom
                super_arrow = Arrow(
                    [gx - 0.42, 1.95, 0.0],
                    [gx - 0.42, -2.10, 0.0],
                    buff=0.0,
                    color=C_YELLOW,
                    stroke_width=4.0,
                    max_tip_length_to_length_ratio=0.07,
                )
                super_lbl = MathTex(r"\text{Direct }\nabla", font_size=21, color=C_YELLOW)
                super_lbl.rotate(math.pi / 2).move_to([gx - 0.78, -0.05, 0.0])

                # Dim Post-Norm side slightly to focus attention on the Pre-Norm highway
                self.play(
                    post_grp.animate.set_opacity(0.38),
                    post_hdr.animate.set_opacity(0.45),
                    GrowArrow(super_arrow),
                    FadeIn(super_lbl),
                    ShowPassingFlash(pulse_r.copy(), time_width=0.50),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("a2_4c_stable"):
                eq_box = Rectangle(
                    width=10.6,
                    height=1.02,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.8,
                ).move_to([0.0, -2.92, 0.0])
                grad_eq = MathTex(
                    r"\frac{\partial \mathcal{L}}{\partial x_0} = \frac{\partial \mathcal{L}}{\partial x_L}\left(I + \sum_{l=1}^{12} \frac{\partial \Delta_l}{\partial x}\right)",
                    font_size=25,
                    color=C_YELLOW,
                ).move_to(eq_box)

                self.play(
                    FadeOut(post_tag),
                    FadeOut(pre_tag),
                    FadeIn(eq_box),
                    Write(grad_eq),
                    ShowPassingFlash(pulse_r.copy(), time_width=0.55),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.20),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 9:a3 — MLP: grow 4 times, tanh GELU, shrink back
# ===========================================================================
class Step9A3(BeatMovingCameraScene):
    step_id = "9:a3"
    step_title = "MLP: grow 4 times, tanh GELU, shrink back"

    NARRATION = [
        # Chapter 1: The 4x Expansion Bottleneck
        {
            "id": "a3_1a_input",
            "narration": "Inside every block, the MLP takes each token vector of seven hundred sixty eight channels and transforms it independently.",
            "pause": 0.25,
        },
        {
            "id": "a3_1b_cfc",
            "narration": "Its first linear layer, c fc, expands that representation four times wider into three thousand seventy two hidden channels.",
            "pause": 0.25,
        },
        {
            "id": "a3_1c_proj",
            "narration": "After a smooth nonlinearity, c proj compresses those three thousand seventy two channels back down to seven hundred sixty eight.",
            "pause": 0.35,
        },
        # Chapter 2: ReLU vs Smooth GELU
        {
            "id": "a3_2a_axes",
            "narration": "Why does GPT two choose GELU instead of the classic ReLU activation function?",
            "pause": 0.25,
        },
        {
            "id": "a3_2b_relu",
            "narration": "ReLU clamps every negative value strictly to zero, creating a sharp corner at the origin and a flat tail with zero slope.",
            "pause": 0.25,
        },
        {
            "id": "a3_2c_gelu",
            "narration": "GELU bends smoothly through zero with a gentle negative dip, weighting each input by its Gaussian cumulative probability.",
            "pause": 0.35,
        },
        # Chapter 3: Tanh Approximation and Alive Gradients
        {
            "id": "a3_3a_dead",
            "narration": "With ReLU, any neuron stuck in the negative region receives zero gradient and stops adapting, a failure mode called a dead neuron.",
            "pause": 0.25,
        },
        {
            "id": "a3_3b_alive",
            "narration": "Because GELU keeps non zero curvature in its negative tail, gradients still flow back and gently revive negative activations.",
            "pause": 0.25,
        },
        {
            "id": "a3_3c_tanh",
            "narration": "GPT two specifically uses the tanh approximation of GELU, matching the fast TensorFlow formula from OpenAI's original release.",
            "pause": 0.35,
        },
        # Chapter 4: MLP Parameter Footprint
        {
            "id": "a3_4a_matrices",
            "narration": "That four times expansion makes the MLP the heaviest parameter engine inside every Transformer block.",
            "pause": 0.25,
        },
        {
            "id": "a3_4b_share",
            "narration": "Together, c fc and c proj hold four point seven two million weights per block, two thirds of each block's seven point zero nine million total.",
            "pause": 0.25,
        },
        {
            "id": "a3_4c_summary",
            "narration": "Grow four times, apply tanh GELU, and project back to seven hundred sixty eight: three lines of PyTorch driving two thirds of GPT two.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The 4x Expansion Bottleneck
        # -------------------------------------------------------------------
        with self.chapter(
            "The 4x Expansion Bottleneck",
            "c_fc expands (B, T, 768) -> (B, T, 3072), GELU activates, c_proj shrinks back to 768.",
            slug="ch1_expand",
        ):
            with self.microbeat("a3_1a_input"):
                hdr = MathTex(r"\text{MLP: } 768 \xrightarrow{c\_fc} 3072 \xrightarrow{\text{GELU}} 3072 \xrightarrow{c\_proj} 768", font_size=31, color=C_GOLD)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.28, lo=0.22, hi=0.55))
                self.set_shape_badge(
                    r"C=768,\; 4C=3072",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.18, hi=0.32),
                )

                in_bar = Rectangle(
                    width=0.72,
                    height=1.15,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.45),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.8,
                ).move_to([-5.15, 0.0, 0.0])
                in_lbl = MathTex(r"x", font_size=26, color=C_WHITE).move_to(in_bar)
                in_shp = MathTex(r"(B, T, 768)", font_size=20, color=C_BLUE).next_to(in_bar, DOWN, buff=0.22)
                in_grp = VGroup(in_bar, in_lbl, in_shp)

                self.play(
                    FadeIn(in_grp, shift=RIGHT * 0.14),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("a3_1b_cfc"):
                cfc_box = make_gate_box(r"\text{c\_fc}", r"768 \to 3072", color=C_GOLD, width=1.70, height=0.92).move_to([-2.95, 0.0, 0.0])
                a1 = Arrow(in_bar.get_right(), cfc_box.get_left(), buff=0.08, color=C_BLUE, stroke_width=2.2)

                # 4x taller hidden representation bar
                hid_bar = Rectangle(
                    width=0.78,
                    height=4.30,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.40),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.8,
                ).move_to([-0.85, 0.0, 0.0])
                # Subtle 4-segment dividers showing 4C
                div_lines = VGroup(
                    *[
                        Line(
                            [-0.85 - 0.39, -2.15 + k * (4.30 / 4.0), 0.0],
                            [-0.85 + 0.39, -2.15 + k * (4.30 / 4.0), 0.0],
                            color=C_GOLD,
                            stroke_width=1.0,
                            stroke_opacity=0.6,
                        )
                        for k in range(1, 4)
                    ]
                )
                hid_lbl = MathTex(r"4C", font_size=26, color=C_YELLOW).move_to(hid_bar)
                hid_shp = MathTex(r"(B, T, 3072)", font_size=20, color=C_GOLD).next_to(hid_bar, DOWN, buff=0.20)
                a2 = Arrow(cfc_box.get_right(), hid_bar.get_left(), buff=0.08, color=C_GOLD, stroke_width=2.2)

                self.play(
                    GrowArrow(a1),
                    FadeIn(cfc_box, shift=RIGHT * 0.12),
                    GrowArrow(a2),
                    GrowFromEdge(hid_bar, DOWN),
                    Create(div_lines),
                    FadeIn(hid_lbl),
                    FadeIn(hid_shp),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("a3_1c_proj"):
                gelu_box = make_gate_box(r"\text{gelu}", r"\tanh\text{ approx}", color=C_TEAL, width=1.68, height=0.92).move_to([1.20, 0.0, 0.0])
                cproj_box = make_gate_box(r"\text{c\_proj}", r"3072 \to 768", color=C_PURPLE, width=1.75, height=0.92).move_to([3.45, 0.0, 0.0])
                out_bar = Rectangle(
                    width=0.72,
                    height=1.15,
                    fill_color=lerp_hex("#000000", C_PURPLE, 0.45),
                    fill_opacity=1.0,
                    stroke_color=C_PURPLE,
                    stroke_width=1.8,
                ).move_to([5.40, 0.0, 0.0])
                out_lbl = MathTex(r"y", font_size=26, color=C_WHITE).move_to(out_bar)
                out_shp = MathTex(r"(B, T, 768)", font_size=20, color=C_PURPLE).next_to(out_bar, DOWN, buff=0.22)

                a3 = Arrow(hid_bar.get_right(), gelu_box.get_left(), buff=0.08, color=C_TEAL, stroke_width=2.2)
                a4 = Arrow(gelu_box.get_right(), cproj_box.get_left(), buff=0.08, color=C_PURPLE, stroke_width=2.2)
                a5 = Arrow(cproj_box.get_right(), out_bar.get_left(), buff=0.08, color=C_PURPLE, stroke_width=2.2)

                self.play(
                    GrowArrow(a3),
                    FadeIn(gelu_box, shift=RIGHT * 0.12),
                    GrowArrow(a4),
                    FadeIn(cproj_box, shift=RIGHT * 0.12),
                    GrowArrow(a5),
                    FadeIn(out_bar, shift=RIGHT * 0.12),
                    FadeIn(out_lbl),
                    FadeIn(out_shp),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

            ch1_all = VGroup(
                in_grp, cfc_box, a1, hid_bar, div_lines, hid_lbl, hid_shp, a2,
                gelu_box, cproj_box, out_bar, out_lbl, out_shp, a3, a4, a5,
            )

        # -------------------------------------------------------------------
        # CHAPTER 2: ReLU vs Smooth GELU
        # -------------------------------------------------------------------
        with self.chapter(
            "ReLU vs Smooth GELU",
            "ReLU has a sharp corner and flat zero tail; GELU curves smoothly through zero.",
            slug="ch2_gelu",
        ):
            with self.microbeat("a3_2a_axes"):
                hdr2 = MathTex(r"\text{Activation: } \text{ReLU}(x) \text{ vs } \text{GELU}(x)", font_size=34, color=C_TEAL)
                self.play(
                    FadeOut(ch1_all),
                    run_time=self.cue_time(0.22, lo=0.18, hi=0.35),
                )
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                axes = Axes(
                    x_range=[-3.2, 3.2, 1.0],
                    y_range=[-0.8, 3.0, 1.0],
                    x_length=6.4,
                    y_length=4.6,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                ).move_to([-2.45, -0.20, 0.0])
                x_ax_lbl = MathTex(r"x", font_size=24, color=C_SILVER).next_to(axes.x_axis.get_end(), RIGHT, buff=0.12)
                y_ax_lbl = MathTex(r"f(x)", font_size=24, color=C_SILVER).next_to(axes.y_axis.get_end(), UP, buff=0.10)

                self.play(
                    Create(axes),
                    FadeIn(x_ax_lbl),
                    FadeIn(y_ax_lbl),
                    run_time=self.cue_time(0.75, lo=0.32, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("a3_2b_relu"):
                relu_curve = axes.plot(lambda x: max(0.0, x), x_range=[-3.0, 2.9], color=C_RED, stroke_width=3.2)
                relu_lbl = MathTex(r"\text{ReLU}(x) = \max(0, x)", font_size=24, color=C_RED).move_to([3.35, 2.22, 0.0])
                kink_dot = Dot(axes.c2p(0.0, 0.0), color=C_RED, radius=0.08)
                flat_tag = MathTex(r"\text{Flat } 0 \text{ for } x < 0", font_size=21, color=C_RED).move_to(axes.c2p(-1.65, 0.42))

                self.play(
                    Create(relu_curve),
                    FadeIn(kink_dot, scale=1.3),
                    FadeIn(relu_lbl, shift=LEFT * 0.10),
                    FadeIn(flat_tag),
                    run_time=self.cue_time(0.80, lo=0.38, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("a3_2c_gelu"):
                gelu_curve = axes.plot(_gelu_tanh, x_range=[-3.0, 2.9], color=C_TEAL, stroke_width=3.6)
                gelu_lbl = MathTex(r"\text{GELU}(x) \approx x\,\Phi(x)", font_size=24, color=C_TEAL).move_to([3.35, 1.62, 0.0])
                dip_dot = Dot(axes.c2p(-0.75, _gelu_tanh(-0.75)), color=C_YELLOW, radius=0.085)
                dip_lbl = MathTex(r"\text{Smooth dip}", font_size=20, color=C_YELLOW).next_to(dip_dot, DOWN, buff=0.16)

                self.play(
                    Create(gelu_curve),
                    FadeIn(gelu_lbl, shift=LEFT * 0.10),
                    FadeIn(dip_dot, scale=1.3),
                    FadeIn(dip_lbl),
                    run_time=self.cue_time(0.82, lo=0.38, hi=2.00),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Tanh Approximation and Alive Gradients
        # -------------------------------------------------------------------
        with self.chapter(
            "Tanh Approximation and Alive Gradients",
            "GELU's non-zero negative slope prevents dead ReLU neurons; GPT-2 uses tanh approx.",
            slug="ch3_tanh",
        ):
            with self.microbeat("a3_3a_dead"):
                hdr3 = MathTex(r"\text{Derivatives: Dead ReLU vs Alive GELU}", font_size=33, color=C_YELLOW)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                # Right-side derivative mini-axes
                d_axes = Axes(
                    x_range=[-3.0, 3.0, 1.0],
                    y_range=[-0.3, 1.3, 0.5],
                    x_length=4.5,
                    y_length=2.15,
                    axis_config={"color": C_GREY, "stroke_width": 1.3, "include_tip": False},
                ).move_to([3.45, -0.35, 0.0])
                d_title = MathTex(r"\text{Derivative } f'(x)", font_size=22, color=C_SILVER).next_to(d_axes, UP, buff=0.12)

                d_relu_neg = d_axes.plot(lambda x: 0.0, x_range=[-2.8, -0.02], color=C_RED, stroke_width=3.0)
                d_relu_pos = d_axes.plot(lambda x: 1.0, x_range=[0.02, 2.8], color=C_RED, stroke_width=3.0)
                dead_tag = MathTex(r"\text{Dead: } f'(x)=0", font_size=19, color=C_RED).move_to(d_axes.c2p(-1.68, 0.42))

                self.play(
                    FadeOut(flat_tag),
                    Create(d_axes),
                    FadeIn(d_title),
                    Create(d_relu_neg),
                    Create(d_relu_pos),
                    FadeIn(dead_tag),
                    run_time=self.cue_time(0.80, lo=0.38, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("a3_3b_alive"):
                d_gelu = d_axes.plot(_gelu_tanh_deriv, x_range=[-2.8, 2.8], color=C_TEAL, stroke_width=3.4)
                probe_x = -0.85
                probe_dot = Dot(d_axes.c2p(probe_x, _gelu_tanh_deriv(probe_x)), color=C_YELLOW, radius=0.075)
                alive_tag = MathTex(r"f'(-0.85) \neq 0", font_size=20, color=C_YELLOW).next_to(probe_dot, DOWN, buff=0.18)

                self.play(
                    Create(d_gelu),
                    FadeIn(probe_dot, scale=1.3),
                    FadeIn(alive_tag),
                    run_time=self.cue_time(0.80, lo=0.38, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a3_3c_tanh"):
                formula_box = Rectangle(
                    width=11.4,
                    height=0.90,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.6,
                ).move_to([0.0, -2.86, 0.0])
                tanh_eq = MathTex(
                    r"\text{GELU}_{\tanh}(x) = \tfrac{1}{2}x\left(1 + \tanh\!\left(\sqrt{\tfrac{2}{\pi}}(x + 0.044715\,x^3)\right)\right)",
                    font_size=23,
                    color=C_WHITE,
                ).move_to(formula_box)

                code_tag = MathTex(r"\texttt{nn.GELU(approximate='tanh')}", font_size=21, color=C_GOLD)
                code_tag.move_to([3.45, -1.98, 0.0])

                self.play(
                    FadeIn(formula_box),
                    Write(tanh_eq),
                    FadeIn(code_tag, shift=UP * 0.08),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

            ch23_all = VGroup(
                axes, x_ax_lbl, y_ax_lbl, relu_curve, relu_lbl, kink_dot,
                gelu_curve, gelu_lbl, dip_dot, dip_lbl,
                d_axes, d_title, d_relu_neg, d_relu_pos, dead_tag,
                d_gelu, probe_dot, alive_tag, formula_box, tanh_eq, code_tag,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: MLP Parameter Footprint
        # -------------------------------------------------------------------
        with self.chapter(
            "MLP Parameter Footprint",
            "MLP holds 4.72M of each block's 7.09M parameters (66.6%).",
            slug="ch4_params",
        ):
            with self.microbeat("a3_4a_matrices"):
                hdr4 = MathTex(r"\text{MLP: Two-Thirds of Every Transformer Block}", font_size=33, color=C_PURPLE)
                self.play(
                    FadeOut(ch23_all),
                    run_time=self.cue_time(0.22, lo=0.18, hi=0.35),
                )
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                w_fc = Rectangle(
                    width=1.40,
                    height=2.25,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.25),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.8,
                ).move_to([-2.40, 1.20, 0.0])
                w_fc_t = MathTex(r"W_{\text{fc}}", font_size=26, color=C_GOLD).move_to(w_fc.get_center() + UP * 0.25)
                w_fc_s = MathTex(r"3072 \times 768", font_size=19, color=C_SILVER).move_to(w_fc.get_center() + DOWN * 0.22)
                w_fc_p = MathTex(r"2.36\text{M}", font_size=21, color=C_YELLOW).next_to(w_fc, RIGHT, buff=0.22)

                w_pr = Rectangle(
                    width=2.25,
                    height=1.40,
                    fill_color=lerp_hex("#000000", C_PURPLE, 0.25),
                    fill_opacity=1.0,
                    stroke_color=C_PURPLE,
                    stroke_width=1.8,
                ).move_to([2.15, 1.20, 0.0])
                w_pr_t = MathTex(r"W_{\text{proj}}", font_size=26, color=C_PURPLE).move_to(w_pr.get_center() + UP * 0.22)
                w_pr_s = MathTex(r"768 \times 3072", font_size=19, color=C_SILVER).move_to(w_pr.get_center() + DOWN * 0.22)
                w_pr_p = MathTex(r"2.36\text{M}", font_size=21, color=C_YELLOW).next_to(w_pr, RIGHT, buff=0.22)

                self.play(
                    FadeIn(VGroup(w_fc, w_fc_t, w_fc_s, w_fc_p), shift=RIGHT * 0.14),
                    FadeIn(VGroup(w_pr, w_pr_t, w_pr_s, w_pr_p), shift=LEFT * 0.14),
                    run_time=self.cue_time(0.80, lo=0.38, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a3_4b_share"):
                # Per-block bar comparison (7.09M total)
                scale_w = 4.60 / 4.72
                b_mlp = _bar_row(r"\text{MLP }(c\_fc + c\_proj)", r"4.72\text{M}\;(66.6\%)", 4.72 * scale_w, C_PURPLE, bar_h=0.40, label_x=-1.45, font_size=22)
                b_attn = _bar_row(r"\text{Attention }(c\_attn + c\_proj)", r"2.36\text{M}\;(33.3\%)", 2.36 * scale_w, C_BLUE, bar_h=0.40, label_x=-1.45, font_size=22)
                b_ln = _bar_row(r"\text{LayerNorms }(ln\_1 + ln\_2)", r"3.1\text{K}\;(0.04\%)", 0.10, C_TEAL, bar_h=0.40, label_x=-1.45, font_size=22)

                bars = VGroup(b_mlp, b_attn, b_ln)
                for idx_b, b_mob in enumerate(bars):
                    b_mob.shift(UP * (-0.55 - idx_b * 0.64))

                self.play(
                    LaggedStart(*[FadeIn(r.lbl, shift=RIGHT * 0.08) for r in bars], lag_ratio=0.10),
                    LaggedStart(*[GrowFromEdge(r.bar, LEFT) for r in bars], lag_ratio=0.12),
                    LaggedStart(*[FadeIn(r.val, shift=RIGHT * 0.08) for r in bars], lag_ratio=0.12),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("a3_4c_summary"):
                hi_mlp = SurroundingRectangle(b_mlp, color=C_YELLOW, buff=0.08, stroke_width=2.0)
                sum_eq = MathTex(
                    r"\text{Per Block: } 7.09\text{M total} \quad\Longrightarrow\quad 12 \times 4.72\text{M} = 56.7\text{M in MLPs alone}",
                    font_size=23,
                    color=C_GOLD,
                ).move_to([0.0, -2.75, 0.0])

                self.play(
                    Create(hi_mlp),
                    Write(sum_eq),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 9:a4 — Attention: split q, k, v into heads
# ===========================================================================
class Step9A4(BeatMovingCameraScene):
    step_id = "9:a4"
    step_title = "Attention: split q, k, v into heads"

    NARRATION = [
        # Chapter 1: One Fused QKV Projection
        {
            "id": "a4_1a_input",
            "narration": "Rather than running three separate linear layers for queries, keys, and values, GPT two fuses them into one wide projection.",
            "pause": 0.25,
        },
        {
            "id": "a4_1b_fused",
            "narration": "The linear layer c attn maps seven hundred sixty eight channels straight to three times seven hundred sixty eight in one matrix multiply.",
            "pause": 0.25,
        },
        {
            "id": "a4_1c_split",
            "narration": "Calling split with n embd along dimension two slices that wide tensor cleanly into separate q, k, and v tensors of shape B by T by C.",
            "pause": 0.35,
        },
        # Chapter 2: Slicing Channels Into Heads
        {
            "id": "a4_2a_heads",
            "narration": "Next we divide the seven hundred sixty eight channels across twelve independent attention heads.",
            "pause": 0.25,
        },
        {
            "id": "a4_2b_view",
            "narration": "Calling view reshapes the last axis from C into n h by h s, splitting seven hundred sixty eight channels into twelve heads of sixty four.",
            "pause": 0.25,
        },
        {
            "id": "a4_2c_nocopy",
            "narration": "View is a zero copy metadata reshape: no numbers move in memory, only how PyTorch indexes the tensor dimensions changes.",
            "pause": 0.35,
        },
        # Chapter 3: Promoting Heads to a Batch Axis
        {
            "id": "a4_3a_problem",
            "narration": "Right now, sequence length T sits at dimension one and head count n h sits at dimension two, which is not yet ready for batched matmul.",
            "pause": 0.25,
        },
        {
            "id": "a4_3b_swap",
            "narration": "Calling transpose one two swaps those middle axes, turning each tensor into shape B by n h by T by h s.",
            "pause": 0.25,
        },
        {
            "id": "a4_3c_allthree",
            "narration": "Applying the exact same view and transpose to q, k, and v aligns all three tensors into identical four dimensional decks of heads.",
            "pause": 0.35,
        },
        # Chapter 4: Why PyTorch Loves (B, nh, T, hs)
        {
            "id": "a4_4a_batch",
            "narration": "PyTorch treats every leading dimension before the last two axes as an independent parallel batch axis during matrix multiplication.",
            "pause": 0.25,
        },
        {
            "id": "a4_4b_matmul",
            "narration": "That means one expression, q at k transpose, launches B times twelve parallel T by T attention score matrices simultaneously on the GPU.",
            "pause": 0.25,
        },
        {
            "id": "a4_4c_summary",
            "narration": "One fused c attn, one split, one view, and one transpose turn multi head attention into pure batched linear algebra.",
            "pause": 0.45,
        },
    ]

    def _make_qkv_slab(
        self,
        label_tex: str,
        shape_tex: str,
        color: str,
        width: float = 1.65,
        height: float = 1.05,
    ) -> VGroup:
        box = Rectangle(
            width=width,
            height=height,
            fill_color=lerp_hex("#000000", color, 0.24),
            fill_opacity=1.0,
            stroke_color=color,
            stroke_width=1.8,
        )
        lbl = MathTex(label_tex, font_size=28, color=color).move_to(box.get_center() + UP * 0.16)
        shp = MathTex(shape_tex, font_size=18, color=C_SILVER).move_to(box.get_center() + DOWN * 0.24)
        g = VGroup(box, lbl, shp)
        g.box = box
        return g

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: One Fused QKV Projection
        # -------------------------------------------------------------------
        with self.chapter(
            "One Fused QKV Projection",
            "c_attn maps (B, T, C) -> (B, T, 3C), then .split(n_embd, dim=2) yields q, k, v.",
            slug="ch1_cattn",
        ):
            with self.microbeat("a4_1a_input"):
                hdr = MathTex(r"\text{Fused } c\_attn \text{ Projection and } Q, K, V \text{ Split}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.28, lo=0.22, hi=0.55))
                self.set_shape_badge(
                    r"C=768,\; n_h=12,\; h_s=64",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.18, hi=0.32),
                )

                x_slab = self._make_qkv_slab(r"x", r"(B, T, C)", C_BLUE, width=1.65, height=1.20)
                x_slab.move_to([-4.95, 0.45, 0.0])

                c_attn = make_gate_box(r"\text{c\_attn}", r"C \to 3C", color=C_GOLD, width=1.75, height=1.00)
                c_attn.move_to([-2.35, 0.45, 0.0])
                a_in = Arrow(x_slab.get_right(), c_attn.get_left(), buff=0.08, color=C_BLUE, stroke_width=2.2)

                self.play(
                    FadeIn(x_slab, shift=RIGHT * 0.14),
                    GrowArrow(a_in),
                    FadeIn(c_attn, shift=RIGHT * 0.14),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("a4_1b_fused"):
                # Wide fused qkv tensor composed of 3 touching colored panels
                q_part = Rectangle(width=1.65, height=1.20, fill_color=lerp_hex("#000000", C_BLUE, 0.28), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.7)
                k_part = Rectangle(width=1.65, height=1.20, fill_color=lerp_hex("#000000", C_TEAL, 0.28), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.7)
                v_part = Rectangle(width=1.65, height=1.20, fill_color=lerp_hex("#000000", C_GOLD, 0.28), fill_opacity=1.0, stroke_color=C_GOLD, stroke_width=1.7)
                fused_rects = VGroup(q_part, k_part, v_part).arrange(RIGHT, buff=0.0).move_to([2.45, 0.45, 0.0])

                ql = MathTex(r"Q", font_size=28, color=C_BLUE).move_to(q_part)
                kl = MathTex(r"K", font_size=28, color=C_TEAL).move_to(k_part)
                vl = MathTex(r"V", font_size=28, color=C_GOLD).move_to(v_part)
                qkv_grp = VGroup(VGroup(q_part, ql), VGroup(k_part, kl), VGroup(v_part, vl))

                qkv_brace = Brace(fused_rects, UP, color=C_SILVER, buff=0.10)
                qkv_shp = MathTex(r"\text{qkv}\;(B, T, 3C = 2304)", font_size=22, color=C_WHITE).next_to(qkv_brace, UP, buff=0.10)
                a_out = Arrow(c_attn.get_right(), fused_rects.get_left(), buff=0.08, color=C_GOLD, stroke_width=2.2)

                self.play(
                    GrowArrow(a_out),
                    FadeIn(qkv_grp, shift=RIGHT * 0.16),
                    FadeIn(qkv_brace),
                    FadeIn(qkv_shp),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("a4_1c_split"):
                split_code = MathTex(
                    r"\texttt{q, k, v = qkv.split(self.n\_embd, dim=2)}",
                    font_size=24,
                    color=C_YELLOW,
                ).move_to([0.0, -2.55, 0.0])

                # Physically separate Q, K, V downward into 3 distinct tensors
                q_dest = [-3.35, -1.35, 0.0]
                k_dest = [0.0, -1.35, 0.0]
                v_dest = [3.35, -1.35, 0.0]

                q_sep = self._make_qkv_slab(r"q", r"(B, T, C)", C_BLUE, width=1.85, height=0.95).move_to(q_dest)
                k_sep = self._make_qkv_slab(r"k", r"(B, T, C)", C_TEAL, width=1.85, height=0.95).move_to(k_dest)
                v_sep = self._make_qkv_slab(r"v", r"(B, T, C)", C_GOLD, width=1.85, height=0.95).move_to(v_dest)

                s_arr_q = Arrow(q_part.get_bottom(), q_sep.get_top(), buff=0.08, color=C_BLUE, stroke_width=1.8)
                s_arr_k = Arrow(k_part.get_bottom(), k_sep.get_top(), buff=0.08, color=C_TEAL, stroke_width=1.8)
                s_arr_v = Arrow(v_part.get_bottom(), v_sep.get_top(), buff=0.08, color=C_GOLD, stroke_width=1.8)

                self.play(
                    GrowArrow(s_arr_q),
                    GrowArrow(s_arr_k),
                    GrowArrow(s_arr_v),
                    FadeIn(q_sep, shift=DOWN * 0.14),
                    FadeIn(k_sep, shift=DOWN * 0.14),
                    FadeIn(v_sep, shift=DOWN * 0.14),
                    Write(split_code),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

            ch1_all = VGroup(
                x_slab, c_attn, a_in, qkv_grp, qkv_brace, qkv_shp, a_out,
                q_sep, k_sep, v_sep, s_arr_q, s_arr_k, s_arr_v, split_code,
            )

        # -------------------------------------------------------------------
        # CHAPTER 2: Slicing Channels Into Heads
        # -------------------------------------------------------------------
        with self.chapter(
            "Slicing Channels Into Heads",
            ".view(B, T, nh, hs) splits C=768 into 12 heads of 64 with zero memory copy.",
            slug="ch2_view",
        ):
            with self.microbeat("a4_2a_heads"):
                hdr2 = MathTex(r"\text{Step 1: }\texttt{.view(B, T, nh, hs)}", font_size=34, color=C_TEAL)
                self.play(
                    FadeOut(ch1_all),
                    run_time=self.cue_time(0.22, lo=0.18, hi=0.35),
                )
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                # Represent one (T=4, C=12-slot) matrix for q (4 visual heads of 3 slots each)
                n_rows = 4
                n_heads_vis = 4
                cols_per_h = 3
                cell_w, cell_h, gap = 0.62, 0.50, 0.04
                head_colors = [C_BLUE, C_TEAL, C_PURPLE, C_GOLD]

                mat_cells = VGroup()
                head_col_groups: list[VGroup] = [VGroup() for _ in range(n_heads_vis)]
                for r in range(n_rows):
                    for h in range(n_heads_vis):
                        for c_in in range(cols_per_h):
                            col_idx = h * cols_per_h + c_in
                            rect = Rectangle(
                                width=cell_w,
                                height=cell_h,
                                fill_color=lerp_hex(C_CELL_BG, C_BLUE, 0.20),
                                fill_opacity=1.0,
                                stroke_color=C_BLUE_D,
                                stroke_width=1.1,
                            )
                            rect.move_to([
                                (col_idx - (n_heads_vis * cols_per_h - 1) / 2.0) * (cell_w + gap),
                                ((n_rows - 1) / 2.0 - r) * (cell_h + gap),
                                0.0,
                            ])
                            mat_cells.add(rect)
                            head_col_groups[h].add(rect)
                mat_cells.move_to([0.0, 0.25, 0.0])

                t_brace = Brace(mat_cells, LEFT, color=C_SILVER, buff=0.12)
                t_lbl = MathTex(r"T", font_size=26, color=C_SILVER).next_to(t_brace, LEFT, buff=0.12)
                c_brace = Brace(mat_cells, UP, color=C_BLUE, buff=0.12)
                c_lbl = MathTex(r"C = 768", font_size=25, color=C_BLUE).next_to(c_brace, UP, buff=0.10)

                self.play(
                    FadeIn(mat_cells),
                    FadeIn(t_brace),
                    FadeIn(t_lbl),
                    FadeIn(c_brace),
                    FadeIn(c_lbl),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a4_2b_view"):
                # Color-code the 4 head slices and add vertical partition dividers
                color_anims = []
                head_labels = VGroup()
                head_boxes = VGroup()
                for h in range(n_heads_vis):
                    col = head_colors[h]
                    for rect in head_col_groups[h]:
                        color_anims.append(
                            rect.animate.set_fill(lerp_hex(C_CELL_BG, col, 0.34), opacity=1.0).set_stroke(col, width=1.4)
                        )
                    hb = SurroundingRectangle(head_col_groups[h], color=col, buff=0.04, stroke_width=2.2)
                    head_boxes.add(hb)
                    hl_tex = rf"h_{{{h}}}" if h < 3 else r"h_{11}"
                    hl = MathTex(hl_tex + r"\;(64)", font_size=20, color=col).next_to(hb, DOWN, buff=0.16)
                    head_labels.add(hl)

                new_c_lbl = MathTex(r"n_h \times h_s = 12 \times 64", font_size=25, color=C_YELLOW).next_to(c_brace, UP, buff=0.10)

                self.play(
                    *color_anims,
                    LaggedStart(*[Create(hb) for hb in head_boxes], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(hl, shift=UP * 0.06) for hl in head_labels], lag_ratio=0.10),
                    FadeOut(c_lbl),
                    FadeIn(new_c_lbl),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("a4_2c_nocopy"):
                view_eq = MathTex(
                    r"(B,\; T,\; 768) \;\xrightarrow{\;\texttt{.view}\;}\; (B,\; T,\; 12,\; 64)",
                    font_size=27,
                    color=C_WHITE,
                ).move_to([0.0, -2.05, 0.0])
                nocopy = MathTex(
                    r"\text{Zero-copy metadata reshape: underlying memory stays contiguous}",
                    font_size=21,
                    color=C_TEAL,
                ).move_to([0.0, -2.68, 0.0])

                self.play(
                    Write(view_eq),
                    FadeIn(nocopy, shift=UP * 0.08),
                    run_time=self.cue_time(0.80, lo=0.38, hi=1.90),
                    rate_func=smooth,
                )

            ch2_all = VGroup(mat_cells, t_brace, t_lbl, c_brace, new_c_lbl, head_boxes, head_labels, view_eq, nocopy)

        # -------------------------------------------------------------------
        # CHAPTER 3: Promoting Heads to a Batch Axis
        # -------------------------------------------------------------------
        with self.chapter(
            "Promoting Heads to a Batch Axis",
            ".transpose(1, 2) swaps T and nh into (B, nh, T, hs) for q, k, and v.",
            slug="ch3_transpose",
        ):
            with self.microbeat("a4_3a_problem"):
                hdr3 = MathTex(r"\text{Step 2: }\texttt{.transpose(1, 2)}", font_size=34, color=C_GOLD)
                self.play(
                    FadeOut(ch2_all),
                    run_time=self.cue_time(0.22, lo=0.18, hi=0.35),
                )
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                # Show shape tuple with explicit dim indices 0, 1, 2, 3
                d_b = MathTex(r"B", font_size=36, color=C_SILVER)
                d_t = MathTex(r"T", font_size=36, color=C_RED)
                d_nh = MathTex(r"n_h", font_size=36, color=C_YELLOW)
                d_hs = MathTex(r"h_s", font_size=36, color=C_SILVER)
                lp = MathTex(r"(", font_size=38, color=C_SILVER)
                c1 = MathTex(r",", font_size=36, color=C_SILVER)
                c2 = MathTex(r",", font_size=36, color=C_SILVER)
                c3 = MathTex(r",", font_size=36, color=C_SILVER)
                rp = MathTex(r")", font_size=38, color=C_SILVER)

                shape_row = VGroup(lp, d_b, c1, d_t, c2, d_nh, c3, d_hs, rp).arrange(RIGHT, buff=0.20)
                shape_row.move_to([0.0, 1.85, 0.0])

                idx_labels = VGroup(
                    MathTex(r"\text{dim }0", font_size=18, color=C_GREY).next_to(d_b, UP, buff=0.16),
                    MathTex(r"\text{dim }1", font_size=18, color=C_RED).next_to(d_t, UP, buff=0.16),
                    MathTex(r"\text{dim }2", font_size=18, color=C_YELLOW).next_to(d_nh, UP, buff=0.16),
                    MathTex(r"\text{dim }3", font_size=18, color=C_GREY).next_to(d_hs, UP, buff=0.16),
                )

                swap_arc1 = CurvedArrow(d_t.get_bottom() + DOWN * 0.06, d_nh.get_bottom() + DOWN * 0.06, angle=0.65, color=C_YELLOW, stroke_width=2.2)
                swap_arc2 = CurvedArrow(d_nh.get_bottom() + DOWN * 0.14, d_t.get_bottom() + DOWN * 0.14, angle=-0.65, color=C_GOLD, stroke_width=2.2)

                self.play(
                    FadeIn(shape_row),
                    FadeIn(idx_labels),
                    Create(swap_arc1),
                    Create(swap_arc2),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("a4_3b_swap"):
                # Swap d_t and d_nh positions cleanly
                t_pos = d_t.get_center().copy()
                nh_pos = d_nh.get_center().copy()

                # Show 4 stacked (T x hs) head cards emerging below
                deck = VGroup()
                deck_colors = [C_GOLD, C_PURPLE, C_TEAL, C_BLUE]
                deck_names = [r"h_{11}", r"\cdots", r"h_1", r"h_0"]
                for i, (col, nm) in enumerate(zip(deck_colors, deck_names)):
                    card = Rectangle(
                        width=2.15,
                        height=1.35,
                        fill_color=lerp_hex("#000000", col, 0.24),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.8,
                    )
                    lbl = MathTex(nm + r"\;(T \times h_s)", font_size=21, color=col).move_to(card)
                    g = VGroup(card, lbl).move_to([0.95 - i * 0.38, -0.35 - i * 0.24, 0.0])
                    deck.add(g)

                deck_cap = MathTex(r"n_h = 12 \text{ independent } (T \times h_s) \text{ matrices}", font_size=22, color=C_SILVER)
                deck_cap.move_to([0.0, -2.35, 0.0])

                self.play(
                    d_t.animate.move_to(nh_pos).set_color(C_TEAL),
                    d_nh.animate.move_to(t_pos).set_color(C_GREEN),
                    FadeOut(swap_arc1),
                    FadeOut(swap_arc2),
                    LaggedStart(*[FadeIn(c, shift=UP * 0.14) for c in deck], lag_ratio=0.12),
                    FadeIn(deck_cap),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("a4_3c_allthree"):
                # Shift single deck left to become Q deck, add K and V decks side by side
                def _mini_deck(title: str, col: str, cx: float) -> VGroup:
                    cards = VGroup()
                    for i in range(3):
                        r = Rectangle(
                            width=1.65,
                            height=1.02,
                            fill_color=lerp_hex("#000000", col, 0.22 + 0.06 * i),
                            fill_opacity=1.0,
                            stroke_color=col,
                            stroke_width=1.6,
                        ).move_to([cx + 0.22 - i * 0.18, -0.45 - i * 0.16, 0.0])
                        cards.add(r)
                    t = MathTex(title, font_size=26, color=col).move_to(cards[-1])
                    s = MathTex(r"(B, n_h, T, h_s)", font_size=19, color=C_SILVER).next_to(cards, DOWN, buff=0.20)
                    return VGroup(cards, t, s)

                q_deck = _mini_deck(r"q", C_BLUE, -3.75)
                k_deck = _mini_deck(r"k", C_TEAL, 0.0)
                v_deck = _mini_deck(r"v", C_GOLD, 3.75)

                self.play(
                    FadeOut(deck),
                    FadeOut(deck_cap),
                    FadeIn(q_deck, shift=RIGHT * 0.12),
                    FadeIn(k_deck, shift=UP * 0.12),
                    FadeIn(v_deck, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.80, lo=0.38, hi=1.90),
                    rate_func=smooth,
                )

            ch3_all = VGroup(shape_row, idx_labels, q_deck, k_deck, v_deck)

        # -------------------------------------------------------------------
        # CHAPTER 4: Why PyTorch Loves (B, nh, T, hs)
        # -------------------------------------------------------------------
        with self.chapter(
            "Why PyTorch Loves (B, nh, T, hs)",
            "Leading (B, nh) axes act as parallel batch dimensions for one batched q @ k^T.",
            slug="ch4_batched",
        ):
            with self.microbeat("a4_4a_batch"):
                hdr4 = MathTex(r"\text{Batched Matmul: } (B, n_h) \text{ Run in Parallel}", font_size=33, color=C_GREEN)
                self.play(
                    FadeOut(ch3_all),
                    run_time=self.cue_time(0.22, lo=0.18, hi=0.35),
                )
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                # Annotated (B, nh, T, hs) with colored underbraces
                part_batch = MathTex(r"B,\; n_h", font_size=40, color=C_GREEN)
                part_comma = MathTex(r",\;", font_size=40, color=C_SILVER)
                part_mat = MathTex(r"T,\; h_s", font_size=40, color=C_BLUE)
                p_l = MathTex(r"(", font_size=42, color=C_SILVER)
                p_r = MathTex(r")", font_size=42, color=C_SILVER)
                big_shp = VGroup(p_l, part_batch, part_comma, part_mat, p_r).arrange(RIGHT, buff=0.22).move_to([0.0, 1.95, 0.0])

                br_batch = Brace(part_batch, DOWN, color=C_GREEN, buff=0.10)
                lbl_batch = MathTex(r"\text{Parallel batch axes}", font_size=21, color=C_GREEN).next_to(br_batch, DOWN, buff=0.10).shift(LEFT * 0.60)

                br_mat = Brace(part_mat, DOWN, color=C_BLUE, buff=0.10)
                lbl_mat = MathTex(r"\text{2D matrix axes}", font_size=21, color=C_BLUE).next_to(br_mat, DOWN, buff=0.10).shift(RIGHT * 0.60)

                self.play(
                    FadeIn(big_shp),
                    FadeIn(br_batch),
                    FadeIn(lbl_batch),
                    FadeIn(br_mat),
                    FadeIn(lbl_mat),
                    run_time=self.cue_time(0.80, lo=0.38, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("a4_4b_matmul"):
                mm_eq = MathTex(
                    r"q\;(B, n_h, T, h_s) \;\times\; k^\top\;(B, n_h, h_s, T) \;=\; \text{att}\;(B, n_h, T, T)",
                    font_size=26,
                    color=C_YELLOW,
                ).move_to([0.0, 0.18, 0.0])

                # 4 parallel causal attention score grids lighting up simultaneously
                grids = VGroup()
                g_colors = [C_BLUE, C_TEAL, C_PURPLE, C_GOLD]
                g_names = [r"\text{Head }0", r"\text{Head }1", r"\text{Head }2", r"\text{Head }11"]
                for col, nm in zip(g_colors, g_names):
                    ag = AttentionGrid(n=3, cell_w=0.34, cell_h=0.28, gap=0.03, stroke_color=C_DIM)
                    for r in range(3):
                        for c in range(3):
                            if c <= r:
                                ag.rects[r][c].set_fill(lerp_hex(C_CELL_BG, col, 0.45 + 0.15 * (r - c == 0)), opacity=1.0)
                    gl = MathTex(nm, font_size=19, color=col).next_to(ag, DOWN, buff=0.12)
                    grids.add(VGroup(ag, gl))
                grids.arrange(RIGHT, buff=0.65).move_to([0.0, -1.20, 0.0])

                self.play(
                    Write(mm_eq),
                    LaggedStart(*[FadeIn(g, shift=UP * 0.10) for g in grids], lag_ratio=0.06),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("a4_4c_summary"):
                pipe_box = Rectangle(
                    width=11.6,
                    height=0.72,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.6,
                ).move_to([0.0, -2.75, 0.0])
                pipe_eq = MathTex(
                    r"(B,T,C) \xrightarrow{c\_attn} (B,T,3C) \xrightarrow{\text{split}} 3\times(B,T,C) \xrightarrow{\text{view}+\text{T}} (B,n_h,T,h_s)",
                    font_size=23,
                    color=C_WHITE,
                ).move_to(pipe_box)

                self.play(
                    FadeIn(pipe_box),
                    Write(pipe_eq),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
