"""Lesson 10 (v10) Part F: Evaluation, CLI Chat & Full Stack (3b1b Manim CE 0.22.1).

Four scenes matching Lesson 10 Part F in v10_nanochat_spec.md:
  - Step10F1 (10:f1): Categorical eval & ChatCORE centered mean
  - Step10F2 (10:f2): Multi-turn chat_cli token loop & truncation guard
  - Step10F3 (10:f3): TaskMixture & SFT warm-start optimizer LR reset
  - Step10F4 (10:f4): Capstone: end-to-end tiny NanoChat (pretrain -> SFT -> RL -> chat)
"""
from __future__ import annotations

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


def _token_cell(tex: str, color: str, width: float = 1.15, height: float = 0.56, font_size: int = 18) -> VGroup:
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
# 10:f1 — Categorical eval & ChatCORE centered mean
# ===========================================================================
class Step10F1(BeatScene):
    step_id = "12:c1"
    step_title = "Categorical eval & ChatCORE centered mean"

    NARRATION = [
        # Chapter 1: Single-Pass Categorical Eval
        {
            "id": "f1_1a_mcq",
            "narration": "To score multiple-choice benchmarks like ARC and MMLU quickly, chat eval runs a single forward pass with no token sampling.",
            "pause": 0.25,
        },
        {
            "id": "f1_1b_clamp",
            "narration": "It indexes the final logit vector down to only the four option letter IDs A, B, C, and D.",
            "pause": 0.25,
        },
        {
            "id": "f1_1c_pick",
            "narration": "Taking argmax over those four entries picks the model's answer instantaneously against a random-guess baseline of zero point two five.",
            "pause": 0.35,
        },
        # Chapter 2: Generative Benchmarks
        {
            "id": "f1_2a_gen",
            "narration": "Meanwhile, generative benchmarks like GSM8K and HumanEval actually sample full completions through the inference engine.",
            "pause": 0.25,
        },
        {
            "id": "f1_2b_base",
            "narration": "Because random guessing gets zero on open-ended math or code, their baseline equals zero point zero rather than one quarter.",
            "pause": 0.35,
        },
        # Chapter 3: Centered Mean ChatCORE
        {
            "id": "f1_3a_formula",
            "narration": "Mixing four-way multiple choice with open-ended generation requires centering each raw accuracy against its own random baseline.",
            "pause": 0.25,
        },
        {
            "id": "f1_3b_bars",
            "narration": "Subtracting baseline and dividing by one minus baseline maps random chance to exactly zero and perfection to one across every task.",
            "pause": 0.25,
        },
        {
            "id": "f1_3c_mean",
            "narration": "Averaging those centered scores produces ChatCORE, one crisp number comparing base, SFT, and RL checkpoints fairly.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Single-Pass Categorical Eval
        # -------------------------------------------------------------------
        with self.chapter(
            "Single-Pass Categorical Eval",
            "Clamp final logits to {A, B, C, D} token IDs for ARC and MMLU.",
            slug="ch1_categorical",
        ):
            with self.microbeat("f1_1a_mcq"):
                hdr = MathTex(r"\text{Categorical Eval \& } \mathrm{ChatCORE}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{scripts/chat\_eval.py}", color=C_GREY, run_time=0.20)

                vocab = VGroup(*[
                    Rectangle(width=0.22, height=0.35 + 0.55 * abs(np.sin(i * 1.3)), fill_color=C_DIM, fill_opacity=0.85, stroke_color=C_GREY, stroke_width=0.7)
                    for i in range(18)
                ]).arrange(RIGHT, buff=0.07, aligned_edge=DOWN).move_to([0.0, 1.35, 0.0])
                v_lbl = MathTex(r"\text{32,768 vocabulary logits (single forward pass)}", font_size=20, color=C_SILVER).next_to(vocab, UP, buff=0.18)
                self.play(FadeIn(vocab, v_lbl), run_time=self.cue_time(0.72, lo=0.40, hi=1.7), rate_func=smooth)

            with self.microbeat("f1_1b_clamp"):
                opts = [("A", 1.1, C_GREY), ("B", 2.9, C_GREEN), ("C", 0.7, C_GREY), ("D", 1.6, C_GREY)]
                bars = VGroup()
                for ch, val, col in opts:
                    r = Rectangle(width=1.05, height=val * 0.58, fill_color=col, fill_opacity=0.85, stroke_color=col, stroke_width=1.5)
                    tl = MathTex(ch, font_size=24, color=C_WHITE).next_to(r, DOWN, buff=0.14)
                    vl = MathTex(f"{val:.1f}", font_size=19, color=col).next_to(r, UP, buff=0.10)
                    bars.add(VGroup(r, tl, vl))
                bars.arrange(RIGHT, buff=0.55, aligned_edge=DOWN).move_to([0.0, -1.05, 0.0])
                arr = Arrow(vocab.get_bottom(), bars.get_top() + UP * 0.08, buff=0.10, color=C_BLUE, stroke_width=2.2)
                self.play(GrowArrow(arr), LaggedStart(*[FadeIn(b, shift=UP * 0.10) for b in bars], lag_ratio=0.10), run_time=self.cue_time(0.76, lo=0.45, hi=1.8), rate_func=smooth)

            with self.microbeat("f1_1c_pick"):
                hi = SurroundingRectangle(bars[1], color=C_YELLOW, buff=0.10, stroke_width=2.0)
                pick = _yellow_pill(r"\arg\max = \text{``B''}\;\; (\text{base} = 0.25)", font_size=19).move_to([0.0, -2.80, 0.0])
                self.play(Create(hi), FadeIn(pick, shift=UP * 0.08), run_time=self.cue_time(0.72, lo=0.40, hi=1.6), rate_func=smooth)

            ch1 = VGroup(vocab, v_lbl, arr, bars, hi, pick)

        # -------------------------------------------------------------------
        # CHAPTER 2: Generative Benchmarks
        # -------------------------------------------------------------------
        with self.chapter(
            "Generative Benchmarks",
            "GSM8K and HumanEval sample full completions with random baseline 0.0.",
            slug="ch2_generative",
        ):
            with self.microbeat("f1_2a_gen"):
                self.play(FadeOut(ch1), run_time=0.35, rate_func=smooth)
                hdr2 = MathTex(r"\text{Two Benchmark Families}", font_size=33, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                cat = _code_box(r"\text{Categorical: ARC-E, ARC-C, MMLU}", color=C_BLUE, font_size=23).move_to([-3.2, 0.70, 0.0])
                gen = _code_box(r"\text{Generative: GSM8K, HumanEval}", color=C_TEAL, font_size=23).move_to([3.2, 0.70, 0.0])
                self.play(FadeIn(cat, shift=RIGHT * 0.12), FadeIn(gen, shift=LEFT * 0.12), run_time=self.cue_time(0.72, lo=0.40, hi=1.7), rate_func=smooth)

            with self.microbeat("f1_2b_base"):
                cb = MathTex(r"\text{random baseline} = 0.25", font_size=24, color=C_GOLD).next_to(cat, DOWN, buff=0.36)
                gb = MathTex(r"\text{random baseline} = 0.00", font_size=24, color=C_GREEN).next_to(gen, DOWN, buff=0.36)
                self.play(FadeIn(cb, gb, shift=UP * 0.10), run_time=self.cue_time(0.72, lo=0.40, hi=1.7), rate_func=smooth)

            ch2 = VGroup(cat, gen, cb, gb)

        # -------------------------------------------------------------------
        # CHAPTER 3: Centered Mean ChatCORE
        # -------------------------------------------------------------------
        with self.chapter(
            "Centered Mean ChatCORE",
            "mean((acc - baseline) / (1 - baseline)) normalizes all tasks onto [0, 1].",
            slug="ch3_chatcore",
        ):
            with self.microbeat("f1_3a_formula"):
                self.play(FadeOut(ch2), run_time=0.35, rate_func=smooth)
                hdr3 = MathTex(r"\mathrm{ChatCORE} = \mathrm{mean}\!\left(\frac{\text{acc} - b}{1 - b}\right)", font_size=33, color=C_GREEN)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                self.set_shape_badge(r"[0.0, 1.0]", color=C_GREEN, run_time=0.20)

                tasks = [
                    ("ARC-E", 0.70, 0.25, C_BLUE),
                    ("ARC-C", 0.46, 0.25, C_BLUE),
                    ("MMLU", 0.55, 0.25, C_BLUE),
                    ("GSM8K", 0.50, 0.00, C_TEAL),
                    ("HumanEval", 0.36, 0.00, C_TEAL),
                ]
                rows = VGroup()
                centered = []
                for name, acc, base, col in tasks:
                    c = (acc - base) / (1.0 - base)
                    centered.append(c)
                    nm = MathTex(rf"\text{{{name}}}", font_size=21, color=C_SILVER)
                    bar_bg = Rectangle(width=4.6, height=0.34, fill_color=C_CELL_BG, fill_opacity=1.0, stroke_color=C_DIM, stroke_width=1.0)
                    bar_raw = Rectangle(width=4.6 * acc, height=0.34, fill_color=col, fill_opacity=0.72, stroke_width=0)
                    bar_raw.align_to(bar_bg, LEFT)
                    val_t = MathTex(f"{acc:.2f}", font_size=19, color=C_WHITE).next_to(bar_bg, RIGHT, buff=0.22)
                    rows.add(VGroup(nm, bar_bg, bar_raw, val_t))
                for i, r in enumerate(rows):
                    y = 1.65 - i * 0.76
                    r[0].move_to([-4.1, y, 0.0]).align_to([-4.8, y, 0.0], LEFT)
                    r[1].move_to([0.2, y, 0.0])
                    r[2].move_to([0.2 - 2.3 + r[2].width / 2.0, y, 0.0])
                    r[3].next_to(r[1], RIGHT, buff=0.24)
                self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.10) for r in rows], lag_ratio=0.09), run_time=self.cue_time(0.75, lo=0.45, hi=1.8), rate_func=smooth)

            with self.microbeat("f1_3b_bars"):
                anims = []
                for i, ((name, acc, base, col), c) in enumerate(zip(tasks, centered)):
                    new_w = max(0.08, 4.6 * c)
                    y = 1.65 - i * 0.76
                    nb = Rectangle(width=new_w, height=0.34, fill_color=C_GREEN, fill_opacity=0.84, stroke_width=0).move_to([0.2 - 2.3 + new_w / 2.0, y, 0.0])
                    nv = MathTex(f"{c:.2f}", font_size=19, color=C_GREEN).next_to(rows[i][1], RIGHT, buff=0.24)
                    anims.append(rows[i][2].animate.become(nb))
                    anims.append(rows[i][3].animate.become(nv))
                self.play(*anims, run_time=self.cue_time(0.78, lo=0.45, hi=1.9), rate_func=smooth)

            with self.microbeat("f1_3c_mean"):
                mean_c = sum(centered) / len(centered)
                pill = _yellow_pill(rf"\mathrm{{ChatCORE}} = \frac{{\sum c_i}}{{5}} = {mean_c:.3f}", font_size=22).move_to([0.0, -2.55, 0.0])
                self.play(FadeIn(pill, shift=UP * 0.10), run_time=self.cue_time(0.72, lo=0.40, hi=1.6), rate_func=smooth)

        self.finish(tail=0.5)


# ===========================================================================
# 10:f2 — Multi-turn chat_cli token loop & truncation guard
# ===========================================================================
class Step10F2(BeatScene):
    step_id = "12:c2"
    step_title = "Multi-turn chat_cli token loop & truncation guard"

    NARRATION = [
        # Chapter 1: Growing the Conversation Tape
        {
            "id": "f2_1a_bos",
            "narration": "NanoChat's terminal chat client keeps one flat list of token IDs, starting with a single beginning-of-sequence marker.",
            "pause": 0.25,
        },
        {
            "id": "f2_1b_user",
            "narration": "When you type a prompt, it appends user start, your encoded message, user end, and assistant start to prime the model.",
            "pause": 0.25,
        },
        # Chapter 2: Streaming Assistant Tokens
        {
            "id": "f2_2a_stream",
            "narration": "Next, it streams tokens straight from engine dot generate, printing each piece live until the model emits assistant end.",
            "pause": 0.25,
        },
        {
            "id": "f2_2b_turn2",
            "narration": "On turn two, the exact same loop appends the next user message right after assistant end, preserving full multi-turn memory.",
            "pause": 0.35,
        },
        # Chapter 3: The Truncation Guard
        {
            "id": "f2_3a_hit",
            "narration": "Suppose a long reply hits max tokens mid-sentence before the model gets to emit its closing assistant end marker.",
            "pause": 0.25,
        },
        {
            "id": "f2_3b_append",
            "narration": "Without a fix, turn two would open user start directly inside an unclosed assistant turn and violate strict role alternation.",
            "pause": 0.25,
        },
        {
            "id": "f2_3c_clean",
            "narration": "Chat cli explicitly checks the last token and appends assistant end whenever it is missing, keeping multi-turn state rock solid.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Growing the Conversation Tape
        # -------------------------------------------------------------------
        with self.chapter(
            "Growing the Conversation Tape",
            "chat_cli.py maintains one flat token list beginning with <|bos|>.",
            slug="ch1_cli_tape",
        ):
            with self.microbeat("f2_1a_bos"):
                hdr = MathTex(r"\texttt{scripts/chat\_cli.py}: \text{Multi-Turn Token Loop}", font_size=32, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\text{no }\texttt{chat\_web.py}", color=C_GREY, run_time=0.20)

                t0 = _token_cell(r"\langle\text{bos}\rangle", C_PURPLE, width=1.18, height=0.60, font_size=18)
                t0.move_to([-4.95, 1.35, 0.0])
                lbl0 = MathTex(r"\texttt{conversation\_tokens = [bos]}", font_size=21, color=C_SILVER).next_to(t0, UP, buff=0.24).align_to(t0, LEFT)
                self.play(FadeIn(t0, lbl0, shift=RIGHT * 0.10), run_time=self.cue_time(0.74, lo=0.40, hi=1.7), rate_func=smooth)

            with self.microbeat("f2_1b_user"):
                u_toks = VGroup(
                    _token_cell(r"\langle\text{u}\rangle", C_BLUE, width=0.88, height=0.60, font_size=18),
                    _token_cell(r"\text{``Hi!''}", C_BLUE, width=1.05, height=0.60, font_size=18),
                    _token_cell(r"\langle/\text{u}\rangle", C_BLUE, width=0.88, height=0.60, font_size=18),
                    _token_cell(r"\langle\text{a}\rangle", C_TEAL, width=0.88, height=0.60, font_size=18),
                ).arrange(RIGHT, buff=0.07).next_to(t0, RIGHT, buff=0.08)
                self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.08) for t in u_toks], lag_ratio=0.14), run_time=self.cue_time(0.76, lo=0.45, hi=1.9), rate_func=smooth)

        # -------------------------------------------------------------------
        # CHAPTER 2: Streaming Assistant Tokens
        # -------------------------------------------------------------------
        with self.chapter(
            "Streaming Assistant Tokens",
            "Append generated tokens until <|assistant_end|>, then repeat for Turn 2.",
            slug="ch2_cli_stream",
        ):
            with self.microbeat("f2_2a_stream"):
                a_toks = VGroup(
                    _token_cell(r"\text{``Hello''}", C_GREEN, width=1.18, height=0.60, font_size=18),
                    _token_cell(r"\text{``there''}", C_GREEN, width=1.18, height=0.60, font_size=18),
                    _token_cell(r"\langle/\text{a}\rangle", C_GREEN, width=0.92, height=0.60, font_size=18),
                ).arrange(RIGHT, buff=0.07).next_to(u_toks, RIGHT, buff=0.08)
                self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.08) for t in a_toks], lag_ratio=0.18), run_time=self.cue_time(0.76, lo=0.45, hi=1.8), rate_func=smooth)

            with self.microbeat("f2_2b_turn2"):
                turn2 = VGroup(
                    _token_cell(r"\langle\text{u}\rangle", C_BLUE, width=0.88, height=0.60, font_size=18),
                    _token_cell(r"\text{``2+2?''}", C_BLUE, width=1.10, height=0.60, font_size=18),
                    _token_cell(r"\langle/\text{u}\rangle", C_BLUE, width=0.88, height=0.60, font_size=18),
                    _token_cell(r"\langle\text{a}\rangle", C_TEAL, width=0.88, height=0.60, font_size=18),
                    _token_cell(r"\text{``4''}", C_GREEN, width=0.88, height=0.60, font_size=18),
                    _token_cell(r"\langle/\text{a}\rangle", C_GREEN, width=0.88, height=0.60, font_size=18),
                ).arrange(RIGHT, buff=0.07).move_to([-1.2, -0.05, 0.0])
                t2_lbl = MathTex(r"\text{Turn 2 continues seamlessly:}", font_size=20, color=C_SILVER).next_to(turn2, UP, buff=0.18).align_to(turn2, LEFT)
                self.play(FadeIn(t2_lbl), LaggedStart(*[FadeIn(t, shift=RIGHT * 0.08) for t in turn2], lag_ratio=0.10), run_time=self.cue_time(0.76, lo=0.45, hi=1.9), rate_func=smooth)

        # -------------------------------------------------------------------
        # CHAPTER 3: The Truncation Guard
        # -------------------------------------------------------------------
        with self.chapter(
            "The Truncation Guard",
            "Append <|assistant_end|> if max_tokens truncates a reply mid-turn.",
            slug="ch3_truncation_guard",
        ):
            with self.microbeat("f2_3a_hit"):
                hdr3 = MathTex(r"\text{Truncation Guard at } \texttt{max\_tokens}", font_size=33, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))
                trunc = VGroup(
                    _token_cell(r"\langle\text{a}\rangle", C_TEAL, width=0.92, height=0.58, font_size=18),
                    _token_cell(r"\text{``Step 1''}", C_GREEN, width=1.22, height=0.58, font_size=18),
                    _token_cell(r"\text{``...''}", C_GOLD, width=0.95, height=0.58, font_size=18),
                ).arrange(RIGHT, buff=0.07).move_to([-1.65, -1.85, 0.0])
                self.play(LaggedStart(*[FadeIn(t, shift=UP * 0.08) for t in trunc], lag_ratio=0.15), run_time=self.cue_time(0.72, lo=0.40, hi=1.6), rate_func=smooth)

            with self.microbeat("f2_3b_append"):
                bad_u = _token_cell(r"\langle\text{u}\rangle \text{ (broken!)}", C_RED, width=2.05, height=0.58, font_size=17).next_to(trunc, RIGHT, buff=0.10)
                x_mark = MathTex(r"\times", font_size=34, color=C_RED).next_to(bad_u, RIGHT, buff=0.16)
                self.play(FadeIn(bad_u, x_mark), run_time=self.cue_time(0.72, lo=0.40, hi=1.6), rate_func=smooth)

            with self.microbeat("f2_3c_clean"):
                fix_tok = _token_cell(r"\langle/\text{a}\rangle", C_YELLOW, width=1.05, height=0.58, font_size=18)
                fix_tok.next_to(trunc, RIGHT, buff=0.10)
                fix_tok.lbl.set_color(BLACK)
                fix_tok.rect.set_fill(C_YELLOW, opacity=1.0)
                ok_u = _token_cell(r"\langle\text{u}\rangle", C_BLUE, width=0.95, height=0.58, font_size=18).next_to(fix_tok, RIGHT, buff=0.10)
                ok_pill = _yellow_pill(r"\text{forced close keeps alternation valid}", font_size=18).next_to(VGroup(trunc, fix_tok, ok_u), DOWN, buff=0.22)
                self.play(
                    FadeOut(bad_u, x_mark),
                    FadeIn(fix_tok, scale=0.88),
                    FadeIn(ok_u, shift=RIGHT * 0.08),
                    FadeIn(ok_pill, shift=UP * 0.08),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 10:f3 — TaskMixture & SFT warm-start optimizer LR reset
# ===========================================================================
class Step10F3(BeatScene):
    step_id = "10:c4"
    step_title = "TaskMixture & SFT warm-start optimizer LR reset"

    NARRATION = [
        # Chapter 1: Deterministic TaskMixture
        {
            "id": "f3_1a_tasks",
            "narration": "SFT blends three very different datasets: four hundred sixty thousand SmolTalk chats, three epochs of MMLU, and four epochs of GSM8K.",
            "pause": 0.25,
        },
        {
            "id": "f3_1b_mix",
            "narration": "TaskMixture builds one deterministic shuffled index table so every mini-batch mixes dialogue, knowledge, and tool-using math evenly.",
            "pause": 0.35,
        },
        # Chapter 2: The Warm-Start LR Trap
        {
            "id": "f3_2a_load",
            "narration": "When SFT resumes from the pretrained checkpoint, loading optimizer state preserves warm momentum buffers from billions of tokens.",
            "pause": 0.25,
        },
        {
            "id": "f3_2b_zero",
            "narration": "The subtle trap is that pretraining's warmdown ended at learning rate zero, so load state dict silently freezes every parameter.",
            "pause": 0.35,
        },
        # Chapter 3: Save/Restore LR & Momentum Ramp
        {
            "id": "f3_3a_reset",
            "narration": "So chat sft saves base LRs before loading state, restores them afterward, and scales by an initial fraction of zero point eight.",
            "pause": 0.25,
        },
        {
            "id": "f3_3b_sched",
            "narration": "It then runs a fresh cosine-free progress schedule with no warmup and linear warmdown across the second half of training.",
            "pause": 0.25,
        },
        {
            "id": "f3_3c_muon",
            "narration": "Meanwhile, Muon momentum ramps smoothly from zero point eight five up to zero point nine five over the first three hundred steps.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Deterministic TaskMixture
        # -------------------------------------------------------------------
        with self.chapter(
            "Deterministic TaskMixture",
            "Interleave SmolTalk (460K), MMLU (100K x 3), and GSM8K (8K x 4).",
            slug="ch1_task_mixture",
        ):
            with self.microbeat("f3_1a_tasks"):
                hdr = MathTex(r"\texttt{TaskMixture} \text{ \& SFT Warm-Start LR Reset}", font_size=32, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{tasks/common.py}", color=C_GREY, run_time=0.20)

                s_bar = Rectangle(width=5.2, height=0.62, fill_color=lerp_hex("#000000", C_BLUE, 0.34), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.5)
                s_lbl = MathTex(r"\text{SmolTalk } 460\text{K}", font_size=20, color=C_WHITE).move_to(s_bar)
                m_bar = Rectangle(width=3.6, height=0.62, fill_color=lerp_hex("#000000", C_TEAL, 0.34), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.5)
                m_lbl = MathTex(r"\text{MMLU } 100\text{K} \times 3", font_size=20, color=C_WHITE).move_to(m_bar)
                g_bar = Rectangle(width=2.1, height=0.62, fill_color=lerp_hex("#000000", C_GOLD, 0.34), fill_opacity=1.0, stroke_color=C_GOLD, stroke_width=1.5)
                g_lbl = MathTex(r"\text{GSM8K } 8\text{K} \times 4", font_size=18, color=C_WHITE).move_to(g_bar)

                src = VGroup(VGroup(s_bar, s_lbl), VGroup(m_bar, m_lbl), VGroup(g_bar, g_lbl)).arrange(RIGHT, buff=0.18).move_to([0.0, 1.45, 0.0])
                self.play(LaggedStart(*[FadeIn(s, shift=DOWN * 0.10) for s in src], lag_ratio=0.14), run_time=self.cue_time(0.75, lo=0.45, hi=1.8), rate_func=smooth)

            with self.microbeat("f3_1b_mix"):
                mix_cols = [C_BLUE, C_TEAL, C_BLUE, C_GOLD, C_BLUE, C_TEAL, C_BLUE, C_GOLD, C_TEAL, C_BLUE, C_BLUE, C_GOLD]
                mix_row = VGroup(*[
                    Rectangle(width=0.76, height=0.56, fill_color=lerp_hex("#000000", c, 0.38), fill_opacity=1.0, stroke_color=c, stroke_width=1.4)
                    for c in mix_cols
                ]).arrange(RIGHT, buff=0.08).move_to([0.0, -0.50, 0.0])
                mix_lbl = MathTex(r"\text{shuffled deterministic index\_map (seed 42)}", font_size=20, color=C_SILVER).next_to(mix_row, DOWN, buff=0.22)
                arr = Arrow(src.get_bottom(), mix_row.get_top(), buff=0.12, color=C_SILVER, stroke_width=2.2)
                self.play(
                    GrowArrow(arr),
                    LaggedStart(*[FadeIn(c, scale=0.85) for c in mix_row], lag_ratio=0.05),
                    FadeIn(mix_lbl),
                    run_time=self.cue_time(0.78, lo=0.45, hi=1.9),
                    rate_func=smooth,
                )

            ch1 = VGroup(src, arr, mix_row, mix_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: The Warm-Start LR Trap
        # -------------------------------------------------------------------
        with self.chapter(
            "The Warm-Start LR Trap",
            "load_state_dict keeps warm momentum but overwrites LR with ~0.",
            slug="ch2_lr_trap",
        ):
            with self.microbeat("f3_2a_load"):
                self.play(FadeOut(ch1), run_time=0.35, rate_func=smooth)
                hdr2 = MathTex(r"\text{The Warm-Start Trap: } \texttt{load\_state\_dict}", font_size=32, color=C_RED)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                mom_box = _code_box(r"\text{Momentum buffers } m, v:\;\; \checkmark \text{ warm from pretrain}", color=C_GREEN, font_size=23).move_to([0.0, 1.25, 0.0])
                self.play(FadeIn(mom_box, shift=DOWN * 0.10), run_time=self.cue_time(0.72, lo=0.40, hi=1.7), rate_func=smooth)

            with self.microbeat("f3_2b_zero"):
                lr_box = _code_box(r"\text{Saved } \texttt{param\_group['lr']} = 0.0000\;\; \Rightarrow\;\; \text{weights frozen!}", color=C_RED, font_size=23).move_to([0.0, -0.25, 0.0])
                hi = SurroundingRectangle(lr_box, color=C_RED, buff=0.10, stroke_width=2.0)
                self.play(FadeIn(lr_box, shift=UP * 0.10), Create(hi), run_time=self.cue_time(0.75, lo=0.45, hi=1.8), rate_func=smooth)

            ch2 = VGroup(mom_box, lr_box, hi)

        # -------------------------------------------------------------------
        # CHAPTER 3: Save/Restore LR & Momentum Ramp
        # -------------------------------------------------------------------
        with self.chapter(
            "Save/Restore LR & Momentum Ramp",
            "Restore base_lrs * 0.8, warmdown last 50%, ramp Muon momentum 0.85 -> 0.95.",
            slug="ch3_lr_reset",
        ):
            with self.microbeat("f3_3a_reset"):
                self.play(FadeOut(ch2), run_time=0.35, rate_func=smooth)
                hdr3 = MathTex(r"\text{Fix: Restore } \texttt{base\_lrs} \times 0.8", font_size=33, color=C_TEAL)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                steps = VGroup(
                    _code_box(r"1.\;\; \texttt{saved = [g['lr'] for g in opt.param\_groups]}", color=C_BLUE, font_size=21),
                    _code_box(r"2.\;\; \texttt{opt.load\_state\_dict(ckpt\_opt)}", color=C_SILVER, font_size=21),
                    _code_box(r"3.\;\; \texttt{g['lr'] = lr * 0.8}\;\; \text{(restore + scale)}", color=C_GREEN, font_size=21),
                ).arrange(DOWN, buff=0.26).move_to([0.0, 1.15, 0.0])
                self.play(LaggedStart(*[FadeIn(s, shift=RIGHT * 0.10) for s in steps], lag_ratio=0.18), run_time=self.cue_time(0.76, lo=0.45, hi=1.9), rate_func=smooth)

            with self.microbeat("f3_3b_sched"):
                sched = _code_box(r"\text{LR schedule: } \text{warmup}=0,\;\; \text{flat } 50\%,\;\; \text{linear warmdown } 50\% \rightarrow 0", color=C_GOLD, font_size=21).move_to([0.0, -1.05, 0.0])
                self.play(FadeIn(sched, shift=UP * 0.10), run_time=self.cue_time(0.72, lo=0.40, hi=1.6), rate_func=smooth)

            with self.microbeat("f3_3c_muon"):
                muon_p = _yellow_pill(r"\text{Muon momentum: } 0.85 \rightarrow 0.95 \text{ over first 300 steps}", font_size=20).move_to([0.0, -2.18, 0.0])
                self.play(FadeIn(muon_p, shift=UP * 0.10), run_time=self.cue_time(0.72, lo=0.40, hi=1.6), rate_func=smooth)

        self.finish(tail=0.5)


# ===========================================================================
# 10:f4 — Capstone: end-to-end tiny NanoChat
# ===========================================================================
class Step10F4(BeatScene):
    step_id = "12:c4"
    step_title = "Capstone: end-to-end tiny NanoChat (pretrain -> SFT -> RL -> chat)"

    NARRATION = [
        # Chapter 1: The Three-Stage Textbook Analogy
        {
            "id": "f4_1a_pretrain",
            "narration": "We can now see the entire modern LLM stack in one frame: pretraining reads the textbook to build a stochastic internet simulator.",
            "pause": 0.25,
        },
        {
            "id": "f4_1b_sft",
            "narration": "Supervised fine-tuning studies worked examples to turn that base simulator into a helpful, well-formatted assistant.",
            "pause": 0.25,
        },
        {
            "id": "f4_1c_rl",
            "narration": "Reinforcement learning solves practice problems with a grading key, pushing reasoning beyond the ceiling of human imitation.",
            "pause": 0.35,
        },
        # Chapter 2: Side-by-Side Stage Progression
        {
            "id": "f4_2a_pre",
            "narration": "On our tiny CPU NanoChat, pretraining drives next-token loss sharply down while producing raw unformatted continuations.",
            "pause": 0.25,
        },
        {
            "id": "f4_2b_sftm",
            "narration": "Assistant-only SFT lifts chat-format compliance straight to one hundred percent without corrupting prompt representations.",
            "pause": 0.25,
        },
        {
            "id": "f4_2c_rlm",
            "narration": "Just fifteen steps of verifiable RL jump exact-match arithmetic reward dramatically using only zero-one outcomes.",
            "pause": 0.35,
        },
        # Chapter 3: Full Live Inference Stack
        {
            "id": "f4_3a_kv",
            "narration": "At chat time, a user turn enters the KV cache, which prefills once and decodes smoothly token by token.",
            "pause": 0.25,
        },
        {
            "id": "f4_3b_tool",
            "narration": "Whenever arithmetic appears, RowState calls the safe calculator and injects the verified answer with mask zero.",
            "pause": 0.25,
        },
        {
            "id": "f4_3c_finale",
            "narration": "From scalar backprop in micrograd to a working, tool-using ChatGPT clone, you have now built the entire stack from scratch.",
            "pause": 0.50,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The Three-Stage Textbook Analogy
        # -------------------------------------------------------------------
        with self.chapter(
            "The Three-Stage Textbook Analogy",
            "Pretrain (exposition) -> SFT (worked examples) -> RL (practice problems).",
            slug="ch1_three_stages",
        ):
            with self.microbeat("f4_1a_pretrain"):
                hdr = MathTex(r"\text{Capstone: Full NanoChat Stack End-to-End}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\text{Zero to Hero } \bullet \text{ Lesson 10}", color=C_GOLD, run_time=0.20)

                s1 = make_gate_box(r"\text{1. Pretrain}", r"\text{textbook exposition}", color=C_BLUE, width=3.3, height=1.28).move_to([-4.05, 0.35, 0.0])
                s1_sub = MathTex(r"\text{internet simulator}", font_size=20, color=C_SILVER).next_to(s1, DOWN, buff=0.18)
                self.play(FadeIn(s1, s1_sub, shift=UP * 0.12), run_time=self.cue_time(0.75, lo=0.45, hi=1.8), rate_func=smooth)

            with self.microbeat("f4_1b_sft"):
                s2 = make_gate_box(r"\text{2. SFT}", r"\text{worked examples}", color=C_TEAL, width=3.3, height=1.28).move_to([0.0, 0.35, 0.0])
                s2_sub = MathTex(r"\text{assistant imitation}", font_size=20, color=C_SILVER).next_to(s2, DOWN, buff=0.18)
                a12 = Arrow(s1.get_right(), s2.get_left(), buff=0.08, color=C_SILVER, stroke_width=2.4)
                self.play(GrowArrow(a12), FadeIn(s2, s2_sub, shift=UP * 0.12), run_time=self.cue_time(0.75, lo=0.45, hi=1.8), rate_func=smooth)

            with self.microbeat("f4_1c_rl"):
                s3 = make_gate_box(r"\text{3. RL}", r"\text{practice + grading key}", color=C_GREEN, width=3.3, height=1.28).move_to([4.05, 0.35, 0.0])
                s3_sub = MathTex(r"\text{reasoning \& tools}", font_size=20, color=C_SILVER).next_to(s3, DOWN, buff=0.18)
                a23 = Arrow(s2.get_right(), s3.get_left(), buff=0.08, color=C_SILVER, stroke_width=2.4)
                self.play(GrowArrow(a23), FadeIn(s3, s3_sub, shift=UP * 0.12), run_time=self.cue_time(0.76, lo=0.45, hi=1.8), rate_func=smooth)

            ch1 = VGroup(s1, s1_sub, s2, s2_sub, s3, s3_sub, a12, a23)

        # -------------------------------------------------------------------
        # CHAPTER 2: Side-by-Side Stage Progression
        # -------------------------------------------------------------------
        with self.chapter(
            "Side-by-Side Stage Progression",
            "Loss drops in Pretrain, format hits 100% in SFT, reward jumps in RL.",
            slug="ch2_stage_metrics",
        ):
            with self.microbeat("f4_2a_pre"):
                self.play(FadeOut(ch1), run_time=0.35, rate_func=smooth)
                hdr2 = MathTex(r"\text{Tiny CPU NanoChat Stage Metrics}", font_size=33, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                m1 = VGroup(
                    MathTex(r"\text{Pretrain loss}", font_size=22, color=C_BLUE),
                    Rectangle(width=4.0, height=0.42, fill_color=C_BLUE, fill_opacity=0.80, stroke_width=0),
                    MathTex(r"4.18 \rightarrow 1.04", font_size=22, color=C_BLUE),
                ).arrange(RIGHT, buff=0.32).move_to([0.0, 1.35, 0.0])
                self.play(FadeIn(m1, shift=RIGHT * 0.12), run_time=self.cue_time(0.72, lo=0.40, hi=1.7), rate_func=smooth)

            with self.microbeat("f4_2b_sftm"):
                m2 = VGroup(
                    MathTex(r"\text{SFT format ok}", font_size=22, color=C_TEAL),
                    Rectangle(width=5.0, height=0.42, fill_color=C_TEAL, fill_opacity=0.82, stroke_width=0),
                    MathTex(r"0\% \rightarrow 100\%", font_size=22, color=C_TEAL),
                ).arrange(RIGHT, buff=0.32).move_to([0.0, 0.10, 0.0])
                self.play(FadeIn(m2, shift=RIGHT * 0.12), run_time=self.cue_time(0.72, lo=0.40, hi=1.7), rate_func=smooth)

            with self.microbeat("f4_2c_rlm"):
                m3 = VGroup(
                    MathTex(r"\text{RL exact match}", font_size=22, color=C_GREEN),
                    Rectangle(width=4.5, height=0.42, fill_color=C_GREEN, fill_opacity=0.85, stroke_width=0),
                    MathTex(r"19\% \rightarrow 88\%", font_size=22, color=C_GREEN),
                ).arrange(RIGHT, buff=0.32).move_to([0.0, -1.15, 0.0])
                self.play(FadeIn(m3, shift=RIGHT * 0.12), run_time=self.cue_time(0.74, lo=0.40, hi=1.8), rate_func=smooth)

            ch2 = VGroup(m1, m2, m3)

        # -------------------------------------------------------------------
        # CHAPTER 3: Full Live Inference Stack
        # -------------------------------------------------------------------
        with self.chapter(
            "Full Live Inference Stack",
            "KVCache + RowState calculator tool + <|assistant_end|> completes the stack.",
            slug="ch3_finale",
        ):
            with self.microbeat("f4_3a_kv"):
                self.play(FadeOut(ch2), run_time=0.35, rate_func=smooth)
                hdr3 = MathTex(r"\text{Zero to Hero: Micrograd} \longrightarrow \text{NanoChat}", font_size=33, color=C_YELLOW)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.42))

                trace = VGroup(
                    _token_cell(r"\langle\text{u}\rangle\text{12*15?}", C_BLUE, width=1.95, height=0.62, font_size=18),
                    _token_cell(r"\langle\text{a}\rangle", C_TEAL, width=0.88, height=0.62, font_size=18),
                    _token_cell(r"\langle\text{py}\rangle\text{12*15}", C_GOLD, width=1.95, height=0.62, font_size=18),
                ).arrange(RIGHT, buff=0.10).move_to([-2.4, 0.60, 0.0])
                self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.08) for t in trace], lag_ratio=0.14), run_time=self.cue_time(0.74, lo=0.40, hi=1.8), rate_func=smooth)

            with self.microbeat("f4_3b_tool"):
                t_out = VGroup(
                    _token_cell(r"\langle\text{out}\rangle\text{180}", C_RED, width=1.70, height=0.62, font_size=18),
                    _token_cell(r"\text{=180}", C_GREEN, width=1.12, height=0.62, font_size=18),
                    _token_cell(r"\langle/\text{a}\rangle", C_GREEN, width=0.95, height=0.62, font_size=18),
                ).arrange(RIGHT, buff=0.10).next_to(trace, RIGHT, buff=0.10)
                mask_note = MathTex(r"\text{KVCache prefill} \;\bullet\; \texttt{RowState}\text{ tool (}m=0\text{ forced)}", font_size=21, color=C_SILVER).move_to([0.0, -0.55, 0.0])
                self.play(
                    LaggedStart(*[FadeIn(t, shift=RIGHT * 0.08) for t in t_out], lag_ratio=0.14),
                    FadeIn(mask_note),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.8),
                    rate_func=smooth,
                )

            with self.microbeat("f4_3c_finale"):
                banner = _yellow_pill(
                    r"\text{micrograd} \to \text{makemore} \to \text{GPT-2} \to \text{NanoChat}",
                    font_size=24,
                    pad_x=0.44,
                    pad_y=0.22,
                ).move_to([0.0, -1.85, 0.0])
                self.play(FadeIn(banner, scale=0.92), run_time=self.cue_time(0.78, lo=0.45, hi=1.9), rate_func=smooth)

        self.finish(tail=0.5)
