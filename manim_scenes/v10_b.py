"""Lesson 10 Part B: Post-Training, Conversation Protocol & SFT (Manim CE 0.22.1).

Five Grant Sanderson 3b1b explainer scenes matching steps/v10.py Part B (b1-b5):
  - Step10B1 (10:b1): System-message surgery & strict role alternation
  - Step10B2 (10:b2): render_conversation & assistant-only loss mask
  - Step10B3 (10:b3): render_for_completion (priming RL & evals)
  - Step10B4 (10:b4): BOS-aligned best-fit packing & padding (zero crop)
  - Step10B5 (10:b5): Shifted mask alignment & SFT cross-entropy step
"""
from __future__ import annotations

from manim import (
    BLACK,
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Create,
    CurvedArrow,
    DashedLine,
    FadeIn,
    FadeOut,
    GrowArrow,
    GrowFromEdge,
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
    C_CELL_BG,
    C_DIM,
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
    make_token_chip,
)


def _panel(tex: str, color: str = C_TEAL, font_size: int = 21, px: float = 0.34, py: float = 0.20, mix: float = 0.14) -> VGroup:
    lbl = MathTex(tex, font_size=font_size, color=color)
    box = Rectangle(
        width=lbl.width + px,
        height=lbl.height + py,
        fill_color=lerp_hex("#000000", color, mix),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.5,
    )
    lbl.move_to(box.get_center())
    g = VGroup(box, lbl)
    g.box = box
    g.lbl = lbl
    return g


# ===========================================================================
# 10:b1 — System-Message Surgery & Strict Role Alternation
# ===========================================================================
class Step10B1(BeatScene):
    step_id = "10:b1"
    step_title = "System-message surgery & strict role alternation"

    NARRATION = [
        {"id": "b1_1a_sys", "narration": "NanoChat has no dedicated system special token, so render conversation handles system messages with a simple surgery step.", "pause": 0.25},
        {"id": "b1_1b_copy", "narration": "First it deep copies the message list so caller data is never mutated, then it prepends the system text and two newlines onto the first user message.", "pause": 0.30},
        {"id": "b1_2a_alt", "narration": "Next it enforces strict alternating roles: every even index must be user, and every odd index must be assistant.", "pause": 0.25},
        {"id": "b1_2b_err", "narration": "Any missing user turn or consecutive duplicate role raises an assertion immediately, keeping chat tokenization deterministic and bug free.", "pause": 0.45},
    ]

    def construct(self) -> None:
        with self.chapter("System-Message Surgery", "Fold system text into messages[1] without mutating input.", slug="b1_ch1"):
            with self.microbeat("b1_1a_sys"):
                self.set_header(MathTex(r"\text{Conversation Surgery \& Strict Alternation}", font_size=33, color=C_WHITE), y=3.28, run_time=self.cue_time(0.25, 0.35, 0.7))
                m0 = _panel(r"\text{[0] system: } \text{``Be concise.''}", C_PURPLE, font_size=21)
                m1 = _panel(r"\text{[1] user: } \text{``What is RoPE?''}", C_BLUE, font_size=21)
                m2 = _panel(r"\text{[2] assistant: } \text{``2D pair rotation.''}", C_TEAL, font_size=21)
                orig = VGroup(m0, m1, m2).arrange(DOWN, buff=0.22).move_to([-2.9, 0.9, 0])
                self.play(LaggedStart(*[FadeIn(m, shift=RIGHT * 0.2) for m in orig], lag_ratio=0.18), run_time=self.cue_time(0.7, 0.55, 1.5))

            with self.microbeat("b1_1b_copy"):
                arr = Arrow([-0.7, 0.9, 0], [0.7, 0.9, 0], color=C_YELLOW, stroke_width=2.4)
                arr_lbl = MathTex(r"\text{deepcopy + fold}", font_size=18, color=C_YELLOW).next_to(arr, UP, buff=0.10)
                n0 = _panel(r"\text{[0] user: } \text{``Be concise.}\backslash\text{n}\backslash\text{n}\text{What is RoPE?''}", C_BLUE, font_size=19)
                n1 = _panel(r"\text{[1] assistant: } \text{``2D pair rotation.''}", C_TEAL, font_size=19)
                merged = VGroup(n0, n1).arrange(DOWN, buff=0.24).move_to([3.4, 0.9, 0])
                if merged.width > 5.4:
                    merged.scale_to_fit_width(5.4)
                self.play(GrowArrow(arr), FadeIn(arr_lbl), FadeIn(merged, shift=LEFT * 0.2), run_time=self.cue_time(0.7, 0.6, 1.5))

        with self.chapter("Strict Role Alternation", "i % 2 == 0 -> user, i % 2 == 1 -> assistant.", slug="b1_ch2"):
            with self.microbeat("b1_2a_alt"):
                slots = VGroup(
                    _panel(r"i=0: \text{user}", C_BLUE, font_size=21, px=0.28),
                    _panel(r"i=1: \text{assistant}", C_TEAL, font_size=21, px=0.28),
                    _panel(r"i=2: \text{user}", C_BLUE, font_size=21, px=0.28),
                    _panel(r"i=3: \text{assistant}", C_TEAL, font_size=21, px=0.28),
                ).arrange(RIGHT, buff=0.20).move_to([0, -1.05, 0])
                self.play(LaggedStart(*[FadeIn(s, shift=UP * 0.14) for s in slots], lag_ratio=0.14), run_time=self.cue_time(0.7, 0.55, 1.4))

            with self.microbeat("b1_2b_err"):
                bad = _panel(r"\text{user} \to \text{user} \;\Rightarrow\; \texttt{AssertionError!}", C_RED, font_size=22).move_to([0, -2.25, 0])
                self.play(FadeIn(bad, shift=UP * 0.15), run_time=self.cue_time(0.65, 0.45, 1.2))
        self.finish(tail=0.5)


# ===========================================================================
# 10:b2 — render_conversation & Assistant-Only Loss Mask
# ===========================================================================
class Step10B2(BeatScene):
    step_id = "10:b2"
    step_title = "render_conversation & assistant-only loss mask"

    NARRATION = [
        {"id": "b2_1a_pair", "narration": "render conversation emits two parallel arrays of equal length: token IDs and a binary supervision mask.", "pause": 0.25},
        {"id": "b2_1b_zero", "narration": "BOS, user tokens, user delimiters, and assistant start all get mask zero because the model should not be graded on predicting the prompt.", "pause": 0.30},
        {"id": "b2_2a_one", "narration": "Assistant text, python start, the python expression, python end, and assistant end all receive mask one so the model learns what to say, when to call a tool, and when to stop.", "pause": 0.30},
        {"id": "b2_2b_out", "narration": "Crucially, output start, the calculator result, and output end receive mask zero because the engine injects them externally at inference time.", "pause": 0.45},
    ]

    def construct(self) -> None:
        with self.chapter("Parallel (ids, mask) Arrays", "Prompt tokens receive mask = 0.", slug="b2_ch1"):
            with self.microbeat("b2_1a_pair"):
                self.set_header(MathTex(r"\texttt{render\_conversation} \;\to\; (\text{ids},\; \text{mask})", font_size=33, color=C_WHITE), y=3.28, run_time=self.cue_time(0.25, 0.35, 0.7))
                row1 = VGroup(
                    make_token_chip("bos", "0", C_RED, width=0.88),
                    make_token_chip("u\\_s", "0", C_RED, width=0.88),
                    make_token_chip("12/60?", "0", C_RED, width=1.18),
                    make_token_chip("u\\_e", "0", C_RED, width=0.88),
                    make_token_chip("a\\_s", "0", C_RED, width=0.88),
                ).arrange(RIGHT, buff=0.14).move_to([0, 1.35, 0])
                lbl1 = MathTex(r"\text{Prompt \& Framing}", font_size=20, color=C_RED).next_to(row1, LEFT, buff=0.25)
                self.play(FadeIn(lbl1), LaggedStart(*[FadeIn(t, shift=UP * 0.14) for t in row1], lag_ratio=0.10), run_time=self.cue_time(0.7, 0.55, 1.4))

            with self.microbeat("b2_1b_zero"):
                note0 = MathTex(r"\text{mask} = 0 \;\Rightarrow\; \text{no loss gradient on prompt}", font_size=21, color=C_RED).next_to(row1, DOWN, buff=0.24)
                self.play(Write(note0), run_time=self.cue_time(0.6, 0.45, 1.1))

        with self.chapter("Assistant & Tool Masking", "Model learns tool calls and stop token; tool output stays mask = 0.", slug="b2_ch2"):
            with self.microbeat("b2_2a_one"):
                row2 = VGroup(
                    make_token_chip("py\\_s", "1", C_GREEN, width=0.92),
                    make_token_chip("12/60", "1", C_GREEN, width=1.05),
                    make_token_chip("py\\_e", "1", C_GREEN, width=0.92),
                    make_token_chip("out\\_s", "0", C_RED, width=0.95),
                    make_token_chip("0.2", "0", C_RED, width=0.82),
                    make_token_chip("out\\_e", "0", C_RED, width=0.95),
                    make_token_chip("0.2\\,hr", "1", C_GREEN, width=1.05),
                    make_token_chip("a\\_e", "1", C_GREEN, width=0.88),
                ).arrange(RIGHT, buff=0.12).move_to([0, -0.85, 0])
                if row2.width > 12.2:
                    row2.scale_to_fit_width(12.2)
                self.play(LaggedStart(*[FadeIn(row2[i], shift=UP * 0.14) for i in (0, 1, 2, 6, 7)], lag_ratio=0.14), run_time=self.cue_time(0.75, 0.6, 1.6))

            with self.microbeat("b2_2b_out"):
                self.play(LaggedStart(*[FadeIn(row2[i], shift=UP * 0.14) for i in (3, 4, 5)], lag_ratio=0.16), run_time=self.cue_time(0.55, 0.45, 1.2))
                legend = VGroup(
                    _panel(r"\text{Green (mask=1): assistant text, } \texttt{python} \text{ call, } \texttt{<|assistant\_end|>}", C_GREEN, font_size=18, px=0.28),
                    _panel(r"\text{Red (mask=0): injected } \texttt{<|output\_start|>...<|output\_end|>}", C_RED, font_size=18, px=0.28),
                ).arrange(DOWN, buff=0.16).move_to([0, -2.35, 0])
                self.play(FadeIn(legend, shift=UP * 0.12), run_time=self.cue_time(0.45, 0.35, 0.9))
        self.finish(tail=0.5)


# ===========================================================================
# 10:b3 — render_for_completion
# ===========================================================================
class Step10B3(BeatScene):
    step_id = "10:b3"
    step_title = "render_for_completion (priming RL & evals)"

    NARRATION = [
        {"id": "b3_1a_pop", "narration": "During RL rollouts and evaluation we must not leak the reference answer into the prompt.", "pause": 0.25},
        {"id": "b3_1b_cut", "narration": "render for completion deep copies the conversation, asserts the last message is from the assistant, and pops it off.", "pause": 0.30},
        {"id": "b3_2a_prime", "narration": "It renders the remaining prefix and appends exactly one assistant start token at the tail.", "pause": 0.25},
        {"id": "b3_2b_gen", "narration": "The model now sits on the exact boundary token seen during SFT and generates its own completion until assistant end.", "pause": 0.45},
    ]

    def construct(self) -> None:
        with self.chapter("Pop Final Assistant Message", "No answer leakage at eval or RL rollout time.", slug="b3_ch1"):
            with self.microbeat("b3_1a_pop"):
                self.set_header(MathTex(r"\texttt{render\_for\_completion}: \text{ Priming Eval \& RL}", font_size=33, color=C_WHITE), y=3.28, run_time=self.cue_time(0.25, 0.35, 0.7))
                chips = VGroup(
                    make_token_chip("bos", "0", C_GREY, width=0.88),
                    make_token_chip("u\\_s", "1", C_BLUE, width=0.88),
                    make_token_chip("prompt", "2", C_BLUE, width=1.18),
                    make_token_chip("u\\_e", "3", C_BLUE, width=0.88),
                    make_token_chip("a\\_s", "4", C_TEAL, width=0.88),
                    make_token_chip("answer", "5", C_RED, width=1.18),
                    make_token_chip("a\\_e", "6", C_RED, width=0.88),
                ).arrange(RIGHT, buff=0.14).move_to([0, 1.30, 0])
                self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.14) for c in chips], lag_ratio=0.10), run_time=self.cue_time(0.7, 0.55, 1.4))

            with self.microbeat("b3_1b_cut"):
                pop_grp = VGroup(chips[5], chips[6])
                cut_target = pop_grp.copy().shift(DOWN * 0.85 + RIGHT * 0.4)
                cut_lbl = MathTex(r"\text{pop final assistant turn}", font_size=19, color=C_RED).next_to(cut_target, DOWN, buff=0.14)
                self.play(pop_grp.animate.shift(DOWN * 0.85 + RIGHT * 0.4).set_opacity(0.35), FadeIn(cut_lbl), run_time=self.cue_time(0.7, 0.55, 1.4))

        with self.chapter("Append <|assistant_start|>", "Matches SFT boundary exactly.", slug="b3_ch2"):
            with self.microbeat("b3_2a_prime"):
                prime_box = _panel(r"\text{Prompt sent to } \texttt{Engine.generate}: \; \texttt{[<|bos|>, <|user\_start|>, ..., <|user\_end|>, <|assistant\_start|>]}", C_TEAL, font_size=18, px=0.28).move_to([0, -1.05, 0])
                if prime_box.width > 12.2:
                    prime_box.scale_to_fit_width(12.2)
                self.play(FadeIn(prime_box, shift=UP * 0.15), chips[4].box.animate.set_stroke(C_YELLOW, width=2.4), run_time=self.cue_time(0.7, 0.5, 1.3))

            with self.microbeat("b3_2b_gen"):
                gen_box = _panel(r"\text{Model samples free tokens until } \texttt{<|assistant\_end|>} \text{ or } \texttt{max\_tokens}", C_GREEN, font_size=20).move_to([0, -2.20, 0])
                self.play(FadeIn(gen_box, shift=UP * 0.15), run_time=self.cue_time(0.7, 0.5, 1.3))
        self.finish(tail=0.5)


# ===========================================================================
# 10:b4 — BOS-Aligned Best-Fit Packing
# ===========================================================================
class Step10B4(BeatScene):
    step_id = "10:b4"
    step_title = "BOS-aligned best-fit packing & padding"

    NARRATION = [
        {"id": "b4_1a_buf", "narration": "Naive padding wastes huge compute on short chats, while naive concatenation slices conversations in half.", "pause": 0.25},
        {"id": "b4_1b_fit", "narration": "NanoChat keeps a one hundred conversation buffer, starts every row with BOS, and greedily picks the largest conversation that fits the remaining capacity.", "pause": 0.30},
        {"id": "b4_2a_pad", "narration": "When no buffered conversation fits, it pads the remaining tail with BOS tokens and mask zero so zero tokens are ever truncated or discarded.", "pause": 0.30},
        {"id": "b4_2b_cap", "narration": "Each packed row has capacity max sequence length plus one so shifting into inputs and targets preserves the full training window.", "pause": 0.45},
    ]

    def construct(self) -> None:
        with self.chapter("Best-Fit Bin Packing", "Pick largest conversation from 100-item buffer.", slug="b4_ch1"):
            with self.microbeat("b4_1a_buf"):
                self.set_header(MathTex(r"\text{BOS-Aligned Best-Fit Packing (Zero Truncation)}", font_size=32, color=C_WHITE), y=3.28, run_time=self.cue_time(0.25, 0.35, 0.7))
                bin_bg = Rectangle(width=10.2, height=0.86, fill_color=C_CELL_BG, fill_opacity=1.0, stroke_color=C_SILVER, stroke_width=1.8).move_to([0, 1.25, 0])
                cap_lbl = MathTex(r"\text{row\_capacity} = T + 1", font_size=20, color=C_SILVER).next_to(bin_bg, UP, buff=0.14).align_to(bin_bg, RIGHT)
                self.play(Create(bin_bg), FadeIn(cap_lbl), run_time=self.cue_time(0.55, 0.4, 1.0))

            with self.microbeat("b4_1b_fit"):
                c1 = Rectangle(width=4.4, height=0.72, fill_color=lerp_hex("#000000", C_BLUE, 0.38), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.5)
                c1_t = MathTex(r"\text{BOS + conv A (440 tok)}", font_size=18, color=C_WHITE).move_to(c1)
                c2 = Rectangle(width=3.6, height=0.72, fill_color=lerp_hex("#000000", C_TEAL, 0.38), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.5)
                c2_t = MathTex(r"\text{BOS + conv C (360 tok)}", font_size=18, color=C_WHITE).move_to(c2)
                g1 = VGroup(c1, c1_t).align_to(bin_bg, LEFT).shift(RIGHT * 0.08).set_y(1.25)
                g2 = VGroup(c2, c2_t).next_to(g1, RIGHT, buff=0.08)
                self.play(FadeIn(g1, shift=RIGHT * 0.25), run_time=self.cue_time(0.42, 0.35, 0.9))
                self.play(FadeIn(g2, shift=UP * 0.25), run_time=self.cue_time(0.45, 0.35, 0.9))

        with self.chapter("BOS Tail Padding & T+1 Shift", "Zero crop; remainder padded with BOS & mask=0.", slug="b4_ch2"):
            with self.microbeat("b4_2a_pad"):
                pad = Rectangle(width=1.96, height=0.72, fill_color=lerp_hex("#000000", C_RED, 0.25), fill_opacity=1.0, stroke_color=C_RED, stroke_width=1.5).next_to(g2, RIGHT, buff=0.08)
                pad_t = MathTex(r"\text{BOS pad (m=0)}", font_size=16, color=C_RED).move_to(pad)
                buf_note = MathTex(r"\text{Buffer has conv B (280 tok) — doesn't fit 200 remaining; saved for next row!}", font_size=19, color=C_GOLD).move_to([0, -0.05, 0])
                self.play(FadeIn(pad), FadeIn(pad_t), Write(buf_note), run_time=self.cue_time(0.7, 0.55, 1.5))

            with self.microbeat("b4_2b_cap"):
                shift_box = VGroup(
                    _panel(r"\texttt{inputs} = \text{row}[:, :-1] \;\text{(length } T\text{)}", C_BLUE, font_size=20),
                    _panel(r"\texttt{targets} = \text{row}[:, 1:] \;\text{(length } T\text{)}", C_GREEN, font_size=20),
                ).arrange(DOWN, buff=0.22).move_to([0, -1.70, 0])
                self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.14) for b in shift_box], lag_ratio=0.18), run_time=self.cue_time(0.7, 0.5, 1.4))
        self.finish(tail=0.5)


# ===========================================================================
# 10:b5 — Shifted Mask Alignment & SFT Step
# ===========================================================================
class Step10B5(BeatScene):
    step_id = "10:b5"
    step_title = "Shifted mask alignment & SFT cross-entropy step"

    NARRATION = [
        {"id": "b5_1a_shift", "narration": "The easiest bug in post training is forgetting to shift the loss mask one position to match targets.", "pause": 0.25},
        {"id": "b5_1b_align", "narration": "Because inputs are tokens zero through T minus one and targets are tokens one through T, the mask must also slice from index one onward.", "pause": 0.30},
        {"id": "b5_2a_grad", "narration": "Every position where shifted mask equals zero gets target minus one, guaranteeing exact zero cross entropy loss and zero gradient on prompt tokens.", "pause": 0.25},
        {"id": "b5_2b_lr", "narration": "Finally, SFT warm starts momentum from the base checkpoint, resets learning rates to zero point eight fraction because pretraining cooled to zero, and ramps Muon momentum from point eight five to point nine five.", "pause": 0.45},
    ]

    def construct(self) -> None:
        with self.chapter("Exact +1 Mask Shift", "mask_targets = mask[:, 1:] aligns with targets.", slug="b5_ch1"):
            with self.microbeat("b5_1a_shift"):
                self.set_header(MathTex(r"\text{Shifted Mask Alignment \& SFT Optimizer Reset}", font_size=32, color=C_WHITE), y=3.28, run_time=self.cue_time(0.25, 0.35, 0.7))
                inp = VGroup(
                    make_token_chip("u\\_e", "x_0", C_BLUE, width=0.95),
                    make_token_chip("a\\_s", "x_1", C_BLUE, width=0.95),
                    make_token_chip("Hi", "x_2", C_TEAL, width=0.95),
                    make_token_chip("!", "x_3", C_TEAL, width=0.95),
                ).arrange(RIGHT, buff=0.28).move_to([0.9, 1.55, 0])
                inp_lbl = MathTex(r"\texttt{inputs}[:, :-1]:", font_size=21, color=C_BLUE).next_to(inp, LEFT, buff=0.42)
                self.play(FadeIn(inp_lbl), FadeIn(inp), run_time=self.cue_time(0.65, 0.45, 1.2))

            with self.microbeat("b5_1b_align"):
                tgt = VGroup(
                    make_token_chip("a\\_s", "y_0 (m=0)", C_RED, width=0.95),
                    make_token_chip("Hi", "y_1 (m=1)", C_GREEN, width=0.95),
                    make_token_chip("!", "y_2 (m=1)", C_GREEN, width=0.95),
                    make_token_chip("a\\_e", "y_3 (m=1)", C_GREEN, width=0.95),
                ).arrange(RIGHT, buff=0.28).move_to([0.9, 0.25, 0])
                tgt_lbl = MathTex(r"\texttt{targets}[:, 1:]:", font_size=21, color=C_GREEN).next_to(tgt, LEFT, buff=0.42)
                arrs = VGroup(*[Arrow(inp[i].get_bottom(), tgt[i].get_top(), buff=0.06, color=C_YELLOW, stroke_width=1.8) for i in range(4)])
                self.play(FadeIn(tgt_lbl), FadeIn(tgt), Create(arrs), run_time=self.cue_time(0.7, 0.55, 1.5))

        with self.chapter("Zero Prompt Gradient & LR Reset", "ignore_index=-1 + init_lr_frac=0.8.", slug="b5_ch2"):
            with self.microbeat("b5_2a_grad"):
                rule = _panel(r"\texttt{targets[mask[:, 1:] == 0] = -1} \;\Rightarrow\; \nabla_{\text{prompt}} \mathcal{L} = 0", C_GREEN, font_size=21).move_to([0, -1.05, 0])
                self.play(FadeIn(rule, shift=UP * 0.15), run_time=self.cue_time(0.65, 0.45, 1.3))

            with self.microbeat("b5_2b_lr"):
                sched = VGroup(
                    _panel(r"\text{LR Reset: } \texttt{init\_lr\_frac = 0.8} \;\text{(warmdown } 0.5 \to 0\text{)}", C_GOLD, font_size=19, px=0.26),
                    _panel(r"\text{Muon Momentum Ramp: } 0.85 \to 0.95 \;\text{(300 steps)}", C_PURPLE, font_size=19, px=0.26),
                ).arrange(DOWN, buff=0.20).move_to([0, -2.30, 0])
                self.play(LaggedStart(*[FadeIn(s, shift=UP * 0.14) for s in sched], lag_ratio=0.18), run_time=self.cue_time(0.75, 0.55, 1.5))
        self.finish(tail=0.5)
