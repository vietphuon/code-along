"""Lesson 10 Part A: Pretraining Recap & Modern NanoChat Base (Manim CE 0.22.1).

Five Grant Sanderson 3b1b explainer scenes matching steps/v10.py Part A (a1-a5):
  - Step10A1 (10:a1): Depth dial & compute-optimal scaling (ClimbMix leaderboard)
  - Step10A2 (10:a2): NanoChat split pattern (\\p{N}{1,2}) & 9 special tokens
  - Step10A3 (10:a3): Raw token_bytes (2ce972a) & bits-per-byte (BPB)
  - Step10A4 (10:a4): Modern NanoChat block: RMSNorm, RoPE, QK-Norm, ReLU^2, Softcap
  - Step10A5 (10:a5): Value Embeds, Smear, Backout & MuonAdamW split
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
    Arc,
    Arrow,
    Axes,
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
    RoundedRectangle,
    ShowPassingFlash,
    Transform,
    VGroup,
    ValueTracker,
    Write,
    always_redraw,
    smooth,
)

from style_3b1b import (
    BeatMovingCameraScene,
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
    make_gate_box,
    make_numeric_vector,
    make_shape_badge,
    make_token_chip,
)


def _panel(tex: str, color: str = C_TEAL, font_size: int = 22, px: float = 0.36, py: float = 0.22, mix: float = 0.14) -> VGroup:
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


def _bar_row(label_tex: str, val_tex: str, frac: float, color: str, max_w: float = 5.6, h: float = 0.38) -> VGroup:
    w = max(0.32, max_w * max(0.0, min(1.0, frac)))
    bar = Rectangle(
        width=w,
        height=h,
        fill_color=lerp_hex("#000000", color, 0.38),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.5,
    )
    lbl = MathTex(label_tex, font_size=21, color=C_WHITE)
    lbl.next_to(bar, LEFT, buff=0.22)
    val = MathTex(val_tex, font_size=20, color=color)
    val.next_to(bar, RIGHT, buff=0.18)
    g = VGroup(lbl, bar, val)
    g.lbl, g.bar, g.val = lbl, bar, val
    return g


# ===========================================================================
# 10:a1 — Depth Dial & Compute-Optimal Scaling
# ===========================================================================
class Step10A1(BeatScene):
    step_id = "10:a1"
    step_title = "Depth dial & compute-optimal scaling"

    NARRATION = [
        {"id": "a1_1a_dial", "narration": "NanoChat collapses every model architecture knob into a single complexity dial called depth.", "pause": 0.25},
        {"id": "a1_1b_round", "narration": "Given depth, model dimension multiplies by sixty four and rounds up to a clean multiple of head dimension one twenty eight.", "pause": 0.30},
        {"id": "a1_2a_examples", "narration": "At depth twelve you get six heads and seven sixty eight width; at depth twenty four you double to twelve heads and fifteen thirty six width.", "pause": 0.25},
        {"id": "a1_2b_ratio", "narration": "Training tokens scale with a target param to data ratio of twelve, or eight with FP8 in the speedrun.", "pause": 0.30},
        {"id": "a1_3a_gpt2", "narration": "OpenAI trained GPT two in twenty nineteen for one hundred sixty eight hours on thirty two TPUs to reach a CORE score of point two five six five.", "pause": 0.25},
        {"id": "a1_3b_climb", "narration": "NanoChat starts at three point zero four hours, jumps to two point zero two hours on NVIDIA ClimbMix, and hits one point six five hours after autoresearch.", "pause": 0.35},
        {"id": "a1_4a_sim", "narration": "Remember Karpathy's mental model: pretraining produces a lossy zip of the internet, a stochastic document simulator waiting for post training.", "pause": 0.45},
    ]

    def construct(self) -> None:
        with self.chapter("Single Complexity Dial", "base_train.py derives width and heads from --depth.", slug="a1_ch1"):
            with self.microbeat("a1_1a_dial"):
                self.set_header(MathTex(r"\text{NanoChat Scaling: One Dial } \texttt{--depth}", font_size=34, color=C_WHITE), y=3.28, run_time=self.cue_time(0.25, 0.35, 0.7))
                dial_frame = Rectangle(width=4.6, height=0.85, fill_color=C_CELL_BG, fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.8).move_to([0, 1.35, 0])
                track = Line([-1.8, 1.35, 0], [1.8, 1.35, 0], color=C_DIM, stroke_width=5)
                ticks = VGroup(*[Line([x, 1.21, 0], [x, 1.49, 0], color=C_SILVER, stroke_width=1.6) for x in [-1.8, -0.6, 0.6, 1.8]])
                tick_lbls = VGroup(*[MathTex(t, font_size=18, color=C_GREY).next_to(ticks[i], DOWN, buff=0.10) for i, t in enumerate(["d=6", "d=12", "d=20", "d=24"])])
                knob = Circle(radius=0.16, fill_color=C_YELLOW, fill_opacity=1.0, stroke_color=C_WHITE, stroke_width=1.4).move_to([-0.6, 1.35, 0])
                self.play(FadeIn(dial_frame), Create(track), FadeIn(ticks), FadeIn(tick_lbls), FadeIn(knob), run_time=self.cue_time(0.65, 0.5, 1.3))
                self.play(knob.animate.move_to([1.8, 1.35, 0]), run_time=self.cue_time(0.6, 0.4, 1.0), rate_func=smooth)

            with self.microbeat("a1_1b_round"):
                eq = MathTex(
                    r"d_{\text{model}} = \left\lceil \frac{\text{depth} \times 64}{128} \right\rceil \times 128",
                    r"\qquad n_{\text{head}} = \frac{d_{\text{model}}}{128}",
                    font_size=28,
                    color=C_TEAL,
                ).move_to([0, 0.12, 0])
                eq[1].set_color(C_GOLD)
                self.play(Write(eq[0]), run_time=self.cue_time(0.55, 0.5, 1.3))
                self.play(Write(eq[1]), run_time=self.cue_time(0.5, 0.4, 1.0))

        with self.chapter("Depth Presets", "d12 vs d24 geometry and token budget.", slug="a1_ch2"):
            with self.microbeat("a1_2a_examples"):
                self.play(FadeOut(dial_frame), FadeOut(track), FadeOut(ticks), FadeOut(tick_lbls), FadeOut(knob), eq.animate.move_to([0, 2.30, 0]).scale(0.84), run_time=self.cue_time(0.30, 0.35, 0.7))
                rows = VGroup(
                    _panel(r"d=12 \;\Rightarrow\; d_{\text{model}}=768,\; n_{\text{head}}=6", color=C_BLUE, font_size=23),
                    _panel(r"d=20 \;\Rightarrow\; d_{\text{model}}=1280,\; n_{\text{head}}=10", color=C_PURPLE, font_size=23),
                    _panel(r"d=24 \;\Rightarrow\; d_{\text{model}}=1536,\; n_{\text{head}}=12", color=C_TEAL, font_size=23),
                ).arrange(DOWN, buff=0.28).move_to([0, 0.65, 0])
                self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.25) for r in rows], lag_ratio=0.22), run_time=self.cue_time(0.75, 0.7, 1.8))

            with self.microbeat("a1_2b_ratio"):
                ratio_box = _panel(
                    r"\text{Tokens} = N_{\text{params}} \times R \qquad R=12\text{ (default)},\; R=8\text{ (d24 + FP8)}",
                    color=C_GOLD,
                    font_size=22,
                ).move_to([0, -1.35, 0])
                self.play(FadeIn(ratio_box, shift=UP * 0.2), run_time=self.cue_time(0.7, 0.5, 1.4))

        with self.chapter("Time-to-GPT-2 Leaderboard", "8xH100 wall-clock to beat DCLM CORE 0.2565.", slug="a1_ch3"):
            with self.microbeat("a1_3a_gpt2"):
                self.play(FadeOut(eq), FadeOut(rows), FadeOut(ratio_box), run_time=self.cue_time(0.25, 0.3, 0.55))
                self.set_header(MathTex(r"\text{Time to Beat GPT-2 (1.6B): } \text{CORE} \ge 0.2565", font_size=32, color=C_WHITE), y=3.28, run_time=self.cue_time(0.25, 0.3, 0.6))
                b0 = _bar_row(r"\text{GPT-2 (2019)}", r"168\text{ h} \;\cdot\; 0.2565", 1.0, C_RED, max_w=5.0)
                b0.move_to([0.3, 1.70, 0])
                self.play(GrowFromEdge(b0.bar, LEFT), FadeIn(b0.lbl), FadeIn(b0.val), run_time=self.cue_time(0.7, 0.5, 1.4))

            with self.microbeat("a1_3b_climb"):
                b1 = _bar_row(r"\text{d24 baseline}", r"3.04\text{ h} \;\cdot\; 0.2585", 0.55, C_GOLD, max_w=5.0)
                b2 = _bar_row(r"\text{ClimbMix}", r"2.02\text{ h} \;\cdot\; 0.2571", 0.37, C_BLUE, max_w=5.0)
                b3 = _bar_row(r"\text{Autoresearch r2}", r"1.65\text{ h} \;\cdot\; 0.2626", 0.30, C_GREEN, max_w=5.0)
                rest = VGroup(b1, b2, b3).arrange(DOWN, buff=0.38, aligned_edge=LEFT).next_to(b0, DOWN, buff=0.45).align_to(b0.bar, LEFT)
                # Shift labels left to match b0
                for b in rest:
                    b.lbl.next_to(b.bar, LEFT, buff=0.22)
                    b.val.next_to(b.bar, RIGHT, buff=0.18)
                self.play(LaggedStart(*[FadeIn(b, shift=RIGHT * 0.2) for b in rest], lag_ratio=0.24), run_time=self.cue_time(0.75, 0.8, 2.0))
                note = MathTex(r"\text{Scale note: GPT-2 bar compressed } 30\times \text{ for visibility (}168\text{h vs }1.65\text{h } \approx 102\times\text{ speedup)}", font_size=18, color=C_GREY).move_to([0, -1.65, 0])
                self.play(FadeIn(note), run_time=self.cue_time(0.45, 0.35, 0.8))

        with self.chapter("Base Model Mental Model", "Stochastic internet document simulator.", slug="a1_ch4"):
            with self.microbeat("a1_4a_sim"):
                stages = VGroup(
                    _panel(r"\text{1. Pretrain (Internet Zip)}", color=C_BLUE, font_size=21),
                    _panel(r"\text{2. SFT (Assistant)}", color=C_TEAL, font_size=21),
                    _panel(r"\text{3. RL / Tool Use}", color=C_GREEN, font_size=21),
                ).arrange(RIGHT, buff=0.55).move_to([0, -2.55, 0])
                arrs = VGroup(
                    Arrow(stages[0].get_right(), stages[1].get_left(), buff=0.08, color=C_SILVER, stroke_width=2),
                    Arrow(stages[1].get_right(), stages[2].get_left(), buff=0.08, color=C_SILVER, stroke_width=2),
                )
                stages[0].box.set_stroke(C_YELLOW, width=2.4)
                self.play(FadeIn(stages, shift=UP * 0.15), Create(arrs), run_time=self.cue_time(0.7, 0.5, 1.3))
        self.finish(tail=0.5)


# ===========================================================================
# 10:a2 — NanoChat Split Pattern & 9 Special Tokens
# ===========================================================================
class Step10A2(BeatScene):
    step_id = "10:a2"
    step_title = "NanoChat split pattern & 9 special tokens"

    NARRATION = [
        {"id": "a2_1a_split", "narration": "NanoChat keeps the GPT four style regex split pattern with one deliberate change for a thirty two K vocabulary.", "pause": 0.25},
        {"id": "a2_1b_digits", "narration": "Instead of grouping up to three digits together, it chunks numbers into one or two digits, which lowers loss better than single or triple digit chunks.", "pause": 0.30},
        {"id": "a2_2a_budget", "narration": "Out of thirty two thousand seven hundred sixty eight total token IDs, BPE learns the first thirty two thousand seven hundred fifty nine merges.", "pause": 0.25},
        {"id": "a2_2b_nine", "narration": "The final nine slots are reserved strictly for control tokens appended after training finishes.", "pause": 0.30},
        {"id": "a2_3a_roles", "narration": "BOS marks document boundaries, while user start, user end, assistant start, and assistant end frame every chat turn.", "pause": 0.25},
        {"id": "a2_3b_tools", "narration": "The remaining four tokens wrap python tool calls and their calculator outputs, turning plain text streams into interactive programs.", "pause": 0.45},
    ]

    def construct(self) -> None:
        with self.chapter("Digit Chunking Pattern", "GPT-4 \\p{N}{1,3} vs NanoChat \\p{N}{1,2}.", slug="a2_ch1"):
            with self.microbeat("a2_1a_split"):
                self.set_header(MathTex(r"\text{NanoChat Tokenizer: } \texttt{SPLIT\_PATTERN} \text{ \& 9 Special Tokens}", font_size=32, color=C_WHITE), y=3.28, run_time=self.cue_time(0.25, 0.35, 0.7))
                raw_txt = MathTex(r"\text{Raw number string: } \quad \texttt{2026489}", font_size=28, color=C_SILVER).move_to([0, 1.85, 0])
                self.play(Write(raw_txt), run_time=self.cue_time(0.6, 0.5, 1.2))

            with self.microbeat("a2_1b_digits"):
                g4_lbl = MathTex(r"\text{GPT-4 } \backslash\text{p}\{N\}\{1,3\}:", font_size=23, color=C_RED).move_to([-3.6, 0.65, 0])
                g4_chips = VGroup(
                    make_token_chip("202", "3 digits", C_RED, width=0.95),
                    make_token_chip("648", "3 digits", C_RED, width=0.95),
                    make_token_chip("9", "1 digit", C_RED, width=0.72),
                ).arrange(RIGHT, buff=0.18).next_to(g4_lbl, RIGHT, buff=0.35)

                nc_lbl = MathTex(r"\text{NanoChat } \backslash\text{p}\{N\}\{1,2\}:", font_size=23, color=C_GREEN).move_to([-3.6, -0.65, 0])
                nc_chips = VGroup(
                    make_token_chip("20", "2 digits", C_GREEN, width=0.82),
                    make_token_chip("26", "2 digits", C_GREEN, width=0.82),
                    make_token_chip("48", "2 digits", C_GREEN, width=0.82),
                    make_token_chip("9", "1 digit", C_GREEN, width=0.70),
                ).arrange(RIGHT, buff=0.18).next_to(nc_lbl, RIGHT, buff=0.35)

                self.play(FadeIn(g4_lbl), LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in g4_chips], lag_ratio=0.16), run_time=self.cue_time(0.45, 0.45, 1.0))
                self.play(FadeIn(nc_lbl), LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in nc_chips], lag_ratio=0.16), run_time=self.cue_time(0.55, 0.5, 1.2))
                verdict = MathTex(r"\text{Empirically optimal for } V=32{,}768 \text{ (less sparse number tail)}", font_size=21, color=C_YELLOW).move_to([0, -1.9, 0])
                self.play(FadeIn(verdict), run_time=self.cue_time(0.4, 0.3, 0.7))

        with self.chapter("Vocabulary Layout", "32,759 learned BPE ranks + 9 appended control IDs.", slug="a2_ch2"):
            with self.microbeat("a2_2a_budget"):
                self.play(FadeOut(raw_txt), FadeOut(g4_lbl), FadeOut(g4_chips), FadeOut(nc_lbl), FadeOut(nc_chips), FadeOut(verdict), run_time=self.cue_time(0.25, 0.3, 0.55))
                bpe_bar = Rectangle(width=8.0, height=0.85, fill_color=lerp_hex("#000000", C_BLUE, 0.25), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.8).move_to([-1.2, 1.5, 0])
                bpe_lbl = MathTex(r"\text{0} \;\dots\; \text{32{,}758: Trained BPE Ranks (256 bytes + merges)}", font_size=21, color=C_WHITE).move_to(bpe_bar.get_center())
                self.play(GrowFromEdge(bpe_bar, LEFT), FadeIn(bpe_lbl), run_time=self.cue_time(0.7, 0.5, 1.4))

            with self.microbeat("a2_2b_nine"):
                sp_bar = Rectangle(width=2.3, height=0.85, fill_color=lerp_hex("#000000", C_GOLD, 0.32), fill_opacity=1.0, stroke_color=C_GOLD, stroke_width=2.0).next_to(bpe_bar, RIGHT, buff=0.06)
                sp_lbl = MathTex(r"\text{9 Special}", font_size=21, color=C_YELLOW).move_to(sp_bar.get_center())
                brace_note = MathTex(r"V = 32{,}759 + 9 = 32{,}768", font_size=24, color=C_TEAL).move_to([0, 0.55, 0])
                self.play(FadeIn(sp_bar, shift=LEFT * 0.2), FadeIn(sp_lbl), Write(brace_note), run_time=self.cue_time(0.7, 0.5, 1.4))

        with self.chapter("Exact 9 Special Tokens", "Conversation delimiters and tool-use tags.", slug="a2_ch3"):
            with self.microbeat("a2_3a_roles"):
                role_row = VGroup(
                    _panel(r"\texttt{<|bos|>}", C_GREY, font_size=19, px=0.22),
                    _panel(r"\texttt{<|user\_start|>}", C_BLUE, font_size=19, px=0.22),
                    _panel(r"\texttt{<|user\_end|>}", C_BLUE, font_size=19, px=0.22),
                    _panel(r"\texttt{<|assistant\_start|>}", C_TEAL, font_size=19, px=0.22),
                    _panel(r"\texttt{<|assistant\_end|>}", C_TEAL, font_size=19, px=0.22),
                ).arrange(RIGHT, buff=0.14).move_to([0, -0.55, 0])
                if role_row.width > 12.2:
                    role_row.scale_to_fit_width(12.2)
                self.play(LaggedStart(*[FadeIn(t, shift=UP * 0.12) for t in role_row], lag_ratio=0.14), run_time=self.cue_time(0.75, 0.6, 1.6))

            with self.microbeat("a2_3b_tools"):
                tool_row = VGroup(
                    _panel(r"\texttt{<|python\_start|>}", C_GREEN, font_size=19, px=0.24),
                    _panel(r"\texttt{<|python\_end|>}", C_GREEN, font_size=19, px=0.24),
                    _panel(r"\texttt{<|output\_start|>}", C_RED, font_size=19, px=0.24),
                    _panel(r"\texttt{<|output\_end|>}", C_RED, font_size=19, px=0.24),
                ).arrange(RIGHT, buff=0.18).move_to([0, -1.60, 0])
                if tool_row.width > 11.4:
                    tool_row.scale_to_fit_width(11.4)
                legend = MathTex(r"\text{Green = model-sampled tool call} \qquad \text{Red = engine-injected output (mask = 0)}", font_size=19, color=C_SILVER).move_to([0, -2.55, 0])
                self.play(LaggedStart(*[FadeIn(t, shift=UP * 0.12) for t in tool_row], lag_ratio=0.14), FadeIn(legend), run_time=self.cue_time(0.75, 0.6, 1.6))
        self.finish(tail=0.5)


# ===========================================================================
# 10:a3 — Raw token_bytes & Bits-Per-Byte (BPB)
# ===========================================================================
class Step10A3(BeatScene):
    step_id = "10:a3"
    step_title = "Raw token_bytes & bits-per-byte (BPB)"

    NARRATION = [
        {"id": "a3_1a_why", "narration": "Cross entropy loss per token cannot compare tokenizers with different vocabulary sizes, because bigger vocabularies pack more text into each token.", "pause": 0.25},
        {"id": "a3_1b_bpb", "narration": "Bits per byte solves this by summing total nats across all valid tokens and dividing by log two times total raw UTF eight bytes.", "pause": 0.30},
        {"id": "a3_2a_bug", "narration": "Commit two c e nine seven two a fixed a subtle bug where decoding partial UTF eight tokens to strings replaced broken bytes with a three byte replacement character.", "pause": 0.25},
        {"id": "a3_2b_fix", "narration": "Calling decode single token bytes directly measures the exact raw byte count, fixing one hundred ninety three out of thirty two thousand seven hundred sixty eight tokens.", "pause": 0.30},
        {"id": "a3_3a_mask", "narration": "Finally, evaluate bpb assigns zero bytes to every special token and skips ignore index minus one so padding and control tags never skew the score.", "pause": 0.45},
    ]

    def construct(self) -> None:
        with self.chapter("Vocab-Invariant Metric", "Why BPB beats raw loss-per-token.", slug="a3_ch1"):
            with self.microbeat("a3_1a_why"):
                self.set_header(MathTex(r"\text{Bits-Per-Byte (BPB) \& Commit } \texttt{2ce972a}", font_size=33, color=C_WHITE), y=3.28, run_time=self.cue_time(0.25, 0.35, 0.7))
                c_left = _panel(r"V=8\text{k}: \; 1.9\text{ nats/tok (short tokens)}", C_RED, font_size=22).move_to([-3.2, 1.5, 0])
                c_right = _panel(r"V=64\text{k}: \; 2.8\text{ nats/tok (long tokens)}", C_GOLD, font_size=22).move_to([3.2, 1.5, 0])
                vs = MathTex(r"\text{Apples} \neq \text{Oranges}", font_size=26, color=C_YELLOW).move_to([0, 0.55, 0])
                self.play(FadeIn(c_left, shift=RIGHT * 0.2), FadeIn(c_right, shift=LEFT * 0.2), Write(vs), run_time=self.cue_time(0.7, 0.55, 1.5))

            with self.microbeat("a3_1b_bpb"):
                eq = MathTex(
                    r"\text{BPB} = \frac{\sum_{i \in \text{valid}} \ell_i}{\ln(2) \cdot \sum_{i \in \text{valid}} \text{token\_bytes}[y_i]}",
                    font_size=32,
                    color=C_TEAL,
                ).move_to([0, -0.75, 0])
                self.play(Write(eq), run_time=self.cue_time(0.7, 0.6, 1.6))

        with self.chapter("Partial UTF-8 Bug (2ce972a)", "String decode inflates 1 byte -> 3 bytes U+FFFD.", slug="a3_ch2"):
            with self.microbeat("a3_2a_bug"):
                self.play(FadeOut(c_left), FadeOut(c_right), FadeOut(vs), eq.animate.move_to([0, 2.25, 0]).scale(0.78), run_time=self.cue_time(0.25, 0.3, 0.55))
                bad_box = _panel(r"\text{OLD: } \texttt{len(decode([id]).encode())} \;\to\; \text{U+FFFD (}\texttt{ef bf bd}\text{) = } 3\text{ bytes!}", C_RED, font_size=21).move_to([0, 0.75, 0])
                self.play(FadeIn(bad_box, shift=UP * 0.15), run_time=self.cue_time(0.7, 0.5, 1.4))

            with self.microbeat("a3_2b_fix"):
                good_box = _panel(r"\text{NEW: } \texttt{len(decode\_single\_token\_bytes(id))} \;\to\; \texttt{0xc3} = 1\text{ byte}", C_GREEN, font_size=21).move_to([0, -0.45, 0])
                stat = MathTex(r"\text{Fixed } \mathbf{193} / 32{,}768 \text{ partial UTF-8 tokens in NanoChat}", font_size=22, color=C_YELLOW).move_to([0, -1.45, 0])
                self.play(FadeIn(good_box, shift=UP * 0.15), Write(stat), run_time=self.cue_time(0.7, 0.5, 1.5))

        with self.chapter("Masking Special & Padding", "Zero-byte tokens excluded from numerator and denominator.", slug="a3_ch3"):
            with self.microbeat("a3_3a_mask"):
                toks = VGroup(
                    make_token_chip("hello", "5 B", C_BLUE, width=1.0),
                    make_token_chip("bos", "0 B (skip)", C_RED, width=1.15),
                    make_token_chip("world", "5 B", C_BLUE, width=1.0),
                    make_token_chip("pad", "y=-1 (skip)", C_GREY, width=1.25),
                ).arrange(RIGHT, buff=0.22).move_to([0, -2.55, 0])
                self.play(LaggedStart(*[FadeIn(t, shift=UP * 0.12) for t in toks], lag_ratio=0.14), run_time=self.cue_time(0.75, 0.55, 1.4))
        self.finish(tail=0.5)


# ===========================================================================
# 10:a4 — Modern NanoChat Block
# ===========================================================================
class Step10A4(BeatScene):
    step_id = "10:a4"
    step_title = "Modern NanoChat block: RoPE, QK-Norm, ReLU^2, Softcap"

    NARRATION = [
        {"id": "a4_1a_stack", "narration": "Every NanoChat block upgrades classic GPT two with five clean architectural choices and zero bias vectors anywhere.", "pause": 0.25},
        {"id": "a4_1b_norm_rope", "narration": "Parameter free RMS norm stabilizes activations, RoPE rotates queries and keys by minus theta at base one hundred thousand, and QK norm sharpens dot products by one point two.", "pause": 0.30},
        {"id": "a4_2a_win", "narration": "Attention uses the S S S L sliding window pattern: three local layers of length seven sixty eight followed by one full global layer.", "pause": 0.25},
        {"id": "a4_2b_relu2", "narration": "The feed forward network swaps GELU for squared ReLU, giving sparser activations and stronger gradient signal.", "pause": 0.30},
        {"id": "a4_3a_cap", "narration": "Finally, output logits pass through fifteen tanh of logits over fifteen in float thirty two, bounding extreme confidence spikes so high learning rates stay rock solid.", "pause": 0.45},
    ]

    def construct(self) -> None:
        with self.chapter("Block Upgrades", "Parameter-free RMSNorm, RoPE, QK-Norm.", slug="a4_ch1"):
            with self.microbeat("a4_1a_stack"):
                self.set_header(MathTex(r"\text{Modern NanoChat Transformer Block (No Biases)}", font_size=33, color=C_WHITE), y=3.28, run_time=self.cue_time(0.25, 0.35, 0.7))
                blocks = VGroup(
                    make_gate_box(r"\text{RMSNorm}", r"F.\text{rms\_norm}", C_SILVER, width=2.2, height=0.72),
                    make_gate_box(r"\text{Attn}", r"\text{RoPE + QK}\times 1.2", C_BLUE, width=2.45, height=0.72),
                    make_gate_box(r"\text{MLP}", r"\text{ReLU}(x)^2", C_TEAL, width=2.1, height=0.72),
                    make_gate_box(r"\text{Softcap}", r"15\tanh(\ell/15)", C_GOLD, width=2.3, height=0.72),
                ).arrange(RIGHT, buff=0.38).move_to([0, 1.45, 0])
                arrs = VGroup(*[Arrow(blocks[i].get_right(), blocks[i + 1].get_left(), buff=0.06, color=C_SILVER, stroke_width=2) for i in range(3)])
                self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.14) for b in blocks], lag_ratio=0.14), Create(arrs), run_time=self.cue_time(0.75, 0.6, 1.6))

            with self.microbeat("a4_1b_norm_rope"):
                eq_rope = _panel(r"\text{RoPE: } R(-\theta),\; b=100{,}000 \qquad q,k \leftarrow 1.2 \cdot \text{rms\_norm}(q,k)", C_BLUE, font_size=21).move_to([0, 0.15, 0])
                self.play(FadeIn(eq_rope, shift=UP * 0.15), blocks[1].box.animate.set_stroke(C_YELLOW, width=2.4), run_time=self.cue_time(0.7, 0.5, 1.4))

        with self.chapter("SSSL Sliding Windows & ReLU^2", "3 short windows + 1 full layer per group.", slug="a4_ch2"):
            with self.microbeat("a4_2a_win"):
                win_row = VGroup(
                    _panel(r"\text{S: } W=768", C_BLUE, font_size=19, px=0.26),
                    _panel(r"\text{S: } W=768", C_BLUE, font_size=19, px=0.26),
                    _panel(r"\text{S: } W=768", C_BLUE, font_size=19, px=0.26),
                    _panel(r"\text{L: } W=2048", C_YELLOW, font_size=19, px=0.26),
                ).arrange(RIGHT, buff=0.16).move_to([-2.75, -1.25, 0])
                win_lbl = MathTex(r"\texttt{window\_pattern = ``SSSL''}", font_size=20, color=C_SILVER).next_to(win_row, UP, buff=0.18)
                self.play(FadeIn(win_lbl), LaggedStart(*[FadeIn(w, shift=UP * 0.12) for w in win_row], lag_ratio=0.12), run_time=self.cue_time(0.7, 0.5, 1.4))

            with self.microbeat("a4_2b_relu2"):
                ax_r = Axes(x_range=[-2, 2, 1], y_range=[-0.5, 4, 1], x_length=2.85, y_length=1.75, tips=False, axis_config={"color": C_GREY, "stroke_width": 1.4}).move_to([4.15, -1.32, 0])
                relu2 = ax_r.plot(lambda x: max(0.0, x) ** 2, color=C_TEAL, stroke_width=2.8)
                gelu = ax_r.plot(lambda x: 0.5 * x * (1.0 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3))), color=C_GREY, stroke_width=1.8)
                rl_lbl = MathTex(r"\text{ReLU}^2 \text{ (teal) vs GELU}", font_size=18, color=C_TEAL).next_to(ax_r, UP, buff=0.18)
                self.play(Create(ax_r), Create(gelu), Create(relu2), FadeIn(rl_lbl), blocks[2].box.animate.set_stroke(C_YELLOW, width=2.4), run_time=self.cue_time(0.7, 0.55, 1.5))

        with self.chapter("Logit Softcapping", "fp32 15 * tanh(logits / 15) bounds extreme spikes.", slug="a4_ch3"):
            with self.microbeat("a4_3a_cap"):
                cap_box = _panel(r"\text{fp32 Logits: } \ell \leftarrow 15 \cdot \tanh(\ell / 15) \in (-15, +15)", C_GOLD, font_size=22).move_to([0, -2.75, 0])
                self.play(FadeIn(cap_box, shift=UP * 0.15), blocks[3].box.animate.set_stroke(C_YELLOW, width=2.4), run_time=self.cue_time(0.7, 0.5, 1.3))
        self.finish(tail=0.5)


# ===========================================================================
# 10:a5 — Value Embeds, Smear, Backout & MuonAdamW Split
# ===========================================================================
class Step10A5(BeatScene):
    step_id = "10:a5"
    step_title = "Value Embeds, Smear, Backout & MuonAdamW split"

    NARRATION = [
        {"id": "a5_1a_ve", "narration": "NanoChat borrows three surgical residual shortcuts from the speedrun: alternating value embeddings, bigram smear, and mid layer backout.", "pause": 0.25},
        {"id": "a5_1b_gates", "narration": "Every other layer ending on the final layer adds a gated value embedding table, smear mixes the previous token embedding, and backout subtracts a scaled mid network residual before the final norm.", "pause": 0.30},
        {"id": "a5_2a_opt", "narration": "Optimizer routing splits parameters cleanly inside one unified Muon Adam W class.", "pause": 0.25},
        {"id": "a5_2b_adam", "narration": "Embeddings, language head, value embeds, smear, and per layer scalars stay in float thirty two Adam W with width scaled learning rates.", "pause": 0.30},
        {"id": "a5_3a_muon", "narration": "All two D transformer matrices run through Muon: Nesterov momentum, Muon E q row equilibration, five step Polar Express, Muon plus norm snap, Nor Muon variance reduction, and cautious weight decay.", "pause": 0.45},
    ]

    def construct(self) -> None:
        with self.chapter("Speedrun Residuals", "Value Embeds, Smear, and Backout.", slug="a5_ch1"):
            with self.microbeat("a5_1a_ve"):
                self.set_header(MathTex(r"\text{Residual Shortcuts \& Unified } \texttt{MuonAdamW}", font_size=33, color=C_WHITE), y=3.28, run_time=self.cue_time(0.25, 0.35, 0.7))
                cards = VGroup(
                    _panel(r"\text{Value Embeds: } v \leftarrow v + 3\sigma(W_g x_{:12}) \cdot \text{VE}", C_BLUE, font_size=19, px=0.28),
                    _panel(r"\text{Smear: } x_t \leftarrow x_t + \lambda_s \sigma(W_s x_{t,:24}) x_{t-1}", C_TEAL, font_size=19, px=0.28),
                    _panel(r"\text{Backout: } x_L \leftarrow x_L - \lambda_b \, x_{\lfloor L/2 \rfloor}", C_PURPLE, font_size=19, px=0.28),
                ).arrange(DOWN, buff=0.24).move_to([0, 1.35, 0])
                self.play(LaggedStart(*[FadeIn(c, shift=RIGHT * 0.2) for c in cards], lag_ratio=0.18), run_time=self.cue_time(0.75, 0.6, 1.6))

            with self.microbeat("a5_1b_gates"):
                layers = VGroup(*[
                    Rectangle(width=0.72, height=0.48, fill_color=lerp_hex("#000000", C_BLUE if (i % 2 == 1) else C_DIM, 0.45), fill_opacity=1.0, stroke_color=C_BLUE if (i % 2 == 1) else C_GREY, stroke_width=1.4)
                    for i in range(6)
                ]).arrange(RIGHT, buff=0.20).move_to([0, -0.15, 0])
                l_lbls = VGroup(*[MathTex(f"L_{i}" + (r"\text{ VE}" if i % 2 == 1 else ""), font_size=15, color=C_WHITE).move_to(layers[i].get_center()) for i in range(6)])
                skip_arc = CurvedArrow(layers[2].get_top(), layers[5].get_top(), angle=-0.6, color=C_PURPLE, stroke_width=2.0)
                self.play(FadeIn(layers), FadeIn(l_lbls), Create(skip_arc), run_time=self.cue_time(0.7, 0.55, 1.5))

        with self.chapter("Unified MuonAdamW Routing", "AdamW (fp32) vs Muon pipeline.", slug="a5_ch2"):
            with self.microbeat("a5_2a_opt"):
                self.play(FadeOut(cards), FadeOut(layers), FadeOut(l_lbls), FadeOut(skip_arc), run_time=self.cue_time(0.25, 0.3, 0.55))
                root = _panel(r"\texttt{MuonAdamW} \text{ (nanochat/optim.py)}", C_WHITE, font_size=24).move_to([0, 2.05, 0])
                left_box = _panel(r"\textbf{AdamW (fp32)} \;\cdot\; \text{lr} \propto (d/768)^{-0.5}", C_GOLD, font_size=21).move_to([-3.2, 0.75, 0])
                right_box = _panel(r"\textbf{Muon (2D Matrices)} \;\cdot\; \text{lr}=0.02\sqrt{\max(1, m/n)}", C_TEAL, font_size=20).move_to([3.1, 0.75, 0])
                a1 = Arrow(root.get_bottom(), left_box.get_top(), buff=0.08, color=C_GOLD, stroke_width=2)
                a2 = Arrow(root.get_bottom(), right_box.get_top(), buff=0.08, color=C_TEAL, stroke_width=2)
                self.play(FadeIn(root), Create(a1), Create(a2), FadeIn(left_box), FadeIn(right_box), run_time=self.cue_time(0.7, 0.55, 1.4))

            with self.microbeat("a5_2b_adam"):
                adam_items = VGroup(
                    MathTex(r"\texttt{wte}: \text{lr } 0.2,\; \beta=(0.8, 0.995)", font_size=19, color=C_SILVER),
                    MathTex(r"\texttt{lm\_head}: \text{lr } 0.004,\; \beta=(0.8, 0.96)", font_size=19, color=C_SILVER),
                    MathTex(r"\texttt{value\_embeds}: \text{lr } 0.1,\; \text{wd } 0.01", font_size=19, color=C_SILVER),
                    MathTex(r"\texttt{resid/x0/smear}: \text{scalar groups}", font_size=19, color=C_SILVER),
                ).arrange(DOWN, buff=0.20, aligned_edge=LEFT).next_to(left_box, DOWN, buff=0.35)
                self.play(LaggedStart(*[FadeIn(x, shift=RIGHT * 0.15) for x in adam_items], lag_ratio=0.14), run_time=self.cue_time(0.75, 0.55, 1.4))

        with self.chapter("6-Stage Muon Update", "Row eq -> Polar Express -> Muon+ -> NorMuon -> CWD.", slug="a5_ch3"):
            with self.microbeat("a5_3a_muon"):
                pipe = VGroup(
                    _panel(r"\text{1. Nesterov Momentum}", C_TEAL, font_size=18, py=0.16),
                    _panel(r"\text{2. MuonEq Row Equilibration}", C_TEAL, font_size=18, py=0.16),
                    _panel(r"\text{3. Polar Express (5 steps)}", C_BLUE, font_size=18, py=0.16),
                    _panel(r"\text{4. Muon+ Snap } \sqrt{\min(m,n)}", C_BLUE, font_size=18, py=0.16),
                    _panel(r"\text{5. NorMuon Factored Var Red.}", C_PURPLE, font_size=18, py=0.16),
                    _panel(r"\text{6. Cautious WD: } (g \cdot p \ge 0)", C_GREEN, font_size=18, py=0.16),
                ).arrange(DOWN, buff=0.12).next_to(right_box, DOWN, buff=0.28)
                self.play(LaggedStart(*[FadeIn(p, shift=LEFT * 0.18) for p in pipe], lag_ratio=0.14), run_time=self.cue_time(0.8, 0.7, 1.9))
        self.finish(tail=0.5)
