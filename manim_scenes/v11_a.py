"""Lesson 10 Part C: LLM Psychology, Hallucination, Tools & Tokens-to-Think (Manim CE 0.22.1).

Five Grant Sanderson 3b1b explainer scenes matching steps/v10.py Part C (c1-c5):
  - Step10C1 (10:c1): Hallucination & knowledge-boundary calibration
  - Step10C2 (10:c2): GSM8K <<expr=result>> -> tool-call parts parser
  - Step10C3 (10:c3): Safe calculator tool (use_calculator)
  - Step10C4 (10:c4): Models need tokens to think (CoT vs direct)
  - Step10C5 (10:c5): Spelling blindness, strawberry & jagged intelligence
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
    make_gate_box,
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
# 10:c1 — Hallucination & Knowledge-Boundary Calibration
# ===========================================================================
class Step10C1(BeatScene):
    step_id = "11:a1"
    step_title = "Hallucination & knowledge-boundary calibration"

    NARRATION = [
        {"id": "c1_1a_mem", "narration": "Parameters act like vague hazy recollection from pretraining, while the context window acts like crisp working memory right in front of the model.", "pause": 0.25},
        {"id": "c1_1b_hallu", "narration": "When asked an unknown fact, an uncalibrated assistant imitates confident human answers and hallucinates a plausible sounding falsehood.", "pause": 0.30},
        {"id": "c1_2a_cal", "narration": "Comparing logit distributions on memorized versus unseen prompts shows high confidence spikes where the model should instead spread mass onto uncertainty.", "pause": 0.25},
        {"id": "c1_2b_idk", "narration": "Training an explicit abstention signal teaches the model where its knowledge boundary ends, and triggers tool use instead of guessing.", "pause": 0.45},
    ]

    def construct(self) -> None:
        with self.chapter("Weights vs Working Memory", "Vague recall in weights; exact text in context.", slug="c1_ch1"):
            with self.microbeat("c1_1a_mem"):
                self.set_header(MathTex(r"\text{Hallucination \& Knowledge-Boundary Calibration}", font_size=33, color=C_WHITE), y=3.28, run_time=self.cue_time(0.25, 0.35, 0.7))
                left_b = _panel(r"\textbf{Weights (Parameters)} \;\cdot\; \text{hazy compressed recall}", C_GOLD, font_size=20).move_to([-3.1, 1.55, 0])
                right_b = _panel(r"\textbf{Context Window} \;\cdot\; \text{crisp working memory}", C_TEAL, font_size=20).move_to([3.1, 1.55, 0])
                self.play(FadeIn(left_b, shift=RIGHT * 0.2), FadeIn(right_b, shift=LEFT * 0.2), run_time=self.cue_time(0.7, 0.55, 1.4))

            with self.microbeat("c1_1b_hallu"):
                q_box = _panel(r"\text{Q: Who won the 2099 Martian Chess Open?}", C_SILVER, font_size=20).move_to([0, 0.45, 0])
                bad = _panel(r"\text{Uncalibrated SFT: ``Dr. Elena Vance'' } (p = 0.84\;\text{WRONG!})", C_RED, font_size=20).move_to([0, -0.45, 0])
                self.play(FadeIn(q_box), FadeIn(bad, shift=UP * 0.14), run_time=self.cue_time(0.7, 0.55, 1.5))

        with self.chapter("Calibrating Abstention", "High entropy / 'I don't know' -> invoke tool.", slug="c1_ch2"):
            with self.microbeat("c1_2a_cal"):
                bars_bad = VGroup(
                    Rectangle(width=2.9, height=0.34, fill_color=lerp_hex("#000000", C_RED, 0.45), fill_opacity=1.0, stroke_color=C_RED, stroke_width=1.4),
                    Rectangle(width=0.55, height=0.34, fill_color=lerp_hex("#000000", C_GREY, 0.35), fill_opacity=1.0, stroke_color=C_GREY, stroke_width=1.2),
                ).arrange(DOWN, buff=0.18, aligned_edge=LEFT).move_to([-2.8, -1.9, 0])
                bl1 = MathTex(r"\text{Guess}", font_size=18, color=C_RED).next_to(bars_bad[0], LEFT, buff=0.18)
                bl2 = MathTex(r"\text{IDK}", font_size=18, color=C_GREY).next_to(bars_bad[1], LEFT, buff=0.18)
                self.play(FadeIn(bars_bad), FadeIn(bl1), FadeIn(bl2), run_time=self.cue_time(0.65, 0.45, 1.2))

            with self.microbeat("c1_2b_idk"):
                bars_ok = VGroup(
                    Rectangle(width=0.55, height=0.34, fill_color=lerp_hex("#000000", C_GREY, 0.35), fill_opacity=1.0, stroke_color=C_GREY, stroke_width=1.2),
                    Rectangle(width=2.9, height=0.34, fill_color=lerp_hex("#000000", C_GREEN, 0.45), fill_opacity=1.0, stroke_color=C_GREEN, stroke_width=1.4),
                ).arrange(DOWN, buff=0.18, aligned_edge=LEFT).move_to([3.3, -1.9, 0])
                ol1 = MathTex(r"\text{Guess}", font_size=18, color=C_GREY).next_to(bars_ok[0], LEFT, buff=0.18)
                ol2 = MathTex(r"\text{IDK / Tool}", font_size=18, color=C_GREEN).next_to(bars_ok[1], LEFT, buff=0.18)
                self.play(FadeIn(bars_ok), FadeIn(ol1), FadeIn(ol2), run_time=self.cue_time(0.7, 0.5, 1.4))
        self.finish(tail=0.5)


# ===========================================================================
# 10:c2 — GSM8K <<expr=result>> Parser
# ===========================================================================
class Step10C2(BeatScene):
    step_id = "11:a2"
    step_title = "GSM8K <<expr=result>> -> tool-call parts parser"

    NARRATION = [
        {"id": "c2_1a_raw", "narration": "GSM eight K annotations embed calculator calls inline inside double angle brackets like twelve divided by sixty equals zero point two.", "pause": 0.25},
        {"id": "c2_1b_split", "narration": "The task parser splits each tag into two structured parts: a python expression with mask one, and a python output with mask zero.", "pause": 0.30},
        {"id": "c2_2a_ans", "narration": "Plain prose outside the brackets stays supervised text, teaching the model to weave reasoning smoothly around calculator calls.", "pause": 0.25},
        {"id": "c2_2b_re", "narration": "At the end of every solution, a regular expression extracts the canonical number after four hashes for exact zero or one RL grading.", "pause": 0.45},
    ]

    def construct(self) -> None:
        with self.chapter("Splitting <<expr=result>> Tags", "tasks/gsm8k.py converts inline math to structured parts.", slug="c2_ch1"):
            with self.microbeat("c2_1a_raw"):
                self.set_header(MathTex(r"\text{GSM8K Tool-Call Parser (\texttt{tasks/gsm8k.py})}", font_size=33, color=C_WHITE), y=3.28, run_time=self.cue_time(0.25, 0.35, 0.7))
                raw = _panel(r"\text{``Time is } \texttt{<<12/60=0.2>>} \text{ hr. \#\#\#\# 0.2''}", C_SILVER, font_size=24).move_to([0, 1.65, 0])
                self.play(FadeIn(raw, shift=UP * 0.14), run_time=self.cue_time(0.65, 0.45, 1.3))

            with self.microbeat("c2_1b_split"):
                parts = VGroup(
                    _panel(r"\text{text: ``Time is '' (m=1)}", C_BLUE, font_size=18, px=0.22),
                    _panel(r"\text{python: ``12/60'' (m=1)}", C_GREEN, font_size=18, px=0.22),
                    _panel(r"\text{python\_output: ``0.2'' (m=0)}", C_RED, font_size=18, px=0.22),
                    _panel(r"\text{text: `` hr.'' (m=1)}", C_BLUE, font_size=18, px=0.22),
                ).arrange(RIGHT, buff=0.14).move_to([0, 0.15, 0])
                if parts.width > 12.2:
                    parts.scale_to_fit_width(12.2)
                arrs = VGroup(*[Arrow(raw.get_bottom(), p.get_top(), buff=0.10, color=C_SILVER, stroke_width=1.4) for p in parts])
                self.play(Create(arrs), LaggedStart(*[FadeIn(p, shift=UP * 0.14) for p in parts], lag_ratio=0.14), run_time=self.cue_time(0.75, 0.6, 1.6))

        with self.chapter("Canonical Answer Extraction", "GSM_RE grabs the number after #### for 0/1 reward.", slug="c2_ch2"):
            with self.microbeat("c2_2a_ans"):
                note = MathTex(r"\text{Model learns } \textit{what} \text{ to type inside } \texttt{python} \text{, never memorizes arithmetic } \texttt{python\_output}", font_size=19, color=C_TEAL).move_to([0, -1.05, 0])
                self.play(Write(note), run_time=self.cue_time(0.65, 0.45, 1.2))

            with self.microbeat("c2_2b_re"):
                rx = _panel(r"\texttt{GSM\_RE = r``\#\#\#\# (\textbackslash{}-?[0-9\textbackslash{}.\textbackslash{},]+)''} \;\Rightarrow\; \text{reward} \in \{0.0,\; 1.0\}", C_YELLOW, font_size=21).move_to([0, -2.20, 0])
                self.play(FadeIn(rx, shift=UP * 0.15), run_time=self.cue_time(0.7, 0.5, 1.4))
        self.finish(tail=0.5)


# ===========================================================================
# 10:c3 — Safe Calculator Tool (use_calculator)
# ===========================================================================
class Step10C3(BeatScene):
    step_id = "11:a3"
    step_title = "Safe calculator tool (use_calculator)"

    NARRATION = [
        {"id": "c3_1a_guard", "narration": "Running model generated strings through raw eval is an instant code execution vulnerability, so NanoChat locks use calculator down tightly.", "pause": 0.25},
        {"id": "c3_1b_math", "narration": "Mode one strips commas, allows only digits and basic arithmetic operators, and explicitly bans double star exponentiation to stop memory bombs.", "pause": 0.30},
        {"id": "c3_2a_count", "narration": "Mode two permits safe dot count string calls, solving spelling questions while rejecting double underscores, imports, exec, eval, open, and getattr.", "pause": 0.30},
        {"id": "c3_2b_eval", "narration": "Only strings that clear every guard reach eval with empty builtins and a three second alarm timeout.", "pause": 0.45},
    ]

    def construct(self) -> None:
        with self.chapter("Input Allowlist Guards", "nanochat/engine.py blocks dangerous expressions before eval.", slug="c3_ch1"):
            with self.microbeat("c3_1a_guard"):
                self.set_header(MathTex(r"\text{Safe Calculator Guard (\texttt{use\_calculator})}", font_size=33, color=C_WHITE), y=3.28, run_time=self.cue_time(0.25, 0.35, 0.7))
                gate = make_gate_box(r"\text{Guard}", r"\text{allowlist + timeout}", C_GOLD, width=2.8, height=1.1).move_to([0, 0.75, 0])
                self.play(FadeIn(gate), run_time=self.cue_time(0.6, 0.45, 1.1))

            with self.microbeat("c3_1b_math"):
                ok1 = _panel(r"\checkmark\; \texttt{12 * (3 + 4)}", C_GREEN, font_size=20).move_to([-4.2, 1.50, 0])
                bad1 = _panel(r"\times\; \texttt{9 ** 9999999}", C_RED, font_size=20).move_to([-4.2, 0.45, 0])
                self.play(FadeIn(ok1, shift=RIGHT * 0.2), FadeIn(bad1, shift=RIGHT * 0.2), run_time=self.cue_time(0.7, 0.5, 1.4))

        with self.chapter("Safe .count() & Empty Builtins", "Blocks __import__, exec, eval, open, getattr.", slug="c3_ch2"):
            with self.microbeat("c3_2a_count"):
                ok2 = _panel(r"\checkmark\; \texttt{'strawberry'.count('r')}", C_GREEN, font_size=19).move_to([-4.2, -0.75, 0])
                bad2 = _panel(r"\times\; \texttt{\_\_import\_\_('os').system()}", C_RED, font_size=18).move_to([-4.2, -1.75, 0])
                self.play(FadeIn(ok2, shift=RIGHT * 0.2), FadeIn(bad2, shift=RIGHT * 0.2), run_time=self.cue_time(0.7, 0.5, 1.4))

            with self.microbeat("c3_2b_eval"):
                res_ok = _panel(r"\texttt{eval(expr, \{\_\_builtins\_\_: \{\}\})} \;\cdot\; 3\text{s SIGALRM}", C_TEAL, font_size=19).move_to([3.85, 1.15, 0])
                res_no = _panel(r"\text{return } \texttt{None} \text{ (blocked)}", C_RED, font_size=19).move_to([3.85, -0.25, 0])
                a_ok = Arrow(gate.get_right(), res_ok.get_left(), buff=0.10, color=C_GREEN, stroke_width=2.0)
                a_no = Arrow(gate.get_right(), res_no.get_left(), buff=0.10, color=C_RED, stroke_width=2.0)
                self.play(GrowArrow(a_ok), FadeIn(res_ok), GrowArrow(a_no), FadeIn(res_no), run_time=self.cue_time(0.75, 0.55, 1.5))
        self.finish(tail=0.5)


# ===========================================================================
# 10:c4 — Models Need Tokens to Think (CoT vs Direct)
# ===========================================================================
class Step10C4(BeatScene):
    step_id = "11:a4"
    step_title = "Models need tokens to think (CoT vs direct)"

    NARRATION = [
        {"id": "c4_1a_fix", "narration": "Each generated token gets only one fixed pass through the transformer's layers, capping how much serial math can happen in a single step.", "pause": 0.25},
        {"id": "c4_1b_fail", "narration": "Forcing a tiny model to jump straight from a multi step problem to the final answer compresses too many operations into one forward pass.", "pause": 0.30},
        {"id": "c4_2a_cot", "narration": "Emitting intermediate scratchpad tokens spreads the computation across multiple forward passes, storing partial results directly in the context window.", "pause": 0.30},
        {"id": "c4_2b_win", "narration": "Attention can then read each partial state cleanly, trading extra test time tokens for dramatically higher multi step accuracy.", "pause": 0.45},
    ]

    def construct(self) -> None:
        with self.chapter("Fixed Compute Per Token", "One forward pass = finite serial depth.", slug="c4_ch1"):
            with self.microbeat("c4_1a_fix"):
                self.set_header(MathTex(r"\text{``Models Need Tokens to Think'' (Direct vs CoT)}", font_size=33, color=C_WHITE), y=3.28, run_time=self.cue_time(0.25, 0.35, 0.7))
                d_lbl = MathTex(r"\textbf{Direct (1 token):}", font_size=22, color=C_RED).move_to([-4.2, 1.35, 0])
                p_tok = make_token_chip("3+4*5-2", "prompt", C_BLUE, width=1.65).move_to([-1.2, 1.35, 0])
                a_dir = Arrow(p_tok.get_right(), [1.6, 1.35, 0], color=C_RED, stroke_width=2.2)
                ans_bad = make_token_chip("?", "1 pass!", C_RED, width=1.2).move_to([2.3, 1.35, 0])
                self.play(FadeIn(d_lbl), FadeIn(p_tok), GrowArrow(a_dir), FadeIn(ans_bad), run_time=self.cue_time(0.7, 0.55, 1.5))

            with self.microbeat("c4_1b_fail"):
                cap = MathTex(r"\text{Fixed } L \text{ layers squeezed onto 1 token} \;\Rightarrow\; \text{errors on multi-step carry/parity}", font_size=20, color=C_RED).move_to([0, 0.45, 0])
                self.play(Write(cap), run_time=self.cue_time(0.65, 0.45, 1.2))

        with self.chapter("Scratchpad Working Memory", "Intermediate tokens multiply effective serial depth.", slug="c4_ch2"):
            with self.microbeat("c4_2a_cot"):
                c_lbl = MathTex(r"\textbf{CoT (4 steps):}", font_size=22, color=C_GREEN).move_to([-4.5, -1.0, 0])
                steps = VGroup(
                    make_token_chip("4*5=20", "pass 1", C_TEAL, width=1.35),
                    make_token_chip("3+20=23", "pass 2", C_TEAL, width=1.45),
                    make_token_chip("23-2=21", "pass 3", C_TEAL, width=1.45),
                    make_token_chip("21", "answer", C_GREEN, width=0.95),
                ).arrange(RIGHT, buff=0.38).move_to([1.2, -1.0, 0])
                arrs = VGroup(*[Arrow(steps[i].get_right(), steps[i + 1].get_left(), buff=0.06, color=C_GREEN, stroke_width=2.0) for i in range(3)])
                self.play(FadeIn(c_lbl), LaggedStart(*[FadeIn(s, shift=RIGHT * 0.16) for s in steps], lag_ratio=0.18), Create(arrs), run_time=self.cue_time(0.75, 0.65, 1.7))

            with self.microbeat("c4_2b_win"):
                gain = _panel(r"\text{Effective serial depth} = L \times (\text{\# reasoning tokens})", C_YELLOW, font_size=22).move_to([0, -2.35, 0])
                self.play(FadeIn(gain, shift=UP * 0.15), run_time=self.cue_time(0.7, 0.5, 1.3))
        self.finish(tail=0.5)


# ===========================================================================
# 10:c5 — Spelling Blindness, strawberry & Jagged Intelligence
# ===========================================================================
class Step10C5(BeatScene):
    step_id = "11:a5"
    step_title = "Spelling blindness, strawberry & jagged intelligence"

    NARRATION = [
        {"id": "c5_1a_bpe", "narration": "Why do frontier models sometimes fail to count the letter r in strawberry? Because the model never sees raw letters, only merged BPE token chunks.", "pause": 0.25},
        {"id": "c5_1b_hide", "narration": "Inside a single token ID like berry, two r's collapse into one opaque integer, hiding character counts behind embedding lookup.", "pause": 0.30},
        {"id": "c5_2a_jagged", "narration": "This creates jagged intelligence: a model can solve Olympiad math yet stumble on comparing nine point eleven versus nine point nine.", "pause": 0.25},
        {"id": "c5_2b_tool", "narration": "Handing the model the safe dot count calculator call turns spelling from fragile memory lookup into one hundred percent exact execution.", "pause": 0.45},
    ]

    def construct(self) -> None:
        with self.chapter("Why BPE Hides Characters", "Model sees integer IDs, not characters.", slug="c5_ch1"):
            with self.microbeat("c5_1a_bpe"):
                self.set_header(MathTex(r"\text{Spelling Blindness \& Jagged Intelligence}", font_size=33, color=C_WHITE), y=3.28, run_time=self.cue_time(0.25, 0.35, 0.7))
                word = MathTex(r"\text{Human sees: } \;\texttt{s t }\mathbf{r}\texttt{ a w b e }\mathbf{r r}\texttt{ y} \;\Rightarrow\; \text{3 r's}", font_size=26, color=C_WHITE).move_to([0, 1.85, 0])
                self.play(Write(word), run_time=self.cue_time(0.65, 0.5, 1.3))

            with self.microbeat("c5_1b_hide"):
                chunks = VGroup(
                    make_token_chip("str", "id 496", C_BLUE, width=1.15),
                    make_token_chip("aw", "id 675", C_PURPLE, width=1.15),
                    make_token_chip("berry", "id 15717", C_RED, width=1.45),
                ).arrange(RIGHT, buff=0.35).move_to([0, 0.60, 0])
                c_lbl = MathTex(r"\text{Model sees 3 opaque integers — 2 r's buried inside }\texttt{15717}!", font_size=21, color=C_RED).next_to(chunks, DOWN, buff=0.22)
                self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.14) for c in chunks], lag_ratio=0.18), Write(c_lbl), run_time=self.cue_time(0.75, 0.55, 1.5))

        with self.chapter("Jagged Intelligence & Tool Fix", "Olympiad math vs 9.11 > 9.9 -> call .count().", slug="c5_ch2"):
            with self.microbeat("c5_2a_jagged"):
                jag = VGroup(
                    _panel(r"\checkmark\; \text{AIME Olympiad Proof}", C_GREEN, font_size=20),
                    _panel(r"\times\; \text{``9.11 > 9.9'' (ver. vs dec.)}", C_RED, font_size=20),
                ).arrange(RIGHT, buff=0.55).move_to([0, -1.15, 0])
                self.play(FadeIn(jag, shift=UP * 0.14), run_time=self.cue_time(0.65, 0.45, 1.2))

            with self.microbeat("c5_2b_tool"):
                fix = _panel(r"\texttt{<|python\_start|>'strawberry'.count('r')<|python\_end|>} \;\to\; \texttt{<|output\_start|>3<|output\_end|>}", C_TEAL, font_size=18, px=0.26).move_to([0, -2.35, 0])
                if fix.width > 12.2:
                    fix.scale_to_fit_width(12.2)
                self.play(FadeIn(fix, shift=UP * 0.15), run_time=self.cue_time(0.75, 0.55, 1.4))
        self.finish(tail=0.5)
