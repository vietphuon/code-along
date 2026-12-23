"""Lesson 11 Part C: RL Edge Cases, Batch Collation & Test-Time Scaling (Manim CE 0.22.1).

Three Grant Sanderson 3b1b explainer scenes matching the 3 new split steps in steps/v11.py Part C:
  - Step11C1 (11:c1): Discussion #558: stripped <|assistant_end|> stop-token gradient bug
  - Step11C2 (11:c2): RL batch collation: right-padding, prompt mask & tool-output mask=0
  - Step11C3 (11:c3): Test-time scaling: pass@1, majority vote (maj@k) & verifier gap
"""
from __future__ import annotations

from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Create,
    FadeIn,
    GrowArrow,
    GrowFromEdge,
    LaggedStart,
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
)


def _panel(
    tex: str,
    color: str = C_TEAL,
    font_size: int = 20,
    px: float = 0.30,
    py: float = 0.18,
    mix: float = 0.14,
) -> VGroup:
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


def _cell(tex: str, width: float, height: float, color: str, font_size: int = 16) -> VGroup:
    rect = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, 0.28),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.4,
    )
    lbl = MathTex(tex, font_size=font_size, color=C_WHITE)
    if lbl.width > width - 0.08:
        lbl.scale_to_fit_width(width - 0.08)
    lbl.move_to(rect.get_center())
    g = VGroup(rect, lbl)
    g.rect = rect
    g.lbl = lbl
    return g


# ===========================================================================
# 11:c1 — Discussion #558: stripped <|assistant_end|> stop-token gradient bug
# ===========================================================================
class Step11C1(BeatScene):
    step_id = "11:c1"
    step_title = "Discussion #558: stripped <|assistant_end|> stop-token gradient bug"

    NARRATION = [
        {
            "id": "c1_1a_strip",
            "narration": "Discussion five fifty-eight uncovered a subtle stop-token gradient bug hiding between inference and reinforcement learning.",
            "pause": 0.25,
        },
        {
            "id": "c1_1b_pad",
            "narration": "Engine generate batch stops and strips assistant end when a rollout finishes, and chat RL then right-pads shorter rollouts with that same token at mask zero.",
            "pause": 0.30,
        },
        {
            "id": "c1_2a_zero",
            "narration": "Because both the true stop token and trailing pads become target negative one, the policy gradient on assistant end is identically zero.",
            "pause": 0.25,
        },
        {
            "id": "c1_2b_fix",
            "narration": "Restoring mask one on the first assistant end while keeping extra pads at mask zero lets RL reinforce concise stopping without polluting pad positions.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        with self.chapter("Stripped EOS Bug (Discussion #558)", "Right-padding with <|assistant_end|> at mask=0 kills stop gradient.", slug="c1_ch1"):
            with self.microbeat("c1_1a_strip"):
                self.set_header(
                    MathTex(r"\text{Discussion \#558: Stripped }\texttt{<|assistant\_end|>}\text{ Stop-Token Bug}", font_size=29, color=C_WHITE),
                    y=3.30,
                    run_time=self.cue_time(0.25, 0.35, 0.7),
                )
                seq_row = VGroup(
                    _cell(r"\text{p0}", 1.15, 0.52, C_BLUE, 17),
                    _cell(r"\text{p1}", 1.15, 0.52, C_BLUE, 17),
                    _cell(r"\text{ans}", 1.15, 0.52, C_TEAL, 17),
                    _cell(r"\texttt{a\_end}", 1.15, 0.52, C_GOLD, 16),
                    _cell(r"\texttt{pad}", 1.15, 0.52, C_GREY, 16),
                ).arrange(RIGHT, buff=0.10).move_to([0.55, 2.05, 0])
                s_lbl = MathTex(r"\texttt{seq}:", font_size=20, color=C_SILVER).next_to(seq_row, LEFT, buff=0.25)
                self.play(FadeIn(s_lbl), LaggedStart(*[FadeIn(c, shift=DOWN * 0.12) for c in seq_row], lag_ratio=0.10), run_time=self.cue_time(0.75, 0.55, 1.5))

            with self.microbeat("c1_1b_pad"):
                bug_m = VGroup(
                    _cell(r"m=0", 1.15, 0.48, C_DIM, 16),
                    _cell(r"m=0", 1.15, 0.48, C_DIM, 16),
                    _cell(r"m=1", 1.15, 0.48, C_TEAL, 16),
                    _cell(r"m=0\;\times", 1.15, 0.48, C_RED, 16),
                    _cell(r"m=0", 1.15, 0.48, C_DIM, 16),
                ).arrange(RIGHT, buff=0.10).move_to([0.55, 0.95, 0])
                bm_lbl = MathTex(r"\text{Buggy mask}:", font_size=19, color=C_RED).next_to(bug_m, LEFT, buff=0.25)
                self.play(FadeIn(bm_lbl), FadeIn(bug_m, shift=UP * 0.12), run_time=self.cue_time(0.72, 0.5, 1.4))

        with self.chapter("Zero EOS Gradient vs. Restored Stop Mask", "Keep mask=1 on first <|assistant_end|>, mask=0 on extra pads.", slug="c1_ch2"):
            with self.microbeat("c1_2a_zero"):
                bug_stat = _panel(
                    r"\texttt{targets}=[-1,\,\text{ans},\,\mathbf{-1},\,-1] \;\Rightarrow\; |\nabla_{\text{EOS}}| = \mathbf{0.000}\;\text{(never learns to stop!)}",
                    C_RED,
                    font_size=18,
                ).move_to([0, -0.05, 0])
                self.play(FadeIn(bug_stat, shift=UP * 0.12), run_time=self.cue_time(0.68, 0.45, 1.3))

            with self.microbeat("c1_2b_fix"):
                fix_m = VGroup(
                    _cell(r"m=0", 1.15, 0.48, C_DIM, 16),
                    _cell(r"m=0", 1.15, 0.48, C_DIM, 16),
                    _cell(r"m=1", 1.15, 0.48, C_TEAL, 16),
                    _cell(r"m=1\;\checkmark", 1.15, 0.48, C_GREEN, 16),
                    _cell(r"m=0", 1.15, 0.48, C_DIM, 16),
                ).arrange(RIGHT, buff=0.10).move_to([0.55, -1.25, 0])
                fm_lbl = MathTex(r"\text{Fixed mask}:", font_size=19, color=C_GREEN).next_to(fix_m, LEFT, buff=0.25)
                fix_stat = _panel(
                    r"\texttt{targets}=[-1,\,\text{ans},\,\mathbf{\texttt{a\_end}},\,-1] \;\Rightarrow\; |\nabla_{\text{EOS}}| > 0 \;\land\; |\nabla_{\text{pad}}| = 0",
                    C_GREEN,
                    font_size=18,
                ).move_to([0, -2.35, 0])
                self.play(FadeIn(fm_lbl), FadeIn(fix_m, shift=UP * 0.12), FadeIn(fix_stat, shift=UP * 0.14), run_time=self.cue_time(0.75, 0.55, 1.5))
        self.finish(tail=0.5)


# ===========================================================================
# 11:c2 — RL batch collation: right-padding, prompt mask & tool-output mask=0
# ===========================================================================
class Step11C2(BeatScene):
    step_id = "11:c2"
    step_title = "RL batch collation: right-padding, prompt & tool mask=0"

    NARRATION = [
        {
            "id": "c2_1a_var",
            "narration": "In chat RL, rollouts sampled for one math question finish at different lengths and contain forced calculator outputs injected by the engine.",
            "pause": 0.25,
        },
        {
            "id": "c2_1b_pad",
            "narration": "collate RL rollouts right-pads every sequence to max length minus one for inputs, and fills a matching target tensor with negative one.",
            "pause": 0.30,
        },
        {
            "id": "c2_2a_three",
            "narration": "Three distinct regions must be masked to negative one in targets: prompt tokens before prefix length minus one, forced tool outputs where mask is zero, and trailing right-padding.",
            "pause": 0.30,
        },
        {
            "id": "c2_2b_only",
            "narration": "Only the model's own sampled reasoning and tool-call tokens survive as active targets, preventing RL from grading prompts, calculator results, or pad tokens.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        with self.chapter("Variable-Length RL Rollouts", "Right-pad B rollouts to (B, max_len - 1).", slug="c2_ch1"):
            with self.microbeat("c2_1a_var"):
                self.set_header(
                    MathTex(r"\texttt{collate\_rl\_rollouts}:\; \text{3 Masked Target Regions}", font_size=30, color=C_WHITE),
                    y=3.30,
                    run_time=self.cue_time(0.25, 0.35, 0.7),
                )
                w, h = 1.15, 0.54
                r0 = VGroup(
                    _cell(r"\text{p1 }(-1)", w, h, C_BLUE, 15),
                    _cell(r"\text{py\_call}", w, h, C_GREEN, 15),
                    _cell(r"\text{out }(-1)", w, h, C_GOLD, 15),
                    _cell(r"\text{ans}", w, h, C_GREEN, 15),
                    _cell(r"\text{eos}", w, h, C_GREEN, 15),
                    _cell(r"\text{pad }(-1)", w, h, C_RED, 15),
                ).arrange(RIGHT, buff=0.06)
                r1 = VGroup(
                    _cell(r"\text{p1 }(-1)", w, h, C_BLUE, 15),
                    _cell(r"\text{thought}", w, h, C_GREEN, 15),
                    _cell(r"\text{py\_call}", w, h, C_GREEN, 15),
                    _cell(r"\text{out }(-1)", w, h, C_GOLD, 15),
                    _cell(r"\text{ans}", w, h, C_GREEN, 15),
                    _cell(r"\text{eos}", w, h, C_GREEN, 15),
                ).arrange(RIGHT, buff=0.06)
                r2 = VGroup(
                    _cell(r"\text{p1 }(-1)", w, h, C_BLUE, 15),
                    _cell(r"\text{ans}", w, h, C_GREEN, 15),
                    _cell(r"\text{eos}", w, h, C_GREEN, 15),
                    _cell(r"\text{pad }(-1)", w, h, C_RED, 15),
                    _cell(r"\text{pad }(-1)", w, h, C_RED, 15),
                    _cell(r"\text{pad }(-1)", w, h, C_RED, 15),
                ).arrange(RIGHT, buff=0.06)
                mat = VGroup(r0, r1, r2).arrange(DOWN, buff=0.18).move_to([0.65, 1.05, 0])
                lbls = VGroup(
                    MathTex(r"\text{Rollout 0}:", font_size=18, color=C_SILVER).next_to(r0, LEFT, buff=0.22),
                    MathTex(r"\text{Rollout 1}:", font_size=18, color=C_SILVER).next_to(r1, LEFT, buff=0.22),
                    MathTex(r"\text{Rollout 2}:", font_size=18, color=C_SILVER).next_to(r2, LEFT, buff=0.22),
                )
                # First reveal non-pad tokens
                self.play(
                    FadeIn(lbls),
                    FadeIn(VGroup(*r0[:5])),
                    FadeIn(r1),
                    FadeIn(VGroup(*r2[:3])),
                    run_time=self.cue_time(0.75, 0.55, 1.5),
                )

            with self.microbeat("c2_1b_pad"):
                pads = VGroup(r0[5], r2[3], r2[4], r2[5])
                shape_note = MathTex(r"\texttt{inputs, targets} \in \mathbb{Z}^{B \times (\text{max\_len}-1)}", font_size=20, color=C_SILVER).next_to(mat, UP, buff=0.16)
                self.play(FadeIn(shape_note), LaggedStart(*[FadeIn(p, shift=LEFT * 0.14) for p in pads], lag_ratio=0.12), run_time=self.cue_time(0.72, 0.5, 1.4))

        with self.chapter("Three Masking Rules", "Prompt, forced tool outputs, and right-padding all map to -1.", slug="c2_ch2"):
            with self.microbeat("c2_2a_three"):
                rules = VGroup(
                    _panel(r"\text{(1) Prompt: }\texttt{[:prefix\_len-1] = -1}", C_BLUE, 17, px=0.22),
                    _panel(r"\text{(2) Tool out: }\texttt{mask[1:]==0} \to \texttt{-1}", C_GOLD, 17, px=0.22),
                    _panel(r"\text{(3) Right-pad: }\texttt{full(..., -1)}", C_RED, 17, px=0.22),
                ).arrange(RIGHT, buff=0.20).move_to([0, -1.05, 0])
                if rules.width > 12.2:
                    rules.scale_to_fit_width(12.2)
                self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.14) for r in rules], lag_ratio=0.16), run_time=self.cue_time(0.75, 0.55, 1.5))

            with self.microbeat("c2_2b_only"):
                ok_bar = _panel(r"\text{Green cells only} \;\Rightarrow\; \text{on-policy RL gradient trains solely model-sampled tokens}", C_GREEN, 19).move_to([0, -2.25, 0])
                self.play(FadeIn(ok_bar, shift=UP * 0.14), run_time=self.cue_time(0.7, 0.5, 1.4))
        self.finish(tail=0.5)


# ===========================================================================
# 11:c3 — Test-time scaling: pass@1, maj@k & verifier gap (2:29:35)
# ===========================================================================
class Step11C3(BeatScene):
    step_id = "11:c3"
    step_title = "Test-time scaling: pass@1, majority vote & verifier gap"

    NARRATION = [
        {
            "id": "c3_1a_samp",
            "narration": "At test time, spending extra compute to sample k independent reasoning chains unlocks hidden accuracy already inside the weights.",
            "pause": 0.25,
        },
        {
            "id": "c3_1b_three",
            "narration": "pass at one checks only the first chain, majority at k picks the consensus answer across k chains, and pass at k succeeds if any single chain is right.",
            "pause": 0.30,
        },
        {
            "id": "c3_2a_aime",
            "narration": "On AIME twenty twenty-four, DeepSeek R1 Zero climbs from seventy-one percent at pass at one to eighty-six point seven percent with majority voting.",
            "pause": 0.25,
        },
        {
            "id": "c3_2b_gap",
            "narration": "On NanoChat GSM8K, pass at one sits near seven point six percent while pass at eight reaches twenty-one percent, revealing a huge verifier gap that RLVR can harvest.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        with self.chapter("Sampling k Independent Chains", "pass@1 <= maj@k <= pass@k.", slug="c3_ch1"):
            with self.microbeat("c3_1a_samp"):
                self.set_header(
                    MathTex(r"\text{Test-Time Scaling: }\texttt{pass@1} \le \texttt{maj@k} \le \texttt{pass@k}", font_size=30, color=C_WHITE),
                    y=3.30,
                    run_time=self.cue_time(0.25, 0.35, 0.7),
                )
                # 3 example problems x 5 rollouts
                rows_data = [
                    ("Q1 (gold=42):", [("42", True), ("42", True), ("41", False), ("42", True), ("39", False)]),
                    ("Q2 (gold=17):", [("15", False), ("17", True), ("17", True), ("17", True), ("19", False)]),
                    ("Q3 (gold=5):", [("7", False), ("5", True), ("7", False), ("3", False), ("3", False)]),
                ]
                grid = VGroup()
                for q_lbl, items in rows_data:
                    cells = VGroup(*[_cell(val, 0.85, 0.44, C_GREEN if ok else C_RED, 17) for val, ok in items]).arrange(RIGHT, buff=0.08)
                    ql = MathTex(rf"\text{{{q_lbl}}}", font_size=18, color=C_SILVER).next_to(cells, LEFT, buff=0.20)
                    grid.add(VGroup(ql, cells))
                grid.arrange(DOWN, buff=0.16, aligned_edge=RIGHT).move_to([-1.2, 1.45, 0])
                self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.14) for r in grid], lag_ratio=0.16), run_time=self.cue_time(0.75, 0.55, 1.5))

            with self.microbeat("c3_1b_three"):
                notes = VGroup(
                    _panel(r"\texttt{pass@1}: \text{Q1 only}", C_BLUE, 17, px=0.22),
                    _panel(r"\texttt{maj@5}: \text{Q1, Q2}", C_TEAL, 17, px=0.22),
                    _panel(r"\texttt{pass@5}: \text{Q1, Q2, Q3}", C_GREEN, 17, px=0.22),
                ).arrange(DOWN, buff=0.18, aligned_edge=LEFT).move_to([3.85, 1.45, 0])
                self.play(LaggedStart(*[FadeIn(n, shift=LEFT * 0.14) for n in notes], lag_ratio=0.15), run_time=self.cue_time(0.72, 0.5, 1.4))

        with self.chapter("Real Benchmarks & Verifier Gap", "DeepSeek-R1-Zero AIME + NanoChat GSM8K.", slug="c3_ch2"):
            with self.microbeat("c3_2a_aime"):
                aime_t = MathTex(r"\textbf{DeepSeek-R1-Zero (AIME 2024)}", font_size=19, color=C_GOLD).move_to([-3.2, -0.35, 0])
                b_a1 = Rectangle(width=3.55, height=0.40, fill_color=lerp_hex("#000000", C_BLUE, 0.42), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.4)
                b_am = Rectangle(width=4.34, height=0.40, fill_color=lerp_hex("#000000", C_GREEN, 0.42), fill_opacity=1.0, stroke_color=C_GREEN, stroke_width=1.4)
                a_bars = VGroup(b_a1, b_am).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([-3.2, -1.30, 0])
                la1 = MathTex(r"\texttt{pass@1}:\; 71.0\%", font_size=16, color=C_WHITE).move_to(b_a1)
                lam = MathTex(r"\texttt{maj@k}:\; 86.7\%", font_size=16, color=C_WHITE).move_to(b_am)
                self.play(FadeIn(aime_t), GrowFromEdge(b_a1, LEFT), FadeIn(la1), GrowFromEdge(b_am, LEFT), FadeIn(lam), run_time=self.cue_time(0.75, 0.55, 1.5))

            with self.microbeat("c3_2b_gap"):
                nc_t = MathTex(r"\textbf{NanoChat d20 (GSM8K)}", font_size=19, color=C_TEAL).move_to([3.2, -0.35, 0])
                b_n1 = Rectangle(width=1.60, height=0.40, fill_color=lerp_hex("#000000", C_BLUE, 0.42), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.4)
                b_n8 = Rectangle(width=4.40, height=0.40, fill_color=lerp_hex("#000000", C_YELLOW, 0.35), fill_opacity=1.0, stroke_color=C_YELLOW, stroke_width=1.4)
                n_bars = VGroup(b_n1, b_n8).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([3.2, -1.30, 0])
                ln1 = MathTex(r"\texttt{pass@1}:\; 7.6\%", font_size=15, color=C_WHITE).move_to(b_n1)
                ln8 = MathTex(r"\texttt{pass@8}:\; 21.0\%\;(\text{verifier gap!})", font_size=15, color=C_YELLOW).move_to(b_n8)
                gap_note = _panel(r"\texttt{verifier\_gap} = \texttt{pass@k} - \texttt{maj@k} \;\Rightarrow\; \text{headroom for RLVR}", C_YELLOW, 18).move_to([0, -2.65, 0])
                self.play(FadeIn(nc_t), GrowFromEdge(b_n1, LEFT), FadeIn(ln1), GrowFromEdge(b_n8, LEFT), FadeIn(ln8), FadeIn(gap_note, shift=UP * 0.14), run_time=self.cue_time(0.78, 0.6, 1.6))
        self.finish(tail=0.5)
