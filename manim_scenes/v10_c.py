"""Lesson 10 Part C: Mid-Training History, PR #582 Ablation, Forgetting & uint16 Shards (Manim CE 0.22.1).

Four Grant Sanderson 3b1b explainer scenes matching the 4 new split steps in steps/v10.py Part C:
  - Step10C1 (10:c1): Mid-training deque stream packing vs. BOS best-fit (43c29dd~1 -> 1ddaad1)
  - Step10C2 (10:c2): PR #582 loss-masking ablation (commit 1ddaad1 bug -> 83dccc2 fix)
  - Step10C3 (10:c3): Catastrophic forgetting in 10 SFT steps (narrow vs. mixture)
  - Step10C5 (10:c5): experiment_refactor pre-packed uint16 .bin shards (65535 = ignore)
(Note: 10:c4 TaskMixture & LR reset already exists in manim_scenes/v12_c.py as Step10F3.)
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


def _seg_block(tex: str, width: float, height: float, color: str, font_size: int = 16) -> VGroup:
    rect = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, 0.30),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.4,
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
# 10:c1 — Mid-training deque stream packing vs. BOS best-fit
# ===========================================================================
class Step10C1(BeatScene):
    step_id = "10:c1"
    step_title = "Mid-training deque stream packing vs. BOS best-fit"

    NARRATION = [
        {
            "id": "c1_1a_deq",
            "narration": "Before mid-training was folded into chat SFT, the old mid train script poured every conversation into one continuous deque and sliced fixed T plus one chunks.",
            "pause": 0.25,
        },
        {
            "id": "c1_1b_mid",
            "narration": "That gave one hundred percent token utilization with zero padding, but most rows started mid-dialogue without a BOS boundary and dropped the leftover tail.",
            "pause": 0.30,
        },
        {
            "id": "c1_2a_leak",
            "narration": "Attention leaked across unrelated conversations inside the same row, and unmasked loss wasted gradient updates on user prompts.",
            "pause": 0.25,
        },
        {
            "id": "c1_2b_fold",
            "narration": "Once BOS-aligned best-fit packing arrived, Karpathy deleted the separate mid train script and unified mid-training and SFT in one file.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        with self.chapter("Legacy Deque Stream", "mid_train.py slices continuous T+1 chunks (100% util, mid-chat splits).", slug="c1_ch1"):
            with self.microbeat("c1_1a_deq"):
                self.set_header(
                    MathTex(r"\texttt{mid\_train.py}\;\text{Deque Stream vs. BOS Best-Fit}", font_size=31, color=C_WHITE),
                    y=3.30,
                    run_time=self.cue_time(0.25, 0.35, 0.7),
                )
                stream = VGroup(
                    _seg_block(r"\text{BOS + Conv A (5)}", 3.1, 0.56, C_BLUE, 17),
                    _seg_block(r"\text{BOS + Conv B (4)}", 2.5, 0.56, C_TEAL, 17),
                    _seg_block(r"\text{BOS + Conv C (5)}", 3.1, 0.56, C_PURPLE, 17),
                    _seg_block(r"\text{tail (2)}", 1.25, 0.56, C_RED, 16),
                ).arrange(RIGHT, buff=0.04).move_to([0.35, 2.05, 0])
                s_lbl = MathTex(r"\texttt{deque}:", font_size=21, color=C_SILVER).next_to(stream, LEFT, buff=0.20)
                self.play(FadeIn(s_lbl), LaggedStart(*[FadeIn(b, shift=RIGHT * 0.16) for b in stream], lag_ratio=0.12), run_time=self.cue_time(0.75, 0.55, 1.5))

            with self.microbeat("c1_1b_mid"):
                r0 = VGroup(
                    _seg_block(r"\text{BOS + Conv A (5)}", 3.1, 0.52, C_BLUE, 16),
                    _seg_block(r"\text{B[0]}", 0.62, 0.52, C_TEAL, 15),
                ).arrange(RIGHT, buff=0.03)
                r1 = VGroup(
                    _seg_block(r"\text{B[1..3] (no BOS!)}", 2.15, 0.52, C_TEAL, 15),
                    _seg_block(r"\text{BOS + C[0..2]}", 1.57, 0.52, C_PURPLE, 15),
                ).arrange(RIGHT, buff=0.03)
                drop = _seg_block(r"\text{dropped tail}", 1.85, 0.52, C_RED, 15)
                rows = VGroup(r0, r1, drop).arrange(RIGHT, buff=0.35).move_to([0, 0.75, 0])
                t0 = MathTex(r"\text{Row 0 (BOS } \checkmark\text{)}", font_size=17, color=C_GREEN).next_to(r0, UP, buff=0.10)
                t1 = MathTex(r"\text{Row 1 (mid-chat } \times\text{)}", font_size=17, color=C_GOLD).next_to(r1, UP, buff=0.10)
                t2 = MathTex(r"\text{len(buf) < T+1}", font_size=17, color=C_RED).next_to(drop, UP, buff=0.10)
                self.play(
                    LaggedStart(FadeIn(r0, shift=DOWN * 0.15), FadeIn(r1, shift=DOWN * 0.15), FadeIn(drop, shift=DOWN * 0.15), lag_ratio=0.16),
                    FadeIn(t0), FadeIn(t1), FadeIn(t2),
                    run_time=self.cue_time(0.75, 0.6, 1.6),
                )

        with self.chapter("Why Commit 1ddaad1 Deleted mid_train.py", "BOS best-fit isolates rows cleanly.", slug="c1_ch2"):
            with self.microbeat("c1_2a_leak"):
                warn = _panel(
                    r"\text{Deque flaws: cross-chat attention leak} \;+\; \text{unmasked prompt loss} \;+\; \text{dropped tail}",
                    C_RED,
                    font_size=19,
                ).move_to([0, -0.55, 0])
                self.play(FadeIn(warn, shift=UP * 0.12), run_time=self.cue_time(0.68, 0.45, 1.3))

            with self.microbeat("c1_2b_fold"):
                best = VGroup(
                    _seg_block(r"\text{BOS + Conv A}", 3.1, 0.54, C_BLUE, 16),
                    _seg_block(r"\text{BOS + Conv B}", 2.5, 0.54, C_TEAL, 16),
                    _seg_block(r"\text{BOS pad (m=0)}", 1.75, 0.54, C_GREY, 15),
                ).arrange(RIGHT, buff=0.05).move_to([0, -1.95, 0])
                b_lbl = MathTex(r"\text{BOS Best-Fit Row (}\texttt{chat\_sft.py}\text{): clean boundaries, zero crop}", font_size=19, color=C_GREEN).next_to(best, UP, buff=0.14)
                self.play(FadeIn(b_lbl), FadeIn(best, shift=UP * 0.16), run_time=self.cue_time(0.72, 0.5, 1.5))
        self.finish(tail=0.5)


# ===========================================================================
# 10:c2 — PR #582 loss-masking ablation (1ddaad1 bug -> 83dccc2 fix)
# ===========================================================================
class Step10C2(BeatScene):
    step_id = "10:c2"
    step_title = "PR #582 loss-masking ablation"

    NARRATION = [
        {
            "id": "c2_1a_bug",
            "narration": "When Karpathy deleted the separate mid train script, one copied line accidentally discarded the loss mask returned by render conversation.",
            "pause": 0.25,
        },
        {
            "id": "c2_1b_waste",
            "narration": "With unmasked targets, over eighty percent of gradient capacity in a small model went toward memorizing noisy user prompts instead of assistant replies.",
            "pause": 0.30,
        },
        {
            "id": "c2_2a_fix",
            "narration": "One month later, PR five eighty-two restored targets at mask zero to negative one, zeroing every prompt gradient in cross-entropy.",
            "pause": 0.25,
        },
        {
            "id": "c2_2b_jump",
            "narration": "On the identical run, HumanEval jumped three point eight times from three point zero five to eleven point five nine percent, while GSM8K and ARC-Easy also climbed.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        with self.chapter("Commit 1ddaad1 Bug", "ids, _ = render_conversation(...) dropped the loss mask.", slug="c2_ch1"):
            with self.microbeat("c2_1a_bug"):
                self.set_header(
                    MathTex(r"\text{PR \#582 Ablation: Restoring Completion-Only Loss Masking}", font_size=30, color=C_WHITE),
                    y=3.30,
                    run_time=self.cue_time(0.25, 0.35, 0.7),
                )
                bug_box = _panel(r"\texttt{1ddaad1 (bug):}\;\texttt{ids, \_ = render\_conversation(doc)}", C_RED, font_size=19).move_to([0, 2.25, 0])
                self.play(FadeIn(bug_box, shift=DOWN * 0.14), run_time=self.cue_time(0.68, 0.45, 1.3))

            with self.microbeat("c2_1b_waste"):
                bar_prompt = _seg_block(r"\text{Prompt noise gradients (84.6\%)}", 6.8, 0.58, C_RED, 18)
                bar_asst = _seg_block(r"\text{Asst (15.4\%)}", 1.4, 0.58, C_TEAL, 15)
                bar_unm = VGroup(bar_prompt, bar_asst).arrange(RIGHT, buff=0.04).move_to([0, 1.15, 0])
                lbl_u = MathTex(r"\text{Unmasked SFT gradient budget:}", font_size=18, color=C_SILVER).next_to(bar_unm, UP, buff=0.12).align_to(bar_unm, LEFT)
                self.play(FadeIn(lbl_u), GrowFromEdge(bar_prompt, LEFT), GrowFromEdge(bar_asst, LEFT), run_time=self.cue_time(0.75, 0.55, 1.5))

        with self.chapter("PR #582 Fix (83dccc2)", "HumanEval jumps 3.8x (3.05% -> 11.59%).", slug="c2_ch2"):
            with self.microbeat("c2_2a_fix"):
                fix_box = _panel(r"\texttt{83dccc2 (PR \#582):}\;\texttt{targets[mask[:, 1:] == 0] = -1}", C_GREEN, font_size=19).move_to([0, 0.05, 0])
                bar_mask = VGroup(
                    _seg_block(r"\text{Prompt ignored (0\% grad)}", 3.1, 0.50, C_DIM, 16),
                    _seg_block(r"\text{100\% gradient on assistant tokens}", 5.1, 0.50, C_GREEN, 17),
                ).arrange(RIGHT, buff=0.04).move_to([0, -0.75, 0])
                self.play(FadeIn(fix_box, shift=UP * 0.12), FadeIn(bar_mask, shift=UP * 0.12), run_time=self.cue_time(0.75, 0.55, 1.5))

            with self.microbeat("c2_2b_jump"):
                cards = VGroup(
                    _panel(r"\textbf{HumanEval:}\; 3.05\% \to \mathbf{11.59\%}\; (\mathbf{3.8\times})", C_YELLOW, font_size=19, px=0.26),
                    _panel(r"\textbf{GSM8K:}\; 7.88\% \to \mathbf{9.63\%}", C_TEAL, font_size=19, px=0.26),
                    _panel(r"\textbf{ARC-Easy:}\; 55.01\% \to \mathbf{58.04\%}", C_BLUE, font_size=19, px=0.26),
                ).arrange(RIGHT, buff=0.25).move_to([0, -2.15, 0])
                if cards.width > 12.2:
                    cards.scale_to_fit_width(12.2)
                self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.18) for c in cards], lag_ratio=0.18), run_time=self.cue_time(0.75, 0.55, 1.6))
        self.finish(tail=0.5)


# ===========================================================================
# 10:c3 — Catastrophic forgetting in 10 SFT steps (narrow vs. mixture)
# ===========================================================================
class Step10C3(BeatScene):
    step_id = "10:c3"
    step_title = "Catastrophic forgetting in 10 SFT steps"

    NARRATION = [
        {
            "id": "c3_1a_demo",
            "narration": "In Signal vs Hype's Mac demo, fine-tuning NanoChat for just ten steps on one single sky-blue question broke the whole assistant.",
            "pause": 0.25,
        },
        {
            "id": "c3_1b_coll",
            "narration": "Every held-out prompt, even a simple greeting, collapsed onto that one memorized sky-blue answer.",
            "pause": 0.30,
        },
        {
            "id": "c3_2a_why",
            "narration": "Shared output weights and chat-template features drift steeply toward the single target when no other examples pull back.",
            "pause": 0.25,
        },
        {
            "id": "c3_2b_mix",
            "narration": "Mixing the new question with diverse anchor examples like SmolTalk, MMLU, and GSM8K learns the new answer while holding one hundred percent accuracy on every other prompt.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        with self.chapter("10-Step Narrow SFT Collapse", "All held-out prompts collapse onto the single target.", slug="c3_ch1"):
            with self.microbeat("c3_1a_demo"):
                self.set_header(
                    MathTex(r"\text{Catastrophic Forgetting: 10 Narrow SFT Steps vs. Anchored Mixture}", font_size=29, color=C_WHITE),
                    y=3.30,
                    run_time=self.cue_time(0.25, 0.35, 0.7),
                )
                l_title = MathTex(r"\textbf{Narrow SFT (1 Q\&A, 10 steps)}", font_size=21, color=C_RED).move_to([-3.2, 2.35, 0])
                p_list = VGroup(
                    _seg_block(r"\text{P0: Sky blue?}", 2.2, 0.46, C_GOLD, 16),
                    _seg_block(r"\text{P1: Hello!}", 2.2, 0.46, C_BLUE, 16),
                    _seg_block(r"\text{P2: 2 + 2?}", 2.2, 0.46, C_BLUE, 16),
                    _seg_block(r"\text{P3..P7 (held-out)}", 2.2, 0.46, C_BLUE, 15),
                ).arrange(DOWN, buff=0.22).move_to([-4.6, 0.35, 0])
                sky_box = _panel(r"\text{``Rayleigh scattering!''}", C_RED, font_size=18, px=0.24).move_to([-1.45, 0.35, 0])
                self.play(FadeIn(l_title), LaggedStart(*[FadeIn(p, shift=RIGHT * 0.14) for p in p_list], lag_ratio=0.10), FadeIn(sky_box), run_time=self.cue_time(0.75, 0.55, 1.5))

            with self.microbeat("c3_1b_coll"):
                red_arrows = VGroup(
                    *[Arrow(p.get_right() + RIGHT * 0.04, sky_box.get_left() + LEFT * 0.04, color=C_RED, stroke_width=2.0, buff=0.05) for p in p_list]
                )
                coll_stat = _panel(r"\text{Held-out acc: } 100\% \to \mathbf{14.3\%}\; (\text{collapse!})", C_RED, font_size=18, px=0.24).move_to([-3.2, -1.85, 0])
                self.play(LaggedStart(*[GrowArrow(a) for a in red_arrows], lag_ratio=0.14), FadeIn(coll_stat, shift=UP * 0.12), run_time=self.cue_time(0.75, 0.55, 1.5))

        with self.chapter("Anchored Mixture Fix", "Mix new Q&A with diverse anchors (SmolTalk + MMLU + GSM8K).", slug="c3_ch2"):
            with self.microbeat("c3_2a_why"):
                div = DashedLine([0.2, 2.55, 0], [0.2, -2.55, 0], color=C_DIM, stroke_width=1.6)
                why_note = MathTex(r"\text{Shared chat features drift unless anchors pull back}", font_size=19, color=C_GOLD).move_to([0, -2.95, 0])
                self.play(Create(div), Write(why_note), run_time=self.cue_time(0.68, 0.45, 1.3))

            with self.microbeat("c3_2b_mix"):
                r_title = MathTex(r"\textbf{Anchored Mixture (New + Anchors)}", font_size=21, color=C_GREEN).move_to([3.4, 2.35, 0])
                r_p = VGroup(
                    _seg_block(r"\text{P0: Sky blue?}", 2.0, 0.46, C_GOLD, 16),
                    _seg_block(r"\text{P1: Hello!}", 2.0, 0.46, C_TEAL, 16),
                    _seg_block(r"\text{P2: 2 + 2?}", 2.0, 0.46, C_TEAL, 16),
                    _seg_block(r"\text{P3..P7}", 2.0, 0.46, C_TEAL, 16),
                ).arrange(DOWN, buff=0.22).move_to([1.75, 0.35, 0])
                r_a = VGroup(
                    _seg_block(r"\text{Rayleigh (new!)}", 2.1, 0.46, C_GOLD, 16),
                    _seg_block(r"\text{Hi there!}", 2.1, 0.46, C_GREEN, 16),
                    _seg_block(r"\text{4}", 2.1, 0.46, C_GREEN, 16),
                    _seg_block(r"\text{A3..A7 intact}", 2.1, 0.46, C_GREEN, 15),
                ).arrange(DOWN, buff=0.22).move_to([4.85, 0.35, 0])
                ok_arrows = VGroup(
                    *[Arrow(r_p[i].get_right(), r_a[i].get_left(), color=C_GOLD if i == 0 else C_GREEN, stroke_width=2.0, buff=0.08) for i in range(4)]
                )
                ok_stat = _panel(r"\text{New Q\&A } \checkmark \;\cdot\; \text{Held-out acc: } \mathbf{100\%}", C_GREEN, font_size=18, px=0.24).move_to([3.4, -1.85, 0])
                self.play(FadeIn(r_title), FadeIn(r_p), FadeIn(r_a), LaggedStart(*[GrowArrow(a) for a in ok_arrows], lag_ratio=0.12), FadeIn(ok_stat, shift=UP * 0.12), run_time=self.cue_time(0.78, 0.6, 1.6))
        self.finish(tail=0.5)


# ===========================================================================
# 10:c5 — experiment_refactor pre-packed uint16 .bin shards (65535 = ignore)
# ===========================================================================
class Step10C5(BeatScene):
    step_id = "10:c5"
    step_title = "experiment_refactor pre-packed uint16 .bin shards"

    NARRATION = [
        {
            "id": "c5_1a_off",
            "narration": "In Karpathy's September twenty twenty-six experiment refactor branch, chat prepare moves all tokenization and BOS best-fit packing offline before training begins.",
            "pause": 0.25,
        },
        {
            "id": "c5_1b_bin",
            "narration": "Each row writes T input IDs and T target IDs into a flat little-endian unsigned sixteen-bit binary shard, shrinking chat train to just two hundred sixteen lines.",
            "pause": 0.30,
        },
        {
            "id": "c5_2a_sen",
            "narration": "Because unsigned sixteen-bit integers cannot store negative one, the sentinel sixty-five thousand five hundred thirty-five marks every masked target.",
            "pause": 0.25,
        },
        {
            "id": "c5_2b_dec",
            "narration": "The loader asserts that no real vocabulary token collides with sixty-five thousand five hundred thirty-five, then decodes that sentinel straight back to negative one for cross-entropy.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        with self.chapter("Offline uint16 Binary Shards", "chat_prepare.py packs (inputs, targets) offline -> 216-LOC chat_train.py.", slug="c5_ch1"):
            with self.microbeat("c5_1a_off"):
                self.set_header(
                    MathTex(r"\texttt{experiment\_refactor}:\; \texttt{uint16 .bin}\;\text{Shards}\; (65535 = \text{ignore})", font_size=29, color=C_WHITE),
                    y=3.30,
                    run_time=self.cue_time(0.25, 0.35, 0.7),
                )
                pipe = VGroup(
                    _panel(r"\text{Raw chats}", C_BLUE, 19),
                    _panel(r"\texttt{chat\_prepare.py}\;(\text{offline})", C_TEAL, 19),
                    _panel(r"\texttt{shard.bin}\;(\texttt{<H})", C_GOLD, 19),
                    _panel(r"\texttt{chat\_train.py}\;(216\text{ LOC})", C_GREEN, 19),
                ).arrange(RIGHT, buff=0.55).move_to([0, 2.05, 0])
                if pipe.width > 12.2:
                    pipe.scale_to_fit_width(12.2)
                p_arrs = VGroup(*[Arrow(pipe[i].get_right(), pipe[i + 1].get_left(), color=C_SILVER, stroke_width=1.8, buff=0.06) for i in range(3)])
                self.play(LaggedStart(*[FadeIn(p, shift=RIGHT * 0.14) for p in pipe], lag_ratio=0.14), LaggedStart(*[GrowArrow(a) for a in p_arrs], lag_ratio=0.14), run_time=self.cue_time(0.75, 0.55, 1.5))

            with self.microbeat("c5_1b_bin"):
                in_cells = VGroup(
                    _seg_block(r"0", 0.95, 0.52, C_BLUE, 17),
                    _seg_block(r"12", 0.95, 0.52, C_BLUE, 17),
                    _seg_block(r"45", 0.95, 0.52, C_BLUE, 17),
                    _seg_block(r"16", 0.95, 0.52, C_BLUE, 17),
                    _seg_block(r"88", 0.95, 0.52, C_BLUE, 17),
                ).arrange(RIGHT, buff=0.04)
                tg_cells = VGroup(
                    _seg_block(r"65535", 0.95, 0.52, C_RED, 16),
                    _seg_block(r"65535", 0.95, 0.52, C_RED, 16),
                    _seg_block(r"65535", 0.95, 0.52, C_RED, 16),
                    _seg_block(r"88", 0.95, 0.52, C_GREEN, 17),
                    _seg_block(r"23", 0.95, 0.52, C_GREEN, 17),
                ).arrange(RIGHT, buff=0.04)
                row_bin = VGroup(in_cells, tg_cells).arrange(RIGHT, buff=0.22).move_to([0, 0.45, 0])
                l_in = MathTex(r"\texttt{inputs}\;(T \times 2\text{B})", font_size=18, color=C_BLUE).next_to(in_cells, UP, buff=0.12)
                l_tg = MathTex(r"\texttt{targets}\;(T \times 2\text{B})", font_size=18, color=C_GOLD).next_to(tg_cells, UP, buff=0.12)
                stride = MathTex(r"\text{row stride} = 4T\text{ bytes (little-endian }\texttt{uint16}\text{)}", font_size=18, color=C_SILVER).next_to(row_bin, DOWN, buff=0.16)
                self.play(FadeIn(l_in), FadeIn(l_tg), FadeIn(row_bin, shift=UP * 0.14), FadeIn(stride), run_time=self.cue_time(0.75, 0.55, 1.5))

        with self.chapter("Sentinel 65535 -> -1", "Unsigned uint16 maps ignore_index via 65535.", slug="c5_ch2"):
            with self.microbeat("c5_2a_sen"):
                sen_box = _panel(r"\texttt{uint16}\in [0,\,65535] \;\Rightarrow\; \texttt{IGNORE\_UINT16} = \mathbf{65535}\;(\texttt{0xFFFF})", C_RED, font_size=19).move_to([0, -1.05, 0])
                self.play(FadeIn(sen_box, shift=UP * 0.12), run_time=self.cue_time(0.68, 0.45, 1.3))

            with self.microbeat("c5_2b_dec"):
                dec = VGroup(
                    _panel(r"\text{Assert } 0 \le v < 65535", C_GOLD, font_size=18, px=0.24),
                    _panel(r"\text{Unpack: } 65535 \to \mathbf{-1}", C_GREEN, font_size=18, px=0.24),
                    _panel(r"\texttt{F.cross\_entropy(..., ignore\_index=-1)}", C_TEAL, font_size=18, px=0.24),
                ).arrange(RIGHT, buff=0.32).move_to([0, -2.25, 0])
                if dec.width > 12.2:
                    dec.scale_to_fit_width(12.2)
                d_arr = VGroup(
                    Arrow(dec[0].get_right(), dec[1].get_left(), color=C_SILVER, stroke_width=1.8, buff=0.05),
                    Arrow(dec[1].get_right(), dec[2].get_left(), color=C_SILVER, stroke_width=1.8, buff=0.05),
                )
                self.play(LaggedStart(*[FadeIn(d, shift=UP * 0.14) for d in dec], lag_ratio=0.15), GrowArrow(d_arr[0]), GrowArrow(d_arr[1]), run_time=self.cue_time(0.75, 0.55, 1.5))
        self.finish(tail=0.5)
