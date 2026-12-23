"""Track 1 (v11) Part D: Era 4 Paired Attention, MTP, Bigram Hash & Hyperconnections (3b1b Manim CE 0.22.1).

Seven scenes matching Track 1 (v11) Part D (#49-#83, 2.17m -> 1.33m) in steps/v11.py:
  - Step11D1 (11:d1): Partial Key Offset
  - Step11D2 (11:d2): Multi-Token Prediction (MTP) & 2/3-Step Embed Untying
  - Step11D3 (11:d3): Asymmetric Logit Rescaling & Gated VE / Skip Mixing
  - Step11D4 (11:d4): Paired Head Attention
  - Step11D5 (11:d5): Bigram Hash Embedding + Sign Trick
  - Step11D6 (11:d6): Partitioned Hyperconnections (Single Saved-Activation Residual)
  - Step11D7 (11:d7): Paired-Head Muon Orthogonalization
"""
from __future__ import annotations

import math
import numpy as np
from manim import (
    BLACK,
    DOWN,
    LEFT,
    RIGHT,
    UP,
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
    VGroup,
    smooth,
)

from style_3b1b import (
    AttentionGrid,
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
    C_TEAL_D,
    C_WHITE,
    C_YELLOW,
    lerp_hex,
    make_brackets,
    make_embedding_table,
    make_gate_box,
    make_numeric_vector,
    make_token_chip,
)


def _code_box(
    tex: str,
    color: str = C_TEAL,
    font_size: int = 23,
    pad_x: float = 0.40,
    pad_y: float = 0.24,
    fill_mix: float = 0.12,
    text_color: str | None = None,
) -> VGroup:
    """Sharp-corner 3b1b formula/code callout frame with unified MathTex typography."""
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


def _yellow_pill(tex: str, font_size: int = 20, pad_x: float = 0.28, pad_y: float = 0.16) -> VGroup:
    """High-contrast black MathTex on sharp-corner yellow fill."""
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


def _code_panel(
    lines: list[tuple[str, str]],
    border_color: str = C_TEAL,
    font_size: int = 20,
    buff: float = 0.15,
    pad_x: float = 0.50,
    pad_y: float = 0.36,
) -> VGroup:
    """Sharp-corner multi-line MathTex code panel."""
    rows = VGroup(*[MathTex(tex, font_size=font_size, color=col) for tex, col in lines])
    rows.arrange(DOWN, aligned_edge=LEFT, buff=buff)
    frame = Rectangle(
        width=rows.width + pad_x,
        height=rows.height + pad_y,
        fill_color=lerp_hex("#000000", border_color, 0.09),
        fill_opacity=1.0,
        stroke_color=border_color,
        stroke_width=1.5,
    ).move_to(rows)
    grp = VGroup(frame, rows)
    grp.frame = frame
    grp.rows = rows
    return grp


def _speed_bar(
    title_tex: str,
    old_label: str,
    new_label: str,
    old_val: float,
    new_val: float,
    old_color: str = C_RED,
    new_color: str = C_TEAL,
    max_w: float = 4.6,
) -> VGroup:
    """Compact sharp-corner before/after wallclock comparison bars."""
    hdr = MathTex(title_tex, font_size=22, color=C_WHITE)
    top_v = max(old_val, new_val, 1e-6)
    w_old = max(0.55, max_w * (old_val / top_v))
    w_new = max(0.55, max_w * (new_val / top_v))

    r_old = Rectangle(
        width=w_old,
        height=0.36,
        fill_color=lerp_hex("#000000", old_color, 0.35),
        fill_opacity=1.0,
        stroke_color=old_color,
        stroke_width=1.5,
    )
    r_new = Rectangle(
        width=w_new,
        height=0.36,
        fill_color=lerp_hex("#000000", new_color, 0.42),
        fill_opacity=1.0,
        stroke_color=new_color,
        stroke_width=1.7,
    )
    r_new.next_to(r_old, DOWN, buff=0.16).align_to(r_old, LEFT)

    t_old = MathTex(old_label, font_size=19, color=C_WHITE).next_to(r_old, RIGHT, buff=0.20)
    t_new = MathTex(new_label, font_size=19, color=new_color).next_to(r_new, RIGHT, buff=0.20)

    bars = VGroup(r_old, t_old, r_new, t_new)
    hdr.next_to(bars, UP, buff=0.18).align_to(r_old, LEFT)
    grp = VGroup(hdr, bars)
    grp.r_old = r_old
    grp.r_new = r_new
    return grp


# ===========================================================================
# 11:d1 - Partial Key Offset
# ===========================================================================
class Step11D1(BeatScene):
    step_id = "13:d1"
    step_title = "Partial Key Offset"

    NARRATION = [
        # Chapter 1: Single-Token Key Blindness
        {
            "id": "d1_1a_problem",
            "narration": "In standard causal attention, every key vector describes only its own token, so the word york looks identical after new or old.",
            "pause": 0.25,
        },
        {
            "id": "d1_1b_split",
            "narration": "Record forty nine splits each key along its head dimension into two equal halves, leaving the first half anchored to token t.",
            "pause": 0.25,
        },
        {
            "id": "d1_1c_idea",
            "narration": "Shifting the second half forward by one token lets each key carry both the current token and its immediate predecessor.",
            "pause": 0.35,
        },
        # Chapter 2: Causal Right-Shift on Half the Channels
        {
            "id": "d1_2a_grid",
            "narration": "Picture four consecutive key columns where blue cells hold the first half of channels and teal cells hold the second half.",
            "pause": 0.25,
        },
        {
            "id": "d1_2b_slide",
            "narration": "Slide every teal block one slot to the right, drop the overflow at the end, and insert a clean zero block at position zero.",
            "pause": 0.25,
        },
        {
            "id": "d1_2c_causal",
            "narration": "Because information moves strictly forward in time, changing the final token never touches any earlier key column.",
            "pause": 0.35,
        },
        # Chapter 3: Two-Token Phrase Matching in One Lookup
        {
            "id": "d1_3a_query",
            "narration": "Now a single query splits naturally into a current token probe and a previous token probe aligned with those two key halves.",
            "pause": 0.25,
        },
        {
            "id": "d1_3b_dot",
            "narration": "Their dot product sums both matches at once, so new york lights up strongly while old york scores only half as high.",
            "pause": 0.25,
        },
        {
            "id": "d1_3c_free",
            "narration": "Keeping the first half unshifted preserves single token retrieval while the shifted half adds bigram matching at zero extra parameters.",
            "pause": 0.35,
        },
        # Chapter 4: Four-Line PyTorch Slice and Record #49
        {
            "id": "d1_4a_code",
            "narration": "In PyTorch, apply partial key offset slices k at D over two and prepends a single zero frame along the time dimension.",
            "pause": 0.25,
        },
        {
            "id": "d1_4b_shape",
            "narration": "Concatenating the unshifted and shifted halves along the last axis restores the exact shape B by T by H by D.",
            "pause": 0.25,
        },
        {
            "id": "d1_4c_record",
            "narration": "That four line slice dropped training time from two point one seven zero minutes to two point one four six, opening Era four.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Single-Token Key Blindness
        # -------------------------------------------------------------------
        with self.chapter(
            "Single-Token Key Blindness",
            "Standard keys encode only token t, so splitting channels prepares a 2-token key.",
            slug="ch1_blindness",
        ):
            with self.microbeat("d1_1a_problem"):
                hdr1 = MathTex(r"\text{Partial Key Offset: 2-Token Keys in One Hop}", font_size=32, color=C_BLUE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))
                self.set_shape_badge(r"k \in \mathbb{R}^{B \times T \times H \times D}", color=C_GREY, run_time=0.18)

                tok_names = ["the", "new", "york", "times"]
                chips = VGroup()
                for i, w in enumerate(tok_names):
                    col = C_YELLOW if i == 2 else (C_TEAL if i == 1 else C_BLUE)
                    chips.add(make_token_chip(w, rf"t={i}", color=col, width=1.18, height=0.46))
                chips.arrange(RIGHT, buff=0.42).move_to([-1.85, 1.72, 0.0])

                k_boxes = VGroup()
                for i in range(4):
                    col = C_YELLOW if i == 2 else C_BLUE
                    b = Rectangle(
                        width=1.08,
                        height=0.92,
                        fill_color=lerp_hex("#000000", col, 0.20),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.6,
                    )
                    lbl = MathTex(rf"k_{i}", font_size=24, color=C_WHITE).move_to(b)
                    g = VGroup(b, lbl).next_to(chips[i], DOWN, buff=0.34)
                    k_boxes.add(g)

                ambig_box = _code_box(
                    r"\text{``new york'' vs ``old york'': same } k_2!",
                    color=C_RED,
                    font_size=20,
                    pad_x=0.34,
                    pad_y=0.22,
                ).move_to([3.55, 1.05, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=UP * 0.08) for c in chips], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(k, shift=UP * 0.08) for k in k_boxes], lag_ratio=0.10),
                    FadeIn(ambig_box, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.75, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d1_1b_split"):
                split_lines = VGroup()
                top_tags = VGroup()
                bot_tags = VGroup()
                for i in range(4):
                    box_rect = k_boxes[i][0]
                    mid_l = box_rect.get_left()
                    mid_r = box_rect.get_right()
                    d_line = DashedLine(mid_l, mid_r, color=C_YELLOW, stroke_width=2.0)
                    split_lines.add(d_line)
                    t_top = MathTex(rf"a_{i}", font_size=19, color=C_BLUE).move_to(box_rect.get_center() + UP * 0.22)
                    t_bot = MathTex(rf"b_{i}", font_size=19, color=C_TEAL).move_to(box_rect.get_center() + DOWN * 0.22)
                    top_tags.add(t_top)
                    bot_tags.add(t_bot)

                half_note = VGroup(
                    MathTex(r"[:D/2]\; \text{stays at } t", font_size=21, color=C_BLUE),
                    MathTex(r"[D/2:]\; \text{shifts from } t-1", font_size=21, color=C_TEAL),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([3.55, -0.25, 0.0])

                self.play(
                    FadeOut(*[k[1] for k in k_boxes]),
                    LaggedStart(*[Create(dl) for dl in split_lines], lag_ratio=0.08),
                    FadeIn(top_tags, bot_tags),
                    FadeIn(half_note, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d1_1c_idea"):
                shift_arcs = VGroup()
                for i in range(3):
                    arc = CurvedArrow(
                        k_boxes[i][0].get_bottom() + DOWN * 0.05,
                        k_boxes[i + 1][0].get_bottom() + DOWN * 0.05,
                        angle=0.55,
                        color=C_TEAL,
                        stroke_width=2.1,
                        tip_length=0.14,
                    )
                    shift_arcs.add(arc)

                rule_box = _code_box(
                    r"k'_t = \big[\, k_t[:D/2],\; k_{t-1}[D/2:] \,\big]",
                    color=C_YELLOW,
                    font_size=23,
                    pad_x=0.40,
                    pad_y=0.24,
                ).move_to([0.0, -2.05, 0.0])

                self.play(
                    LaggedStart(*[Create(a) for a in shift_arcs], lag_ratio=0.14),
                    FadeIn(rule_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            ch1_all = VGroup(
                chips, k_boxes, ambig_box, split_lines, top_tags, bot_tags,
                half_note, shift_arcs, rule_box,
            )

        # -------------------------------------------------------------------
        # CHAPTER 2: Causal Right-Shift on Half the Channels
        # -------------------------------------------------------------------
        with self.chapter(
            "Causal Right-Shift on Half the Channels",
            "Right-shifting k[..., D/2:] by 1 with zero padding at t=0 preserves strict causality.",
            slug="ch2_causal_shift",
        ):
            with self.microbeat("d1_2a_grid"):
                hdr2 = MathTex(r"\text{Causal Channel Shift Along } \texttt{dim=1}", font_size=32, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                col_xs = [-3.15, -1.25, 0.65, 2.55]
                col_hdrs = VGroup(*[
                    MathTex(rf"t={i}", font_size=22, color=C_SILVER).move_to([col_xs[i], 1.85, 0.0])
                    for i in range(4)
                ])
                row_lbls = VGroup(
                    MathTex(r"[:D/2]", font_size=21, color=C_BLUE).move_to([-4.75, 0.92, 0.0]),
                    MathTex(r"[D/2:]", font_size=21, color=C_TEAL).move_to([-4.75, -0.18, 0.0]),
                )

                top_blocks = VGroup()
                bot_blocks = VGroup()
                for i, x in enumerate(col_xs):
                    rt = Rectangle(
                        width=1.42, height=0.80,
                        fill_color=lerp_hex("#000000", C_BLUE, 0.28),
                        fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.6,
                    ).move_to([x, 0.92, 0.0])
                    tt = MathTex(rf"A_{i}", font_size=24, color=C_WHITE).move_to(rt)
                    top_blocks.add(VGroup(rt, tt))

                    rb = Rectangle(
                        width=1.42, height=0.80,
                        fill_color=lerp_hex("#000000", C_TEAL, 0.28),
                        fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.6,
                    ).move_to([x, -0.18, 0.0])
                    tb = MathTex(rf"B_{i}", font_size=24, color=C_WHITE).move_to(rb)
                    bot_blocks.add(VGroup(rb, tb))

                self.play(
                    FadeOut(ch1_all),
                    FadeIn(col_hdrs, row_lbls),
                    LaggedStart(*[FadeIn(b, shift=UP * 0.08) for b in top_blocks], lag_ratio=0.08),
                    LaggedStart(*[FadeIn(b, shift=UP * 0.08) for b in bot_blocks], lag_ratio=0.08),
                    run_time=self.cue_time(0.75, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d1_2b_slide"):
                zero_rect = Rectangle(
                    width=1.42, height=0.80,
                    fill_color=lerp_hex("#000000", C_GREY, 0.24),
                    fill_opacity=1.0, stroke_color=C_YELLOW, stroke_width=1.8,
                ).move_to([col_xs[0], -0.18, 0.0])
                zero_txt = MathTex(r"\mathbf{0}", font_size=26, color=C_YELLOW).move_to(zero_rect)
                zero_blk = VGroup(zero_rect, zero_txt)

                drop_lbl = MathTex(r"\text{dropped}", font_size=18, color=C_RED).move_to([4.65, -0.18, 0.0])
                pad_note = MathTex(r"\text{zero pad at } t=0", font_size=19, color=C_YELLOW).next_to(zero_blk, DOWN, buff=0.16)

                self.play(
                    bot_blocks[0].animate.move_to([col_xs[1], -0.18, 0.0]),
                    bot_blocks[1].animate.move_to([col_xs[2], -0.18, 0.0]),
                    bot_blocks[2].animate.move_to([col_xs[3], -0.18, 0.0]),
                    bot_blocks[3].animate.move_to([4.65, -0.18, 0.0]).set_opacity(0.22),
                    FadeIn(zero_blk, shift=RIGHT * 0.25),
                    FadeIn(drop_lbl, pad_note),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("d1_2c_causal"):
                mut_badge = _code_box(r"k_{3} \leftarrow k_{3} + 99", color=C_RED, font_size=21, pad_x=0.30, pad_y=0.18)
                mut_badge.move_to([col_xs[3], -1.65, 0.0])

                shield_box = Rectangle(
                    width=5.60, height=2.20,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.07),
                    fill_opacity=1.0, stroke_color=C_GREEN, stroke_width=2.0,
                ).move_to([-1.25, 0.37, 0.0])
                shield_lbl = MathTex(
                    r"\text{Strictly causal: } t \in \{0,1,2\} \text{ unchanged}",
                    font_size=21, color=C_GREEN,
                ).move_to([-1.25, -1.65, 0.0])

                self.play(
                    Create(shield_box),
                    FadeIn(shield_lbl, shift=UP * 0.08),
                    FadeIn(mut_badge, shift=UP * 0.08),
                    top_blocks[3][0].animate.set_stroke(C_RED, width=2.4),
                    run_time=self.cue_time(0.75, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            ch2_all = VGroup(
                col_hdrs, row_lbls, top_blocks, bot_blocks, zero_blk,
                drop_lbl, pad_note, mut_badge, shield_box, shield_lbl,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: Two-Token Phrase Matching in One Dot Product
        # -------------------------------------------------------------------
        with self.chapter(
            "Two-Token Phrase Matching",
            "One dot product matches both current token (first half) and previous token (second half).",
            slug="ch3_phrase_match",
        ):
            with self.microbeat("d1_3a_query"):
                hdr3 = MathTex(r"\text{One Dot Product Matches a 2-Token Phrase}", font_size=32, color=C_YELLOW)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                q_top = Rectangle(
                    width=1.85, height=0.72,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.25), fill_opacity=1.0,
                    stroke_color=C_GOLD, stroke_width=1.7,
                ).move_to([-4.25, 0.85, 0.0])
                q_top_t = MathTex(r"q_{\text{cur}}\; (\text{``york''})", font_size=20, color=C_WHITE).move_to(q_top)

                q_bot = Rectangle(
                    width=1.85, height=0.72,
                    fill_color=lerp_hex("#000000", C_YELLOW, 0.22), fill_opacity=1.0,
                    stroke_color=C_YELLOW, stroke_width=1.7,
                ).move_to([-4.25, -0.05, 0.0])
                q_bot_t = MathTex(r"q_{\text{prev}}\; (\text{``new''})", font_size=20, color=C_YELLOW).move_to(q_bot)
                q_grp = VGroup(q_top, q_top_t, q_bot, q_bot_t)
                q_hdr = MathTex(r"\text{Query } q_m", font_size=23, color=C_GOLD).next_to(q_grp, UP, buff=0.18)

                # Two candidate keys: "new york" vs "old york"
                k1_top = Rectangle(
                    width=1.95, height=0.72,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.26), fill_opacity=1.0,
                    stroke_color=C_BLUE, stroke_width=1.6,
                ).move_to([-0.55, 0.85, 0.0])
                k1_top_t = MathTex(r"k_t:\; \text{``york''}", font_size=20, color=C_WHITE).move_to(k1_top)
                k1_bot = Rectangle(
                    width=1.95, height=0.72,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.30), fill_opacity=1.0,
                    stroke_color=C_TEAL, stroke_width=1.6,
                ).move_to([-0.55, -0.05, 0.0])
                k1_bot_t = MathTex(r"k_{t-1}:\; \text{``new''}", font_size=20, color=C_TEAL).move_to(k1_bot)
                k1_grp = VGroup(k1_top, k1_top_t, k1_bot, k1_bot_t)
                k1_hdr = MathTex(r"\text{``new york''}", font_size=22, color=C_GREEN).next_to(k1_grp, UP, buff=0.18)

                k2_top = Rectangle(
                    width=1.95, height=0.72,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.26), fill_opacity=1.0,
                    stroke_color=C_BLUE, stroke_width=1.6,
                ).move_to([2.45, 0.85, 0.0])
                k2_top_t = MathTex(r"k_t:\; \text{``york''}", font_size=20, color=C_WHITE).move_to(k2_top)
                k2_bot = Rectangle(
                    width=1.95, height=0.72,
                    fill_color=lerp_hex("#000000", C_RED, 0.20), fill_opacity=1.0,
                    stroke_color=C_RED, stroke_width=1.6,
                ).move_to([2.45, -0.05, 0.0])
                k2_bot_t = MathTex(r"k_{t-1}:\; \text{``old''}", font_size=20, color=C_RED).move_to(k2_bot)
                k2_grp = VGroup(k2_top, k2_top_t, k2_bot, k2_bot_t)
                k2_hdr = MathTex(r"\text{``old york''}", font_size=22, color=C_RED).next_to(k2_grp, UP, buff=0.18)

                self.play(
                    FadeOut(ch2_all),
                    FadeIn(q_grp, q_hdr, shift=RIGHT * 0.10),
                    FadeIn(k1_grp, k1_hdr, k2_grp, k2_hdr, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.75, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d1_3b_dot"):
                dot_eq = _code_box(
                    r"q_m \cdot k'_t = \langle q_{\text{cur}}, k_t \rangle + \langle q_{\text{prev}}, k_{t-1} \rangle",
                    color=C_YELLOW, font_size=22, pad_x=0.36, pad_y=0.20,
                ).move_to([-0.50, -1.25, 0.0])

                bar_ny = Rectangle(
                    width=2.10, height=0.34,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.50), fill_opacity=1.0,
                    stroke_color=C_GREEN, stroke_width=1.7,
                ).move_to([-0.55, -2.18, 0.0])
                lbl_ny = MathTex(r"+1.0 + 1.0 = +2.0", font_size=19, color=C_GREEN).next_to(bar_ny, DOWN, buff=0.10)

                bar_oy = Rectangle(
                    width=1.05, height=0.34,
                    fill_color=lerp_hex("#000000", C_RED, 0.35), fill_opacity=1.0,
                    stroke_color=C_RED, stroke_width=1.5,
                ).move_to([2.45, -2.18, 0.0])
                lbl_oy = MathTex(r"+1.0 + 0.0 = +1.0", font_size=19, color=C_RED).next_to(bar_oy, DOWN, buff=0.10)

                self.play(
                    FadeIn(dot_eq, shift=UP * 0.08),
                    GrowFromEdge(bar_ny, LEFT),
                    GrowFromEdge(bar_oy, LEFT),
                    FadeIn(lbl_ny, lbl_oy),
                    run_time=self.cue_time(0.78, lo=0.32, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("d1_3c_free"):
                free_box = VGroup(
                    MathTex(r"\text{0 extra params}", font_size=21, color=C_TEAL),
                    MathTex(r"\text{0 extra FLOPs}", font_size=21, color=C_TEAL),
                    MathTex(r"\text{1-hop bigrams}", font_size=21, color=C_YELLOW),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([4.75, 0.35, 0.0])
                free_frame = Rectangle(
                    width=free_box.width + 0.38, height=free_box.height + 0.34,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.10), fill_opacity=1.0,
                    stroke_color=C_TEAL, stroke_width=1.5,
                ).move_to(free_box)

                self.play(
                    FadeIn(free_frame, free_box, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.45),
                    rate_func=smooth,
                )

            ch3_all = VGroup(
                q_grp, q_hdr, k1_grp, k1_hdr, k2_grp, k2_hdr,
                dot_eq, bar_ny, lbl_ny, bar_oy, lbl_oy, free_frame, free_box,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Four-Line PyTorch Slice and Record #49
        # -------------------------------------------------------------------
        with self.chapter(
            "Four-Line Slice and Record #49",
            "Four lines of pure tensor slicing cut GPT-2 speedrun time from 2.170m to 2.146m.",
            slug="ch4_code_record",
        ):
            with self.microbeat("d1_4a_code"):
                hdr4 = MathTex(r"\texttt{apply\_partial\_key\_offset(k)}", font_size=31, color=C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                code_box = _code_panel(
                    [
                        (r"\texttt{half = k.size(-1) // 2}", C_SILVER),
                        (r"\texttt{k\_stay = k[..., :half]}", C_BLUE),
                        (r"\texttt{pad = torch.zeros\_like(k[:, :1, :, half:])}", C_YELLOW),
                        (r"\texttt{k\_shift = torch.cat([pad, k[:, :-1, :, half:]], dim=1)}", C_TEAL),
                        (r"\texttt{return torch.cat([k\_stay, k\_shift], dim=-1)}", C_GREEN),
                    ],
                    border_color=C_TEAL,
                    font_size=21,
                ).move_to([0.0, 1.25, 0.0])

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(code_box.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.08) for ln in code_box.rows[:4]], lag_ratio=0.12),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d1_4b_shape"):
                shape_flow = _code_box(
                    r"(B, T, H, D) \;\to\; (B, T, H, D/2) \oplus (B, T, H, D/2) \;\to\; (B, T, H, D)",
                    color=C_BLUE, font_size=20, pad_x=0.34, pad_y=0.20,
                ).move_to([0.0, -0.42, 0.0])

                self.play(
                    FadeIn(code_box.rows[4], shift=RIGHT * 0.08),
                    FadeIn(shape_flow, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("d1_4c_record"):
                spd = _speed_bar(
                    r"\text{Record \#49 (@classiclarryd)}",
                    r"2.170\text{m (standard keys)}",
                    r"2.146\text{m (partial key offset)}",
                    2.170,
                    2.146,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=3.6,
                ).move_to([-1.55, -1.95, 0.0])

                pill = _yellow_pill(r"-24\text{ ms} \;\;|\;\; \text{Zero-Param Bigram Keys}", font_size=19)
                pill.move_to([3.55, -1.85, 0.0])

                self.play(
                    FadeIn(spd, shift=UP * 0.08),
                    FadeIn(pill, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:d2 - Multi-Token Prediction (MTP) & 2/3-Step Embed Untying
# ===========================================================================
class Step11D2(BeatScene):
    step_id = "13:d2"
    step_title = "Multi-Token Prediction (MTP) & 2/3-Step Embed Untying"

    NARRATION = [
        # Chapter 1: Predicting Two Steps Ahead With One Head
        {
            "id": "d2_1a_banner",
            "narration": "Record fifty three broke the two minute barrier by pairing lightweight multi token prediction with delayed embedding untying.",
            "pause": 0.25,
        },
        {
            "id": "d2_1b_ntp",
            "narration": "Standard next token loss compares every logit vector at position t against the immediate target token at t plus one.",
            "pause": 0.25,
        },
        {
            "id": "d2_1c_t2",
            "narration": "Multi token prediction reuses the exact same language model head to score logits at t against targets two steps ahead.",
            "pause": 0.35,
        },
        # Chapter 2: Linearly Decaying MTP Weight Schedule
        {
            "id": "d2_2a_axes",
            "narration": "We combine both objectives as next token loss plus w sub mtp times the t plus two cross entropy loss.",
            "pause": 0.25,
        },
        {
            "id": "d2_2b_ramp",
            "narration": "That auxiliary weight decays linearly from zero point five at step zero down to exactly zero by the end of training.",
            "pause": 0.25,
        },
        {
            "id": "d2_2c_why",
            "narration": "Strong early supervision builds lookahead features in the trunk, while decaying to zero keeps final predictions sharp on t plus one.",
            "pause": 0.35,
        },
        # Chapter 3: Two-Thirds Tied, Then Cleanly Untied
        {
            "id": "d2_3a_tied",
            "narration": "During the first two thirds of training, the input embedding and output head share one physical weight matrix for faster alignment.",
            "pause": 0.25,
        },
        {
            "id": "d2_3b_split",
            "narration": "Once training crosses two thirds of total steps, we detach and clone the head weight into an independent embedding parameter.",
            "pause": 0.25,
        },
        {
            "id": "d2_3c_diverge",
            "narration": "From that exact handoff onward, both matrices start identical and then specialize cleanly for reading inputs versus predicting logits.",
            "pause": 0.35,
        },
        # Chapter 4: Three Functions and Breaking Two Minutes
        {
            "id": "d2_4a_code",
            "narration": "Three compact helper functions capture the whole trick: mtp loss, the linear decay schedule, and maybe untie embed.",
            "pause": 0.25,
        },
        {
            "id": "d2_4b_ablation",
            "narration": "On a cyclic lookahead probe, decaying multi token supervision cuts t plus two error sharply while improving next token loss too.",
            "pause": 0.25,
        },
        {
            "id": "d2_4c_record",
            "narration": "Together they drove wallclock time from two point zero three seven minutes down to one point nine eight eight, breaking two minutes.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Predicting Two Steps Ahead With One Head
        # -------------------------------------------------------------------
        with self.chapter(
            "Predicting Two Steps Ahead",
            "Reuse lm_head to supervise both t+1 (NTP) and t+2 (MTP) with zero extra head params.",
            slug="ch1_mtp_alignment",
        ):
            with self.microbeat("d2_1a_banner"):
                hdr1 = MathTex(r"\text{Multi-Token Prediction (MTP) on One } \texttt{lm\_head}", font_size=31, color=C_BLUE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))
                self.set_shape_badge(r"\texttt{logits} \in \mathbb{R}^{B \times T \times V}", color=C_GREY, run_time=0.18)

                xs = [-3.60, -1.20, 1.20, 3.60]
                logit_boxes = VGroup()
                for i, x in enumerate(xs):
                    b = make_gate_box(rf"z_{i}", r"\texttt{lm\_head}", color=C_BLUE, width=1.65, height=0.78)
                    b.move_to([x, 1.35, 0.0])
                    logit_boxes.add(b)

                target_boxes = VGroup()
                for i, x in enumerate(xs):
                    t = make_token_chip(f"y{i+1}", rf"\texttt{{targets}}[{i}]", color=C_TEAL, width=1.45, height=0.48)
                    t.move_to([x, -0.75, 0.0])
                    target_boxes.add(t)

                self.play(
                    LaggedStart(*[FadeIn(b, shift=DOWN * 0.08) for b in logit_boxes], lag_ratio=0.08),
                    LaggedStart(*[FadeIn(t, shift=UP * 0.08) for t in target_boxes], lag_ratio=0.08),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d2_1b_ntp"):
                ntp_arrows = VGroup()
                for i in range(4):
                    arr = Arrow(
                        logit_boxes[i].get_bottom() + DOWN * 0.04,
                        target_boxes[i].idx.get_top() + UP * 0.04,
                        buff=0.04, color=C_BLUE, stroke_width=2.2,
                    )
                    ntp_arrows.add(arr)

                ntp_lbl = _code_box(
                    r"\mathcal{L}_{\text{NTP}} = \text{CE}(\texttt{logits},\, \texttt{targets})",
                    color=C_BLUE, font_size=21, pad_x=0.30, pad_y=0.18,
                ).move_to([-2.75, -2.15, 0.0])

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in ntp_arrows], lag_ratio=0.08),
                    FadeIn(ntp_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.75, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d2_1c_t2"):
                t2_arrows = VGroup()
                for i in range(3):
                    arr = Arrow(
                        logit_boxes[i].get_bottom() + RIGHT * 0.25 + DOWN * 0.04,
                        target_boxes[i + 1].idx.get_top() + LEFT * 0.25 + UP * 0.04,
                        buff=0.05, color=C_YELLOW, stroke_width=2.5,
                    )
                    t2_arrows.add(arr)

                t2_lbl = _code_box(
                    r"\mathcal{L}_{t+2} = \text{CE}(\texttt{logits[:, :-1]},\, \texttt{targets[:, 1:]})",
                    color=C_YELLOW, font_size=21, pad_x=0.30, pad_y=0.18,
                ).move_to([2.45, -2.15, 0.0])

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in t2_arrows], lag_ratio=0.12),
                    FadeIn(t2_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            ch1_all = VGroup(logit_boxes, target_boxes, ntp_arrows, ntp_lbl, t2_arrows, t2_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: Linearly Decaying MTP Weight Schedule
        # -------------------------------------------------------------------
        with self.chapter(
            "Linearly Decaying MTP Weight",
            "w_mtp decays linearly from 0.5 at step 0 to 0.0 at total_steps.",
            slug="ch2_mtp_decay",
        ):
            with self.microbeat("d2_2a_axes"):
                hdr2 = MathTex(r"\text{Linear Decay: } w_{\text{mtp}}(s) = 0.5\,(1 - s/S)", font_size=31, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                ax = Axes(
                    x_range=[0.0, 1.05, 0.25],
                    y_range=[0.0, 0.62, 0.25],
                    x_length=6.0,
                    y_length=3.35,
                    axis_config={"color": C_SILVER, "stroke_width": 1.6, "include_tip": False},
                ).move_to([-2.10, -0.35, 0.0])

                x_lbl = MathTex(r"\text{step} / S", font_size=21, color=C_SILVER).next_to(ax.x_axis, DOWN, buff=0.18)
                y_lbl = MathTex(r"w_{\text{mtp}}", font_size=22, color=C_TEAL).next_to(ax.y_axis, UP, buff=0.10)
                t_0 = MathTex(r"0.0", font_size=18, color=C_GREY).next_to(ax.c2p(0.0, 0.0), DOWN, buff=0.10)
                t_half = MathTex(r"0.5", font_size=18, color=C_GREY).next_to(ax.c2p(0.5, 0.0), DOWN, buff=0.10)
                t_1 = MathTex(r"1.0", font_size=18, color=C_GREY).next_to(ax.c2p(1.0, 0.0), DOWN, buff=0.10)
                y_05 = MathTex(r"0.50", font_size=18, color=C_TEAL).next_to(ax.c2p(0.0, 0.5), LEFT, buff=0.12)
                y_025 = MathTex(r"0.25", font_size=18, color=C_GREY).next_to(ax.c2p(0.0, 0.25), LEFT, buff=0.12)

                loss_eq = _code_box(
                    r"\mathcal{L} = \mathcal{L}_{\text{NTP}} + w_{\text{mtp}} \cdot \mathcal{L}_{t+2}",
                    color=C_BLUE, font_size=22, pad_x=0.34, pad_y=0.22,
                ).move_to([3.55, 1.35, 0.0])

                self.play(
                    FadeOut(ch1_all),
                    Create(ax),
                    FadeIn(x_lbl, y_lbl, t_0, t_half, t_1, y_05, y_025),
                    FadeIn(loss_eq, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.75, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d2_2b_ramp"):
                ramp_line = Line(ax.c2p(0.0, 0.5), ax.c2p(1.0, 0.0), color=C_TEAL, stroke_width=3.5)
                pt_start = Dot(ax.c2p(0.0, 0.5), color=C_YELLOW, radius=0.08)
                pt_mid = Dot(ax.c2p(0.5, 0.25), color=C_GOLD, radius=0.07)
                pt_end = Dot(ax.c2p(1.0, 0.0), color=C_GREEN, radius=0.08)

                lbl_start = MathTex(r"(0,\, 0.50)", font_size=18, color=C_YELLOW).next_to(pt_start, UP + RIGHT, buff=0.08)
                lbl_mid = MathTex(r"(0.5,\, 0.25)", font_size=18, color=C_GOLD).next_to(pt_mid, UP + RIGHT, buff=0.08)
                lbl_end = MathTex(r"(1.0,\, 0.00)", font_size=18, color=C_GREEN).next_to(pt_end, UP, buff=0.14)

                self.play(
                    Create(ramp_line),
                    FadeIn(pt_start, lbl_start, pt_mid, lbl_mid, pt_end, lbl_end),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("d2_2c_why"):
                early_card = _code_box(
                    r"\text{Early: } w=0.5 \;\Rightarrow\; \text{plan 2 tokens ahead}",
                    color=C_GOLD, font_size=19, pad_x=0.28, pad_y=0.18,
                ).move_to([3.55, 0.05, 0.0])
                late_card = _code_box(
                    r"\text{Late: } w=0.0 \;\Rightarrow\; \text{pure } t+1 \text{ accuracy}",
                    color=C_GREEN, font_size=19, pad_x=0.28, pad_y=0.18,
                ).move_to([3.55, -1.15, 0.0])

                self.play(
                    FadeIn(early_card, shift=LEFT * 0.10),
                    FadeIn(late_card, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

            ch2_all = VGroup(
                ax, x_lbl, y_lbl, t_0, t_half, t_1, y_05, y_025,
                loss_eq, ramp_line, pt_start, pt_mid, pt_end,
                lbl_start, lbl_mid, lbl_end, early_card, late_card,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: Two-Thirds Tied, Then Cleanly Untied
        # -------------------------------------------------------------------
        with self.chapter(
            "Two-Thirds Tied, Then Untied",
            "Share embed and lm_head for the first 2/3 of training, then clone into separate parameters.",
            slug="ch3_embed_untying",
        ):
            with self.microbeat("d2_3a_tied"):
                hdr3 = MathTex(r"\text{2/3-Step Embedding Untying}", font_size=32, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                # Progress bar at top
                bar_bg = Rectangle(
                    width=9.2, height=0.32,
                    fill_color=C_CELL_BG, fill_opacity=1.0,
                    stroke_color=C_DIM, stroke_width=1.4,
                ).move_to([0.0, 2.05, 0.0])
                bar_tied = Rectangle(
                    width=9.2 * (2.0 / 3.0), height=0.32,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.40), fill_opacity=1.0,
                    stroke_color=C_BLUE, stroke_width=1.5,
                ).align_to(bar_bg, LEFT).match_y(bar_bg)
                bar_untied = Rectangle(
                    width=9.2 * (1.0 / 3.0), height=0.32,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.40), fill_opacity=1.0,
                    stroke_color=C_TEAL, stroke_width=1.5,
                ).align_to(bar_bg, RIGHT).match_y(bar_bg)

                cut_x = bar_tied.get_right()[0]
                cut_line = DashedLine([cut_x, 2.45, 0.0], [cut_x, 1.65, 0.0], color=C_YELLOW, stroke_width=2.2)
                cut_lbl = MathTex(r"\text{step} = \tfrac{2}{3} S", font_size=20, color=C_YELLOW).next_to(cut_line, UP, buff=0.06)
                lbl_t = MathTex(r"\text{Tied (0 to 2/3)}", font_size=18, color=C_WHITE).move_to(bar_tied)
                lbl_u = MathTex(r"\text{Untied (final 1/3)}", font_size=18, color=C_WHITE).move_to(bar_untied)

                # Shared weight slab
                emb_ptr = make_gate_box(r"\texttt{embed.weight}", "", color=C_BLUE, width=2.45, height=0.66).move_to([-3.65, 0.25, 0.0])
                head_ptr = make_gate_box(r"\texttt{lm\_head.weight}", "", color=C_TEAL, width=2.65, height=0.66).move_to([-3.65, -1.05, 0.0])
                shared_mat = make_gate_box(r"W_{\text{shared}}", r"(V \times D)\; \text{same tensor}", color=C_GOLD, width=2.85, height=1.30).move_to([0.35, -0.40, 0.0])

                arr_e = Arrow(emb_ptr.get_right(), shared_mat.get_left() + UP * 0.28, buff=0.08, color=C_BLUE, stroke_width=2.2)
                arr_h = Arrow(head_ptr.get_right(), shared_mat.get_left() + DOWN * 0.28, buff=0.08, color=C_TEAL, stroke_width=2.2)

                self.play(
                    FadeOut(ch2_all),
                    FadeIn(bar_bg, bar_tied, lbl_t),
                    FadeIn(emb_ptr, head_ptr, shared_mat),
                    GrowArrow(arr_e),
                    GrowArrow(arr_h),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d2_3b_split"):
                clone_arrow = Arrow(shared_mat.get_right() + RIGHT * 0.05, [3.15, -0.40, 0.0], buff=0.06, color=C_YELLOW, stroke_width=2.5)
                clone_tag = _yellow_pill(r"\texttt{detach().clone()}", font_size=18).next_to(clone_arrow, UP, buff=0.12)

                w_emb_new = make_gate_box(r"W_{\text{embed}}", r"\text{new } \texttt{Parameter}", color=C_BLUE, width=2.55, height=0.86).move_to([4.55, 0.35, 0.0])
                w_head_new = make_gate_box(r"W_{\text{head}}", r"\text{kept } \texttt{Parameter}", color=C_TEAL, width=2.55, height=0.86).move_to([4.55, -1.10, 0.0])

                self.play(
                    FadeIn(bar_untied, lbl_u, cut_line, cut_lbl),
                    GrowArrow(clone_arrow),
                    FadeIn(clone_tag, shift=UP * 0.06),
                    FadeIn(w_emb_new, shift=RIGHT * 0.14),
                    FadeIn(w_head_new, shift=RIGHT * 0.14),
                    run_time=self.cue_time(0.78, lo=0.32, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("d2_3c_diverge"):
                eq_note = _code_box(
                    r"\text{At } \tfrac{2}{3}S:\; W_{\text{embed}} = W_{\text{head}} \;\;(\text{exact values, distinct memory})",
                    color=C_GREEN, font_size=20, pad_x=0.34, pad_y=0.18,
                ).move_to([0.0, -2.35, 0.0])

                self.play(
                    FadeIn(eq_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.45),
                    rate_func=smooth,
                )

            ch3_all = VGroup(
                bar_bg, bar_tied, bar_untied, cut_line, cut_lbl, lbl_t, lbl_u,
                emb_ptr, head_ptr, shared_mat, arr_e, arr_h,
                clone_arrow, clone_tag, w_emb_new, w_head_new, eq_note,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Three Functions and Breaking Two Minutes
        # -------------------------------------------------------------------
        with self.chapter(
            "Three Helpers and Sub-2-Minute Record",
            "MTP + 2/3-step untying breaks the 2-minute barrier at Record #53 (1.988m).",
            slug="ch4_code_record",
        ):
            with self.microbeat("d2_4a_code"):
                hdr4 = MathTex(r"\text{Record \#53: Breaking the 2-Minute Barrier}", font_size=32, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                code_box = _code_panel(
                    [
                        (r"\texttt{loss\_t2 = F.cross\_entropy(logits[:, :-1], targets[:, 1:])}", C_YELLOW),
                        (r"\texttt{loss = loss\_ntp + w\_mtp * loss\_t2}", C_BLUE),
                        (r"\texttt{w\_mtp = max(0.0, 0.5 * (1.0 - step / total\_steps))}", C_TEAL),
                        (r"\texttt{if step >= (2 * total\_steps) // 3 and tied:}", C_GOLD),
                        (r"\texttt{    embed.weight = nn.Parameter(lm\_head.weight.detach().clone())}", C_GREEN),
                    ],
                    border_color=C_TEAL,
                    font_size=18,
                ).move_to([0.0, 1.35, 0.0])

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(code_box.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.08) for ln in code_box.rows], lag_ratio=0.10),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d2_4b_ablation"):
                abl = _speed_bar(
                    r"\text{Lookahead Probe } (t+2 \text{ CE})",
                    r"\text{NTP only (high } t+2 \text{ loss)}",
                    r"\text{NTP + MTP (sharp lookahead)}",
                    2.40,
                    0.55,
                    old_color=C_RED,
                    new_color=C_GREEN,
                    max_w=3.2,
                ).move_to([-2.45, -1.25, 0.0])

                self.play(
                    FadeIn(abl, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("d2_4c_record"):
                spd = _speed_bar(
                    r"\text{Record \#53 (@varunneal)}",
                    r"2.037\text{m}",
                    r"1.988\text{m}",
                    2.037,
                    1.988,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=2.8,
                ).move_to([2.95, -0.95, 0.0])

                pill = _yellow_pill(r"\text{First Sub-2-Minute Run: } 1.988\text{m}", font_size=19)
                pill.move_to([2.85, -2.35, 0.0])

                self.play(
                    FadeIn(spd, shift=LEFT * 0.10),
                    FadeIn(pill, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:d3 - Asymmetric Logit Rescaling & Gated VE / Skip Mixing
# ===========================================================================
class Step11D3(BeatScene):
    step_id = "13:d3"
    step_title = "Asymmetric Logit Rescaling & Gated VE / Skip Mixing"

    NARRATION = [
        # Chapter 1: Symmetric Softcap vs Asymmetric Sigmoid
        {
            "id": "d3_1a_old",
            "narration": "Era one capped vocabulary logits symmetrically using fifteen times hyperbolic tangent of z over fifteen, centered right at zero.",
            "pause": 0.25,
        },
        {
            "id": "d3_1b_new",
            "narration": "Record fifty four replaced that curve with twenty three times sigmoid of z plus five divided by seven point five.",
            "pause": 0.25,
        },
        {
            "id": "d3_1c_shift",
            "narration": "Shifting the center to minus five puts the midpoint eleven point five below zero, so zero maps above fifteen while positives cap cleanly at twenty three.",
            "pause": 0.35,
        },
        # Chapter 2: Rare-Token Suppression vs Confident Peaks
        {
            "id": "d3_2a_spec",
            "narration": "Compare three kinds of tokens in a vocabulary distribution: impossible rare words, plausible contenders, and the true target.",
            "pause": 0.25,
        },
        {
            "id": "d3_2b_suppress",
            "narration": "Asymmetric rescaling pushes rare negative logits gently toward a floor of zero while bounding confident positive logits below twenty three.",
            "pause": 0.25,
        },
        {
            "id": "d3_2c_grad",
            "narration": "Because the steepest slope now sits at z equals minus five, rare and moderately unlikely tokens receive richer gradient separation.",
            "pause": 0.35,
        },
        # Chapter 3: Input-Dependent Value-Embed & Skip Gates
        {
            "id": "d3_3a_ve",
            "narration": "One record later, Record fifty five projected the first k channels of x through two times sigmoid to gate each head's value embedding.",
            "pause": 0.25,
        },
        {
            "id": "d3_3b_skip",
            "narration": "At the same time, a learned scalar sigmoid gate scales every U Net skip connection before it merges back into the main stream.",
            "pause": 0.25,
        },
        {
            "id": "d3_3c_zeroinit",
            "narration": "Zero initializing those gate parameters starts the value gate cleanly at one point zero and the skip gate smoothly at zero point five.",
            "pause": 0.35,
        },
        # Chapter 4: Exact Formulas and Records #54 & #55
        {
            "id": "d3_4a_code",
            "narration": "Both upgrades fit in four lines of PyTorch: one asymmetric sigmoid rescale and two elementwise gated additions.",
            "pause": 0.25,
        },
        {
            "id": "d3_4b_bars",
            "narration": "Asymmetric rescaling dropped wallclock time from one point nine eight eight to one point nine four zero, and gated mixing reached one point nine one eight.",
            "pause": 0.25,
        },
        {
            "id": "d3_4c_summary",
            "narration": "Together Records fifty four and fifty five shaved seventy milliseconds off training purely by shaping logit bounds and residual gates.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Symmetric Softcap vs Asymmetric Sigmoid
        # -------------------------------------------------------------------
        with self.chapter(
            "Symmetric Softcap vs Asymmetric Sigmoid",
            "23 * sigmoid((z + 5) / 7.5) replaces symmetric 15 * tanh(z / 15) with a shifted (0, 23) range.",
            slug="ch1_logit_curves",
        ):
            with self.microbeat("d3_1a_old"):
                hdr1 = MathTex(r"\text{Asymmetric Logit Rescaling: } 23\,\sigma\!\left(\frac{z+5}{7.5}\right)", font_size=31, color=C_TEAL)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))
                self.set_shape_badge(r"z \in \mathbb{R}^{B \times T \times V}", color=C_GREY, run_time=0.18)

                ax = Axes(
                    x_range=[-25.0, 25.0, 5.0],
                    y_range=[-16.0, 26.0, 10.0],
                    x_length=6.4,
                    y_length=4.4,
                    axis_config={"color": C_SILVER, "stroke_width": 1.5, "include_tip": False},
                ).move_to([-2.05, -0.35, 0.0])

                x_lbl = MathTex(r"z", font_size=22, color=C_SILVER).next_to(ax.x_axis, RIGHT, buff=0.10)
                y_lbl = MathTex(r"f(z)", font_size=22, color=C_SILVER).next_to(ax.y_axis, UP, buff=0.08)

                old_curve = ax.plot(
                    lambda z: 15.0 * math.tanh(z / 15.0),
                    x_range=[-24.0, 24.0],
                    color=C_RED,
                    stroke_width=2.6,
                )
                old_leg = _code_box(
                    r"\text{Old: } 15\tanh(z/15) \in (-15, 15)",
                    color=C_RED, font_size=19, pad_x=0.28, pad_y=0.18,
                ).move_to([3.55, 1.55, 0.0])

                self.play(
                    Create(ax),
                    FadeIn(x_lbl, y_lbl),
                    Create(old_curve),
                    FadeIn(old_leg, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d3_1b_new"):
                def _asym(z: float) -> float:
                    return 23.0 / (1.0 + math.exp(-(z + 5.0) / 7.5))

                new_curve = ax.plot(_asym, x_range=[-24.0, 24.0], color=C_TEAL, stroke_width=3.2)
                cap_line = DashedLine(
                    ax.c2p(-24.0, 23.0), ax.c2p(24.0, 23.0), color=C_TEAL_D, stroke_width=1.4
                )
                cap_lbl = MathTex(r"23", font_size=18, color=C_TEAL).next_to(ax.c2p(-24.0, 23.0), LEFT, buff=0.08)
                new_leg = _code_box(
                    r"\text{New: } 23\,\sigma((z+5)/7.5) \in (0, 23)",
                    color=C_TEAL, font_size=19, pad_x=0.28, pad_y=0.18,
                ).move_to([3.55, 0.55, 0.0])

                self.play(
                    Create(new_curve),
                    Create(cap_line),
                    FadeIn(cap_lbl),
                    FadeIn(new_leg, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.78, lo=0.32, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("d3_1c_shift"):
                pt_mid = Dot(ax.c2p(-5.0, 11.5), color=C_YELLOW, radius=0.085)
                lbl_mid = MathTex(r"(-5,\; 11.5)", font_size=18, color=C_YELLOW).next_to(pt_mid, UP + LEFT, buff=0.08)

                f0 = _asym(0.0)
                pt_zero = Dot(ax.c2p(0.0, f0), color=C_GOLD, radius=0.085)
                lbl_zero = MathTex(r"(0,\; 15.2)", font_size=18, color=C_GOLD).next_to(pt_zero, DOWN + RIGHT, buff=0.08)

                shift_note = _code_box(
                    r"\text{+5 shift } \Rightarrow f(0) = 15.2 > 11.5",
                    color=C_YELLOW, font_size=19, pad_x=0.28, pad_y=0.18,
                ).move_to([3.55, -0.65, 0.0])

                self.play(
                    FadeIn(pt_mid, lbl_mid, pt_zero, lbl_zero),
                    FadeIn(shift_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.75, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

            ch1_all = VGroup(
                ax, x_lbl, y_lbl, old_curve, old_leg, new_curve, cap_line, cap_lbl,
                new_leg, pt_mid, lbl_mid, pt_zero, lbl_zero, shift_note,
            )

        # -------------------------------------------------------------------
        # CHAPTER 2: Rare-Token Suppression vs Confident Peaks
        # -------------------------------------------------------------------
        with self.chapter(
            "Rare-Token Suppression & Gradients",
            "Negative logits compress smoothly toward 0 while maximum slope concentrates near z = -5.",
            slug="ch2_vocab_effect",
        ):
            with self.microbeat("d3_2a_spec"):
                hdr2 = MathTex(r"\text{Vocabulary Shaping: Rare vs Plausible vs Target}", font_size=31, color=C_BLUE)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                # Show 3 token groups: raw z -> rescaled f(z)
                specs = [
                    (r"\text{Rare}", -12.0, 23.0 / (1.0 + math.exp(7.0 / 7.5)), C_RED),
                    (r"\text{Plausible}", 0.0, 23.0 / (1.0 + math.exp(-5.0 / 7.5)), C_GOLD),
                    (r"\text{Target}", 12.0, 23.0 / (1.0 + math.exp(-17.0 / 7.5)), C_GREEN),
                ]
                raw_cards = VGroup()
                for idx, (nm, z_v, _fv, col) in enumerate(specs):
                    y_p = 1.40 - idx * 1.32
                    card = make_gate_box(rf"z = {z_v:+.0f}", nm, color=col, width=2.25, height=0.86)
                    card.move_to([-4.20, y_p, 0.0])
                    raw_cards.add(card)

                self.play(
                    FadeOut(ch1_all),
                    LaggedStart(*[FadeIn(c, shift=RIGHT * 0.10) for c in raw_cards], lag_ratio=0.12),
                    run_time=self.cue_time(0.75, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d3_2b_suppress"):
                arrows_r = VGroup()
                bars_r = VGroup()
                for idx, (_nm, _zv, fv, col) in enumerate(specs):
                    y_p = 1.40 - idx * 1.32
                    arr = Arrow([-2.95, y_p, 0.0], [-1.75, y_p, 0.0], buff=0.04, color=C_TEAL, stroke_width=2.2)
                    arrows_r.add(arr)

                    bw = max(0.38, 3.60 * (fv / 23.0))
                    bar = Rectangle(
                        width=bw, height=0.46,
                        fill_color=lerp_hex("#000000", col, 0.45), fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.7,
                    ).move_to([-1.55 + bw / 2.0, y_p, 0.0])
                    val_t = MathTex(rf"{fv:.1f}", font_size=21, color=col).next_to(bar, RIGHT, buff=0.16)
                    bars_r.add(VGroup(bar, val_t))

                cap_dash = DashedLine([-1.55 + 3.60, 2.05, 0.0], [-1.55 + 3.60, -1.85, 0.0], color=C_TEAL_D, stroke_width=1.5)
                cap_tag = MathTex(r"\text{cap } 23.0", font_size=18, color=C_TEAL).next_to(cap_dash, UP, buff=0.06)

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in arrows_r], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(b, shift=RIGHT * 0.10) for b in bars_r], lag_ratio=0.12),
                    Create(cap_dash),
                    FadeIn(cap_tag),
                    run_time=self.cue_time(0.78, lo=0.32, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("d3_2c_grad"):
                # Mini derivative bell centered at z = -5 on right
                g_ax = Axes(
                    x_range=[-20.0, 15.0, 5.0],
                    y_range=[0.0, 0.95, 0.4],
                    x_length=3.1,
                    y_length=1.85,
                    axis_config={"color": C_DIM, "stroke_width": 1.3, "include_tip": False},
                ).move_to([4.15, 0.25, 0.0])

                def _grad(z: float) -> float:
                    s = 1.0 / (1.0 + math.exp(-(z + 5.0) / 7.5))
                    return (23.0 / 7.5) * s * (1.0 - s)

                g_curve = g_ax.plot(_grad, x_range=[-19.0, 14.0], color=C_YELLOW, stroke_width=2.5)
                peak_dot = Dot(g_ax.c2p(-5.0, _grad(-5.0)), color=C_YELLOW, radius=0.07)
                g_title = MathTex(r"f'(z)\; \text{peaks at } z=-5", font_size=19, color=C_YELLOW).next_to(g_ax, UP, buff=0.12)
                g_sub = MathTex(r"\text{strong negative suppression}", font_size=17, color=C_SILVER).next_to(g_ax, DOWN, buff=0.14)

                self.play(
                    Create(g_ax),
                    Create(g_curve),
                    FadeIn(peak_dot, g_title, g_sub),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

            ch2_all = VGroup(
                raw_cards, arrows_r, bars_r, cap_dash, cap_tag,
                g_ax, g_curve, peak_dot, g_title, g_sub,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: Input-Dependent Value-Embed & Skip Gates
        # -------------------------------------------------------------------
        with self.chapter(
            "Gated Value Embeds and Skip Mixing",
            "Record #55 adds 2*sigmoid(Linear(x[:k])) on value embeds and sigmoid(logit) on U-Net skips.",
            slug="ch3_gated_mixing",
        ):
            with self.microbeat("d3_3a_ve"):
                hdr3 = MathTex(r"\text{Record \#55: Gated Value Embeds \& U-Net Skips}", font_size=31, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                # Top circuit: VE gate
                x_slice = make_gate_box(r"x[\dots, :k]", r"\text{first } k \text{ dims}", color=C_BLUE, width=2.05, height=0.80).move_to([-4.65, 1.35, 0.0])
                ve_proj = make_gate_box(r"2\,\sigma(W_g x)", r"\in (0, 2)^H", color=C_GOLD, width=2.25, height=0.80).move_to([-1.60, 1.35, 0.0])
                ve_mul = make_gate_box(r"v + g_{\text{ve}} \odot v_e", r"\text{per-head gate}", color=C_TEAL, width=2.55, height=0.80).move_to([1.75, 1.35, 0.0])
                ve_arr1 = Arrow(x_slice.get_right(), ve_proj.get_left(), buff=0.06, color=C_BLUE, stroke_width=2.2)
                ve_arr2 = Arrow(ve_proj.get_right(), ve_mul.get_left(), buff=0.06, color=C_GOLD, stroke_width=2.2)
                ve_tag = MathTex(r"\text{Value Embed Gate}", font_size=20, color=C_TEAL).next_to(ve_mul, RIGHT, buff=0.22)

                self.play(
                    FadeOut(ch2_all),
                    FadeIn(x_slice, ve_proj, ve_mul, ve_tag),
                    GrowArrow(ve_arr1),
                    GrowArrow(ve_arr2),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d3_3b_skip"):
                # Bottom circuit: Skip gate
                sk_param = make_gate_box(r"\lambda_{\text{skip}}", r"\text{scalar logit}", color=C_PURPLE, width=2.05, height=0.80).move_to([-4.65, -0.35, 0.0])
                sk_sig = make_gate_box(r"\sigma(\lambda_{\text{skip}})", r"\in (0, 1)", color=C_PURPLE, width=2.25, height=0.80).move_to([-1.60, -0.35, 0.0])
                sk_add = make_gate_box(r"x + g_{\text{skip}}\, x_{\text{skip}}", r"\text{gated U-Net skip}", color=C_BLUE, width=2.55, height=0.80).move_to([1.75, -0.35, 0.0])
                sk_arr1 = Arrow(sk_param.get_right(), sk_sig.get_left(), buff=0.06, color=C_PURPLE, stroke_width=2.2)
                sk_arr2 = Arrow(sk_sig.get_right(), sk_add.get_left(), buff=0.06, color=C_PURPLE, stroke_width=2.2)
                sk_tag = MathTex(r"\text{U-Net Skip Gate}", font_size=20, color=C_PURPLE).next_to(sk_add, RIGHT, buff=0.22)

                self.play(
                    FadeIn(sk_param, sk_sig, sk_add, sk_tag),
                    GrowArrow(sk_arr1),
                    GrowArrow(sk_arr2),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d3_3c_zeroinit"):
                z_box = _code_box(
                    r"\text{Zero-init: } 2\,\sigma(0) = 1.0 \;\;(\text{full } v + v_e) \quad|\quad \sigma(0) = 0.5 \;\;(x + 0.5\,x_{\text{skip}})",
                    color=C_YELLOW, font_size=19, pad_x=0.34, pad_y=0.22,
                ).move_to([0.0, -1.95, 0.0])

                self.play(
                    FadeIn(z_box, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

            ch3_all = VGroup(
                x_slice, ve_proj, ve_mul, ve_arr1, ve_arr2, ve_tag,
                sk_param, sk_sig, sk_add, sk_arr1, sk_arr2, sk_tag, z_box,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Exact Formulas and Records #54 & #55
        # -------------------------------------------------------------------
        with self.chapter(
            "Four-Line Code and Records #54 & #55",
            "Asymmetric logit rescaling and gated mixing cut wallclock time from 1.988m to 1.918m.",
            slug="ch4_code_records",
        ):
            with self.microbeat("d3_4a_code"):
                hdr4 = MathTex(r"\text{Records \#54 \& \#55: Logits + Gated Mixing}", font_size=31, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                code_box = _code_panel(
                    [
                        (r"\texttt{logits = 23.0 * torch.sigmoid((logits + 5.0) / 7.5)}", C_TEAL),
                        (r"\texttt{ve\_g = 2.0 * torch.sigmoid(ve\_gate\_proj(x[..., :k]))}", C_GOLD),
                        (r"\texttt{skip\_g = torch.sigmoid(skip\_gate\_logit)}", C_PURPLE),
                        (r"\texttt{return v + ve\_g.unsqueeze(-1) * ve, x + skip\_g * x\_skip}", C_GREEN),
                    ],
                    border_color=C_TEAL,
                    font_size=18,
                ).move_to([0.0, 1.45, 0.0])

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(code_box.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.08) for ln in code_box.rows], lag_ratio=0.12),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d3_4b_bars"):
                b54 = _speed_bar(
                    r"\text{Record \#54 (Asymmetric Logits)}",
                    r"1.988\text{m}",
                    r"1.940\text{m}",
                    1.988, 1.940,
                    old_color=C_RED, new_color=C_TEAL, max_w=2.8,
                ).move_to([-2.85, -0.90, 0.0])

                b55 = _speed_bar(
                    r"\text{Record \#55 (Gated VE + Skip)}",
                    r"1.940\text{m}",
                    r"1.918\text{m}",
                    1.940, 1.918,
                    old_color=C_GOLD, new_color=C_GREEN, max_w=2.8,
                ).move_to([2.65, -0.90, 0.0])

                self.play(
                    FadeIn(b54, shift=UP * 0.08),
                    FadeIn(b55, shift=UP * 0.08),
                    run_time=self.cue_time(0.76, lo=0.30, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d3_4c_summary"):
                pill = _yellow_pill(r"1.988\text{m} \to 1.918\text{m} \;\;|\;\; -70\text{ ms from Better Bounds \& Gates}", font_size=19)
                pill.move_to([-0.20, -2.42, 0.0])

                self.play(
                    FadeIn(pill, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.45),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:d4 - Paired Head Attention
# ===========================================================================
class Step11D4(BeatScene):
    step_id = "13:d4"
    step_title = "Paired Head Attention"

    NARRATION = [
        # Chapter 1: Independent Heads Never Talk Inside Attention
        {
            "id": "d4_1a_mha",
            "narration": "In standard multi head attention, each head runs in its own sealed lane and never sees another head's keys or values until the output projection.",
            "pause": 0.25,
        },
        {
            "id": "d4_1b_pair",
            "narration": "Record fifty eight pairs head k with head k plus H over two so both heads attend across each other inside one attention kernel.",
            "pause": 0.25,
        },
        {
            "id": "d4_1c_reshape",
            "narration": "Remarkably, this needs zero extra weights and no custom CUDA kernel, just a single reshape from T by H to two T by H over two.",
            "pause": 0.35,
        },
        # Chapter 2: Zero-Copy Interleaving Along the Sequence Axis
        {
            "id": "d4_2a_before",
            "narration": "Start with three tokens and four heads laid out in row major order, where each token row holds heads zero and one beside heads two and three.",
            "pause": 0.25,
        },
        {
            "id": "d4_2b_fold",
            "narration": "Reshaping to two T by H over two folds the right half underneath the left half, interleaving head zero with head two at every token.",
            "pause": 0.25,
        },
        {
            "id": "d4_2c_slots",
            "narration": "Not a single byte moves in memory, yet FlashAttention now sees an interleaved sequence of length two T across H over two paired lanes.",
            "pause": 0.35,
        },
        # Chapter 3: The 2T x 2T Causal Attention Matrix
        {
            "id": "d4_3a_grid",
            "narration": "Look at the resulting six by six causal attention matrix for paired lane zero, where every token owns two adjacent rows and columns.",
            "pause": 0.25,
        },
        {
            "id": "d4_3b_cross",
            "narration": "At token zero, head two attends to head zero at the exact same token plus itself, unlocking instant cross head mixing inside softmax.",
            "pause": 0.25,
        },
        {
            "id": "d4_3c_causal",
            "narration": "Notice the strict token boundaries along the diagonal, so mutating token two never leaks backward into any head at token zero or one.",
            "pause": 0.35,
        },
        # Chapter 4: One FlashAttention Call and Record #58
        {
            "id": "d4_4a_code",
            "narration": "The entire paired head attention function reshapes q, k, and v to two T by H over two, calls causal scaled dot product attention, and folds back.",
            "pause": 0.25,
        },
        {
            "id": "d4_4b_benefit",
            "narration": "By letting one head act as a retriever and its partner read directly from it in the same kernel, model capacity jumps cleanly.",
            "pause": 0.25,
        },
        {
            "id": "d4_4c_record",
            "narration": "Paired Head Attention powered Record fifty eight, cutting training time by fifty eight milliseconds from one point eight seven eight to one point eight two zero.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Independent Heads Never Talk Inside Attention
        # -------------------------------------------------------------------
        with self.chapter(
            "Independent Heads vs Paired Heads",
            "Reshaping (B, T, H, hd) -> (B, 2*T, H//2, hd) pairs heads (k, k+H//2) in one SDPA call.",
            slug="ch1_isolated_heads",
        ):
            with self.microbeat("d4_1a_mha"):
                hdr1 = MathTex(r"\text{Paired Head Attention: Cross-Head Softmax}", font_size=32, color=C_BLUE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))
                self.set_shape_badge(r"q, k, v \in \mathbb{R}^{B \times T \times H \times d_h}", color=C_GREY, run_time=0.18)

                head_cols = [C_BLUE, C_GOLD, C_TEAL, C_PURPLE]
                lanes = VGroup()
                walls = VGroup()
                lane_xs = [-4.20, -2.55, -0.90, 0.75]
                for i, (x, col) in enumerate(zip(lane_xs, head_cols)):
                    b = Rectangle(
                        width=1.22, height=1.85,
                        fill_color=lerp_hex("#000000", col, 0.18), fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.6,
                    ).move_to([x, 0.55, 0.0])
                    t_h = MathTex(rf"H_{i}", font_size=24, color=col).move_to([x, 1.05, 0.0])
                    t_s = MathTex(r"T \times T", font_size=18, color=C_SILVER).move_to([x, 0.35, 0.0])
                    t_i = MathTex(r"\text{isolated}", font_size=16, color=C_GREY).move_to([x, -0.05, 0.0])
                    lanes.add(VGroup(b, t_h, t_s, t_i))
                    if i < 3:
                        w = DashedLine([(x + lane_xs[i + 1]) / 2.0, 1.60, 0.0], [(x + lane_xs[i + 1]) / 2.0, -0.50, 0.0], color=C_RED, stroke_width=1.6)
                        walls.add(w)

                mha_lbl = MathTex(r"\text{Vanilla MHA: 4 sealed lanes}", font_size=21, color=C_RED).move_to([-1.72, 2.00, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(ln, shift=UP * 0.08) for ln in lanes], lag_ratio=0.08),
                    LaggedStart(*[Create(w) for w in walls], lag_ratio=0.10),
                    FadeIn(mha_lbl),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d4_1b_pair"):
                arc_p0 = CurvedArrow(
                    lanes[0].get_bottom() + DOWN * 0.08,
                    lanes[2].get_bottom() + DOWN * 0.08,
                    angle=0.52, color=C_TEAL, stroke_width=2.5, tip_length=0.15,
                )
                arc_p1 = CurvedArrow(
                    lanes[1].get_bottom() + DOWN * 0.14,
                    lanes[3].get_bottom() + DOWN * 0.14,
                    angle=0.52, color=C_GOLD, stroke_width=2.5, tip_length=0.15,
                )
                pair_card = VGroup(
                    _code_box(r"\text{Pair 0: } (H_0,\, H_2)", color=C_TEAL, font_size=21, pad_x=0.32, pad_y=0.18),
                    _code_box(r"\text{Pair 1: } (H_1,\, H_3)", color=C_GOLD, font_size=21, pad_x=0.32, pad_y=0.18),
                ).arrange(DOWN, buff=0.22).move_to([3.85, 0.85, 0.0])

                self.play(
                    Create(arc_p0),
                    Create(arc_p1),
                    FadeIn(pair_card, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d4_1c_reshape"):
                r_box = _code_box(
                    r"(B,\, T,\, H,\, d_h) \;\xrightarrow{\;\texttt{reshape}\;}\; (B,\, 2T,\, H/2,\, d_h)",
                    color=C_YELLOW, font_size=22, pad_x=0.36, pad_y=0.22,
                ).move_to([0.0, -2.05, 0.0])

                self.play(
                    FadeIn(r_box, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

            ch1_all = VGroup(lanes, walls, mha_lbl, arc_p0, arc_p1, pair_card, r_box)

        # -------------------------------------------------------------------
        # CHAPTER 2: Zero-Copy Interleaving Along the Sequence Axis
        # -------------------------------------------------------------------
        with self.chapter(
            "Zero-Copy Sequence Interleaving",
            "Contiguous reshape (T, H) -> (2*T, H//2) interleaves (t, h) and (t, h+H//2) with zero copies.",
            slug="ch2_interleave",
        ):
            with self.microbeat("d4_2a_before"):
                hdr2 = MathTex(r"\text{Row-Major Reshape: } (T=3,\, H=4) \to (2T=6,\, H/2=2)", font_size=30, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                # Build 3x4 grid of tiles (t, h) on left, animate folding right half under left half
                tiles: list[list[VGroup]] = []
                cell_w, cell_h = 1.24, 0.56
                col_colors = [C_BLUE, C_GOLD, C_TEAL, C_PURPLE]
                left_x0 = -4.65
                top_y0 = 1.35

                col_hdrs = VGroup(*[
                    MathTex(rf"h_{h}", font_size=21, color=col_colors[h]).move_to([left_x0 + h * (cell_w + 0.08), top_y0 + 0.55, 0.0])
                    for h in range(4)
                ])
                row_hdrs = VGroup(*[
                    MathTex(rf"t={t}", font_size=20, color=C_SILVER).move_to([left_x0 - 0.98, top_y0 - t * (cell_h + 0.14), 0.0])
                    for t in range(3)
                ])

                all_tiles = VGroup()
                for t in range(3):
                    row = []
                    for h in range(4):
                        col = col_colors[h]
                        r = Rectangle(
                            width=cell_w, height=cell_h,
                            fill_color=lerp_hex("#000000", col, 0.28), fill_opacity=1.0,
                            stroke_color=col, stroke_width=1.5,
                        ).move_to([left_x0 + h * (cell_w + 0.08), top_y0 - t * (cell_h + 0.14), 0.0])
                        lbl = MathTex(rf"(t_{t},h_{h})", font_size=18, color=C_WHITE).move_to(r)
                        g = VGroup(r, lbl)
                        row.append(g)
                        all_tiles.add(g)
                    tiles.append(row)

                self.play(
                    FadeOut(ch1_all),
                    FadeIn(col_hdrs, row_hdrs),
                    LaggedStart(*[FadeIn(g, shift=UP * 0.06) for g in all_tiles], lag_ratio=0.05),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d4_2b_fold"):
                # Animate a folded copy on the right showing (2T=6, H/2=2)
                fold_arr = Arrow([-0.05, 0.45, 0.0], [1.15, 0.45, 0.0], buff=0.06, color=C_YELLOW, stroke_width=2.5)
                fold_lbl = MathTex(r"\texttt{reshape}", font_size=19, color=C_YELLOW).next_to(fold_arr, UP, buff=0.08)

                right_x0 = 2.65
                right_y0 = 1.65
                folded_tiles = VGroup()
                slot_hdrs = VGroup()
                lane_hdrs = VGroup(
                    MathTex(r"\text{Lane 0}", font_size=20, color=C_TEAL).move_to([right_x0, right_y0 + 0.50, 0.0]),
                    MathTex(r"\text{Lane 1}", font_size=20, color=C_GOLD).move_to([right_x0 + 1.48, right_y0 + 0.50, 0.0]),
                )

                for t in range(3):
                    for sub in range(2):
                        slot = 2 * t + sub
                        y_pos = right_y0 - slot * 0.62
                        slot_hdrs.add(MathTex(rf"s={slot}", font_size=17, color=C_GREY).move_to([right_x0 - 1.05, y_pos, 0.0]))
                        for lane in range(2):
                            h = lane + sub * 2
                            col = col_colors[h]
                            r = Rectangle(
                                width=1.32, height=0.50,
                                fill_color=lerp_hex("#000000", col, 0.30), fill_opacity=1.0,
                                stroke_color=col, stroke_width=1.5,
                            ).move_to([right_x0 + lane * 1.48, y_pos, 0.0])
                            lbl = MathTex(rf"(t_{t},h_{h})", font_size=18, color=C_WHITE).move_to(r)
                            folded_tiles.add(VGroup(r, lbl))

                self.play(
                    GrowArrow(fold_arr),
                    FadeIn(fold_lbl, lane_hdrs, slot_hdrs),
                    LaggedStart(*[FadeIn(ft, shift=RIGHT * 0.14) for ft in folded_tiles], lag_ratio=0.05),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("d4_2c_slots"):
                mem_note = _code_box(
                    r"\text{Zero-copy view: } [t_0 h_0,\, t_0 h_2,\, t_1 h_0,\, t_1 h_2,\, t_2 h_0,\, t_2 h_2]",
                    color=C_GREEN, font_size=19, pad_x=0.32, pad_y=0.18,
                ).move_to([-2.35, -1.95, 0.0])

                self.play(
                    FadeIn(mem_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.45),
                    rate_func=smooth,
                )

            ch2_all = VGroup(
                col_hdrs, row_hdrs, all_tiles, fold_arr, fold_lbl,
                lane_hdrs, slot_hdrs, folded_tiles, mem_note,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: The 2T x 2T Causal Attention Matrix
        # -------------------------------------------------------------------
        with self.chapter(
            "The 2T x 2T Causal Attention Matrix",
            "Head H//2 attends to Head 0 at the same token t while remaining strictly causal across tokens.",
            slug="ch3_causal_2t",
        ):
            with self.microbeat("d4_3a_grid"):
                hdr3 = MathTex(r"\text{Causal } 2T \times 2T \text{ Mask Inside Paired Lane 0}", font_size=31, color=C_YELLOW)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                grid = AttentionGrid(6, cell_w=0.66, cell_h=0.56, gap=0.05, stroke_color=C_DIM)
                grid.move_to([-2.05, -0.30, 0.0])

                slot_names = [r"t_0 h_0", r"t_0 h_2", r"t_1 h_0", r"t_1 h_2", r"t_2 h_0", r"t_2 h_2"]
                row_lbls = VGroup()
                col_lbls = VGroup()
                cell_marks = VGroup()
                for i, sn in enumerate(slot_names):
                    col_t = C_BLUE if i % 2 == 0 else C_TEAL
                    row_lbls.add(MathTex(sn, font_size=17, color=col_t).next_to(grid.rects[i][0], LEFT, buff=0.20))
                    col_lbls.add(MathTex(sn, font_size=16, color=col_t).next_to(grid.rects[0][i], UP, buff=0.18))

                for r in range(6):
                    for c in range(6):
                        if c <= r:
                            same_tok_cross = (r % 2 == 1) and (c == r - 1)
                            fill_c = lerp_hex("#000000", C_TEAL if same_tok_cross else C_BLUE, 0.35 if same_tok_cross else 0.22)
                            grid.rects[r][c].set_fill(fill_c, opacity=1.0)
                            grid.rects[r][c].set_stroke(C_TEAL if same_tok_cross else C_BLUE, width=1.1)
                            sym = r"\star" if same_tok_cross else r"\checkmark"
                            m_col = C_YELLOW if same_tok_cross else C_SILVER
                            cell_marks.add(grid.make_cell_label(r, c, sym, color=m_col, font_size=18))
                        else:
                            grid.rects[r][c].set_fill("#07090D", opacity=1.0)
                            cell_marks.add(grid.make_cell_label(r, c, r"-\infty", color=C_DIM, font_size=13))

                self.play(
                    FadeOut(ch2_all),
                    FadeIn(grid, row_lbls, col_lbls),
                    FadeIn(cell_marks),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d4_3b_cross"):
                # Highlight cell (1, 0): (t0, h2) attending to (t0, h0)
                hi_row = Rectangle(
                    width=1.42, height=0.64,
                    fill_opacity=0.0, stroke_color=C_YELLOW, stroke_width=2.6,
                ).move_to((grid.cell_center(1, 0) + grid.cell_center(1, 1)) / 2.0)

                cross_card = _code_box(
                    r"\star\;\; (t_0, h_2) \text{ attends to } (t_0, h_0) \text{ + itself!}",
                    color=C_YELLOW, font_size=19, pad_x=0.28, pad_y=0.20,
                ).move_to([3.55, 1.05, 0.0])

                solo_card = _code_box(
                    r"(t_0, h_0) \text{ sees only } (t_0, h_0) \;\Rightarrow\; y_0 = v_0",
                    color=C_BLUE, font_size=19, pad_x=0.28, pad_y=0.20,
                ).move_to([3.55, -0.05, 0.0])

                self.play(
                    Create(hi_row),
                    FadeIn(cross_card, shift=LEFT * 0.10),
                    FadeIn(solo_card, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d4_3c_causal"):
                # Draw token-boundary dashed lines between row 1/2 and row 3/4, col 1/2 and col 3/4
                dividers = VGroup()
                for idx in (1, 3):
                    ym = (grid.rects[idx][0].get_bottom()[1] + grid.rects[idx + 1][0].get_top()[1]) / 2.0
                    xm = (grid.rects[0][idx].get_right()[0] + grid.rects[0][idx + 1].get_left()[0]) / 2.0
                    dividers.add(DashedLine([grid.grid_group.get_left()[0], ym, 0.0], [grid.grid_group.get_right()[0], ym, 0.0], color=C_GOLD, stroke_width=1.6))
                    dividers.add(DashedLine([xm, grid.grid_group.get_top()[1], 0.0], [xm, grid.grid_group.get_bottom()[1], 0.0], color=C_GOLD, stroke_width=1.6))

                causal_box = _code_box(
                    r"\text{Strictly causal: } t_2 \text{ never leaks to } t_0, t_1",
                    color=C_GREEN, font_size=19, pad_x=0.28, pad_y=0.20,
                ).move_to([3.55, -1.25, 0.0])

                self.play(
                    LaggedStart(*[Create(d) for d in dividers], lag_ratio=0.10),
                    FadeIn(causal_box, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

            ch3_all = VGroup(
                grid, row_lbls, col_lbls, cell_marks,
                hi_row, cross_card, solo_card, dividers, causal_box,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: One FlashAttention Call and Record #58
        # -------------------------------------------------------------------
        with self.chapter(
            "One FlashAttention Call and Record #58",
            "Five lines of reshape + SDPA deliver Record #58 (1.878m -> 1.820m).",
            slug="ch4_code_record",
        ):
            with self.microbeat("d4_4a_code"):
                hdr4 = MathTex(r"\texttt{paired\_head\_attention(q, k, v)}", font_size=31, color=C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                code_box = _code_panel(
                    [
                        (r"\texttt{q\_p = q.reshape(B, 2 * T, H // 2, hd).transpose(1, 2)}", C_BLUE),
                        (r"\texttt{k\_p = k.reshape(B, 2 * T, H // 2, hd).transpose(1, 2)}", C_TEAL),
                        (r"\texttt{v\_p = v.reshape(B, 2 * T, H // 2, hd).transpose(1, 2)}", C_GOLD),
                        (r"\texttt{y\_p = F.scaled\_dot\_product\_attention(q\_p, k\_p, v\_p, is\_causal=True)}", C_YELLOW),
                        (r"\texttt{return y\_p.transpose(1, 2).reshape(B, T, H, hd)}", C_GREEN),
                    ],
                    border_color=C_TEAL,
                    font_size=17,
                ).move_to([0.0, 1.35, 0.0])

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(code_box.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.08) for ln in code_box.rows], lag_ratio=0.10),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d4_4b_benefit"):
                ben_box = _code_box(
                    r"\text{Head } k \text{ retrieves} \;\;+\;\; \text{Head } (k + H/2) \text{ refines in one fused kernel}",
                    color=C_BLUE, font_size=20, pad_x=0.34, pad_y=0.20,
                ).move_to([0.0, -0.35, 0.0])

                self.play(
                    FadeIn(ben_box, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("d4_4c_record"):
                spd = _speed_bar(
                    r"\text{Record \#58 (@classiclarryd)}",
                    r"1.878\text{m (independent MHA)}",
                    r"1.820\text{m (paired head attn)}",
                    1.878, 1.820,
                    old_color=C_RED, new_color=C_TEAL, max_w=3.4,
                ).move_to([-1.65, -1.92, 0.0])

                pill = _yellow_pill(r"-58\text{ ms} \;\;|\;\; \text{Zero Extra Params}", font_size=19)
                pill.move_to([3.45, -1.85, 0.0])

                self.play(
                    FadeIn(spd, shift=UP * 0.08),
                    FadeIn(pill, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:d5 - Bigram Hash Embedding + Sign Trick
# ===========================================================================
class Step11D5(BeatScene):
    step_id = "13:d5"
    step_title = "Bigram Hash Embedding + Sign Trick"

    NARRATION = [
        # Chapter 1: Hashing Adjacent Bigrams in O(1)
        {
            "id": "d5_1a_pairs",
            "narration": "Record sixty two gave GPT two instant phrase memory by pairing every current token with its immediate predecessor, padded with zero at position zero.",
            "pause": 0.25,
        },
        {
            "id": "d5_1b_hash",
            "narration": "A full bigram table over fifty thousand tokens would need two point five billion rows, so we hash each pair modulo table size using two large primes.",
            "pause": 0.25,
        },
        {
            "id": "d5_1c_repeat",
            "narration": "Whenever the exact same bigram reappears later in the sequence, it maps to the exact same row and pulls out the identical learned vector.",
            "pause": 0.35,
        },
        # Chapter 2: The Hash Collision Trap
        {
            "id": "d5_2a_collide",
            "narration": "Compressing millions of bigrams into a compact table creates inevitable collisions where unrelated pairs like new york and ice cream share one bucket.",
            "pause": 0.25,
        },
        {
            "id": "d5_2b_identical",
            "narration": "Without a safeguard, both colliding bigrams receive the exact same vector with cosine similarity one, making them indistinguishable to a linear layer.",
            "pause": 0.25,
        },
        {
            "id": "d5_2c_interference",
            "narration": "During backpropagation, conflicting gradients from unrelated phrases collide on that shared row and stall learning at high load factors.",
            "pause": 0.35,
        },
        # Chapter 3: Record #83's +-1 Sign Trick
        {
            "id": "d5_3a_second_hash",
            "narration": "Record eighty three solved collisions cleanly by running a second independent prime hash into a fixed pool of plus one and minus one vectors.",
            "pause": 0.25,
        },
        {
            "id": "d5_3b_flip",
            "narration": "Multiplying the bucket row elementwise by a deterministic sign mask keeps the exact L2 norm untouched while flipping half of its coordinates.",
            "pause": 0.25,
        },
        {
            "id": "d5_3c_orthog",
            "narration": "Two bigrams that share the same bucket now point nearly ninety degrees apart, so their interference averages out to zero mean.",
            "pause": 0.35,
        },
        # Chapter 4: Implementation and Dual Record Impact
        {
            "id": "d5_4a_code",
            "narration": "In six lines of PyTorch, bigram hash embed builds prev, looks up the hashed row, and multiplies by sign pool when provided.",
            "pause": 0.25,
        },
        {
            "id": "d5_4b_ablation",
            "narration": "Packing sixty four bigrams into sixteen colliding buckets stalls an unsigned hash, while the sign trick drops cross entropy by more than four times.",
            "pause": 0.25,
        },
        {
            "id": "d5_4c_records",
            "narration": "Bigram hashing triggered a massive ninety three millisecond drop at Record sixty two, and the sign trick pushed Record eighty three down to one point three two eight.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Hashing Adjacent Bigrams in O(1)
        # -------------------------------------------------------------------
        with self.chapter(
            "Hashing Adjacent Bigrams in O(1)",
            "Hash every causal token pair (prev, cur) modulo M into a compact learned embedding table.",
            slug="ch1_bigram_hash",
        ):
            with self.microbeat("d5_1a_pairs"):
                hdr1 = MathTex(r"\text{Bigram Hash Embedding: Instant Phrase Memory}", font_size=31, color=C_BLUE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))
                self.set_shape_badge(r"\texttt{out} \in \mathbb{R}^{B \times T \times D}", color=C_GREY, run_time=0.18)

                cur_vals = [1, 7, 9, 7, 9]
                prev_vals = [0, 1, 7, 9, 7]
                xs = [-4.60, -3.25, -1.90, -0.55, 0.80]

                cur_row = VGroup()
                prev_row = VGroup()
                pair_lbls = VGroup()
                for i, (p, c, x) in enumerate(zip(prev_vals, cur_vals, xs)):
                    is_rep = (p == 7 and c == 9)
                    col_c = C_YELLOW if is_rep else C_BLUE
                    rc = Rectangle(
                        width=0.98, height=0.46,
                        fill_color=lerp_hex("#000000", col_c, 0.25), fill_opacity=1.0,
                        stroke_color=col_c, stroke_width=1.6,
                    ).move_to([x, 1.55, 0.0])
                    tc = MathTex(str(c), font_size=22, color=C_WHITE).move_to(rc)
                    cur_row.add(VGroup(rc, tc))

                    rp = Rectangle(
                        width=0.98, height=0.46,
                        fill_color=lerp_hex("#000000", C_TEAL if p != 0 else C_GREY, 0.22), fill_opacity=1.0,
                        stroke_color=C_TEAL if p != 0 else C_GREY, stroke_width=1.4,
                    ).move_to([x, 0.85, 0.0])
                    tp = MathTex(str(p), font_size=22, color=C_WHITE if p != 0 else C_YELLOW).move_to(rp)
                    prev_row.add(VGroup(rp, tp))

                    pl = MathTex(rf"({p},{c})", font_size=19, color=C_YELLOW if is_rep else C_SILVER).move_to([x, 0.22, 0.0])
                    pair_lbls.add(pl)

                lbl_cur = MathTex(r"\texttt{tokens}", font_size=19, color=C_BLUE).move_to([-5.65, 1.55, 0.0])
                lbl_prev = MathTex(r"\texttt{prev}", font_size=19, color=C_TEAL).move_to([-5.65, 0.85, 0.0])

                self.play(
                    FadeIn(lbl_cur, lbl_prev),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.06) for c in cur_row], lag_ratio=0.07),
                    LaggedStart(*[FadeIn(p, shift=UP * 0.06) for p in prev_row], lag_ratio=0.07),
                    FadeIn(pair_lbls),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d5_1b_hash"):
                hash_box = _code_box(
                    r"h = (36313 \cdot \texttt{prev} + 27191 \cdot \texttt{cur}) \bmod M",
                    color=C_GOLD, font_size=20, pad_x=0.32, pad_y=0.20,
                ).move_to([-1.90, -1.10, 0.0])

                tbl = make_embedding_table(
                    r"\texttt{table } (M \times D)",
                    [r"0:\; e_0", r"\vdots", r"h_{(7,9)}:\; e_{42}", r"\vdots", r"M\!-\!1:\; e_{M-1}"],
                    highlight_indices=[2],
                    color=C_TEAL,
                    width=2.30,
                    row_h=0.40,
                    font_size=17,
                ).move_to([4.15, 0.35, 0.0])

                v2_note = MathTex(r"V^2 \approx 2.5\text{B} \;\to\; M \ll V^2", font_size=19, color=C_RED).move_to([-1.90, -2.05, 0.0])
                arr_ht = Arrow(hash_box.get_right(), tbl.rows[2].get_left(), buff=0.10, color=C_YELLOW, stroke_width=2.2)

                self.play(
                    FadeIn(hash_box, shift=UP * 0.08),
                    FadeIn(v2_note),
                    FadeIn(tbl, shift=LEFT * 0.10),
                    GrowArrow(arr_ht),
                    run_time=self.cue_time(0.78, lo=0.32, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("d5_1c_repeat"):
                # Connect both (7,9) positions (i=2 and i=4) to the hash box
                a_rep1 = Arrow(pair_lbls[2].get_bottom(), hash_box.get_top() + LEFT * 0.35, buff=0.06, color=C_YELLOW, stroke_width=2.2)
                a_rep2 = Arrow(pair_lbls[4].get_bottom(), hash_box.get_top() + RIGHT * 0.65, buff=0.06, color=C_YELLOW, stroke_width=2.2)
                same_pill = _yellow_pill(r"t=2 \text{ and } t=4:\; \text{identical } e_{42}", font_size=18).move_to([4.15, -1.85, 0.0])

                self.play(
                    GrowArrow(a_rep1),
                    GrowArrow(a_rep2),
                    FadeIn(same_pill, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

            ch1_all = VGroup(
                cur_row, prev_row, pair_lbls, lbl_cur, lbl_prev,
                hash_box, tbl, v2_note, arr_ht, a_rep1, a_rep2, same_pill,
            )

        # -------------------------------------------------------------------
        # CHAPTER 2: The Hash Collision Trap
        # -------------------------------------------------------------------
        with self.chapter(
            "The Hash Collision Trap",
            "Unsigned hash collisions map distinct bigrams to the identical vector (cos = +1.00).",
            slug="ch2_collision_trap",
        ):
            with self.microbeat("d5_2a_collide"):
                hdr2 = MathTex(r"\text{Collision Trap at } 4\times \text{ Load Factor}", font_size=32, color=C_RED)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                bg_a = make_gate_box(r"\text{``new york''}", r"(p_A, c_A)", color=C_BLUE, width=2.45, height=0.82).move_to([-4.25, 1.15, 0.0])
                bg_b = make_gate_box(r"\text{``ice cream''}", r"(p_B, c_B)", color=C_GOLD, width=2.45, height=0.82).move_to([-4.25, -0.85, 0.0])

                bucket = make_gate_box(r"\text{Bucket } h = 11", r"e_{11} \in \mathbb{R}^D", color=C_RED, width=2.55, height=1.15).move_to([-0.25, 0.15, 0.0])
                arr_a = Arrow(bg_a.get_right(), bucket.get_left() + UP * 0.25, buff=0.08, color=C_BLUE, stroke_width=2.3)
                arr_b = Arrow(bg_b.get_right(), bucket.get_left() + DOWN * 0.25, buff=0.08, color=C_GOLD, stroke_width=2.3)

                self.play(
                    FadeOut(ch1_all),
                    FadeIn(bg_a, bg_b, shift=RIGHT * 0.10),
                    FadeIn(bucket, shift=UP * 0.08),
                    GrowArrow(arr_a),
                    GrowArrow(arr_b),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d5_2b_identical"):
                vec_a = make_numeric_vector(
                    [0.82, -0.45, 0.61, 0.34], color=C_BLUE, cell_w=0.86, cell_h=0.36,
                    font_size=19, label_tex=r"e_A = e_{11}", label_dir=UP,
                ).move_to([3.05, 0.55, 0.0])
                vec_b = make_numeric_vector(
                    [0.82, -0.45, 0.61, 0.34], color=C_GOLD, cell_w=0.86, cell_h=0.36,
                    font_size=19, label_tex=r"e_B = e_{11}", label_dir=UP,
                ).move_to([4.95, 0.55, 0.0])

                cos_bad = _code_box(
                    r"\cos(e_A,\, e_B) = +1.00 \;\;(\text{inseparable!})",
                    color=C_RED, font_size=20, pad_x=0.30, pad_y=0.18,
                ).move_to([3.95, -1.35, 0.0])

                arr_out = Arrow(bucket.get_right(), [2.30, 0.15, 0.0], buff=0.08, color=C_RED, stroke_width=2.2)

                self.play(
                    GrowArrow(arr_out),
                    FadeIn(vec_a, vec_b, shift=LEFT * 0.10),
                    FadeIn(cos_bad, shift=UP * 0.08),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d5_2c_interference"):
                grad_warn = _code_box(
                    r"\nabla e_{11} = g_{\text{new york}} + g_{\text{ice cream}} \;\;\Rightarrow\;\; \text{gradient tug-of-war}",
                    color=C_RED, font_size=20, pad_x=0.34, pad_y=0.20,
                ).move_to([-0.55, -2.25, 0.0])

                self.play(
                    FadeIn(grad_warn, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.45),
                    rate_func=smooth,
                )

            ch2_all = VGroup(
                bg_a, bg_b, bucket, arr_a, arr_b, arr_out,
                vec_a, vec_b, cos_bad, grad_warn,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: Record #83's +-1 Sign Trick
        # -------------------------------------------------------------------
        with self.chapter(
            "Record #83's +-1 Sign Trick",
            "Elementwise deterministic +-1 flips preserve L2 norm and make colliding bigrams near-orthogonal.",
            slug="ch3_sign_trick",
        ):
            with self.microbeat("d5_3a_second_hash"):
                hdr3 = MathTex(r"\text{Record \#83: Independent } \pm 1 \text{ Sign Pool}", font_size=32, color=C_YELLOW)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                s_hash = _code_box(
                    r"s = (19381 \cdot \texttt{prev} + 42197 \cdot \texttt{cur}) \bmod P \;\;\Rightarrow\;\; \texttt{sign\_pool}[s] \in \{-1, +1\}^D",
                    color=C_YELLOW, font_size=19, pad_x=0.32, pad_y=0.18,
                ).move_to([0.0, 2.05, 0.0])

                base_vec = make_numeric_vector(
                    [0.82, -0.45, 0.61, 0.34], color=C_SILVER, cell_w=0.84, cell_h=0.36,
                    font_size=19, label_tex=r"e_{11}", label_dir=UP,
                ).move_to([-4.65, -0.15, 0.0])

                sign_a = make_numeric_vector(
                    [1, 1, -1, 1], color=C_BLUE, cell_w=0.62, cell_h=0.36,
                    font_size=19, label_tex=r"s_A", label_dir=UP, fmt="+.0f",
                ).move_to([-2.45, 0.50, 0.0])
                sign_b = make_numeric_vector(
                    [1, -1, 1, -1], color=C_GOLD, cell_w=0.62, cell_h=0.36,
                    font_size=19, label_tex=r"s_B", label_dir=UP, fmt="+.0f",
                ).move_to([-2.45, -1.25, 0.0])

                mul_a = MathTex(r"\odot", font_size=26, color=C_BLUE).move_to([-3.55, 0.50, 0.0])
                mul_b = MathTex(r"\odot", font_size=26, color=C_GOLD).move_to([-3.55, -1.25, 0.0])

                self.play(
                    FadeOut(ch2_all),
                    FadeIn(s_hash, shift=DOWN * 0.08),
                    FadeIn(base_vec, sign_a, sign_b, mul_a, mul_b),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d5_3b_flip"):
                out_a = make_numeric_vector(
                    [0.82, -0.45, -0.61, 0.34], color=C_BLUE, cell_w=0.84, cell_h=0.36,
                    font_size=19, label_tex=r"\tilde{e}_A", label_dir=UP,
                ).move_to([-0.35, 0.50, 0.0])
                out_b = make_numeric_vector(
                    [0.82, 0.45, 0.61, -0.34], color=C_GOLD, cell_w=0.84, cell_h=0.36,
                    font_size=19, label_tex=r"\tilde{e}_B", label_dir=UP,
                ).move_to([-0.35, -1.25, 0.0])

                eq_a = MathTex(r"=", font_size=24, color=C_SILVER).move_to([-1.45, 0.50, 0.0])
                eq_b = MathTex(r"=", font_size=24, color=C_SILVER).move_to([-1.45, -1.25, 0.0])

                norm_note = _code_box(
                    r"\|\tilde{e}_A\|_2 = \|\tilde{e}_B\|_2 = \|e_{11}\|_2",
                    color=C_TEAL, font_size=19, pad_x=0.28, pad_y=0.16,
                ).move_to([3.55, 1.05, 0.0])

                self.play(
                    FadeIn(eq_a, eq_b, out_a, out_b, shift=RIGHT * 0.10),
                    FadeIn(norm_note, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d5_3c_orthog"):
                # 2D near-orthogonal vector diagram on right
                orig = np.array([3.35, -1.25, 0.0])
                ax_h = Line(orig + LEFT * 0.35, orig + RIGHT * 1.65, color=C_DIM, stroke_width=1.4)
                ax_v = Line(orig + DOWN * 0.35, orig + UP * 1.45, color=C_DIM, stroke_width=1.4)
                va = Arrow(orig, orig + np.array([1.35, 0.15, 0.0]), buff=0.0, color=C_BLUE, stroke_width=3.0)
                vb = Arrow(orig, orig + np.array([0.08, 1.32, 0.0]), buff=0.0, color=C_GOLD, stroke_width=3.0)
                la = MathTex(r"\tilde{e}_A", font_size=20, color=C_BLUE).next_to(va.get_end(), RIGHT, buff=0.08)
                lb = MathTex(r"\tilde{e}_B", font_size=20, color=C_GOLD).next_to(vb.get_end(), UP, buff=0.06)
                cos_good = MathTex(r"\mathbb{E}[\langle \tilde{e}_A, \tilde{e}_B \rangle] = 0", font_size=21, color=C_GREEN).move_to([3.55, -2.25, 0.0])

                self.play(
                    Create(ax_h), Create(ax_v),
                    GrowArrow(va), GrowArrow(vb),
                    FadeIn(la, lb, cos_good),
                    run_time=self.cue_time(0.76, lo=0.30, hi=1.55),
                    rate_func=smooth,
                )

            ch3_all = VGroup(
                s_hash, base_vec, sign_a, sign_b, mul_a, mul_b,
                out_a, out_b, eq_a, eq_b, norm_note,
                ax_h, ax_v, va, vb, la, lb, cos_good,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Implementation and Dual Record Impact
        # -------------------------------------------------------------------
        with self.chapter(
            "Implementation and Dual Record Impact",
            "6 lines deliver Record #62 (-93ms) and Record #83 (Sign Trick, 1.328m).",
            slug="ch4_code_ablation",
        ):
            with self.microbeat("d5_4a_code"):
                hdr4 = MathTex(r"\texttt{bigram\_hash\_embed(tokens, table, sign\_pool)}", font_size=29, color=C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                code_box = _code_panel(
                    [
                        (r"\texttt{prev = torch.cat([torch.zeros\_like(tokens[:, :1]), tokens[:, :-1]], dim=1)}", C_SILVER),
                        (r"\texttt{h = (prev * 36313 + tokens * 27191) \% table\_size}", C_BLUE),
                        (r"\texttt{out = table(h)}", C_TEAL),
                        (r"\texttt{if sign\_pool is not None:}", C_YELLOW),
                        (r"\texttt{    s\_idx = (prev * 19381 + tokens * 42197) \% sign\_pool.size(0)}", C_GOLD),
                        (r"\texttt{    out = out * sign\_pool[s\_idx]}", C_GREEN),
                    ],
                    border_color=C_TEAL,
                    font_size=16,
                    buff=0.12,
                ).move_to([0.0, 1.38, 0.0])

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(code_box.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.08) for ln in code_box.rows], lag_ratio=0.09),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d5_4b_ablation"):
                abl = _speed_bar(
                    r"\text{4x-Load Collision Probe (64 pairs / 16 buckets)}",
                    r"\text{Unsigned hash (stalls)}",
                    r"\pm 1\text{ Sign Trick (> 4x lower CE)}",
                    1.12, 0.14,
                    old_color=C_RED, new_color=C_GREEN, max_w=3.2,
                ).move_to([-2.55, -0.95, 0.0])

                self.play(
                    FadeIn(abl, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("d5_4c_records"):
                rec = _speed_bar(
                    r"\text{Record \#62 (-93ms) \& \#83 (+Sign)}",
                    r"1.748\text{m (no bigram hash)}",
                    r"1.328\text{m (with Sign Trick)}",
                    1.748, 1.328,
                    old_color=C_RED, new_color=C_TEAL, max_w=2.8,
                ).move_to([2.90, -0.95, 0.0])

                pill = _yellow_pill(r"\#62:\; 1.748\text{m} \to 1.655\text{m} \quad|\quad \#83:\; 1.353\text{m} \to 1.328\text{m}", font_size=18)
                pill.move_to([-0.20, -2.42, 0.0])

                self.play(
                    FadeIn(rec, shift=LEFT * 0.10),
                    FadeIn(pill, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:d6 - Partitioned Hyperconnections (Single Saved-Activation Residual)
# ===========================================================================
class Step11D6(BeatScene):
    step_id = "13:d6"
    step_title = "Partitioned Hyperconnections (Single Saved-Activation Residual)"

    NARRATION = [
        # Chapter 1: From Wide Multi-Stream HC to One Saved Stream
        {
            "id": "d6_1a_hc",
            "narration": "Full Hyperconnections widen the residual highway into four parallel streams, boosting expressivity but quadrupling activation memory traffic.",
            "pause": 0.25,
        },
        {
            "id": "d6_1b_simplify",
            "narration": "Record seventy three introduced Partitioned Hyperconnections, and Record seventy seven simplified them to just one main stream plus one saved activation.",
            "pause": 0.25,
        },
        {
            "id": "d6_1c_goal",
            "narration": "That sleek two track layout keeps multi stream residual expressivity while paying only one extra tensor of activation memory.",
            "pause": 0.35,
        },
        # Chapter 2: Per-Layer Learned Mixing
        {
            "id": "d6_2a_block",
            "narration": "Before each transformer block i, a learned pair of scalar weights blends the current main stream x with the saved anchor x saved.",
            "pause": 0.25,
        },
        {
            "id": "d6_2b_update",
            "narration": "The block transforms that mixed input h in and adds its output strictly to the main stream, leaving x saved untouched as a clean reference.",
            "pause": 0.25,
        },
        {
            "id": "d6_2c_weights",
            "narration": "Setting mix weights to one and zero recovers a standard residual stack exactly, while learned weights route gradients cleanly into both streams.",
            "pause": 0.35,
        },
        # Chapter 3: Mid-Depth Anchor Refresh
        {
            "id": "d6_3a_stack",
            "narration": "Across a six layer stack, x saved starts as a snapshot of the raw input embedding x zero.",
            "pause": 0.25,
        },
        {
            "id": "d6_3b_refresh",
            "narration": "Right at mid depth, layer three refreshes x saved by copying the updated main stream into the saved track.",
            "pause": 0.25,
        },
        {
            "id": "d6_3c_late",
            "narration": "Early blocks can therefore reference fresh token features while deeper blocks mix against a richer mid depth semantic anchor.",
            "pause": 0.35,
        },
        # Chapter 4: Eight-Line Forward Pass and Records #73 & #77
        {
            "id": "d6_4a_code",
            "narration": "The entire single saved hyperconnection loop fits in eight lines of PyTorch with one conditional refresh at mid depth.",
            "pause": 0.25,
        },
        {
            "id": "d6_4b_memory",
            "narration": "Compared to four stream hyperconnections, storing one saved activation cuts residual stream memory in half with almost identical modeling power.",
            "pause": 0.25,
        },
        {
            "id": "d6_4c_record",
            "narration": "Partitioned Hyperconnections and their single saved simplification carried the speedrun from one point four nine six minutes down to one point four three five.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: From Wide Multi-Stream HC to One Saved Stream
        # -------------------------------------------------------------------
        with self.chapter(
            "From Wide Multi-Stream HC to One Saved Stream",
            "Collapse 4 parallel HC streams into (x, x_saved): multi-stream power at 1x extra memory.",
            slug="ch1_stream_cost",
        ):
            with self.microbeat("d6_1a_hc"):
                hdr1 = MathTex(r"\text{Partitioned Hyperconnections: Single Saved Stream}", font_size=31, color=C_BLUE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))
                self.set_shape_badge(r"\texttt{mix\_weights} \in \mathbb{R}^{L \times 2}", color=C_GREY, run_time=0.18)

                # Left: 4-stream HC
                hc_title = MathTex(r"\text{4-Stream HC } (4\times \text{ mem})", font_size=21, color=C_RED).move_to([-3.25, 1.95, 0.0])
                hc_lanes = VGroup()
                for j in range(4):
                    y = 1.25 - j * 0.58
                    ln = Rectangle(
                        width=3.70, height=0.36,
                        fill_color=lerp_hex("#000000", C_RED if j >= 2 else C_BLUE, 0.24),
                        fill_opacity=1.0, stroke_color=C_RED if j >= 2 else C_BLUE, stroke_width=1.4,
                    ).move_to([-3.25, y, 0.0])
                    t = MathTex(rf"\text{{stream }} {j}", font_size=18, color=C_WHITE).move_to(ln)
                    hc_lanes.add(VGroup(ln, t))

                self.play(
                    FadeIn(hc_title),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.10) for ln in hc_lanes], lag_ratio=0.10),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d6_1b_simplify"):
                arr_sim = Arrow([-1.15, 0.40, 0.0], [0.25, 0.40, 0.0], buff=0.06, color=C_YELLOW, stroke_width=2.5)
                sim_lbl = MathTex(r"\text{Rec \#77}", font_size=19, color=C_YELLOW).next_to(arr_sim, UP, buff=0.08)

                s2_title = MathTex(r"\text{Single Saved HC } (1\times \text{ extra})", font_size=21, color=C_TEAL).move_to([3.10, 1.95, 0.0])
                main_lane = Rectangle(
                    width=4.05, height=0.52,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.30), fill_opacity=1.0,
                    stroke_color=C_BLUE, stroke_width=1.8,
                ).move_to([3.10, 1.00, 0.0])
                main_t = MathTex(r"x\;\; (\text{active main stream})", font_size=20, color=C_WHITE).move_to(main_lane)

                save_lane = Rectangle(
                    width=4.05, height=0.52,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.28), fill_opacity=1.0,
                    stroke_color=C_GOLD, stroke_width=1.8,
                ).move_to([3.10, -0.05, 0.0])
                save_t = MathTex(r"x_{\text{saved}}\;\; (\text{single anchor})", font_size=20, color=C_GOLD).move_to(save_lane)

                cross1 = Line(hc_lanes[2].get_left(), hc_lanes[2].get_right(), color=C_RED, stroke_width=2.6)
                cross2 = Line(hc_lanes[3].get_left(), hc_lanes[3].get_right(), color=C_RED, stroke_width=2.6)

                self.play(
                    Create(cross1), Create(cross2),
                    GrowArrow(arr_sim), FadeIn(sim_lbl),
                    FadeIn(s2_title, main_lane, main_t, save_lane, save_t, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.78, lo=0.32, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("d6_1c_goal"):
                goal_box = _code_box(
                    r"\text{Every layer blends } (x,\, x_{\text{saved}}) \text{ via learned } (w_{\text{main}},\, w_{\text{save}})",
                    color=C_YELLOW, font_size=21, pad_x=0.34, pad_y=0.20,
                ).move_to([0.0, -1.95, 0.0])

                self.play(
                    FadeIn(goal_box, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.45),
                    rate_func=smooth,
                )

            ch1_all = VGroup(
                hc_title, hc_lanes, cross1, cross2, arr_sim, sim_lbl,
                s2_title, main_lane, main_t, save_lane, save_t, goal_box,
            )

        # -------------------------------------------------------------------
        # CHAPTER 2: Per-Layer Learned Mixing
        # -------------------------------------------------------------------
        with self.chapter(
            "Per-Layer Learned Mixing",
            "h_in = w_main * x + w_save * x_saved feeds blk(h_in), updating only main stream x.",
            slug="ch2_per_layer_mix",
        ):
            with self.microbeat("d6_2a_block"):
                hdr2 = MathTex(r"\text{Layer } i\text{: Mix Into } h_{\text{in}}\text{, Update Only } x", font_size=31, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                # Two rails: main rail y=+1.35, saved rail y=-1.35
                rail_main = Arrow([-5.40, 1.35, 0.0], [5.40, 1.35, 0.0], buff=0.0, color=C_BLUE, stroke_width=3.0)
                rail_save = Arrow([-5.40, -1.35, 0.0], [5.40, -1.35, 0.0], buff=0.0, color=C_GOLD, stroke_width=3.0)
                lbl_rm = MathTex(r"x", font_size=24, color=C_BLUE).next_to(rail_main.get_start(), LEFT, buff=0.12)
                lbl_rs = MathTex(r"x_{\text{saved}}", font_size=22, color=C_GOLD).next_to(rail_save.get_start(), LEFT, buff=0.12)

                mix_node = make_gate_box(r"h_{\text{in}}", r"w_m x + w_s x_{\text{saved}}", color=C_YELLOW, width=2.55, height=0.88).move_to([-1.65, 0.0, 0.0])
                tap_m = Arrow([-3.10, 1.35, 0.0], mix_node.get_top() + LEFT * 0.35, buff=0.04, color=C_BLUE, stroke_width=2.2)
                tap_s = Arrow([-3.10, -1.35, 0.0], mix_node.get_bottom() + LEFT * 0.35, buff=0.04, color=C_GOLD, stroke_width=2.2)
                wm_lbl = MathTex(r"w_{\text{main}}", font_size=19, color=C_BLUE).move_to([-3.05, 0.72, 0.0])
                ws_lbl = MathTex(r"w_{\text{save}}", font_size=19, color=C_GOLD).move_to([-3.05, -0.72, 0.0])

                self.play(
                    FadeOut(ch1_all),
                    GrowArrow(rail_main), GrowArrow(rail_save),
                    FadeIn(lbl_rm, lbl_rs),
                    FadeIn(mix_node, shift=UP * 0.06),
                    GrowArrow(tap_m), GrowArrow(tap_s),
                    FadeIn(wm_lbl, ws_lbl),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d6_2b_update"):
                blk_box = make_gate_box(r"\texttt{blk}_i(h_{\text{in}})", r"\text{Attn / MLP}", color=C_TEAL, width=2.25, height=0.88).move_to([1.60, 0.0, 0.0])
                arr_mb = Arrow(mix_node.get_right(), blk_box.get_left(), buff=0.06, color=C_YELLOW, stroke_width=2.3)

                plus_c = Circle(radius=0.26, color=C_GREEN, stroke_width=2.0, fill_color=C_CELL_BG, fill_opacity=1.0).move_to([3.55, 1.35, 0.0])
                plus_t = MathTex(r"+", font_size=26, color=C_GREEN).move_to(plus_c)
                arr_up = Arrow(blk_box.get_right(), plus_c.get_bottom(), buff=0.06, color=C_GREEN, stroke_width=2.4)
                untouch = MathTex(r"\text{untouched!}", font_size=19, color=C_GOLD).move_to([3.55, -1.72, 0.0])

                self.play(
                    GrowArrow(arr_mb),
                    FadeIn(blk_box, shift=RIGHT * 0.08),
                    GrowArrow(arr_up),
                    FadeIn(plus_c, plus_t, untouch),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d6_2c_weights"):
                w_cmp = _code_box(
                    r"[1.0,\, 0.0] \Rightarrow \text{standard residual} \quad|\quad [0.7,\, 0.3] \Rightarrow \text{active cross-stream blend}",
                    color=C_GREEN, font_size=19, pad_x=0.30, pad_y=0.18,
                ).move_to([0.0, -2.35, 0.0])

                self.play(
                    FadeIn(w_cmp, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.45),
                    rate_func=smooth,
                )

            ch2_all = VGroup(
                rail_main, rail_save, lbl_rm, lbl_rs, mix_node, tap_m, tap_s,
                wm_lbl, ws_lbl, blk_box, arr_mb, plus_c, plus_t, arr_up, untouch, w_cmp,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: Mid-Depth Anchor Refresh (i == mid)
        # -------------------------------------------------------------------
        with self.chapter(
            "Mid-Depth Anchor Refresh",
            "x_saved starts as x_0 and refreshes once at mid-depth (i == len(blocks) // 2).",
            slug="ch3_mid_refresh",
        ):
            with self.microbeat("d6_3a_stack"):
                hdr3 = MathTex(r"\text{6-Layer Stack With Mid-Depth Refresh } (i = 3)", font_size=31, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                layer_xs = [-4.25, -2.55, -0.85, 0.85, 2.55, 4.25]
                blocks_g = VGroup()
                for i, x in enumerate(layer_xs):
                    col = C_BLUE if i <= 3 else C_TEAL
                    b = Rectangle(
                        width=1.18, height=0.68,
                        fill_color=lerp_hex("#000000", col, 0.25), fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.6,
                    ).move_to([x, 1.05, 0.0])
                    t = MathTex(rf"L_{i}", font_size=22, color=C_WHITE).move_to(b)
                    blocks_g.add(VGroup(b, t))

                main_links = VGroup(*[
                    Arrow(blocks_g[i].get_right(), blocks_g[i + 1].get_left(), buff=0.05, color=C_BLUE, stroke_width=2.0)
                    for i in range(5)
                ])
                save_early = Line([-5.30, -0.85, 0.0], [1.65, -0.85, 0.0], color=C_GOLD, stroke_width=3.2)
                init_lbl = MathTex(r"x_{\text{saved}} = x_0", font_size=20, color=C_GOLD).move_to([-3.65, -1.30, 0.0])

                early_taps = VGroup(*[
                    Arrow([layer_xs[i], -0.85, 0.0], blocks_g[i].get_bottom(), buff=0.05, color=C_GOLD, stroke_width=1.6)
                    for i in range(4)
                ])

                self.play(
                    FadeOut(ch2_all),
                    LaggedStart(*[FadeIn(b, shift=UP * 0.06) for b in blocks_g], lag_ratio=0.07),
                    LaggedStart(*[GrowArrow(a) for a in main_links], lag_ratio=0.06),
                    Create(save_early),
                    FadeIn(init_lbl),
                    LaggedStart(*[GrowArrow(a) for a in early_taps], lag_ratio=0.07),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d6_3b_refresh"):
                # Mid-depth refresh right after L_3 (between x=0.85 and x=2.55 -> x=1.70)
                rx = 1.70
                ref_arrow = Arrow([rx, 1.05, 0.0], [rx, -0.85, 0.0], buff=0.04, color=C_YELLOW, stroke_width=3.4)
                ref_pill = _yellow_pill(r"i = \texttt{mid}:\; x_{\text{saved}} \leftarrow x", font_size=18).move_to([rx, 2.05, 0.0])

                save_late = Line([rx, -0.85, 0.0], [5.30, -0.85, 0.0], color=C_TEAL, stroke_width=3.4)
                late_lbl = MathTex(r"x_{\text{saved}} = x_{\text{mid}}", font_size=20, color=C_TEAL).move_to([3.55, -1.30, 0.0])

                self.play(
                    GrowArrow(ref_arrow),
                    FadeIn(ref_pill, shift=DOWN * 0.08),
                    Create(save_late),
                    FadeIn(late_lbl),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d6_3c_late"):
                late_taps = VGroup(*[
                    Arrow([layer_xs[i], -0.85, 0.0], blocks_g[i].get_bottom(), buff=0.05, color=C_TEAL, stroke_width=2.0)
                    for i in (4, 5)
                ])
                summary_c3 = _code_box(
                    r"\text{Early layers read } x_0 \text{ (syntax)} \quad|\quad \text{Late layers read } x_{\text{mid}} \text{ (semantics)}",
                    color=C_GREEN, font_size=19, pad_x=0.32, pad_y=0.18,
                ).move_to([0.0, -2.25, 0.0])

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in late_taps], lag_ratio=0.12),
                    FadeIn(summary_c3, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

            ch3_all = VGroup(
                blocks_g, main_links, save_early, init_lbl, early_taps,
                ref_arrow, ref_pill, save_late, late_lbl, late_taps, summary_c3,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Eight-Line Forward Pass and Records #73 & #77
        # -------------------------------------------------------------------
        with self.chapter(
            "Eight-Line Loop and Records #73 & #77",
            "Single saved activation delivers Hyperconnection speedups from 1.496m down to 1.435m.",
            slug="ch4_code_record",
        ):
            with self.microbeat("d6_4a_code"):
                hdr4 = MathTex(r"\texttt{single\_saved\_hc\_forward(x, blocks, mix\_weights)}", font_size=28, color=C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                code_box = _code_panel(
                    [
                        (r"\texttt{x\_saved = x;  mid = len(blocks) // 2}", C_GOLD),
                        (r"\texttt{for i, blk in enumerate(blocks):}", C_SILVER),
                        (r"\texttt{    w\_main, w\_save = mix\_weights[i, 0], mix\_weights[i, 1]}", C_BLUE),
                        (r"\texttt{    h\_in = w\_main * x + w\_save * x\_saved}", C_YELLOW),
                        (r"\texttt{    x = x + blk(h\_in)}", C_GREEN),
                        (r"\texttt{    if i == mid: x\_saved = x}", C_TEAL),
                    ],
                    border_color=C_TEAL,
                    font_size=17,
                    buff=0.12,
                ).move_to([0.0, 1.38, 0.0])

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(code_box.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.08) for ln in code_box.rows], lag_ratio=0.09),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d6_4b_memory"):
                mem_cmp = _speed_bar(
                    r"\text{Residual Stream Memory}",
                    r"4\times\text{ (4-stream HC)}",
                    r"2\times\text{ (main + 1 saved)}",
                    4.0, 2.0,
                    old_color=C_RED, new_color=C_GREEN, max_w=3.2,
                ).move_to([-2.55, -0.95, 0.0])

                self.play(
                    FadeIn(mem_cmp, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("d6_4c_record"):
                spd = _speed_bar(
                    r"\text{Hyperconnection Arc (\#73} \to \text{\#77)}",
                    r"1.496\text{m (pre-HC)}",
                    r"1.435\text{m (single saved)}",
                    1.496, 1.435,
                    old_color=C_RED, new_color=C_TEAL, max_w=2.8,
                ).move_to([2.85, -0.95, 0.0])

                pill = _yellow_pill(r"\#73 \to \#77:\; 1.496\text{m} \to 1.435\text{m} \;\;|\;\; 1\times \text{ Extra Mem}", font_size=18)
                pill.move_to([-0.20, -2.42, 0.0])

                self.play(
                    FadeIn(spd, shift=LEFT * 0.10),
                    FadeIn(pill, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:d7 - Paired-Head Muon Orthogonalization
# ===========================================================================
class Step11D7(BeatScene):
    step_id = "13:d7"
    step_title = "Paired-Head Muon Orthogonalization"

    NARRATION = [
        # Chapter 1: The Geometry Mismatch in Full-Matrix Muon
        {
            "id": "d7_1a_matrix",
            "narration": "Standard Muon orthogonalizes the entire query or key projection gradient as one tall matrix of shape H times head dim by D.",
            "pause": 0.25,
        },
        {
            "id": "d7_1b_imbalance",
            "narration": "Imagine head pair zero develops a gradient ten times larger than head pairs one and two during a training spike.",
            "pause": 0.25,
        },
        {
            "id": "d7_1c_starve",
            "narration": "When Newton Schulz runs globally across all rows, the loud pair dominates the shared singular spectrum while quieter pairs get starved.",
            "pause": 0.35,
        },
        # Chapter 2: Slicing G_qk Into Paired-Head Blocks
        {
            "id": "d7_2a_recall",
            "narration": "Record eighty observed that under Paired Head Attention, each true functional unit is a head pair of two times head dim rows.",
            "pause": 0.25,
        },
        {
            "id": "d7_2b_split",
            "narration": "So we reshape the gradient matrix into H over two independent slices, each with shape two times head dim by model dimension D.",
            "pause": 0.25,
        },
        {
            "id": "d7_2c_parallel",
            "narration": "Running five step Newton Schulz separately on each paired slice completely isolates pair zero's spike from every other pair.",
            "pause": 0.35,
        },
        # Chapter 3: Independent Singular-Value & Norm Equalization
        {
            "id": "d7_3a_sv_before",
            "narration": "Before orthogonalization, pair zero's singular values tower near ten while pairs one and two sit near one.",
            "pause": 0.25,
        },
        {
            "id": "d7_3b_sv_after",
            "narration": "After paired Newton Schulz, every single pair snaps cleanly onto near unit singular values, giving flat well conditioned spectra across all pairs.",
            "pause": 0.25,
        },
        {
            "id": "d7_3c_norms",
            "narration": "Now every head pair matches in Frobenius norm and takes an equally balanced orthogonal update step every iteration.",
            "pause": 0.35,
        },
        # Chapter 4: Five-Line Reshape and Record #80
        {
            "id": "d7_4a_code",
            "narration": "In five lines of PyTorch, paired head muon orth reshapes G into head pairs, applies zeropower via newtonschulz five per slice, and reshapes back.",
            "pause": 0.25,
        },
        {
            "id": "d7_4b_symmetry",
            "narration": "This embodies a deep optimizer lesson: always align orthogonalization blocks with the model's true architectural units.",
            "pause": 0.25,
        },
        {
            "id": "d7_4c_record",
            "narration": "Record eighty trimmed training time from one point four one one minutes to one point four zero six, capping Era four's leap from two point one seven down to one point four zero.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The Geometry Mismatch in Full-Matrix Muon
        # -------------------------------------------------------------------
        with self.chapter(
            "Geometry Mismatch in Full-Matrix Muon",
            "Global NS5 on (H*hd, D) lets a 10x gradient spike in Pair 0 starve quieter head pairs.",
            slug="ch1_full_muon_flaw",
        ):
            with self.microbeat("d7_1a_matrix"):
                hdr1 = MathTex(r"\text{Paired-Head Muon: Aligning Optimizer to Attention}", font_size=31, color=C_BLUE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))
                self.set_shape_badge(r"G_{qk} \in \mathbb{R}^{(H \cdot d_h) \times D}", color=C_GREY, run_time=0.18)

                # Stacked matrix (3 pairs = 6 heads)
                pair_specs = [
                    (r"\text{Pair 0 } (H_0, H_1)", C_BLUE),
                    (r"\text{Pair 1 } (H_2, H_3)", C_TEAL),
                    (r"\text{Pair 2 } (H_4, H_5)", C_PURPLE),
                ]
                stack_slabs = VGroup()
                for idx, (lbl_t, col) in enumerate(pair_specs):
                    r = Rectangle(
                        width=3.20, height=0.82,
                        fill_color=lerp_hex("#000000", col, 0.25), fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.6,
                    )
                    t = MathTex(lbl_t, font_size=20, color=C_WHITE).move_to(r)
                    stack_slabs.add(VGroup(r, t))
                stack_slabs.arrange(DOWN, buff=0.04).move_to([-3.65, 0.25, 0.0])
                stack_br = make_brackets(stack_slabs, color=C_SILVER, buff=0.10, tick=0.12, stroke_width=1.8)
                stack_hdr = MathTex(r"G_{qk}\; (H \cdot d_h \times D)", font_size=21, color=C_SILVER).next_to(stack_slabs, UP, buff=0.18)

                self.play(
                    LaggedStart(*[FadeIn(s, shift=UP * 0.06) for s in stack_slabs], lag_ratio=0.10),
                    FadeIn(stack_br, stack_hdr),
                    run_time=self.cue_time(0.75, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d7_1b_imbalance"):
                spike_pill = _yellow_pill(r"\times 10\text{ Spike!}", font_size=18).next_to(stack_slabs[0], LEFT, buff=0.16)
                quiet_1 = MathTex(r"1\times", font_size=19, color=C_GREY).next_to(stack_slabs[1], LEFT, buff=0.22)
                quiet_2 = MathTex(r"1\times", font_size=19, color=C_GREY).next_to(stack_slabs[2], LEFT, buff=0.22)

                self.play(
                    stack_slabs[0][0].animate.set_fill(lerp_hex("#000000", C_RED, 0.50), opacity=1.0).set_stroke(C_RED, width=2.4),
                    FadeIn(spike_pill, shift=RIGHT * 0.08),
                    FadeIn(quiet_1, quiet_2),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d7_1c_starve"):
                ns_global = make_gate_box(r"\text{Global NS5}", r"\text{full } G_{qk}", color=C_RED, width=2.25, height=0.92).move_to([-0.25, 0.25, 0.0])
                arr_g1 = Arrow(stack_br.get_right(), ns_global.get_left(), buff=0.08, color=C_SILVER, stroke_width=2.2)

                # Output pair norm bars showing imbalance
                bar_title = MathTex(r"\text{Output Pair Norms}", font_size=20, color=C_RED).move_to([3.55, 1.55, 0.0])
                norm_bars = VGroup()
                bar_data = [(r"P_0", 2.95, C_RED, r"3.8"), (r"P_1", 1.15, C_GREY, r"1.4"), (r"P_2", 1.10, C_GREY, r"1.3")]
                for idx, (nm, bw, col, val_s) in enumerate(bar_data):
                    yp = 0.85 - idx * 0.68
                    lb = MathTex(nm, font_size=19, color=col).move_to([1.65, yp, 0.0])
                    br = Rectangle(
                        width=bw, height=0.36,
                        fill_color=lerp_hex("#000000", col, 0.42), fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.6,
                    ).move_to([2.05 + bw / 2.0, yp, 0.0])
                    vt = MathTex(val_s, font_size=18, color=col).next_to(br, RIGHT, buff=0.12)
                    norm_bars.add(VGroup(lb, br, vt))

                arr_g2 = Arrow(ns_global.get_right(), [1.35, 0.25, 0.0], buff=0.06, color=C_RED, stroke_width=2.2)
                starve_note = _code_box(
                    r"\text{Full-matrix NS5 lets } P_0 \text{ starve } P_1, P_2",
                    color=C_RED, font_size=19, pad_x=0.30, pad_y=0.18,
                ).move_to([0.45, -1.95, 0.0])

                self.play(
                    GrowArrow(arr_g1),
                    FadeIn(ns_global),
                    GrowArrow(arr_g2),
                    FadeIn(bar_title, norm_bars, shift=LEFT * 0.10),
                    FadeIn(starve_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.78, lo=0.32, hi=1.60),
                    rate_func=smooth,
                )

            ch1_all = VGroup(
                stack_slabs, stack_br, stack_hdr, spike_pill, quiet_1, quiet_2,
                ns_global, arr_g1, arr_g2, bar_title, norm_bars, starve_note,
            )

        # -------------------------------------------------------------------
        # CHAPTER 2: Slicing G_qk Into Paired-Head Blocks
        # -------------------------------------------------------------------
        with self.chapter(
            "Slicing G_qk Into Paired-Head Blocks",
            "Reshape (H*hd, D) -> (H//2, 2*hd, D) and run Newton-Schulz5 independently per pair.",
            slug="ch2_pair_slicing",
        ):
            with self.microbeat("d7_2a_recall"):
                hdr2 = MathTex(r"\text{Split } G_{qk} \text{ Into } H/2 \text{ Paired-Head Slices}", font_size=31, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                # Compact full block on left
                full_blk = make_gate_box(r"G_{qk}", r"(H \cdot d_h,\, D)", color=C_SILVER, width=2.25, height=2.55).move_to([-4.55, 0.15, 0.0])
                recall_note = _code_box(
                    r"\text{From 10:d4: attention pairs } (2k,\, 2k+1) \;\Rightarrow\; 2 d_h \text{ rows per unit}",
                    color=C_GOLD, font_size=19, pad_x=0.32, pad_y=0.18,
                ).move_to([0.65, 2.05, 0.0])

                self.play(
                    FadeOut(ch1_all),
                    FadeIn(full_blk, shift=RIGHT * 0.10),
                    FadeIn(recall_note, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("d7_2b_split"):
                slice_ys = [1.05, -0.05, -1.15]
                slice_cols = [C_RED, C_TEAL, C_PURPLE]
                slice_boxes = VGroup()
                split_arrows = VGroup()
                for i, (y, col) in enumerate(zip(slice_ys, slice_cols)):
                    sb = make_gate_box(rf"G_{{\text{{pair}},{i}}}", r"(2 d_h,\, D)", color=col, width=2.20, height=0.76).move_to([-1.05, y, 0.0])
                    slice_boxes.add(sb)
                    split_arrows.add(Arrow(full_blk.get_right(), sb.get_left(), buff=0.06, color=col, stroke_width=2.0))

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in split_arrows], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(s, shift=RIGHT * 0.10) for s in slice_boxes], lag_ratio=0.10),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d7_2c_parallel"):
                ns_boxes = VGroup()
                out_boxes = VGroup()
                mid_arrows = VGroup()
                out_arrows = VGroup()
                for i, (y, col) in enumerate(zip(slice_ys, slice_cols)):
                    nb = make_gate_box(r"\text{NS5}", r"\text{indep.}", color=C_YELLOW, width=1.45, height=0.72).move_to([1.65, y, 0.0])
                    ob = make_gate_box(rf"O_{{\text{{pair}},{i}}}", r"\sigma \approx 1", color=C_GREEN, width=1.95, height=0.72).move_to([4.25, y, 0.0])
                    ns_boxes.add(nb)
                    out_boxes.add(ob)
                    mid_arrows.add(Arrow(slice_boxes[i].get_right(), nb.get_left(), buff=0.06, color=col, stroke_width=2.0))
                    out_arrows.add(Arrow(nb.get_right(), ob.get_left(), buff=0.06, color=C_GREEN, stroke_width=2.0))

                iso_note = _code_box(
                    r"\text{Pair 0's } 10\times \text{ spike is strictly isolated from Pairs 1 and 2}",
                    color=C_GREEN, font_size=19, pad_x=0.30, pad_y=0.18,
                ).move_to([0.25, -2.25, 0.0])

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in mid_arrows], lag_ratio=0.08),
                    LaggedStart(*[FadeIn(nb) for nb in ns_boxes], lag_ratio=0.08),
                    LaggedStart(*[GrowArrow(a) for a in out_arrows], lag_ratio=0.08),
                    LaggedStart(*[FadeIn(ob, shift=RIGHT * 0.08) for ob in out_boxes], lag_ratio=0.08),
                    FadeIn(iso_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.78, lo=0.32, hi=1.60),
                    rate_func=smooth,
                )

            ch2_all = VGroup(
                full_blk, recall_note, slice_boxes, split_arrows,
                ns_boxes, out_boxes, mid_arrows, out_arrows, iso_note,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: Independent Singular-Value & Norm Equalization
        # -------------------------------------------------------------------
        with self.chapter(
            "Singular-Value & Norm Equalization",
            "Every paired-head slice emerges with near-unit singular values and matched Frobenius norm.",
            slug="ch3_spectrum_equalize",
        ):
            with self.microbeat("d7_3a_sv_before"):
                hdr3 = MathTex(r"\text{Per-Pair Singular Spectra: Before } \to \text{ After NS5}", font_size=31, color=C_YELLOW)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                # Three side-by-side mini bar charts showing singular values before -> after
                pair_xs = [-3.90, 0.0, 3.90]
                before_sv = [
                    [2.10, 1.85, 1.55, 1.25],  # Pair 0 scaled 10x
                    [0.36, 0.30, 0.24, 0.18],  # Pair 1 quiet
                    [0.34, 0.28, 0.22, 0.16],  # Pair 2 quiet
                ]
                after_sv = [
                    [1.02, 0.96, 0.90, 0.84],
                    [1.00, 0.95, 0.89, 0.82],
                    [0.99, 0.94, 0.88, 0.83],
                ]
                p_titles = [r"\text{Pair 0 } (10\times \text{ raw})", r"\text{Pair 1 } (1\times \text{ raw})", r"\text{Pair 2 } (1\times \text{ raw})"]
                p_cols = [C_RED, C_TEAL, C_PURPLE]

                baselines = VGroup()
                unit_lines = VGroup()
                panel_hdrs = VGroup()
                sv_bars_all = VGroup()
                base_y = -0.85

                for p_idx in range(3):
                    cx = pair_xs[p_idx]
                    bl = Line([cx - 1.35, base_y, 0.0], [cx + 1.35, base_y, 0.0], color=C_SILVER, stroke_width=1.4)
                    ul = DashedLine([cx - 1.35, base_y + 1.0, 0.0], [cx + 1.35, base_y + 1.0, 0.0], color=C_YELLOW, stroke_width=1.2)
                    ph = MathTex(p_titles[p_idx], font_size=19, color=p_cols[p_idx]).move_to([cx, 1.68, 0.0])
                    baselines.add(bl)
                    unit_lines.add(ul)
                    panel_hdrs.add(ph)

                    bars_p = VGroup()
                    for k, h in enumerate(before_sv[p_idx]):
                        bx = cx - 0.84 + k * 0.56
                        bar = Rectangle(
                            width=0.38, height=h,
                            fill_color=lerp_hex("#000000", p_cols[p_idx], 0.45), fill_opacity=1.0,
                            stroke_color=p_cols[p_idx], stroke_width=1.5,
                        ).move_to([bx, base_y + h / 2.0, 0.0])
                        bars_p.add(bar)
                    sv_bars_all.add(bars_p)

                u_lbl = MathTex(r"\sigma = 1", font_size=18, color=C_YELLOW).next_to(unit_lines[0], LEFT, buff=0.10)

                self.play(
                    FadeOut(ch2_all),
                    FadeIn(baselines, unit_lines, u_lbl, panel_hdrs),
                    FadeIn(sv_bars_all, shift=UP * 0.08),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d7_3b_sv_after"):
                anims = []
                for p_idx in range(3):
                    cx = pair_xs[p_idx]
                    for k, h_new in enumerate(after_sv[p_idx]):
                        bx = cx - 0.84 + k * 0.56
                        target_r = Rectangle(
                            width=0.38, height=h_new,
                            fill_color=lerp_hex("#000000", C_GREEN, 0.48), fill_opacity=1.0,
                            stroke_color=C_GREEN, stroke_width=1.6,
                        ).move_to([bx, base_y + h_new / 2.0, 0.0])
                        anims.append(sv_bars_all[p_idx][k].animate.become(target_r))

                after_badge = MathTex(r"\text{All slices: } \sigma_{\min} > 0.55,\; \sigma \approx 1.0", font_size=21, color=C_GREEN).move_to([0.0, -1.45, 0.0])

                self.play(
                    *anims,
                    FadeIn(after_badge, shift=UP * 0.08),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("d7_3c_norms"):
                eq_norms = _code_box(
                    r"\|O_{\text{pair},0}\|_F \approx \|O_{\text{pair},1}\|_F \approx \|O_{\text{pair},2}\|_F \;\;(\Delta < 0.35)",
                    color=C_YELLOW, font_size=20, pad_x=0.34, pad_y=0.20,
                ).move_to([0.0, -2.28, 0.0])

                self.play(
                    FadeIn(eq_norms, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.45),
                    rate_func=smooth,
                )

            ch3_all = VGroup(
                baselines, unit_lines, u_lbl, panel_hdrs, sv_bars_all,
                after_badge, eq_norms,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Five-Line Reshape and Record #80
        # -------------------------------------------------------------------
        with self.chapter(
            "Five-Line Reshape and Record #80",
            "Match Muon's orthogonalization blocks to Paired Head Attention for Record #80 (1.406m).",
            slug="ch4_code_record",
        ):
            with self.microbeat("d7_4a_code"):
                hdr4 = MathTex(r"\texttt{paired\_head\_muon\_orth(G\_qk, n\_heads, head\_dim)}", font_size=27, color=C_TEAL)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.20, lo=0.18, hi=0.38))

                code_box = _code_panel(
                    [
                        (r"\texttt{n\_pairs = n\_heads // 2;  pair\_rows = 2 * head\_dim}", C_SILVER),
                        (r"\texttt{G\_pairs = G\_qk.reshape(n\_pairs, pair\_rows, -1)}", C_BLUE),
                        (r"\texttt{O\_pairs = torch.stack([}", C_YELLOW),
                        (r"\texttt{    zeropower\_via\_newtonschulz5(G\_pairs[i]) for i in range(n\_pairs)], dim=0)", C_TEAL),
                        (r"\texttt{return O\_pairs.reshape\_as(G\_qk)}", C_GREEN),
                    ],
                    border_color=C_TEAL,
                    font_size=16,
                    buff=0.12,
                ).move_to([0.0, 1.42, 0.0])

                self.play(
                    FadeOut(ch3_all),
                    FadeIn(code_box.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.08) for ln in code_box.rows], lag_ratio=0.10),
                    run_time=self.cue_time(0.76, lo=0.32, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("d7_4b_symmetry"):
                sym_box = _code_box(
                    r"\text{Design Rule: match optimizer orthogonalization blocks to true model units}",
                    color=C_GOLD, font_size=20, pad_x=0.34, pad_y=0.20,
                ).move_to([0.0, -0.25, 0.0])

                self.play(
                    FadeIn(sym_box, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("d7_4c_record"):
                spd = _speed_bar(
                    r"\text{Record \#80 (@samacqua)}",
                    r"1.411\text{m (full-matrix Muon)}",
                    r"1.406\text{m (paired-head Muon)}",
                    1.411, 1.406,
                    old_color=C_RED, new_color=C_TEAL, max_w=3.2,
                ).move_to([-1.75, -1.85, 0.0])

                pill = _yellow_pill(r"\text{Era 4 Complete: } 2.17\text{m} \to 1.40\text{m}", font_size=19)
                pill.move_to([3.35, -1.80, 0.0])

                self.play(
                    FadeIn(spd, shift=UP * 0.08),
                    FadeIn(pill, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.50),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)
