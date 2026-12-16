"""Video 8 Parts B & C (8:b3, 8:b4, 8:c1, 8:c2, 8:c3) - 3Blue1Brown Manim CE 0.22.1 scenes.

Scenes:
  Step8B3 (8:b3): Find the most common pair (argmax over pair frequency histogram)
  Step8B4 (8:b4): merge: swap each match of the pair for a new id (linear while scan + triple overlap)
  Step8C1 (8:c1): Pick the vocab size and copy the tokens (num_merges = vocab_size - 256, list copy)
  Step8C2 (8:c2): The training loop: merge the top pair again and again (iterative loop + merge tree)
  Step8C3 (8:c3): The compression ratio (len(tokens) / len(ids), sequence vs vocab trade-off)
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
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    GrowArrow,
    GrowFromEdge,
    LaggedStart,
    Line,
    MathTex,
    Polygon,
    Rectangle,
    ShowPassingFlash,
    SurroundingRectangle,
    Text,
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
    C_GREEN,
    C_GREY,
    C_PURPLE,
    C_RED,
    C_SILVER,
    C_TEAL,
    C_WHITE,
    C_YELLOW,
    FONT_MONO,
    FONT_SANS,
    lerp_hex,
)


# ---------------------------------------------------------------------------
# Shared Sharp-Corner 3b1b Helpers
# ---------------------------------------------------------------------------
def _tile(
    label: str,
    color: str = C_BLUE,
    width: float = 0.60,
    height: float = 0.56,
    font_size: int = 22,
    fill_mix: float = 0.14,
    text_color: str = C_WHITE,
    is_math: bool = False,
    solid_fill: bool = False,
) -> VGroup:
    """Sharp-corner 3b1b tile with unified MathTex or monospace label."""
    fill_col = color if solid_fill else lerp_hex("#000000", color, fill_mix)
    box = Rectangle(
        width=width,
        height=height,
        fill_color=fill_col,
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    if is_math:
        txt = MathTex(label, font_size=font_size, color=text_color)
    else:
        txt = Text(label, font=FONT_MONO, font_size=font_size, color=text_color)
    if txt.width > width - 0.10:
        txt.scale_to_fit_width(width - 0.10)
    if txt.height > height - 0.10:
        txt.scale_to_fit_height(height - 0.10)
    txt.move_to(box.get_center())
    grp = VGroup(box, txt)
    grp.box = box
    grp.txt = txt
    return grp


def _banner(
    text: str,
    color: str = C_GREEN,
    width: float = 11.40,
    height: float = 0.68,
    y: float = -2.92,
    font_size: int = 18,
    solid_gold: bool = False,
) -> VGroup:
    """Sharp-corner takeaway banner; uses crisp BLACK text when solid_gold is True."""
    bg = Rectangle(
        width=width,
        height=height,
        fill_color=color if solid_gold else lerp_hex("#000000", color, 0.14),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.8,
    ).move_to([0.0, y, 0.0])
    txt = Text(
        text,
        font=FONT_SANS,
        font_size=font_size,
        color=BLACK if solid_gold else C_WHITE,
    ).move_to(bg.get_center())
    if txt.width > width - 0.40:
        txt.scale_to_fit_width(width - 0.40)
    return VGroup(bg, txt)


def _hbar(
    label_text: str,
    val_tex: str,
    frac: float,
    color: str,
    max_w: float = 6.40,
    bar_h: float = 0.48,
    label_x: float = -5.85,
    bar_left_x: float = -2.10,
    y: float = 0.0,
    sub_text: str = "",
    val_outside: bool = False,
) -> VGroup:
    """Sharp-corner horizontal bar with left label, track, filled bar, and MathTex value."""
    lbl = Text(label_text, font=FONT_SANS, font_size=19, color=C_WHITE)
    lbl.align_to([label_x, y, 0.0], LEFT)
    lbl.set_y(y + (0.10 if sub_text else 0.0))

    items = [lbl]
    if sub_text:
        sub = Text(sub_text, font=FONT_SANS, font_size=14, color=C_GREY)
        sub.align_to([label_x, y, 0.0], LEFT)
        sub.set_y(y - 0.16)
        items.append(sub)

    track = Rectangle(
        width=max_w,
        height=bar_h,
        fill_color=C_CELL_BG,
        fill_opacity=1.0,
        stroke_color=C_DIM,
        stroke_width=1.0,
    )
    track.align_to([bar_left_x, y, 0.0], LEFT).set_y(y)

    fill_w = max(0.08, max_w * float(np.clip(frac, 0.0, 1.0)))
    bar = Rectangle(
        width=fill_w,
        height=bar_h,
        fill_color=lerp_hex("#000000", color, 0.78),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    bar.align_to([bar_left_x, y, 0.0], LEFT).set_y(y)

    val = MathTex(val_tex, font_size=24, color=color)
    val.next_to(track if val_outside else bar, RIGHT, buff=0.22 if val_outside else 0.18)

    items.extend([track, bar, val])
    grp = VGroup(*items)
    grp.track = track
    grp.bar = bar
    grp.val = val
    return grp


# ===========================================================================
# SCENE 1: Step8B3 (8:b3) - Find the most common pair
# ===========================================================================
class Step8B3(BeatScene):
    step_id = "8:b3"
    step_title = "Find the most common pair"

    NARRATION = [
        # Chapter 1: The Pair Frequency Table (3 cues)
        {
            "id": "b3_c1a_dict",
            "narration": "After counting every neighbor pair in our ninety four byte text, the stats dictionary maps each byte pair to its frequency.",
            "pause": 0.25,
        },
        {
            "id": "b3_c1b_bars",
            "narration": "Plotting the top pairs as a histogram makes the tallest peak stand out immediately at nine occurrences.",
            "pause": 0.28,
        },
        {
            "id": "b3_c1c_naive_max",
            "narration": "Be careful though, because calling plain max on a dictionary compares the tuple keys instead of their counts.",
            "pause": 0.30,
        },
        # Chapter 2: Key Function Argmax (3 cues)
        {
            "id": "b3_c2a_key_fn",
            "narration": "Passing stats dot get as the key function turns max into a true argmax over frequency.",
            "pause": 0.28,
        },
        {
            "id": "b3_c2b_lookup",
            "narration": "Python walks through every candidate pair, looks up its count in the dictionary, and keeps the running leader.",
            "pause": 0.30,
        },
        {
            "id": "b3_c2c_winner",
            "narration": "That scan locks cleanly onto the winning key ninety seven comma one hundred sixteen with a peak count of nine.",
            "pause": 0.32,
        },
        # Chapter 3: Decoding the Winning Pair (3 cues)
        {
            "id": "b3_c3a_bytes",
            "narration": "To see what text pattern actually won, let us decode those two raw byte integers back into ASCII characters.",
            "pause": 0.26,
        },
        {
            "id": "b3_c3b_ascii",
            "narration": "Byte ninety seven is lowercase a, and byte one hundred sixteen is lowercase t, forming the two letter bigram a t.",
            "pause": 0.28,
        },
        {
            "id": "b3_c3c_occurrences",
            "narration": "Scanning our training sentence reveals a t appearing nine separate times across cat, sat, mat, ate, rat, and hat.",
            "pause": 0.32,
        },
        # Chapter 4: Greedy Compression Payoff (3 cues)
        {
            "id": "b3_c4a_savings",
            "narration": "Replacing all nine copies of that two byte pair with a single token will immediately remove nine tokens from the stream.",
            "pause": 0.28,
        },
        {
            "id": "b3_c4b_mint_ready",
            "narration": "No other pair can shrink the sequence more in one step, making ninety seven comma one hundred sixteen the greedy choice for token two hundred fifty six.",
            "pause": 0.30,
        },
        {
            "id": "b3_c4c_summary",
            "narration": "With one line of argmax code, byte pair encoding always finds the single most profitable merge next.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # Real top 7 pairs from steps/v08.py TEXT
        pairs_data = [
            ("(97, 116)", "at", 9),
            ("(116, 104)", "th", 7),
            ("(104, 101)", "he", 7),
            ("(101, 32)", "e␣", 7),
            ("(32, 116)", "␣t", 6),
            ("(116, 32)", "t␣", 5),
            ("(110, 32)", "n␣", 3),
        ]

        # -------------------------------------------------------------------
        # CHAPTER 1: The Pair Frequency Table
        # -------------------------------------------------------------------
        with self.chapter(
            "Pair Frequency Table",
            "stats maps every consecutive byte pair to its count; plain max compares keys, not counts.",
            slug="ch1_freq_table",
        ):
            with self.microbeat("b3_c1a_dict"):
                hdr1 = MathTex(r"\texttt{stats} = \texttt{get\_stats(tokens)}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"46\text{ unique pairs}", color=C_GREY, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                dict_panel = Rectangle(
                    width=4.30,
                    height=4.40,
                    fill_color=C_CELL_BG,
                    fill_opacity=1.0,
                    stroke_color=C_BLUE_D,
                    stroke_width=1.4,
                ).move_to([-4.15, -0.25, 0.0])
                dict_title = MathTex(r"\texttt{stats}\text{ (key } \rightarrow \text{ count)}", font_size=22, color=C_BLUE)
                dict_title.next_to(dict_panel, UP, buff=0.14)

                dict_rows = VGroup()
                for p_str, _, cnt in pairs_data:
                    row = MathTex(rf"{p_str} \mapsto {cnt}", font_size=23, color=C_WHITE)
                    dict_rows.add(row)
                dict_rows.arrange(DOWN, buff=0.22, aligned_edge=LEFT)
                dict_rows.move_to(dict_panel.get_center())

                self.play(
                    FadeIn(dict_panel),
                    FadeIn(dict_title, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.12) for r in dict_rows], lag_ratio=0.10),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3_c1b_bars"):
                # Histogram on right side: x from -1.0 to 5.8
                base_y = -2.10
                max_h = 3.60
                bar_w = 0.70
                gap = 0.24
                n_bars = len(pairs_data)
                total_w = n_bars * bar_w + (n_bars - 1) * gap
                start_x = 2.40 - total_w / 2 + bar_w / 2

                baseline = Line([start_x - 0.55, base_y, 0.0], [start_x + total_w - bar_w + 0.55, base_y, 0.0], color=C_GREY, stroke_width=1.5)
                bars = VGroup()
                bar_vals = VGroup()
                bar_lbls = VGroup()
                for idx, (p_str, ch_str, cnt) in enumerate(pairs_data):
                    h = (cnt / 9.0) * max_h
                    bx = start_x + idx * (bar_w + gap)
                    b = Rectangle(
                        width=bar_w,
                        height=h,
                        fill_color=lerp_hex("#0B1622", C_BLUE, 0.35 + 0.60 * (cnt / 9.0)),
                        fill_opacity=1.0,
                        stroke_color=C_BLUE,
                        stroke_width=1.5,
                    )
                    b.move_to([bx, base_y + h / 2, 0.0])
                    v = MathTex(str(cnt), font_size=22, color=C_WHITE).next_to(b, UP, buff=0.10)
                    l = Text(ch_str, font=FONT_MONO, font_size=16, color=C_SILVER).move_to([bx, base_y - 0.28, 0.0])
                    bars.add(b)
                    bar_vals.add(v)
                    bar_lbls.add(l)

                hist_title = Text("Top 7 pair frequencies", font=FONT_SANS, font_size=18, color=C_SILVER)
                hist_title.move_to([2.40, 2.25, 0.0])

                self.play(
                    Create(baseline),
                    FadeIn(hist_title),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(v, shift=UP * 0.06) for v in bar_vals], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(l) for l in bar_lbls], lag_ratio=0.08),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3_c1c_naive_max"):
                # Plain max(stats) compares tuple keys: (116, 104) > (97, 116)
                wrong_box = SurroundingRectangle(bars[1], color=C_RED, buff=0.06, stroke_width=2.4)
                wrong_tag = MathTex(r"\texttt{max(stats)} \rightarrow (116, 104)\;\text{(wrong!)}", font_size=23, color=C_RED)
                wrong_tag.move_to([2.40, -3.00, 0.0])
                wrong_dict_hl = SurroundingRectangle(dict_rows[1], color=C_RED, buff=0.06, stroke_width=2.0)

                self.play(
                    Create(wrong_box),
                    Create(wrong_dict_hl),
                    FadeIn(wrong_tag, shift=UP * 0.08),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Key Function Argmax
        # -------------------------------------------------------------------
        with self.chapter(
            "Key Function Argmax",
            "max(stats, key=stats.get) evaluates each pair by its dictionary count.",
            slug="ch2_argmax",
        ):
            with self.microbeat("b3_c2a_key_fn"):
                hdr2 = MathTex(
                    r"\texttt{top\_pair} = \arg\max_{p \in \texttt{stats}}\,\texttt{stats.get}(p)",
                    font_size=33,
                    color=C_YELLOW,
                )
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\texttt{key=stats.get}", color=C_YELLOW, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                key_code = MathTex(
                    r"\texttt{max(stats, key=stats.get)}",
                    font_size=26,
                    color=C_TEAL,
                ).move_to([2.40, -3.00, 0.0])

                self.play(
                    FadeOut(wrong_box),
                    FadeOut(wrong_dict_hl),
                    FadeOut(wrong_tag),
                    FadeIn(key_code, shift=UP * 0.08),
                    run_time=self.cue_time(0.85, lo=1.00, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3_c2b_lookup"):
                # Scan pointer across bars from right to left or left to right
                scanner = SurroundingRectangle(bars[0], color=C_TEAL, buff=0.06, stroke_width=2.4)
                dict_scan = SurroundingRectangle(dict_rows[0], color=C_TEAL, buff=0.05, stroke_width=2.0)
                self.play(Create(scanner), Create(dict_scan), run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                for idx in (1, 2, 4, 5):
                    self.play(
                        scanner.animate.move_to(bars[idx].get_center()).stretch_to_fit_height(bars[idx].height + 0.12),
                        dict_scan.animate.move_to(dict_rows[idx].get_center()),
                        run_time=self.cue_time(0.22, lo=0.22, hi=0.45),
                        rate_func=smooth,
                    )
                self.play(
                    scanner.animate.move_to(bars[0].get_center()).stretch_to_fit_height(bars[0].height + 0.12),
                    dict_scan.animate.move_to(dict_rows[0].get_center()),
                    run_time=self.cue_time(0.75, lo=0.35, hi=0.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3_c2c_winner"):
                # Solid yellow winning bar with crisp BLACK numeral badge
                win_bar = Rectangle(
                    width=bars[0].width,
                    height=bars[0].height,
                    fill_color=C_YELLOW,
                    fill_opacity=1.0,
                    stroke_color=C_YELLOW,
                    stroke_width=2.0,
                ).move_to(bars[0].get_center())
                win_num_in = MathTex("9", font_size=28, color=BLACK).move_to(win_bar.get_top() + DOWN * 0.36)
                win_badge = _tile(
                    r"(97, 116)",
                    color=C_YELLOW,
                    width=1.85,
                    height=0.50,
                    font_size=24,
                    text_color=BLACK,
                    is_math=True,
                    solid_fill=True,
                ).move_to([2.40, 2.25, 0.0])

                self.play(
                    FadeOut(scanner),
                    FadeOut(dict_scan),
                    FadeOut(hist_title),
                    FadeOut(bar_vals[0]),
                    FadeIn(win_bar),
                    FadeIn(win_num_in),
                    FadeIn(win_badge, shift=DOWN * 0.08),
                    dict_rows[0].animate.set_color(C_YELLOW),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            ch12_group = VGroup(
                dict_panel, dict_title, dict_rows, baseline, bars, bar_vals[1:], bar_lbls,
                key_code, win_bar, win_num_in, win_badge,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: Decoding the Winning Pair
        # -------------------------------------------------------------------
        with self.chapter(
            "Decoding the Winner",
            "Byte 97 is 'a' and byte 116 is 't'; the pair 'at' appears 9 times in our text.",
            slug="ch3_decode",
        ):
            with self.microbeat("b3_c3a_bytes"):
                hdr3 = MathTex(r"\texttt{top\_pair} = (97,\, 116)", font_size=34, color=C_YELLOW)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\text{count} = 9", color=C_YELLOW, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                b97 = _tile("97", color=C_YELLOW, width=1.20, height=0.82, font_size=30, text_color=BLACK, is_math=True, solid_fill=True)
                b116 = _tile("116", color=C_YELLOW, width=1.20, height=0.82, font_size=30, text_color=BLACK, is_math=True, solid_fill=True)
                byte_pair = VGroup(b97, b116).arrange(RIGHT, buff=0.55).move_to([0.0, 1.85, 0.0])
                byte_lbl = Text("Raw UTF-8 byte IDs", font=FONT_SANS, font_size=18, color=C_SILVER).next_to(byte_pair, UP, buff=0.16)

                self.play(
                    FadeOut(ch12_group),
                    FadeIn(byte_pair, shift=DOWN * 0.14),
                    FadeIn(byte_lbl),
                    run_time=self.cue_time(0.85, lo=1.00, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3_c3b_ascii"):
                arr1 = Arrow(b97.get_bottom(), b97.get_bottom() + DOWN * 0.72, color=C_TEAL, buff=0.08, stroke_width=2.4)
                arr2 = Arrow(b116.get_bottom(), b116.get_bottom() + DOWN * 0.72, color=C_TEAL, buff=0.08, stroke_width=2.4)
                ch_a = _tile("'a'", color=C_TEAL, width=1.20, height=0.72, font_size=24)
                ch_t = _tile("'t'", color=C_TEAL, width=1.20, height=0.72, font_size=24)
                ch_a.next_to(arr1, DOWN, buff=0.08)
                ch_t.next_to(arr2, DOWN, buff=0.08)

                eq_at = MathTex(r"\rightarrow\;\text{bigram }\texttt{'at'}", font_size=30, color=C_TEAL)
                eq_at.next_to(ch_t, RIGHT, buff=0.50)

                self.play(
                    GrowArrow(arr1),
                    GrowArrow(arr2),
                    FadeIn(ch_a, shift=DOWN * 0.10),
                    FadeIn(ch_t, shift=DOWN * 0.10),
                    FadeIn(eq_at, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3_c3c_occurrences"):
                # Show the 9 words containing 'at' in the actual TEXT from steps/v08.py
                words_line1 = ["the", "cat", "sat", "on", "the", "mat.", "the", "cat", "ate"]
                words_line2 = ["the", "rat,", "then", "the", "rat", "sat", "on", "the", "hat."]

                def _make_word_row(words, y_pos):
                    grp = VGroup()
                    at_tiles = []
                    for w in words:
                        has_at = "at" in w
                        tile = _tile(
                            w,
                            color=C_YELLOW if has_at else C_DIM,
                            width=max(0.76, 0.24 * len(w) + 0.34),
                            height=0.52,
                            font_size=20,
                            fill_mix=0.18 if has_at else 0.35,
                            text_color=BLACK if has_at else C_SILVER,
                            solid_fill=has_at,
                        )
                        grp.add(tile)
                        if has_at:
                            at_tiles.append(tile)
                    grp.arrange(RIGHT, buff=0.14)
                    grp.move_to([0.0, y_pos, 0.0])
                    return grp, at_tiles

                row1, at1 = _make_word_row(words_line1, -1.35)
                row2, at2 = _make_word_row(words_line2, -2.05)
                count_note = MathTex(r"9\text{ matches of }\texttt{'at'}", font_size=26, color=C_YELLOW).move_to([0.0, -2.85, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(t, shift=UP * 0.08) for t in row1], lag_ratio=0.05),
                    LaggedStart(*[FadeIn(t, shift=UP * 0.08) for t in row2], lag_ratio=0.05),
                    FadeIn(count_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            ch3_group = VGroup(byte_pair, byte_lbl, arr1, arr2, ch_a, ch_t, eq_at, row1, row2, count_note)

        # -------------------------------------------------------------------
        # CHAPTER 4: Greedy Compression Payoff
        # -------------------------------------------------------------------
        with self.chapter(
            "Greedy Compression Payoff",
            "Replacing 9 occurrences of a 2-byte pair removes 9 tokens in a single pass.",
            slug="ch4_payoff",
        ):
            with self.microbeat("b3_c4a_savings"):
                hdr4 = MathTex(r"\text{Single-Step Savings: } 94 - 9 = 85\text{ tokens}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\Delta L = -9", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                bar_before = _hbar("Before merge", "94", 1.0, C_BLUE, max_w=6.80, bar_h=0.56, label_x=-5.85, bar_left_x=-2.20, y=1.35, sub_text="raw UTF-8 bytes")
                bar_after = _hbar("After merging 'at'", "85", 85 / 94, C_TEAL, max_w=6.80, bar_h=0.56, label_x=-5.85, bar_left_x=-2.20, y=0.35, sub_text="9 pairs collapsed")

                self.play(
                    FadeOut(ch3_group),
                    FadeIn(bar_before[0]), FadeIn(bar_before[1]), FadeIn(bar_before.track),
                    GrowFromEdge(bar_before.bar, LEFT), FadeIn(bar_before.val),
                    FadeIn(bar_after[0]), FadeIn(bar_after[1]), FadeIn(bar_after.track),
                    GrowFromEdge(bar_after.bar, LEFT), FadeIn(bar_after.val),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3_c4b_mint_ready"):
                # Show token 256 slot ready to mint
                lhs = _tile(r"(97, 116)", color=C_BLUE, width=2.20, height=0.72, font_size=26, is_math=True)
                arr_m = Arrow(LEFT * 0.70, RIGHT * 0.70, color=C_YELLOW, stroke_width=2.6)
                rhs = _tile(r"256\;\texttt{'at'}", color=C_YELLOW, width=2.30, height=0.72, font_size=26, text_color=BLACK, is_math=True, solid_fill=True)
                mint_row = VGroup(lhs, arr_m, rhs).arrange(RIGHT, buff=0.35).move_to([0.0, -1.15, 0.0])

                self.play(
                    FadeIn(lhs, shift=RIGHT * 0.12),
                    GrowArrow(arr_m),
                    FadeIn(rhs, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3_c4c_summary"):
                banner = _banner(
                    "top_pair = max(stats, key=stats.get)   |   Always picks the highest-payoff merge",
                    color=C_GREEN,
                    y=-2.75,
                )
                self.play(
                    FadeIn(banner, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(rhs, color=C_WHITE, buff=0.05, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 2: Step8B4 (8:b4) - merge: swap each match of the pair for a new id
# ===========================================================================
class Step8B4(BeatScene):
    step_id = "8:b4"
    step_title = "merge: swap each match of the pair for a new id"

    NARRATION = [
        # Chapter 1: The Linear Scan Setup (3 cues)
        {
            "id": "b4_c1a_goal",
            "narration": "Now that we know the winning pair, merge walks through the token list and replaces every matching pair with a brand new id.",
            "pause": 0.25,
        },
        {
            "id": "b4_c1b_arrays",
            "narration": "Let us trace the example list five, six, six, seven, nine, one, replacing every pair six seven with id ninety nine.",
            "pause": 0.28,
        },
        {
            "id": "b4_c1c_pointer",
            "narration": "We start with an empty output list and a manual index i at position zero, inspecting two adjacent slots at a time.",
            "pause": 0.28,
        },
        # Chapter 2: Stepping One or Two (4 cues)
        {
            "id": "b4_c2a_miss",
            "narration": "At index zero, five and six do not match, so we copy five into newids and advance i by one.",
            "pause": 0.28,
        },
        {
            "id": "b4_c2b_match",
            "narration": "Index one sees six and six, another miss, so we copy six and step forward by one again.",
            "pause": 0.28,
        },
        {
            "id": "b4_c2c_skip2",
            "narration": "At index two, six and seven match our pair, so we append ninety nine and jump i forward by two slots to skip both consumed items.",
            "pause": 0.30,
        },
        {
            "id": "b4_c2d_tail",
            "narration": "Finally we copy nine and guard the very last index so we never read past the end, finishing with five, six, ninety nine, nine, one.",
            "pause": 0.32,
        },
        # Chapter 3: The Overlapping Triple Edge Case (3 cues)
        {
            "id": "b4_c3a_triple",
            "narration": "Using a while loop with a jump of two also resolves overlapping triples like one, one, one when merging pair one one.",
            "pause": 0.28,
        },
        {
            "id": "b4_c3b_left_match",
            "narration": "The scan matches the first two ones from left to right, writes id nine, and jumps i straight to index two.",
            "pause": 0.30,
        },
        {
            "id": "b4_c3c_lone_third",
            "narration": "Because index two is now the lone final element, the boundary check keeps it untouched, giving nine followed by one.",
            "pause": 0.32,
        },
        # Chapter 4: Real Text Pass (3 cues)
        {
            "id": "b4_c4a_mint256",
            "narration": "Running merge on our actual text replaces every ninety seven and one hundred sixteen pair with freshly minted token two hundred fifty six.",
            "pause": 0.28,
        },
        {
            "id": "b4_c4b_shrink",
            "narration": "Every match collapses two bytes into one id, compressing our ninety four byte sequence cleanly down to eighty five tokens.",
            "pause": 0.30,
        },
        {
            "id": "b4_c4c_summary",
            "narration": "One clean linear while loop handles matches, overlaps, and the final boundary without ever mutating the input list.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The Linear Scan Setup
        # -------------------------------------------------------------------
        with self.chapter(
            "Linear Scan Setup",
            "merge(ids, pair, idx) scans ids left to right with a manual index i.",
            slug="ch1_setup",
        ):
            with self.microbeat("b4_c1a_goal"):
                hdr1 = MathTex(r"\texttt{merge(ids, pair, idx)}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"O(N)\text{ while scan}", color=C_GREY, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                rule_box = _banner(
                    "Match at (i, i+1) -> append idx, i += 2     |     Otherwise -> append ids[i], i += 1",
                    color=C_BLUE,
                    y=2.48,
                    font_size=17,
                )
                self.play(
                    FadeIn(rule_box, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.86, lo=1.00, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4_c1b_arrays"):
                nums = [5, 6, 6, 7, 9, 1]
                in_tiles = VGroup()
                in_indices = VGroup()
                tile_w = 0.92
                gap = 0.16
                tot_w = len(nums) * tile_w + (len(nums) - 1) * gap
                x0 = -tot_w / 2 + tile_w / 2
                for k, v in enumerate(nums):
                    t = _tile(str(v), color=C_BLUE, width=tile_w, height=0.72, font_size=28, is_math=True)
                    t.move_to([x0 + k * (tile_w + gap), 0.72, 0.0])
                    ix = MathTex(str(k), font_size=20, color=C_GREY).next_to(t, UP, buff=0.10)
                    in_tiles.add(t)
                    in_indices.add(ix)

                ids_lbl = MathTex(r"\texttt{ids}:", font_size=26, color=C_BLUE).next_to(in_tiles, LEFT, buff=0.32)
                param_lbl = MathTex(r"\texttt{pair}=(6, 7),\quad \texttt{idx}=99", font_size=25, color=C_YELLOW)
                param_lbl.move_to([0.0, -0.35, 0.0])

                self.play(
                    FadeIn(ids_lbl),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.10) for t in in_tiles], lag_ratio=0.08),
                    LaggedStart(*[FadeIn(ix) for ix in in_indices], lag_ratio=0.06),
                    FadeIn(param_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4_c1c_pointer"):
                # Output shelf for newids
                out_lbl = MathTex(r"\texttt{newids}:", font_size=26, color=C_TEAL).move_to([ids_lbl.get_x(), -1.75, 0.0])
                out_track = Rectangle(
                    width=tot_w + 0.12,
                    height=0.84,
                    fill_color=C_CELL_BG,
                    fill_opacity=1.0,
                    stroke_color=C_DIM,
                    stroke_width=1.2,
                ).move_to([0.0, -1.75, 0.0])

                win = SurroundingRectangle(VGroup(in_tiles[0], in_tiles[1]), color=C_GOLD, buff=0.07, stroke_width=2.4)
                ptr = MathTex(r"i = 0", font_size=24, color=C_GOLD).next_to(in_tiles[0], DOWN, buff=0.18)

                self.play(
                    FadeIn(out_lbl),
                    FadeIn(out_track),
                    Create(win),
                    FadeIn(ptr, shift=UP * 0.06),
                    run_time=self.cue_time(0.86, lo=1.00, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Stepping One or Two
        # -------------------------------------------------------------------
        with self.chapter(
            "Stepping One or Two",
            "Misses copy one token (i += 1); matches emit idx and jump two slots (i += 2).",
            slug="ch2_stepping",
        ):
            out_x0 = x0
            out_step = tile_w + gap
            out_tiles = VGroup()

            with self.microbeat("b4_c2a_miss"):
                t0 = _tile("5", color=C_TEAL, width=tile_w, height=0.68, font_size=26, is_math=True)
                t0.move_to([out_x0 + 0 * out_step, -1.75, 0.0])
                out_tiles.add(t0)

                ptr1 = MathTex(r"i = 1", font_size=24, color=C_GOLD).next_to(in_tiles[1], DOWN, buff=0.18)
                self.play(
                    FadeIn(t0, shift=DOWN * 0.25),
                    run_time=self.cue_time(0.45, lo=0.45, hi=1.10),
                    rate_func=smooth,
                )
                self.play(
                    win.animate.move_to(VGroup(in_tiles[1], in_tiles[2]).get_center()),
                    FadeOut(ptr),
                    FadeIn(ptr1),
                    run_time=self.cue_time(0.85, lo=0.45, hi=1.10, leave=0.25),
                    rate_func=smooth,
                )
                ptr = ptr1

            with self.microbeat("b4_c2b_match"):
                t1 = _tile("6", color=C_TEAL, width=tile_w, height=0.68, font_size=26, is_math=True)
                t1.move_to([out_x0 + 1 * out_step, -1.75, 0.0])
                out_tiles.add(t1)

                ptr2 = MathTex(r"i = 2", font_size=24, color=C_YELLOW).next_to(in_tiles[2], DOWN, buff=0.18)
                self.play(
                    FadeIn(t1, shift=DOWN * 0.25),
                    run_time=self.cue_time(0.45, lo=0.45, hi=1.10),
                    rate_func=smooth,
                )
                self.play(
                    win.animate.move_to(VGroup(in_tiles[2], in_tiles[3]).get_center()).set_color(C_YELLOW),
                    FadeOut(ptr),
                    FadeIn(ptr2),
                    run_time=self.cue_time(0.85, lo=0.45, hi=1.10, leave=0.25),
                    rate_func=smooth,
                )
                ptr = ptr2

            with self.microbeat("b4_c2c_skip2"):
                # Highlight (6, 7) match and jump i += 2 to index 4
                t2 = _tile("99", color=C_YELLOW, width=tile_w, height=0.68, font_size=26, text_color=BLACK, is_math=True, solid_fill=True)
                t2.move_to([out_x0 + 2 * out_step, -1.75, 0.0])
                out_tiles.add(t2)

                jump_arc = CurvedArrow(
                    in_tiles[2].get_top() + UP * 0.32,
                    in_tiles[4].get_top() + UP * 0.32,
                    angle=-0.38,
                    color=C_YELLOW,
                    stroke_width=2.4,
                )
                jump_lbl = MathTex(r"i \mathrel{+}= 2", font_size=22, color=C_YELLOW).next_to(jump_arc, UP, buff=0.06)
                ptr4 = MathTex(r"i = 4", font_size=24, color=C_GOLD).next_to(in_tiles[4], DOWN, buff=0.18)

                self.play(
                    FadeIn(t2, shift=DOWN * 0.28),
                    Create(jump_arc),
                    FadeIn(jump_lbl),
                    run_time=self.cue_time(0.50, lo=0.60, hi=1.40),
                    rate_func=smooth,
                )
                self.play(
                    win.animate.move_to(VGroup(in_tiles[4], in_tiles[5]).get_center()).set_color(C_GOLD),
                    FadeOut(ptr),
                    FadeIn(ptr4),
                    run_time=self.cue_time(0.85, lo=0.50, hi=1.30, leave=0.25),
                    rate_func=smooth,
                )
                ptr = ptr4

            with self.microbeat("b4_c2d_tail"):
                t3 = _tile("9", color=C_TEAL, width=tile_w, height=0.68, font_size=26, is_math=True)
                t3.move_to([out_x0 + 3 * out_step, -1.75, 0.0])
                t4 = _tile("1", color=C_TEAL, width=tile_w, height=0.68, font_size=26, is_math=True)
                t4.move_to([out_x0 + 4 * out_step, -1.75, 0.0])
                out_tiles.add(t3, t4)

                guard_note = MathTex(r"i < \texttt{len(ids)} - 1\text{ guards the last slot}", font_size=22, color=C_SILVER)
                guard_note.move_to([0.0, -2.85, 0.0])

                self.play(
                    FadeOut(jump_arc),
                    FadeOut(jump_lbl),
                    FadeIn(t3, shift=DOWN * 0.20),
                    run_time=self.cue_time(0.38, lo=0.40, hi=0.90),
                    rate_func=smooth,
                )
                self.play(
                    FadeOut(win),
                    FadeOut(ptr),
                    FadeIn(t4, shift=DOWN * 0.20),
                    FadeIn(guard_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.85, lo=0.60, hi=1.60, leave=0.25),
                    rate_func=smooth,
                )

            ch12_group = VGroup(rule_box, ids_lbl, in_tiles, in_indices, param_lbl, out_lbl, out_track, out_tiles, guard_note)

        # -------------------------------------------------------------------
        # CHAPTER 3: The Overlapping Triple Edge Case
        # -------------------------------------------------------------------
        with self.chapter(
            "Overlapping Triple Edge Case",
            "Left-to-right scanning with i += 2 turns [1, 1, 1] into [9, 1], never double-counting.",
            slug="ch3_triple",
        ):
            with self.microbeat("b4_c3a_triple"):
                hdr3 = MathTex(r"\text{Edge Case: }\texttt{merge([1, 1, 1], (1, 1), 9)}", font_size=32, color=C_GOLD)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\text{left-to-right}", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                trip = VGroup(*[_tile("1", color=C_BLUE, width=1.10, height=0.82, font_size=32, is_math=True) for _ in range(3)])
                trip.arrange(RIGHT, buff=0.25).move_to([0.0, 1.35, 0.0])
                trip_idx = VGroup(*[MathTex(str(k), font_size=21, color=C_GREY).next_to(trip[k], UP, buff=0.12) for k in range(3)])

                ov1 = SurroundingRectangle(VGroup(trip[0], trip[1]), color=C_YELLOW, buff=0.08, stroke_width=2.4)
                ov2 = SurroundingRectangle(VGroup(trip[1], trip[2]), color=C_RED, buff=0.14, stroke_width=1.8)
                ov_note = Text("Two overlapping pairs share index 1", font=FONT_SANS, font_size=19, color=C_SILVER).move_to([0.0, 0.25, 0.0])

                self.play(
                    FadeOut(ch12_group),
                    FadeIn(trip, shift=DOWN * 0.12),
                    FadeIn(trip_idx),
                    Create(ov1),
                    Create(ov2),
                    FadeIn(ov_note),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4_c3b_left_match"):
                out_9 = _tile("9", color=C_YELLOW, width=1.10, height=0.82, font_size=32, text_color=BLACK, is_math=True, solid_fill=True)
                out_9.move_to([-0.68, -1.45, 0.0])
                skip_arr = CurvedArrow(
                    trip[0].get_bottom() + DOWN * 0.10,
                    trip[2].get_bottom() + DOWN * 0.10,
                    angle=0.55,
                    color=C_YELLOW,
                    stroke_width=2.6,
                )
                skip_txt = MathTex(r"i = 0 \xrightarrow{\;+2\;} i = 2", font_size=24, color=C_YELLOW).next_to(skip_arr, DOWN, buff=0.10)

                self.play(
                    FadeOut(ov2),
                    FadeOut(ov_note),
                    FadeIn(out_9, shift=DOWN * 0.22),
                    Create(skip_arr),
                    FadeIn(skip_txt),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4_c3c_lone_third"):
                out_1 = _tile("1", color=C_TEAL, width=1.10, height=0.82, font_size=32, is_math=True)
                out_1.move_to([0.68, -1.45, 0.0])
                lone_box = SurroundingRectangle(trip[2], color=C_TEAL, buff=0.08, stroke_width=2.4)
                res_tex = MathTex(r"[1, 1, 1] \longrightarrow [9, 1]", font_size=30, color=C_GREEN).move_to([0.0, -2.75, 0.0])

                self.play(
                    Create(lone_box),
                    FadeIn(out_1, shift=DOWN * 0.22),
                    FadeIn(res_tex, shift=UP * 0.10),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            ch3_group = VGroup(trip, trip_idx, ov1, skip_arr, skip_txt, out_9, out_1, lone_box, res_tex)

        # -------------------------------------------------------------------
        # CHAPTER 4: Real Text Pass
        # -------------------------------------------------------------------
        with self.chapter(
            "Real Text Pass",
            "Merging (97, 116) into 256 turns 94 bytes of our training text into 85 tokens.",
            slug="ch4_real_pass",
        ):
            with self.microbeat("b4_c4a_mint256"):
                hdr4 = MathTex(r"\texttt{merge(tokens, (97, 116), 256)}", font_size=34, color=C_TEAL)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"94 \rightarrow 85\text{ tokens}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                # Show slice: "c a t ␣ s a t ␣ m a t"
                raw_chars = ["c", "a", "t", "␣", "s", "a", "t", "␣", "m", "a", "t"]
                raw_row = VGroup()
                for ch in raw_chars:
                    is_at = ch in ("a", "t")
                    raw_row.add(_tile(ch, color=C_GOLD if is_at else C_BLUE, width=0.68, height=0.58, font_size=22))
                raw_row.arrange(RIGHT, buff=0.08).move_to([0.0, 1.55, 0.0])

                merged_spec = [
                    ("c", C_BLUE, False),
                    ("256", C_YELLOW, True),
                    ("␣", C_BLUE, False),
                    ("s", C_BLUE, False),
                    ("256", C_YELLOW, True),
                    ("␣", C_BLUE, False),
                    ("m", C_BLUE, False),
                    ("256", C_YELLOW, True),
                ]
                merged_row = VGroup()
                for lbl, col, is_new in merged_spec:
                    merged_row.add(
                        _tile(
                            lbl,
                            color=col,
                            width=0.92 if is_new else 0.68,
                            height=0.58,
                            font_size=22,
                            text_color=BLACK if is_new else C_WHITE,
                            is_math=is_new,
                            solid_fill=is_new,
                        )
                    )
                merged_row.arrange(RIGHT, buff=0.10).move_to([0.0, 0.25, 0.0])
                down_arr = Arrow([0.0, 1.15, 0.0], [0.0, 0.65, 0.0], color=C_YELLOW, stroke_width=2.4)

                self.play(
                    FadeOut(ch3_group),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.08) for t in raw_row], lag_ratio=0.04),
                    GrowArrow(down_arr),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.12) for t in merged_row], lag_ratio=0.06),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4_c4b_shrink"):
                bar_full = _hbar("Original tokens", "94", 1.0, C_BLUE, max_w=6.40, bar_h=0.42, label_x=-5.85, bar_left_x=-2.10, y=-0.95, val_outside=True)
                bar_new = _hbar("After 1st merge", "85", 85 / 94, C_TEAL, max_w=6.40, bar_h=0.42, label_x=-5.85, bar_left_x=-2.10, y=-1.68, val_outside=True)

                self.play(
                    FadeIn(bar_full[0]), FadeIn(bar_full.track), GrowFromEdge(bar_full.bar, LEFT), FadeIn(bar_full.val),
                    FadeIn(bar_new[0]), FadeIn(bar_new.track), GrowFromEdge(bar_new.bar, LEFT), FadeIn(bar_new.val),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4_c4c_summary"):
                banner = _banner(
                    "while i < len(ids):  match -> append idx, i += 2   |   miss -> append ids[i], i += 1",
                    color=C_GREEN,
                    y=-2.80,
                )
                self.play(
                    FadeIn(banner, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(bar_new.bar, color=C_YELLOW, buff=0.04, stroke_width=2.4), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 3: Step8C1 (8:c1) - Pick the vocab size and copy the tokens
# ===========================================================================
class Step8C1(BeatScene):
    step_id = "8:c1"
    step_title = "Pick the vocab size and copy the tokens"

    NARRATION = [
        # Chapter 1: The Fixed 256-Byte Base (3 cues)
        {
            "id": "c1_c1a_base",
            "narration": "Before running the training loop, we first set our target vocabulary size above the base layer of raw UTF eight bytes.",
            "pause": 0.25,
        },
        {
            "id": "c1_c1b_range",
            "narration": "Ids zero through two hundred fifty five are permanently reserved for every single byte value.",
            "pause": 0.28,
        },
        {
            "id": "c1_c1c_reserve",
            "narration": "Keeping all two hundred fifty six bytes guarantees that our tokenizer can encode any Unicode string without ever hitting an unknown token.",
            "pause": 0.30,
        },
        # Chapter 2: Budgeting New Merges (3 cues)
        {
            "id": "c1_c2a_hyperparam",
            "narration": "Every integer above two hundred fifty five represents a brand new merged token that we mint during training.",
            "pause": 0.28,
        },
        {
            "id": "c1_c2b_subtract",
            "narration": "Choosing a vocab size of two hundred sixty six gives num merges equal to two hundred sixty six minus two hundred fifty six, or exactly ten rounds.",
            "pause": 0.30,
        },
        {
            "id": "c1_c2c_scale",
            "narration": "Our quick exercise runs ten merges, while production models like GPT four scale this exact same knob up to one hundred thousand merges.",
            "pause": 0.32,
        },
        # Chapter 3: Why Copy the Token List (3 cues)
        {
            "id": "c1_c3a_alias_bug",
            "narration": "Next, we need a working sequence called ids, and writing ids equals tokens would only bind a second name to the same list in memory.",
            "pause": 0.28,
        },
        {
            "id": "c1_c3b_list_copy",
            "narration": "Calling list of tokens instead allocates a fresh independent copy with identical integer values.",
            "pause": 0.28,
        },
        {
            "id": "c1_c3c_memory",
            "narration": "Now ids equals tokens in content, while ids is not tokens in memory, keeping the original byte list completely untouched.",
            "pause": 0.32,
        },
        # Chapter 4: Ready for Training (3 cues)
        {
            "id": "c1_c4a_baseline",
            "narration": "Preserving the original tokens list lets us compare its ninety four bytes against our compressed output after training finishes.",
            "pause": 0.28,
        },
        {
            "id": "c1_c4b_state",
            "narration": "With vocab size at two hundred sixty six, num merges at ten, and our safe copy in ids, every input to the training loop is ready.",
            "pause": 0.30,
        },
        {
            "id": "c1_c4c_summary",
            "narration": "Three short setup lines lock in the merge budget and protect our ground truth baseline.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The Fixed 256-Byte Base
        # -------------------------------------------------------------------
        with self.chapter(
            "Fixed 256-Byte Base",
            "IDs 0..255 are permanently reserved for raw UTF-8 bytes so no character is ever unknown.",
            slug="ch1_base",
        ):
            with self.microbeat("c1_c1a_base"):
                hdr1 = MathTex(r"\text{Vocabulary Layout: } 256\text{ Base Bytes} + \text{Merges}", font_size=33, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\texttt{range(256)}", color=C_BLUE, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                base_bar = Rectangle(
                    width=8.60,
                    height=1.05,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.24),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.8,
                ).move_to([-1.25, 0.90, 0.0])
                base_lbl = MathTex(r"\text{Raw UTF-8 Bytes: } 0 \dots 255", font_size=28, color=C_WHITE).move_to(base_bar.get_center())

                self.play(
                    GrowFromEdge(base_bar, LEFT),
                    FadeIn(base_lbl),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c1_c1b_range"):
                # Sample anchors along the 0..255 bar
                anchors = [
                    ("0", "NUL", -5.25),
                    ("32", "'␣'", -3.65),
                    ("97", "'a'", -1.55),
                    ("116", "'t'", 0.35),
                    ("255", "0xFF", 2.70),
                ]
                anchor_mobs = VGroup()
                for id_s, ch_s, ax in anchors:
                    tick = Line([ax, 0.37, 0.0], [ax, 0.14, 0.0], color=C_BLUE, stroke_width=1.8)
                    id_t = MathTex(id_s, font_size=21, color=C_BLUE).move_to([ax, -0.10, 0.0])
                    ch_t = Text(ch_s, font=FONT_MONO, font_size=15, color=C_SILVER).move_to([ax, -0.42, 0.0])
                    anchor_mobs.add(VGroup(tick, id_t, ch_t))

                self.play(
                    LaggedStart(*[FadeIn(a, shift=DOWN * 0.08) for a in anchor_mobs], lag_ratio=0.12),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c1_c1c_reserve"):
                cov_note = _banner(
                    "All 256 byte values stay in vocab   |   Zero <UNK> tokens on any Unicode text",
                    color=C_TEAL,
                    y=-1.65,
                )
                self.play(
                    FadeIn(cov_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Budgeting New Merges
        # -------------------------------------------------------------------
        with self.chapter(
            "Budgeting New Merges",
            "num_merges = vocab_size - 256 determines how many new tokens training will mint.",
            slug="ch2_budget",
        ):
            with self.microbeat("c1_c2a_hyperparam"):
                hdr2 = MathTex(r"\texttt{num\_merges} = \texttt{vocab\_size} - 256", font_size=34, color=C_YELLOW)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\texttt{vocab\_size} = 266", color=C_YELLOW, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                # 10 yellow merge slots appended immediately to the right of base_bar
                merge_slots = VGroup()
                slot_w = 0.24
                x_start = base_bar.get_right()[0] + 0.04 + slot_w / 2
                for k in range(10):
                    s = Rectangle(
                        width=slot_w,
                        height=1.05,
                        fill_color=C_YELLOW,
                        fill_opacity=1.0,
                        stroke_color=BLACK,
                        stroke_width=1.0,
                    ).move_to([x_start + k * slot_w, 0.90, 0.0])
                    merge_slots.add(s)

                merge_lbl = MathTex(r"256 \dots 265", font_size=22, color=C_YELLOW).next_to(merge_slots, UP, buff=0.14)

                self.play(
                    FadeOut(cov_note),
                    LaggedStart(*[GrowFromEdge(s, DOWN) for s in merge_slots], lag_ratio=0.06),
                    FadeIn(merge_lbl, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c1_c2b_subtract"):
                eq_sub = MathTex(r"266 - 256 = 10\text{ new merged tokens}", font_size=32, color=C_YELLOW)
                eq_sub.move_to([0.0, -1.35, 0.0])
                self.play(
                    FadeIn(eq_sub, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(merge_slots, color=C_WHITE, buff=0.05, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c1_c2c_scale"):
                scales = VGroup(
                    _tile("Code-Along: 266 (10 merges)", color=C_YELLOW, width=3.55, height=0.58, font_size=15, text_color=BLACK, solid_fill=True),
                    _tile("Video Demo: 276 (20 merges)", color=C_TEAL, width=3.55, height=0.58, font_size=15),
                    _tile("GPT-4 cl100k: ~100,000 merges", color=C_PURPLE, width=3.65, height=0.58, font_size=15),
                ).arrange(RIGHT, buff=0.28).move_to([0.0, -2.45, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(s, shift=UP * 0.10) for s in scales], lag_ratio=0.16),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            ch12_group = VGroup(base_bar, base_lbl, anchor_mobs, merge_slots, merge_lbl, eq_sub, scales)

        # -------------------------------------------------------------------
        # CHAPTER 3: Why Copy the Token List
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Copy the Token List",
            "ids = list(tokens) creates an independent list so training never destroys tokens.",
            slug="ch3_copy",
        ):
            with self.microbeat("c1_c3a_alias_bug"):
                hdr3 = MathTex(r"\text{Aliasing vs Independent Copy}", font_size=34, color=C_RED)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\texttt{ids is not tokens}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                # Left side: aliasing bug (ids = tokens)
                bad_title = MathTex(r"\texttt{ids = tokens}\;\text{(alias!)}", font_size=25, color=C_RED).move_to([-3.20, 2.05, 0.0])
                var_tok_bad = _tile("tokens", color=C_BLUE, width=1.45, height=0.52, font_size=18).move_to([-4.60, 0.85, 0.0])
                var_ids_bad = _tile("ids", color=C_RED, width=1.45, height=0.52, font_size=18).move_to([-4.60, -0.35, 0.0])
                mem_shared = _tile("[116, 104, 101, ...]", color=C_RED, width=2.85, height=0.72, font_size=16).move_to([-1.65, 0.25, 0.0])
                a_bad1 = Arrow(var_tok_bad.get_right(), mem_shared.get_left() + UP * 0.14, color=C_BLUE, buff=0.08, stroke_width=2.0)
                a_bad2 = Arrow(var_ids_bad.get_right(), mem_shared.get_left() + DOWN * 0.14, color=C_RED, buff=0.08, stroke_width=2.0)
                bad_note = Text("Same list object in memory", font=FONT_SANS, font_size=16, color=C_RED).move_to([-3.20, -1.25, 0.0])
                bad_grp = VGroup(bad_title, var_tok_bad, var_ids_bad, mem_shared, a_bad1, a_bad2, bad_note)

                self.play(
                    FadeOut(ch12_group),
                    FadeIn(bad_grp, shift=RIGHT * 0.12),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c1_c3b_list_copy"):
                div = DashedLine([0.15, 2.35, 0.0], [0.15, -1.55, 0.0], color=C_DIM, stroke_width=1.6, dash_length=0.10)
                good_title = MathTex(r"\texttt{ids = list(tokens)}\;\text{(copy)}", font_size=25, color=C_GREEN).move_to([3.35, 2.05, 0.0])
                var_tok_ok = _tile("tokens", color=C_BLUE, width=1.45, height=0.52, font_size=18).move_to([1.65, 0.85, 0.0])
                var_ids_ok = _tile("ids", color=C_TEAL, width=1.45, height=0.52, font_size=18).move_to([1.65, -0.35, 0.0])
                mem_tok = _tile("[116, 104, 101, ...]", color=C_BLUE, width=2.85, height=0.64, font_size=16).move_to([4.55, 0.85, 0.0])
                mem_ids = _tile("[116, 104, 101, ...]", color=C_TEAL, width=2.85, height=0.64, font_size=16).move_to([4.55, -0.35, 0.0])
                a_ok1 = Arrow(var_tok_ok.get_right(), mem_tok.get_left(), color=C_BLUE, buff=0.08, stroke_width=2.0)
                a_ok2 = Arrow(var_ids_ok.get_right(), mem_ids.get_left(), color=C_TEAL, buff=0.08, stroke_width=2.0)
                good_note = Text("Two separate lists in memory", font=FONT_SANS, font_size=16, color=C_GREEN).move_to([3.35, -1.25, 0.0])
                good_grp = VGroup(div, good_title, var_tok_ok, var_ids_ok, mem_tok, mem_ids, a_ok1, a_ok2, good_note)

                self.play(
                    Create(div),
                    FadeIn(good_title),
                    FadeIn(var_tok_ok), FadeIn(var_ids_ok),
                    GrowArrow(a_ok1), GrowArrow(a_ok2),
                    FadeIn(mem_tok, shift=LEFT * 0.10),
                    FadeIn(mem_ids, shift=LEFT * 0.10),
                    FadeIn(good_note),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c1_c3c_memory"):
                chk_box = _banner(
                    "ids == tokens  is True  (same 94 bytes)     |     ids is not tokens  is True  (safe copy)",
                    color=C_TEAL,
                    y=-2.50,
                )
                self.play(
                    FadeIn(chk_box, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(mem_ids, color=C_YELLOW, buff=0.05, stroke_width=2.4), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            ch3_group = VGroup(bad_grp, good_grp, chk_box)

        # -------------------------------------------------------------------
        # CHAPTER 4: Ready for Training
        # -------------------------------------------------------------------
        with self.chapter(
            "Ready for Training",
            "Three setup variables lock in the merge budget and preserve the original byte baseline.",
            slug="ch4_ready",
        ):
            with self.microbeat("c1_c4a_baseline"):
                hdr4 = MathTex(r"\text{Training Setup Complete}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"10\text{ rounds ready}", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                c_tok = _tile("tokens: 94 bytes (frozen baseline)", color=C_BLUE, width=5.30, height=0.72, font_size=17)
                c_ids = _tile("ids: 94 -> 46 tokens (working copy)", color=C_TEAL, width=5.30, height=0.72, font_size=17)
                pair_cards = VGroup(c_tok, c_ids).arrange(RIGHT, buff=0.45).move_to([0.0, 1.45, 0.0])

                self.play(
                    FadeOut(ch3_group),
                    FadeIn(pair_cards, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c1_c4b_state"):
                v1 = _tile(r"\texttt{vocab\_size} = 266", color=C_GOLD, width=3.40, height=0.95, font_size=26, is_math=True)
                v2 = _tile(r"\texttt{num\_merges} = 10", color=C_YELLOW, width=3.40, height=0.95, font_size=26, text_color=BLACK, is_math=True, solid_fill=True)
                v3 = _tile(r"\texttt{len(ids)} = 94", color=C_TEAL, width=3.40, height=0.95, font_size=26, is_math=True)
                state_row = VGroup(v1, v2, v3).arrange(RIGHT, buff=0.40).move_to([0.0, -0.35, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(v, shift=UP * 0.12) for v in state_row], lag_ratio=0.16),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c1_c4c_summary"):
                banner = _banner(
                    "vocab_size = 266   |   num_merges = vocab_size - 256   |   ids = list(tokens)",
                    color=C_GREEN,
                    y=-2.35,
                )
                self.play(
                    FadeIn(banner, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(v2, color=C_WHITE, buff=0.05, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 4: Step8C2 (8:c2) - The training loop: merge the top pair again and again
# ===========================================================================
class Step8C2(BeatScene):
    step_id = "8:c2"
    step_title = "The training loop: merge the top pair again and again"

    NARRATION = [
        # Chapter 1: The Five-Line Loop (3 cues)
        {
            "id": "c2_c1a_cycle",
            "narration": "Training a byte pair tokenizer is just repeating our count, argmax, and merge pipeline inside one short loop.",
            "pause": 0.25,
        },
        {
            "id": "c2_c1b_steps",
            "narration": "On iteration i, we recount all pairs in ids, pick the top pair, mint id two hundred fifty six plus i, and replace every match.",
            "pause": 0.28,
        },
        {
            "id": "c2_c1c_merges_dict",
            "narration": "We also record each rule inside the merges dictionary, mapping the winning pair tuple to its newly minted token id.",
            "pause": 0.30,
        },
        # Chapter 2: First Merges Build Atoms (3 cues)
        {
            "id": "c2_c2a_iter0",
            "narration": "In round zero, the pair a t wins with nine occurrences, minting token two hundred fifty six and shrinking ninety four bytes to eighty five.",
            "pause": 0.28,
        },
        {
            "id": "c2_c2b_iter1",
            "narration": "In round one, t h leads with seven occurrences, minting token two hundred fifty seven and dropping the length to seventy eight.",
            "pause": 0.28,
        },
        {
            "id": "c2_c2c_recount",
            "narration": "Crucially, recounting on the updated list means freshly minted tokens immediately compete to form even bigger pairs.",
            "pause": 0.30,
        },
        # Chapter 3: Hierarchical Merge Tree (4 cues)
        {
            "id": "c2_c3a_compound",
            "narration": "Watch what happens in round two: our new token two hundred fifty seven for t h pairs with letter e to mint token two hundred fifty eight for the.",
            "pause": 0.30,
        },
        {
            "id": "c2_c3b_the_space",
            "narration": "Next, token two hundred fifty eight merges with a trailing space into two hundred fifty nine, and then with a leading space into two hundred sixty one.",
            "pause": 0.30,
        },
        {
            "id": "c2_c3c_cat_sat",
            "narration": "Meanwhile, token two hundred fifty six for a t absorbs a space to become two hundred sixty, which then combines with c and s to mint cat and sat.",
            "pause": 0.32,
        },
        {
            "id": "c2_c3d_tree",
            "narration": "Iteration by iteration, byte pair encoding grows a binary forest of compound tokens straight up from raw UTF eight bytes.",
            "pause": 0.32,
        },
        # Chapter 4: The Training Curve & Merge Table (3 cues)
        {
            "id": "c2_c4a_curve",
            "narration": "Plotting sequence length across all ten rounds shows steep drops early on, shrinking from ninety four bytes down to forty six tokens.",
            "pause": 0.30,
        },
        {
            "id": "c2_c4b_ordered_dict",
            "narration": "The finished merges dictionary stores all ten rules in exact creation order, which our encoder and decoder will replay later.",
            "pause": 0.30,
        },
        {
            "id": "c2_c4c_summary",
            "narration": "That five line loop is the entire training algorithm behind modern BPE tokenizers.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The Five-Line Loop
        # -------------------------------------------------------------------
        with self.chapter(
            "The Five-Line Loop",
            "Repeat get_stats -> max -> merge -> merges[pair] = idx for i in range(num_merges).",
            slug="ch1_loop",
        ):
            with self.microbeat("c2_c1a_cycle"):
                hdr1 = MathTex(r"\texttt{for i in range(num\_merges):}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"i = 0 \dots 9", color=C_GREY, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                n1 = _tile("1. get_stats(ids)", color=C_BLUE, width=3.10, height=0.82, font_size=18).move_to([-3.20, 1.35, 0.0])
                n2 = _tile("2. max(stats, key=...)", color=C_YELLOW, width=3.30, height=0.82, font_size=17, text_color=BLACK, solid_fill=True).move_to([3.20, 1.35, 0.0])
                n3 = _tile("3. merge(ids, pair, idx)", color=C_TEAL, width=3.30, height=0.82, font_size=17).move_to([3.20, -1.25, 0.0])
                n4 = _tile("4. merges[pair] = idx", color=C_PURPLE, width=3.10, height=0.82, font_size=18).move_to([-3.20, -1.25, 0.0])

                a12 = Arrow(n1.get_right(), n2.get_left(), color=C_SILVER, buff=0.14, stroke_width=2.4)
                a23 = Arrow(n2.get_bottom(), n3.get_top(), color=C_SILVER, buff=0.14, stroke_width=2.4)
                a34 = Arrow(n3.get_left(), n4.get_right(), color=C_SILVER, buff=0.14, stroke_width=2.4)
                a41 = Arrow(n4.get_top(), n1.get_bottom(), color=C_SILVER, buff=0.14, stroke_width=2.4)

                self.play(
                    LaggedStart(FadeIn(n1), FadeIn(n2), FadeIn(n3), FadeIn(n4), lag_ratio=0.14),
                    LaggedStart(GrowArrow(a12), GrowArrow(a23), GrowArrow(a34), GrowArrow(a41), lag_ratio=0.14),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c2_c1b_steps"):
                center_idx = MathTex(r"\texttt{idx} = 256 + i", font_size=30, color=C_GOLD).move_to([0.0, 0.05, 0.0])
                self.play(
                    FadeIn(center_idx, shift=UP * 0.08),
                    ShowPassingFlash(SurroundingRectangle(n2, color=C_WHITE, buff=0.05, stroke_width=2.4), time_width=0.5),
                    ShowPassingFlash(SurroundingRectangle(n3, color=C_YELLOW, buff=0.05, stroke_width=2.4), time_width=0.5),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c2_c1c_merges_dict"):
                dict_note = _banner(
                    "merges[(p0, p1)] = idx   |   Ordered recipe book of every learned merge",
                    color=C_PURPLE,
                    y=-2.75,
                )
                self.play(
                    FadeIn(dict_note, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(n4, color=C_YELLOW, buff=0.05, stroke_width=2.4), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            ch1_group = VGroup(n1, n2, n3, n4, a12, a23, a34, a41, center_idx, dict_note)

        # -------------------------------------------------------------------
        # CHAPTER 2: First Merges Build Atoms
        # -------------------------------------------------------------------
        with self.chapter(
            "First Merges Build Atoms",
            "Rounds 0 and 1 mint 256 ('at') and 257 ('th'), immediately shrinking ids.",
            slug="ch2_atoms",
        ):
            with self.microbeat("c2_c2a_iter0"):
                hdr2 = MathTex(r"\text{Early Rounds: Minting Base Pairs}", font_size=34, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"94 \rightarrow 85", color=C_YELLOW, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                r0_lbl = MathTex(r"i = 0:", font_size=28, color=C_GOLD).move_to([-5.40, 1.55, 0.0])
                r0_p = _tile("(97, 116)  'a'+'t'  x9", color=C_BLUE, width=3.55, height=0.68, font_size=17).move_to([-2.45, 1.55, 0.0])
                r0_arr = Arrow([-0.55, 1.55, 0.0], [0.55, 1.55, 0.0], color=C_YELLOW, stroke_width=2.4)
                r0_new = _tile("256  'at'", color=C_YELLOW, width=2.25, height=0.68, font_size=19, text_color=BLACK, solid_fill=True).move_to([1.85, 1.55, 0.0])
                r0_len = MathTex(r"94 \rightarrow 85", font_size=26, color=C_TEAL).move_to([4.55, 1.55, 0.0])

                self.play(
                    FadeOut(ch1_group),
                    FadeIn(r0_lbl), FadeIn(r0_p, shift=RIGHT * 0.10),
                    GrowArrow(r0_arr), FadeIn(r0_new, shift=LEFT * 0.10), FadeIn(r0_len),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c2_c2b_iter1"):
                self.set_shape_badge(r"85 \rightarrow 78", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))
                r1_lbl = MathTex(r"i = 1:", font_size=28, color=C_GOLD).move_to([-5.40, 0.25, 0.0])
                r1_p = _tile("(116, 104)  't'+'h'  x7", color=C_BLUE, width=3.55, height=0.68, font_size=17).move_to([-2.45, 0.25, 0.0])
                r1_arr = Arrow([-0.55, 0.25, 0.0], [0.55, 0.25, 0.0], color=C_YELLOW, stroke_width=2.4)
                r1_new = _tile("257  'th'", color=C_YELLOW, width=2.25, height=0.68, font_size=19, text_color=BLACK, solid_fill=True).move_to([1.85, 0.25, 0.0])
                r1_len = MathTex(r"85 \rightarrow 78", font_size=26, color=C_TEAL).move_to([4.55, 0.25, 0.0])

                self.play(
                    FadeIn(r1_lbl), FadeIn(r1_p, shift=RIGHT * 0.10),
                    GrowArrow(r1_arr), FadeIn(r1_new, shift=LEFT * 0.10), FadeIn(r1_len),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c2_c2c_recount"):
                rec_banner = _banner(
                    "get_stats(ids) recounts the updated list -> 256 and 257 can now merge again!",
                    color=C_TEAL,
                    y=-1.45,
                )
                self.play(
                    FadeIn(rec_banner, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(r0_new, color=C_WHITE, buff=0.05, stroke_width=2.4), time_width=0.5),
                    ShowPassingFlash(SurroundingRectangle(r1_new, color=C_WHITE, buff=0.05, stroke_width=2.4), time_width=0.5),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            ch2_group = VGroup(r0_lbl, r0_p, r0_arr, r0_new, r0_len, r1_lbl, r1_p, r1_arr, r1_new, r1_len, rec_banner)

        # -------------------------------------------------------------------
        # CHAPTER 3: Hierarchical Merge Tree
        # -------------------------------------------------------------------
        with self.chapter(
            "Hierarchical Merge Tree",
            "Compound merges stack into a binary forest: 'th'+'e' -> 'the' -> 'the ' -> ' the '.",
            slug="ch3_tree",
        ):
            with self.microbeat("c2_c3a_compound"):
                hdr3 = MathTex(r"\text{Hierarchical Merge Forest (Rounds } 2 \dots 8\text{)}", font_size=33, color=C_YELLOW)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\text{compound tokens}", color=C_YELLOW, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                # Left tree: 'th'(257) + 'e'(101) -> 'the'(258) -> 'the␣'(259) -> '␣the␣'(261)
                n_257 = _tile("257 'th'", color=C_BLUE, width=1.65, height=0.54, font_size=16).move_to([-4.60, -2.10, 0.0])
                n_101 = _tile("101 'e'", color=C_GREY, width=1.45, height=0.54, font_size=16).move_to([-2.75, -2.10, 0.0])
                n_258 = _tile("258 'the'", color=C_TEAL, width=1.80, height=0.56, font_size=17).move_to([-3.65, -0.85, 0.0])
                e_257_258 = Line(n_257.get_top(), n_258.get_bottom() + LEFT * 0.25, color=C_TEAL, stroke_width=1.8)
                e_101_258 = Line(n_101.get_top(), n_258.get_bottom() + RIGHT * 0.25, color=C_TEAL, stroke_width=1.8)

                self.play(
                    FadeOut(ch2_group),
                    FadeIn(n_257), FadeIn(n_101),
                    Create(e_257_258), Create(e_101_258),
                    FadeIn(n_258, shift=UP * 0.10),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c2_c3b_the_space"):
                n_32a = _tile("32 '␣'", color=C_GREY, width=1.35, height=0.54, font_size=16).move_to([-1.45, -0.85, 0.0])
                n_259 = _tile("259 'the␣'", color=C_GOLD, width=1.95, height=0.56, font_size=17).move_to([-2.55, 0.45, 0.0])
                e_258_259 = Line(n_258.get_top(), n_259.get_bottom() + LEFT * 0.25, color=C_GOLD, stroke_width=1.8)
                e_32a_259 = Line(n_32a.get_top(), n_259.get_bottom() + RIGHT * 0.25, color=C_GOLD, stroke_width=1.8)

                n_32b = _tile("32 '␣'", color=C_GREY, width=1.35, height=0.54, font_size=16).move_to([-4.65, 0.45, 0.0])
                n_261 = _tile("261 '␣the␣'", color=C_YELLOW, width=2.15, height=0.60, font_size=17, text_color=BLACK, solid_fill=True).move_to([-3.55, 1.75, 0.0])
                e_32b_261 = Line(n_32b.get_top(), n_261.get_bottom() + LEFT * 0.25, color=C_YELLOW, stroke_width=2.0)
                e_259_261 = Line(n_259.get_top(), n_261.get_bottom() + RIGHT * 0.25, color=C_YELLOW, stroke_width=2.0)

                self.play(
                    FadeIn(n_32a), Create(e_258_259), Create(e_32a_259), FadeIn(n_259, shift=UP * 0.08),
                    FadeIn(n_32b), Create(e_32b_261), Create(e_259_261), FadeIn(n_261, shift=UP * 0.08),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c2_c3c_cat_sat"):
                # Right tree: 'at'(256) + '␣'(32) -> 'at␣'(260) -> 'cat␣'(263) and 'sat␣'(264)
                n_256 = _tile("256 'at'", color=C_BLUE, width=1.60, height=0.54, font_size=16).move_to([2.20, -2.10, 0.0])
                n_32c = _tile("32 '␣'", color=C_GREY, width=1.35, height=0.54, font_size=16).move_to([4.05, -2.10, 0.0])
                n_260 = _tile("260 'at␣'", color=C_TEAL, width=1.80, height=0.56, font_size=17).move_to([3.10, -0.85, 0.0])
                e_256_260 = Line(n_256.get_top(), n_260.get_bottom() + LEFT * 0.25, color=C_TEAL, stroke_width=1.8)
                e_32c_260 = Line(n_32c.get_top(), n_260.get_bottom() + RIGHT * 0.25, color=C_TEAL, stroke_width=1.8)

                n_99 = _tile("99 'c'", color=C_GREY, width=1.25, height=0.52, font_size=16).move_to([1.15, -0.85, 0.0])
                n_115 = _tile("115 's'", color=C_GREY, width=1.35, height=0.52, font_size=16).move_to([5.10, -0.85, 0.0])
                n_263 = _tile("263 'cat␣'", color=C_YELLOW, width=1.95, height=0.58, font_size=17, text_color=BLACK, solid_fill=True).move_to([1.85, 0.75, 0.0])
                n_264 = _tile("264 'sat␣'", color=C_YELLOW, width=1.95, height=0.58, font_size=17, text_color=BLACK, solid_fill=True).move_to([4.40, 0.75, 0.0])

                e_99_263 = Line(n_99.get_top(), n_263.get_bottom() + LEFT * 0.22, color=C_YELLOW, stroke_width=1.8)
                e_260_263 = Line(n_260.get_top() + LEFT * 0.20, n_263.get_bottom() + RIGHT * 0.22, color=C_YELLOW, stroke_width=1.8)
                e_260_264 = Line(n_260.get_top() + RIGHT * 0.20, n_264.get_bottom() + LEFT * 0.22, color=C_YELLOW, stroke_width=1.8)
                e_115_264 = Line(n_115.get_top(), n_264.get_bottom() + RIGHT * 0.22, color=C_YELLOW, stroke_width=1.8)

                self.play(
                    FadeIn(n_256), FadeIn(n_32c), Create(e_256_260), Create(e_32c_260), FadeIn(n_260),
                    FadeIn(n_99), FadeIn(n_115),
                    Create(e_99_263), Create(e_260_263), Create(e_260_264), Create(e_115_264),
                    FadeIn(n_263, shift=UP * 0.08), FadeIn(n_264, shift=UP * 0.08),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c2_c3d_tree"):
                tree_note = _banner(
                    "BPE grows whole words and phrases hierarchically from raw 1-byte leaves",
                    color=C_GOLD,
                    y=-3.00,
                )
                self.play(
                    FadeIn(tree_note, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(n_261, color=C_WHITE, buff=0.05, stroke_width=2.4), time_width=0.5),
                    ShowPassingFlash(SurroundingRectangle(n_263, color=C_WHITE, buff=0.05, stroke_width=2.4), time_width=0.5),
                    ShowPassingFlash(SurroundingRectangle(n_264, color=C_WHITE, buff=0.05, stroke_width=2.4), time_width=0.5),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            ch3_group = VGroup(
                n_257, n_101, n_258, e_257_258, e_101_258,
                n_32a, n_259, e_258_259, e_32a_259, n_32b, n_261, e_32b_261, e_259_261,
                n_256, n_32c, n_260, e_256_260, e_32c_260, n_99, n_115, n_263, n_264,
                e_99_263, e_260_263, e_260_264, e_115_264, tree_note,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: The Training Curve & Merge Table
        # -------------------------------------------------------------------
        with self.chapter(
            "Training Curve & Merge Table",
            "Sequence length drops from 94 bytes to 46 tokens across 10 ordered merges.",
            slug="ch4_curve",
        ):
            with self.microbeat("c2_c4a_curve"):
                hdr4 = MathTex(r"\text{Sequence Length Across } 10\text{ Merges: } 94 \rightarrow 46", font_size=33, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\texttt{len(merges)} = 10", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                lengths = [94, 85, 78, 71, 65, 60, 55, 52, 50, 48, 46]
                ax_x0, ax_w = -5.50, 6.20
                ax_y0, ax_h = -1.75, 3.65

                x_axis = Line([ax_x0, ax_y0, 0.0], [ax_x0 + ax_w, ax_y0, 0.0], color=C_GREY, stroke_width=1.6)
                y_axis = Line([ax_x0, ax_y0, 0.0], [ax_x0, ax_y0 + ax_h, 0.0], color=C_GREY, stroke_width=1.6)
                x_lbl = Text("Merge round", font=FONT_SANS, font_size=15, color=C_GREY).move_to([ax_x0 + ax_w / 2, ax_y0 - 0.42, 0.0])

                pts = []
                dots = VGroup()
                for k, L in enumerate(lengths):
                    px = ax_x0 + (k / 10.0) * ax_w
                    py = ax_y0 + ((L - 35.0) / 65.0) * ax_h
                    pts.append(np.array([px, py, 0.0]))
                    dots.add(Dot(pts[-1], radius=0.065, color=C_YELLOW if k in (0, 10) else C_TEAL))

                segs = VGroup(*[Line(pts[k], pts[k + 1], color=C_TEAL, stroke_width=2.6) for k in range(len(pts) - 1)])
                lbl_start = MathTex("94", font_size=23, color=C_BLUE).next_to(dots[0], RIGHT + UP, buff=0.10)
                lbl_end = MathTex("46", font_size=24, color=C_YELLOW).next_to(dots[-1], UP, buff=0.14)

                self.play(
                    FadeOut(ch3_group),
                    Create(x_axis), Create(y_axis), FadeIn(x_lbl),
                    LaggedStart(*[Create(s) for s in segs], lag_ratio=0.08),
                    LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.08),
                    FadeIn(lbl_start), FadeIn(lbl_end),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c2_c4b_ordered_dict"):
                tbl_bg = Rectangle(
                    width=4.35,
                    height=3.90,
                    fill_color=C_CELL_BG,
                    fill_opacity=1.0,
                    stroke_color=C_PURPLE,
                    stroke_width=1.5,
                ).move_to([3.55, 0.10, 0.0])
                tbl_title = MathTex(r"\texttt{merges}\text{ (10 rules)}", font_size=23, color=C_PURPLE).next_to(tbl_bg, UP, buff=0.12)
                sample_rules = VGroup(
                    MathTex(r"(97, 116) \mapsto 256\;\texttt{'at'}", font_size=20, color=C_WHITE),
                    MathTex(r"(116, 104) \mapsto 257\;\texttt{'th'}", font_size=20, color=C_WHITE),
                    MathTex(r"(257, 101) \mapsto 258\;\texttt{'the'}", font_size=20, color=C_TEAL),
                    MathTex(r"(258, 32) \mapsto 259\;\texttt{'the␣'}", font_size=20, color=C_TEAL),
                    MathTex(r"(256, 32) \mapsto 260\;\texttt{'at␣'}", font_size=20, color=C_GOLD),
                    MathTex(r"\vdots", font_size=22, color=C_GREY),
                    MathTex(r"(264, 111) \mapsto 265\;\texttt{'sat o'}", font_size=20, color=C_YELLOW),
                ).arrange(DOWN, buff=0.18, aligned_edge=LEFT).move_to(tbl_bg.get_center())

                self.play(
                    FadeIn(tbl_bg),
                    FadeIn(tbl_title),
                    LaggedStart(*[FadeIn(r, shift=LEFT * 0.10) for r in sample_rules], lag_ratio=0.08),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c2_c4c_summary"):
                banner = _banner(
                    "Count -> argmax -> merge -> save rule   |   10 merges cut 94 bytes down to 46 tokens",
                    color=C_GREEN,
                    y=-2.85,
                )
                self.play(
                    FadeIn(banner, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(tbl_bg, color=C_YELLOW, buff=0.05, stroke_width=2.4), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 5: Step8C3 (8:c3) - The compression ratio
# ===========================================================================
class Step8C3(BeatScene):
    step_id = "8:c3"
    step_title = "The compression ratio"

    NARRATION = [
        # Chapter 1: Measuring Before and After (3 cues)
        {
            "id": "c3_c1a_formula",
            "narration": "To measure how well our trained tokenizer compresses text, we divide the original byte length by the final token length.",
            "pause": 0.25,
        },
        {
            "id": "c3_c1b_bars",
            "narration": "Our untouched tokens list holds ninety four UTF eight bytes, while our merged ids list holds only forty six tokens.",
            "pause": 0.28,
        },
        {
            "id": "c3_c1c_ratio",
            "narration": "Ninety four divided by forty six gives a compression ratio of two point zero four X, meaning each token packs over two raw bytes.",
            "pause": 0.30,
        },
        # Chapter 2: How Ratio Grows with Merges (3 cues)
        {
            "id": "c3_c2a_curve",
            "narration": "Watching the compression ratio climb from merge zero to merge ten reveals a clear diminishing returns curve.",
            "pause": 0.28,
        },
        {
            "id": "c3_c2b_early_gain",
            "narration": "The first five merges target common bigrams like a t and the, jumping our ratio quickly from one point zero to one point five seven.",
            "pause": 0.30,
        },
        {
            "id": "c3_c2c_diminish",
            "narration": "Later merges match rarer pairs that appear only twice, so each extra vocabulary slot buys a smaller step in compression.",
            "pause": 0.32,
        },
        # Chapter 3: The Vocabulary vs Sequence Trade-Off (3 cues)
        {
            "id": "c3_c3a_short_seq",
            "narration": "Higher compression shrinks sequence length T, speeding up quadratic self attention and fitting far more text into a fixed context window.",
            "pause": 0.30,
        },
        {
            "id": "c3_c3b_big_vocab",
            "narration": "Yet pushing vocab size too high balloons the embedding table and final softmax layer while leaving rare tokens under trained.",
            "pause": 0.30,
        },
        {
            "id": "c3_c3c_balance",
            "narration": "Modern language models balance both forces in a sweet spot of roughly thirty two thousand to one hundred thousand tokens.",
            "pause": 0.32,
        },
        # Chapter 4: Tokenizer as a Separate Stage (3 cues)
        {
            "id": "c3_c4a_pipeline",
            "narration": "Remember that the tokenizer is a completely separate preprocessing stage sitting directly in front of the transformer.",
            "pause": 0.28,
        },
        {
            "id": "c3_c4b_freeze",
            "narration": "We train BPE once, freeze its merges table, and then train the neural network purely on the compressed integer streams.",
            "pause": 0.30,
        },
        {
            "id": "c3_c4c_summary",
            "narration": "Compression ratio turns raw byte efficiency into real transformer capacity, setting us up to build decode and encode next.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Measuring Before and After
        # -------------------------------------------------------------------
        with self.chapter(
            "Measuring Before & After",
            "ratio = len(tokens) / len(ids) = 94 / 46 ≈ 2.04x compression.",
            slug="ch1_measure",
        ):
            with self.microbeat("c3_c1a_formula"):
                hdr1 = MathTex(r"\texttt{ratio} = \frac{\texttt{len(tokens)}}{\texttt{len(ids)}}", font_size=36, color=C_BLUE)
                self.set_header(hdr1, y=3.30, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\text{bytes / token}", color=C_GREY, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                sub_eq = Text("Original UTF-8 bytes divided by merged token count", font=FONT_SANS, font_size=20, color=C_SILVER)
                sub_eq.move_to([0.0, 2.05, 0.0])
                self.play(
                    FadeIn(sub_eq, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.86, lo=1.00, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c3_c1b_bars"):
                b_tok = _hbar("tokens (before)", "94", 1.0, C_BLUE, max_w=6.80, bar_h=0.56, label_x=-5.90, bar_left_x=-2.15, y=0.85, sub_text="raw UTF-8 bytes")
                b_ids = _hbar("ids (after 10 merges)", "46", 46 / 94, C_TEAL, max_w=6.80, bar_h=0.56, label_x=-5.90, bar_left_x=-2.15, y=-0.25, sub_text="compressed tokens")

                self.play(
                    FadeIn(b_tok[0]), FadeIn(b_tok[1]), FadeIn(b_tok.track), GrowFromEdge(b_tok.bar, LEFT), FadeIn(b_tok.val),
                    FadeIn(b_ids[0]), FadeIn(b_ids[1]), FadeIn(b_ids.track), GrowFromEdge(b_ids.bar, LEFT), FadeIn(b_ids.val),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c3_c1c_ratio"):
                res_box = _tile(
                    r"\frac{94}{46} \approx 2.04\times",
                    color=C_YELLOW,
                    width=3.60,
                    height=1.08,
                    font_size=34,
                    text_color=BLACK,
                    is_math=True,
                    solid_fill=True,
                ).move_to([0.0, -1.95, 0.0])

                self.play(
                    FadeIn(res_box, shift=UP * 0.14),
                    ShowPassingFlash(SurroundingRectangle(b_ids.bar, color=C_YELLOW, buff=0.04, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            ch1_group = VGroup(sub_eq, b_tok, b_ids, res_box)

        # -------------------------------------------------------------------
        # CHAPTER 2: How Ratio Grows with Merges
        # -------------------------------------------------------------------
        with self.chapter(
            "Ratio vs Merge Count",
            "Early frequent merges drive steep compression gains; later rare merges give diminishing returns.",
            slug="ch2_growth",
        ):
            with self.microbeat("c3_c2a_curve"):
                hdr2 = MathTex(r"\text{Compression Ratio Across } 10\text{ Merges}", font_size=34, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"1.00\times \rightarrow 2.04\times", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                lengths = [94, 85, 78, 71, 65, 60, 55, 52, 50, 48, 46]
                ratios = [94.0 / L for L in lengths]

                ax_x0, ax_w = -4.80, 9.60
                ax_y0, ax_h = -2.05, 4.10
                x_ax = Line([ax_x0, ax_y0, 0.0], [ax_x0 + ax_w, ax_y0, 0.0], color=C_GREY, stroke_width=1.6)
                y_ax = Line([ax_x0, ax_y0, 0.0], [ax_x0, ax_y0 + ax_h, 0.0], color=C_GREY, stroke_width=1.6)

                # Y ticks at 1.0x, 1.5x, 2.0x
                y_ticks = VGroup()
                for rv in (1.0, 1.5, 2.0):
                    ty = ax_y0 + ((rv - 0.85) / 1.35) * ax_h
                    y_ticks.add(
                        Line([ax_x0 - 0.10, ty, 0.0], [ax_x0 + 0.10, ty, 0.0], color=C_GREY, stroke_width=1.4),
                        MathTex(rf"{rv:.1f}\times", font_size=20, color=C_GREY).move_to([ax_x0 - 0.55, ty, 0.0]),
                    )

                pts = []
                dots = VGroup()
                for k, rv in enumerate(ratios):
                    px = ax_x0 + (k / 10.0) * ax_w
                    py = ax_y0 + ((rv - 0.85) / 1.35) * ax_h
                    pts.append(np.array([px, py, 0.0]))
                    dots.add(Dot(pts[-1], radius=0.07, color=C_YELLOW if k in (0, 5, 10) else C_TEAL))

                segs = VGroup(*[Line(pts[k], pts[k + 1], color=C_TEAL, stroke_width=2.8) for k in range(10)])
                x_lbl = Text("Number of merges (0 to 10)", font=FONT_SANS, font_size=16, color=C_GREY).move_to([0.0, ax_y0 - 0.45, 0.0])

                self.play(
                    FadeOut(ch1_group),
                    Create(x_ax), Create(y_ax), FadeIn(y_ticks), FadeIn(x_lbl),
                    LaggedStart(*[Create(s) for s in segs], lag_ratio=0.07),
                    LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.07),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c3_c2b_early_gain"):
                early_hi = VGroup(*[Line(pts[k], pts[k + 1], color=C_YELLOW, stroke_width=4.0) for k in range(5)])
                early_lbl = MathTex(r"\text{First 5 merges: } 1.00\times \rightarrow 1.57\times", font_size=24, color=C_YELLOW)
                early_lbl.move_to([-2.10, 1.35, 0.0])

                self.play(
                    LaggedStart(*[Create(s) for s in early_hi], lag_ratio=0.10),
                    FadeIn(early_lbl, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c3_c2c_diminish"):
                late_hi = VGroup(*[Line(pts[k], pts[k + 1], color=C_PURPLE, stroke_width=4.0) for k in range(5, 10)])
                late_lbl = MathTex(r"\text{Next 5 merges: } 1.57\times \rightarrow 2.04\times", font_size=24, color=C_PURPLE)
                late_lbl.move_to([2.45, 0.20, 0.0])

                self.play(
                    LaggedStart(*[Create(s) for s in late_hi], lag_ratio=0.10),
                    FadeIn(late_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            ch2_group = VGroup(x_ax, y_ax, y_ticks, x_lbl, segs, dots, early_hi, early_lbl, late_hi, late_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 3: The Vocabulary vs Sequence Trade-Off
        # -------------------------------------------------------------------
        with self.chapter(
            "Vocab vs Sequence Trade-Off",
            "Shorter T speeds up attention, but huge V bloats embeddings and under-trains rare tokens.",
            slug="ch3_tradeoff",
        ):
            with self.microbeat("c3_c3a_short_seq"):
                hdr3 = MathTex(r"\text{The Fundamental Trade-Off: } T \text{ vs } V", font_size=34, color=C_GOLD)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"O(T^2)\text{ vs } V \times C", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                left_bg = Rectangle(
                    width=5.40,
                    height=3.60,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.6,
                ).move_to([-3.15, 0.25, 0.0])
                left_t = MathTex(r"\text{Shorter Sequence } T \downarrow", font_size=27, color=C_TEAL).move_to([-3.15, 1.45, 0.0])
                left_b = VGroup(
                    Text("+ Faster self-attention O(T^2)", font=FONT_SANS, font_size=18, color=C_WHITE),
                    Text("+ More text inside context window", font=FONT_SANS, font_size=18, color=C_WHITE),
                    Text("+ Fewer autoregressive decode steps", font=FONT_SANS, font_size=18, color=C_SILVER),
                ).arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to([-3.15, -0.20, 0.0])
                left_card = VGroup(left_bg, left_t, left_b)

                self.play(
                    FadeOut(ch2_group),
                    FadeIn(left_card, shift=RIGHT * 0.14),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c3_c3b_big_vocab"):
                right_bg = Rectangle(
                    width=5.40,
                    height=3.60,
                    fill_color=lerp_hex("#000000", C_RED, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.6,
                ).move_to([3.15, 0.25, 0.0])
                right_t = MathTex(r"\text{Larger Vocab } V \uparrow", font_size=27, color=C_RED).move_to([3.15, 1.45, 0.0])
                right_b = VGroup(
                    Text("- Bigger embedding table (V x C)", font=FONT_SANS, font_size=18, color=C_WHITE),
                    Text("- Costlier final softmax head", font=FONT_SANS, font_size=18, color=C_WHITE),
                    Text("- Rare tokens see fewer updates", font=FONT_SANS, font_size=18, color=C_SILVER),
                ).arrange(DOWN, buff=0.28, aligned_edge=LEFT).move_to([3.15, -0.20, 0.0])
                right_card = VGroup(right_bg, right_t, right_b)

                self.play(
                    FadeIn(right_card, shift=LEFT * 0.14),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c3_c3c_balance"):
                sweet = _banner(
                    "Modern LLM Sweet Spot:   V = 32k (LLaMA)   |   50k (GPT-2)   |   100k (GPT-4)",
                    color=C_YELLOW,
                    y=-2.45,
                    solid_gold=True,
                )
                self.play(
                    FadeIn(sweet, shift=UP * 0.12),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            ch3_group = VGroup(left_card, right_card, sweet)

        # -------------------------------------------------------------------
        # CHAPTER 4: Tokenizer as a Separate Stage
        # -------------------------------------------------------------------
        with self.chapter(
            "Separate Pipeline Stage",
            "The tokenizer is trained once and frozen before LLM training ever starts.",
            slug="ch4_pipeline",
        ):
            with self.microbeat("c3_c4a_pipeline"):
                hdr4 = MathTex(r"\text{Two-Stage Architecture: Tokenizer } \rightarrow \text{ LLM}", font_size=33, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\text{frozen before LLM}", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                s1 = _tile("Raw UTF-8 Text", color=C_BLUE, width=2.55, height=0.95, font_size=18)
                s2 = _tile("BPE Tokenizer", color=C_YELLOW, width=2.55, height=0.95, font_size=18, text_color=BLACK, solid_fill=True)
                s3 = _tile("Token IDs", color=C_TEAL, width=2.15, height=0.95, font_size=18)
                s4 = _tile("Transformer LLM", color=C_PURPLE, width=2.75, height=0.95, font_size=18)
                pipe = VGroup(s1, s2, s3, s4).arrange(RIGHT, buff=0.65).move_to([0.0, 0.75, 0.0])

                pa1 = Arrow(s1.get_right(), s2.get_left(), color=C_SILVER, buff=0.08, stroke_width=2.4)
                pa2 = Arrow(s2.get_right(), s3.get_left(), color=C_SILVER, buff=0.08, stroke_width=2.4)
                pa3 = Arrow(s3.get_right(), s4.get_left(), color=C_SILVER, buff=0.08, stroke_width=2.4)

                self.play(
                    FadeOut(ch3_group),
                    LaggedStart(FadeIn(s1), GrowArrow(pa1), FadeIn(s2), GrowArrow(pa2), FadeIn(s3), GrowArrow(pa3), FadeIn(s4), lag_ratio=0.10),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c3_c4b_freeze"):
                freeze_tag = MathTex(r"\text{Train once, freeze }\texttt{merges}", font_size=24, color=C_YELLOW).next_to(s2, DOWN, buff=0.45)
                freeze_arr = Arrow(freeze_tag.get_top(), s2.get_bottom(), color=C_YELLOW, buff=0.08, stroke_width=2.0)

                llm_tag = MathTex(r"\text{Sees only compressed IDs}", font_size=24, color=C_PURPLE).next_to(s4, DOWN, buff=0.45)
                llm_arr = Arrow(llm_tag.get_top(), s4.get_bottom(), color=C_PURPLE, buff=0.08, stroke_width=2.0)

                self.play(
                    FadeIn(freeze_tag, shift=UP * 0.08), GrowArrow(freeze_arr),
                    FadeIn(llm_tag, shift=UP * 0.08), GrowArrow(llm_arr),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("c3_c4c_summary"):
                banner = _banner(
                    "ratio = len(tokens) / len(ids) = 2.04x   |   Next: build decode() and encode()",
                    color=C_GREEN,
                    y=-2.45,
                )
                self.play(
                    FadeIn(banner, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(s2, color=C_WHITE, buff=0.05, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
