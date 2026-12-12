"""Video 8 Queue B Blindspot (8:g2b) — 3Blue1Brown Manim CE 0.22.1 scene.

Step8G2B (8:g2b): BPE regex pre-split pollution & real corpus compression.
4 chapters, 14 one-sentence TTS-synced microbeats:
  1. Naive BPE Pollution (4 cues)
  2. Regex Pre-Split Walls (3 cues)
  3. Real Corpus Compression (4 cues)
  4. Effective Context Window (3 cues)
"""
from __future__ import annotations

import numpy as np
from manim import (
    BLACK,
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Create,
    DashedLine,
    FadeIn,
    FadeOut,
    GrowFromEdge,
    LaggedStart,
    Line,
    MathTex,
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


def _tile(
    label: str,
    color: str = C_BLUE,
    width: float = 0.56,
    height: float = 0.56,
    font_size: int = 20,
    fill_mix: float = 0.14,
    text_color: str = C_WHITE,
) -> VGroup:
    """Sharp-corner 3b1b character/token tile."""
    box = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, fill_mix),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    txt = Text(label, font=FONT_MONO, font_size=font_size, color=text_color)
    if txt.width > width - 0.10:
        txt.scale_to_fit_width(width - 0.10)
    txt.move_to(box.get_center())
    grp = VGroup(box, txt)
    grp.box = box
    grp.txt = txt
    return grp


def _vocab_row(
    id_str: str,
    tok_str: str,
    tag_str: str,
    color: str,
    width: float = 5.40,
    height: float = 0.50,
) -> VGroup:
    """Sharp-corner vocabulary entry row with unified MathTex id."""
    bg = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, 0.12),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.4,
    )
    id_mob = MathTex(id_str, font_size=24, color=color)
    id_mob.move_to(bg.get_left() + RIGHT * 0.55)
    sep = Line(
        bg.get_top() + LEFT * (width / 2 - 1.08),
        bg.get_bottom() + LEFT * (width / 2 - 1.08),
        color=C_DIM,
        stroke_width=1.2,
    )
    tok_mob = Text(tok_str, font=FONT_MONO, font_size=19, color=C_WHITE)
    tok_mob.move_to(bg.get_left() + RIGHT * 2.15)
    tag_mob = Text(tag_str, font=FONT_SANS, font_size=15, color=C_SILVER)
    tag_mob.move_to(bg.get_right() + LEFT * 1.10)
    return VGroup(bg, id_mob, sep, tok_mob, tag_mob)


def _hbar_row(
    label_text: str,
    val_tex: str,
    frac: float,
    color: str,
    max_w: float = 6.20,
    bar_h: float = 0.44,
    label_x: float = -5.85,
    bar_left_x: float = -1.75,
    y: float = 0.0,
    sub_text: str = "",
    val_outside_track: bool = False,
) -> VGroup:
    """Sharp-corner horizontal bar with left label, background track, filled bar, and MathTex value."""
    lbl = Text(label_text, font=FONT_SANS, font_size=19, color=C_WHITE)
    lbl.align_to([label_x, y, 0.0], LEFT)
    lbl.set_y(y + (0.10 if sub_text else 0.0))

    items = [lbl]
    if sub_text:
        sub = Text(sub_text, font=FONT_SANS, font_size=14, color=C_GREY)
        sub.align_to([label_x, y, 0.0], LEFT)
        sub.set_y(y - 0.17)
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
    val.next_to(track if val_outside_track else bar, RIGHT, buff=0.22 if val_outside_track else 0.18)

    items.extend([track, bar, val])
    grp = VGroup(*items)
    grp.track = track
    grp.bar = bar
    grp.val = val
    return grp


class Step8G2B(BeatScene):
    step_id = "8:g2b"
    step_title = "BPE regex pre-split pollution & real corpus compression"

    NARRATION = [
        # Chapter 1: Naive BPE Pollution (4 cues)
        {
            "id": "g2b_c1a_stream",
            "narration": "Without any pre-splitting, byte pair encoding sees raw text as one unbroken stream of bytes.",
            "pause": 0.25,
        },
        {
            "id": "g2b_c1b_cross",
            "narration": "When a word repeats next to punctuation, naive BPE greedily merges letters right across the boundary.",
            "pause": 0.28,
        },
        {
            "id": "g2b_c1c_bloat",
            "narration": "Soon the vocabulary fills up with separate tokens for dog period, dog comma, dog exclamation, and dog question mark.",
            "pause": 0.30,
        },
        {
            "id": "g2b_c1d_waste",
            "narration": "On our forty five merge corpus, naive BPE creates seven polluted cross-boundary tokens that fragment one word across multiple embeddings.",
            "pause": 0.35,
        },
        # Chapter 2: Regex Pre-Split Walls (3 cues)
        {
            "id": "g2b_c2a_walls",
            "narration": "GPT four prevents this by slicing text with a regex pattern before BPE ever counts a single pair.",
            "pause": 0.28,
        },
        {
            "id": "g2b_c2b_chunk_merge",
            "narration": "Because pair counts stay strictly inside each chunk, dog merges cleanly once while every punctuation mark stays separate.",
            "pause": 0.30,
        },
        {
            "id": "g2b_c2c_zero_pollution",
            "narration": "Comparing the two vocabularies on the same prose drops cross-boundary punctuation pollution from seven tokens down to zero.",
            "pause": 0.35,
        },
        # Chapter 3: Real Corpus Compression (4 cues)
        {
            "id": "g2b_c3a_three_domains",
            "narration": "Now let us measure real tiktoken compression in bytes per token across English prose, indented Python code, and Korean with emoji.",
            "pause": 0.28,
        },
        {
            "id": "g2b_c3b_english",
            "narration": "On real English prose from Taylor Swift Wikipedia, cl100k base packs four point three four UTF eight bytes into every single token.",
            "pause": 0.30,
        },
        {
            "id": "g2b_c3c_python",
            "narration": "On indented Python code, GPT two wastes separate tokens on every space, while cl100k base merges indentation and cuts four hundred nineteen tokens down to two hundred four.",
            "pause": 0.32,
        },
        {
            "id": "g2b_c3d_korean",
            "narration": "On Korean and emoji text, three byte syllables and four byte emojis expand UTF eight length, yielding two point two six bytes per token.",
            "pause": 0.35,
        },
        # Chapter 4: Effective Context Window (3 cues)
        {
            "id": "g2b_c4a_window",
            "narration": "Compression ratio directly multiplies how much text fits inside a fixed transformer context window of one thousand twenty four tokens.",
            "pause": 0.28,
        },
        {
            "id": "g2b_c4b_capacity",
            "narration": "That exact same token budget holds over four point three times more English prose and over twice as much Python code as GPT two.",
            "pause": 0.32,
        },
        {
            "id": "g2b_c4c_takeaway",
            "narration": "Regex pre-splitting keeps the vocabulary clean, and stronger BPE merges give every transformer far more effective memory for free.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Naive BPE Pollution
        # -------------------------------------------------------------------
        with self.chapter(
            "Naive BPE Pollution",
            "Without regex walls, BPE greedily merges letters with adjacent punctuation.",
            slug="ch1_naive_pollution",
        ):
            # Cue 1a: Unbroken byte stream
            with self.microbeat("g2b_c1a_stream"):
                hdr1 = MathTex(r"\text{Naive BPE: raw UTF-8 stream}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.24, lo=0.32, hi=0.55))
                self.set_shape_badge(r"\text{no regex split}", color=C_GREY, run_time=self.cue_time(0.16, lo=0.20, hi=0.35))

                stream_chars = list("dog. dog, dog! dog?")
                tile_w = 0.56
                gap = 0.06
                total_w = len(stream_chars) * tile_w + (len(stream_chars) - 1) * gap
                start_x = -total_w / 2 + tile_w / 2

                stream_tiles = VGroup()
                punct_indices = []
                for idx, ch in enumerate(stream_chars):
                    is_p = ch in ".,!?"
                    is_sp = ch == " "
                    col = C_GOLD if is_p else (C_GREY if is_sp else C_BLUE)
                    disp = "␣" if is_sp else ch
                    t = _tile(disp, color=col, width=tile_w, height=0.60, font_size=22)
                    t.move_to([start_x + idx * (tile_w + gap), 1.65, 0.0])
                    stream_tiles.add(t)
                    if is_p:
                        punct_indices.append(idx)

                stream_caption = Text(
                    "Consecutive bytes compete purely by frequency",
                    font=FONT_SANS,
                    font_size=19,
                    color=C_SILVER,
                ).move_to([0.0, 0.85, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.12) for t in stream_tiles], lag_ratio=0.04),
                    FadeIn(stream_caption, shift=UP * 0.08),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 1b: Greedy cross-boundary merges
            with self.microbeat("g2b_c1b_cross"):
                cross_boxes = VGroup()
                # Highlight each "dog." "dog," "dog!" "dog?" span: indices (0..3), (5..8), (10..13), (15..18)
                spans = [(0, 3), (5, 8), (10, 13), (15, 18)]
                for a, b in spans:
                    grp_span = VGroup(*[stream_tiles[k] for k in range(a, b + 1)])
                    rect = SurroundingRectangle(grp_span, color=C_RED, buff=0.06, stroke_width=2.4)
                    cross_boxes.add(rect)

                cross_lbl = Text(
                    "Merges cross letter + punctuation boundaries",
                    font=FONT_SANS,
                    font_size=19,
                    color=C_RED,
                ).move_to([0.0, 0.85, 0.0])

                self.play(
                    FadeOut(stream_caption),
                    FadeIn(cross_lbl, shift=UP * 0.06),
                    LaggedStart(*[Create(r) for r in cross_boxes], lag_ratio=0.18),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 1c: Polluted vocabulary table
            with self.microbeat("g2b_c1c_bloat"):
                vocab_title = Text("Polluted naive BPE vocabulary", font=FONT_SANS, font_size=18, color=C_RED)
                vocab_title.move_to([-2.40, 0.15, 0.0])

                rows = VGroup(
                    _vocab_row("256", "' dog.'", "polluted", C_RED, width=5.30, height=0.48),
                    _vocab_row("257", "' dog,'", "polluted", C_RED, width=5.30, height=0.48),
                    _vocab_row("258", "' dog!'", "polluted", C_RED, width=5.30, height=0.48),
                    _vocab_row("259", "' dog?'", "polluted", C_RED, width=5.30, height=0.48),
                )
                rows.arrange(DOWN, buff=0.14)
                rows.move_to([-2.40, -1.45, 0.0])

                self.play(
                    FadeIn(vocab_title, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(r, shift=DOWN * 0.14) for r in rows], lag_ratio=0.18),
                    run_time=self.cue_time(0.90, lo=1.60, hi=3.40, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 1d: Waste / fragmentation callout on right side
            with self.microbeat("g2b_c1d_waste"):
                card_bg = Rectangle(
                    width=5.10,
                    height=2.34,
                    fill_color=lerp_hex("#000000", C_RED, 0.09),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.6,
                ).move_to([3.40, -1.45, 0.0])

                big_num = MathTex("7", font_size=64, color=C_RED).move_to([3.40, -0.92, 0.0])
                sub1 = Text("polluted tokens in 45 merges", font=FONT_SANS, font_size=18, color=C_WHITE)
                sub1.move_to([3.40, -1.68, 0.0])
                sub2 = Text("1 concept split across duplicate IDs", font=FONT_SANS, font_size=16, color=C_SILVER)
                sub2.move_to([3.40, -2.14, 0.0])
                waste_card = VGroup(card_bg, big_num, sub1, sub2)

                self.play(
                    FadeIn(waste_card, shift=LEFT * 0.16),
                    LaggedStart(
                        *[ShowPassingFlash(SurroundingRectangle(r, color=C_YELLOW, buff=0.03, stroke_width=2.2), time_width=0.5) for r in rows],
                        lag_ratio=0.15,
                    ),
                    run_time=self.cue_time(0.90, lo=1.50, hi=3.40, leave=0.25),
                    rate_func=smooth,
                )

            ch1_group = VGroup(stream_tiles, cross_boxes, cross_lbl, vocab_title, rows, waste_card)

        # -------------------------------------------------------------------
        # CHAPTER 2: Regex Pre-Split Walls
        # -------------------------------------------------------------------
        with self.chapter(
            "Regex Pre-Split Walls",
            "GPT-4 splits text into letter, digit, punctuation, and space chunks before counting pairs.",
            slug="ch2_regex_walls",
        ):
            # Cue 2a: Drop regex walls between categories
            with self.microbeat("g2b_c2a_walls"):
                hdr2 = MathTex(r"\text{GPT-4 Regex Pre-Split: }\texttt{GPT4\_SPLIT\_PATTERN}", font_size=32, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.22, lo=0.30, hi=0.50))
                self.set_shape_badge(r"\text{chunk-isolated BPE}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(
                    FadeOut(ch1_group),
                    run_time=self.cue_time(0.20, lo=0.28, hi=0.45),
                    rate_func=smooth,
                )

                # Build chunked tokens: "dog" | "." | " dog" | "," | " dog" | "!" | " dog" | "?"
                chunks_spec = [
                    ("dog", C_BLUE, 1.02),
                    (".", C_GOLD, 0.50),
                    ("␣dog", C_BLUE, 1.24),
                    (",", C_GOLD, 0.50),
                    ("␣dog", C_BLUE, 1.24),
                    ("!", C_GOLD, 0.50),
                    ("␣dog", C_BLUE, 1.24),
                    ("?", C_GOLD, 0.50),
                ]
                chunk_mobs = VGroup()
                wall_mobs = VGroup()
                gap_c = 0.28
                tot_w = sum(w for _, _, w in chunks_spec) + gap_c * (len(chunks_spec) - 1)
                cur_x = -tot_w / 2
                for i, (lbl, col, w) in enumerate(chunks_spec):
                    cx = cur_x + w / 2
                    t = _tile(lbl, color=col, width=w, height=0.66, font_size=21, fill_mix=0.16)
                    t.move_to([cx, 1.60, 0.0])
                    chunk_mobs.add(t)
                    if i < len(chunks_spec) - 1:
                        wx = cur_x + w + gap_c / 2
                        wall = DashedLine(
                            [wx, 2.28, 0.0],
                            [wx, 0.92, 0.0],
                            color=C_TEAL,
                            stroke_width=2.6,
                            dash_length=0.10,
                        )
                        wall_mobs.add(wall)
                    cur_x += w + gap_c

                wall_note = Text(
                    "Regex walls isolate letters from punctuation before any merge",
                    font=FONT_SANS,
                    font_size=19,
                    color=C_TEAL,
                ).move_to([0.0, 0.48, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.14) for c in chunk_mobs], lag_ratio=0.08),
                    LaggedStart(*[Create(w) for w in wall_mobs], lag_ratio=0.08),
                    FadeIn(wall_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.88, lo=1.40, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 2b: Clean per-chunk merges
            with self.microbeat("g2b_c2b_chunk_merge"):
                clean_title = Text("Clean regex BPE vocabulary", font=FONT_SANS, font_size=18, color=C_GREEN)
                clean_title.move_to([-2.75, -0.30, 0.0])

                clean_rows = VGroup(
                    _vocab_row("256", "' dog'", "clean word", C_TEAL, width=5.10, height=0.48),
                    _vocab_row("46", "'.'", "raw byte", C_GOLD, width=5.10, height=0.48),
                    _vocab_row("44", "','", "raw byte", C_GOLD, width=5.10, height=0.48),
                    _vocab_row("33", "'!'", "raw byte", C_GOLD, width=5.10, height=0.48),
                )
                clean_rows.arrange(DOWN, buff=0.14)
                clean_rows.move_to([-2.75, -1.85, 0.0])

                dog_flashes = [
                    ShowPassingFlash(SurroundingRectangle(chunk_mobs[idx], color=C_TEAL, buff=0.05, stroke_width=2.8), time_width=0.55)
                    for idx in (0, 2, 4, 6)
                ]

                self.play(
                    FadeIn(clean_title, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(r, shift=DOWN * 0.12) for r in clean_rows], lag_ratio=0.14),
                    *dog_flashes,
                    run_time=self.cue_time(0.90, lo=1.50, hi=3.30, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 2c: Side-by-side pollution bar comparison (7 vs 0)
            with self.microbeat("g2b_c2c_zero_pollution"):
                cmp_title = Text("Cross-boundary polluted merges", font=FONT_SANS, font_size=18, color=C_WHITE)
                cmp_title.move_to([3.30, -0.30, 0.0])

                bar_panel = Rectangle(
                    width=5.30,
                    height=2.34,
                    fill_color=C_CELL_BG,
                    fill_opacity=1.0,
                    stroke_color=C_DIM,
                    stroke_width=1.4,
                ).move_to([3.30, -1.85, 0.0])

                naive_lbl = Text("Naive BPE", font=FONT_SANS, font_size=17, color=C_SILVER).move_to([1.55, -1.30, 0.0])
                naive_bar = Rectangle(
                    width=2.60,
                    height=0.42,
                    fill_color=lerp_hex("#000000", C_RED, 0.78),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.6,
                )
                naive_bar.align_to([2.40, -1.30, 0.0], LEFT).set_y(-1.30)
                naive_val = MathTex("7", font_size=26, color=C_RED).next_to(naive_bar, RIGHT, buff=0.18)

                regex_lbl = Text("Regex BPE", font=FONT_SANS, font_size=17, color=C_SILVER).move_to([1.55, -2.25, 0.0])
                regex_bar = Rectangle(
                    width=0.10,
                    height=0.42,
                    fill_color=C_GREEN,
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.6,
                )
                regex_bar.align_to([2.40, -2.25, 0.0], LEFT).set_y(-2.25)
                regex_val = MathTex(r"0\;\text{(clean)}", font_size=24, color=C_GREEN).next_to(regex_bar, RIGHT, buff=0.18)

                cmp_group = VGroup(cmp_title, bar_panel, naive_lbl, naive_bar, naive_val, regex_lbl, regex_bar, regex_val)

                self.play(
                    FadeIn(cmp_title),
                    FadeIn(bar_panel),
                    FadeIn(naive_lbl),
                    GrowFromEdge(naive_bar, LEFT),
                    FadeIn(naive_val),
                    FadeIn(regex_lbl),
                    GrowFromEdge(regex_bar, LEFT),
                    FadeIn(regex_val),
                    run_time=self.cue_time(0.90, lo=1.50, hi=3.30, leave=0.25),
                    rate_func=smooth,
                )

            ch2_group = VGroup(chunk_mobs, wall_mobs, wall_note, clean_title, clean_rows, cmp_group)

        # -------------------------------------------------------------------
        # CHAPTER 3: Real Corpus Compression
        # -------------------------------------------------------------------
        with self.chapter(
            "Real Corpus Compression",
            "Compare UTF-8 bytes per token across English prose, indented Python, and Korean + emoji.",
            slug="ch3_compression",
        ):
            # Cue 3a: Introduce 3 domains and axis
            with self.microbeat("g2b_c3a_three_domains"):
                hdr3 = MathTex(r"\text{Compression Ratio} = \frac{\text{UTF-8 bytes}}{\text{tokens}}", font_size=34, color=C_BLUE)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.22, lo=0.30, hi=0.50))
                self.set_shape_badge(r"\text{higher = more text / token}", color=C_GREY, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(
                    FadeOut(ch2_group),
                    run_time=self.cue_time(0.20, lo=0.26, hi=0.42),
                    rate_func=smooth,
                )

                # Axis baseline from x = -1.75 to x = 4.45 (width = 6.20, representing 0.0x to 5.0x)
                axis_x0 = -1.75
                axis_w = 6.20
                axis_y = -2.35
                axis_line = Line([axis_x0, axis_y, 0.0], [axis_x0 + axis_w, axis_y, 0.0], color=C_GREY, stroke_width=1.6)
                ticks = VGroup()
                for xv in (0, 1, 2, 3, 4, 5):
                    tx = axis_x0 + (xv / 5.0) * axis_w
                    tick = Line([tx, axis_y - 0.08, 0.0], [tx, axis_y + 0.08, 0.0], color=C_GREY, stroke_width=1.4)
                    tlbl = MathTex(rf"{xv}\times", font_size=20, color=C_GREY).move_to([tx, axis_y - 0.30, 0.0])
                    ticks.add(tick, tlbl)
                base_line = DashedLine(
                    [axis_x0 + (1.0 / 5.0) * axis_w, 2.25, 0.0],
                    [axis_x0 + (1.0 / 5.0) * axis_w, axis_y, 0.0],
                    color=C_DIM,
                    stroke_width=1.6,
                    dash_length=0.10,
                )
                base_tag = Text("UTF-8 baseline (1.0x)", font=FONT_SANS, font_size=14, color=C_GREY)
                base_tag.move_to([axis_x0 + (1.0 / 5.0) * axis_w + 0.90, 2.38, 0.0])

                axis_grp = VGroup(axis_line, ticks, base_line, base_tag)

                self.play(
                    Create(axis_line),
                    LaggedStart(*[FadeIn(t) for t in ticks], lag_ratio=0.06),
                    Create(base_line),
                    FadeIn(base_tag),
                    run_time=self.cue_time(0.86, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 3b: English prose (4.34x)
            with self.microbeat("g2b_c3b_english"):
                row_en = _hbar_row(
                    "English prose",
                    r"4.34\times",
                    frac=4.34 / 5.0,
                    color=C_BLUE,
                    max_w=axis_w,
                    bar_h=0.48,
                    label_x=-5.95,
                    bar_left_x=axis_x0,
                    y=1.55,
                    sub_text="4,005 B -> 923 toks (cl100k)",
                )
                self.play(
                    FadeIn(row_en[0]),
                    FadeIn(row_en[1]),
                    FadeIn(row_en.track),
                    GrowFromEdge(row_en.bar, LEFT),
                    FadeIn(row_en.val, shift=RIGHT * 0.10),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 3c: Indented Python code (gpt2 1.74x vs cl100k 3.57x + space collapse strip)
            with self.microbeat("g2b_c3c_python"):
                row_py2 = _hbar_row(
                    "Python (gpt2)",
                    r"1.74\times",
                    frac=1.74 / 5.0,
                    color=C_GOLD,
                    max_w=axis_w,
                    bar_h=0.40,
                    label_x=-5.95,
                    bar_left_x=axis_x0,
                    y=0.52,
                    sub_text="728 B -> 419 toks",
                )
                row_py4 = _hbar_row(
                    "Python (cl100k)",
                    r"3.57\times",
                    frac=3.57 / 5.0,
                    color=C_TEAL,
                    max_w=axis_w,
                    bar_h=0.40,
                    label_x=-5.95,
                    bar_left_x=axis_x0,
                    y=-0.22,
                    sub_text="728 B -> 204 toks (-51%)",
                )

                # Mini visual strip on bottom-right showing 4 spaces collapsing into 1 token
                sp_strip = VGroup()
                sp_note = Text("4-space indent:", font=FONT_SANS, font_size=14, color=C_SILVER)
                sp_g2_tiles = VGroup(*[_tile("␣", color=C_GOLD, width=0.34, height=0.34, font_size=14) for _ in range(4)])
                sp_g2_tiles.arrange(RIGHT, buff=0.04)
                sp_arr = MathTex(r"\rightarrow", font_size=22, color=C_WHITE)
                sp_g4_tile = _tile("␣␣␣␣", color=C_TEAL, width=1.18, height=0.34, font_size=14)
                sp_strip.add(sp_note, sp_g2_tiles, sp_arr, sp_g4_tile)
                sp_strip.arrange(RIGHT, buff=0.14)
                sp_strip.move_to([2.05, -3.08, 0.0])

                self.play(
                    FadeIn(row_py2[0]), FadeIn(row_py2[1]), FadeIn(row_py2.track),
                    GrowFromEdge(row_py2.bar, LEFT), FadeIn(row_py2.val),
                    run_time=self.cue_time(0.45, lo=0.90, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    FadeIn(row_py4[0]), FadeIn(row_py4[1]), FadeIn(row_py4.track),
                    GrowFromEdge(row_py4.bar, LEFT), FadeIn(row_py4.val),
                    FadeIn(sp_strip, shift=UP * 0.08),
                    run_time=self.cue_time(0.90, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 3d: Korean + emoji (2.26x)
            with self.microbeat("g2b_c3d_korean"):
                row_ko = _hbar_row(
                    "Korean + emoji",
                    r"2.26\times",
                    frac=2.26 / 5.0,
                    color=C_PURPLE,
                    max_w=axis_w,
                    bar_h=0.48,
                    label_x=-5.95,
                    bar_left_x=axis_x0,
                    y=-1.30,
                    sub_text="576 chars = 1,364 B -> 604 toks",
                )
                ko_note = Text(
                    "3-byte syllables & 4-byte emojis expand UTF-8",
                    font=FONT_SANS,
                    font_size=14,
                    color=C_PURPLE,
                ).move_to([-3.30, -3.15, 0.0])

                self.play(
                    FadeIn(row_ko[0]),
                    FadeIn(row_ko[1]),
                    FadeIn(row_ko.track),
                    GrowFromEdge(row_ko.bar, LEFT),
                    FadeIn(row_ko.val, shift=RIGHT * 0.10),
                    FadeIn(ko_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            ch3_group = VGroup(axis_grp, row_en, row_py2, row_py4, sp_strip, row_ko, ko_note)

        # -------------------------------------------------------------------
        # CHAPTER 4: Effective Context Window
        # -------------------------------------------------------------------
        with self.chapter(
            "Effective Context Window",
            "Higher bytes per token multiplies how much real text fits inside T = 1024 tokens.",
            slug="ch4_context_window",
        ):
            # Cue 4a: Fixed T=1024 token window
            with self.microbeat("g2b_c4a_window"):
                hdr4 = MathTex(r"\text{Fixed Transformer Budget: } T = 1024\text{ tokens}", font_size=34, color=C_YELLOW)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.22, lo=0.30, hi=0.50))
                self.set_shape_badge(r"\text{bytes} = T \times \text{ratio}", color=C_YELLOW, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(
                    FadeOut(ch3_group),
                    run_time=self.cue_time(0.20, lo=0.26, hi=0.42),
                    rate_func=smooth,
                )

                win_frame = Rectangle(
                    width=11.60,
                    height=0.66,
                    fill_color=lerp_hex("#000000", C_YELLOW, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_YELLOW,
                    stroke_width=1.8,
                ).move_to([0.0, 2.20, 0.0])
                win_lbl = Text(
                    "Same 1,024-token attention window  (identical FLOPs and KV cache)",
                    font=FONT_SANS,
                    font_size=19,
                    color=C_WHITE,
                ).move_to(win_frame.get_center())
                win_banner = VGroup(win_frame, win_lbl)

                self.play(
                    FadeIn(win_banner, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.86, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 4b: Effective byte capacity bars inside T=1024
            with self.microbeat("g2b_c4b_capacity"):
                cap_x0 = -2.20
                cap_w = 6.20
                # Max capacity = 4444 bytes (4.34 * 1024) -> scale to 4600; align values cleanly outside track
                cap_rows = VGroup(
                    _hbar_row("Raw UTF-8 bytes", r"1{,}024\text{ B}", 1024 / 4600, C_GREY, max_w=cap_w, bar_h=0.44, label_x=-5.95, bar_left_x=cap_x0, y=1.10, val_outside_track=True),
                    _hbar_row("Python (gpt2)", r"1{,}782\text{ B}", 1782 / 4600, C_GOLD, max_w=cap_w, bar_h=0.44, label_x=-5.95, bar_left_x=cap_x0, y=0.35, val_outside_track=True),
                    _hbar_row("Korean + emoji", r"2{,}314\text{ B}", 2314 / 4600, C_PURPLE, max_w=cap_w, bar_h=0.44, label_x=-5.95, bar_left_x=cap_x0, y=-0.40, val_outside_track=True),
                    _hbar_row("Python (cl100k)", r"3{,}656\text{ B}", 3656 / 4600, C_TEAL, max_w=cap_w, bar_h=0.44, label_x=-5.95, bar_left_x=cap_x0, y=-1.15, val_outside_track=True),
                    _hbar_row("English (cl100k)", r"4{,}444\text{ B}", 4444 / 4600, C_BLUE, max_w=cap_w, bar_h=0.44, label_x=-5.95, bar_left_x=cap_x0, y=-1.90, val_outside_track=True),
                )

                self.play(
                    LaggedStart(*[FadeIn(r[0]) for r in cap_rows], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(r.track) for r in cap_rows], lag_ratio=0.10),
                    LaggedStart(*[GrowFromEdge(r.bar, LEFT) for r in cap_rows], lag_ratio=0.14),
                    LaggedStart(*[FadeIn(r.val, shift=RIGHT * 0.08) for r in cap_rows], lag_ratio=0.14),
                    run_time=self.cue_time(0.90, lo=1.80, hi=3.50, leave=0.25),
                    rate_func=smooth,
                )

            # Cue 4c: Final takeaway banner
            with self.microbeat("g2b_c4c_takeaway"):
                take_bg = Rectangle(
                    width=11.60,
                    height=0.72,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.8,
                ).move_to([0.0, -2.92, 0.0])
                take_txt = Text(
                    "Regex walls = 0 polluted merges   |   cl100k_base = 4.3x English & 2.05x Python context",
                    font=FONT_SANS,
                    font_size=18,
                    color=C_WHITE,
                ).move_to(take_bg.get_center())
                takeaway = VGroup(take_bg, take_txt)

                self.play(
                    FadeIn(takeaway, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(cap_rows[3].bar, color=C_YELLOW, buff=0.04, stroke_width=2.6), time_width=0.6),
                    ShowPassingFlash(SurroundingRectangle(cap_rows[4].bar, color=C_YELLOW, buff=0.04, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.40, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
