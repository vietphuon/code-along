"""Video 7 (Let's build GPT) Part A: Data & Batching — 3b1b Manim CE 0.22.1 scenes.

Four scenes matching the full Grant Sanderson 3b1b craft bar:
  - Step7A1 (7:a1): The vocabulary: every character in the text
  - Step7A2 (7:a2): encode and decode
  - Step7A3 (7:a3): The whole text as a tensor, split 90/10
  - Step7A4 (7:a4): get_batch: random chunks, targets shifted by one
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
    Axes,
    Brace,
    Create,
    CurvedArrow,
    DashedLine,
    DoubleArrow,
    FadeIn,
    FadeOut,
    GrowArrow,
    GrowFromEdge,
    Indicate,
    LaggedStart,
    Line,
    MathTex,
    Rectangle,
    ShowPassingFlash,
    SurroundingRectangle,
    VGroup,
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
    C_GREEN,
    C_GREY,
    C_PURPLE,
    C_RED,
    C_RED_D,
    C_SILVER,
    C_TEAL,
    C_WHITE,
    C_YELLOW,
    lerp_hex,
)

# Authentic 65-character Tiny Shakespeare sorted vocabulary
TS_CHARS = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
TS_STOI = {ch: i for i, ch in enumerate(TS_CHARS)}


def _tex_char(ch: str) -> str:
    """Render a single character cleanly inside MathTex."""
    if ch == "\n":
        return r"\text{\textbackslash n}"
    if ch == " ":
        return r"\text{\textvisiblespace}"
    if ch == "$":
        return r"\text{\$}"
    if ch == "&":
        return r"\text{\&}"
    if ch == "'":
        return r"\text{'}"
    return rf"\text{{{ch}}}"


def _sharp_bar(width: float, height: float, color: str, stroke_width: float = 1.6) -> Rectangle:
    return Rectangle(
        width=width,
        height=max(0.06, height),
        fill_color=lerp_hex("#080C12", color, 0.72),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=stroke_width,
    )


def _tile(
    tex: str,
    width: float = 0.72,
    height: float = 0.56,
    color: str = C_BLUE,
    fill_mix: float = 0.20,
    text_color: str = C_WHITE,
    font_size: int = 24,
    stroke_width: float = 1.5,
) -> VGroup:
    box = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#060A10", color, fill_mix) if fill_mix < 0.95 else color,
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=stroke_width,
    )
    lbl = MathTex(tex, font_size=font_size, color=text_color)
    if lbl.width > width - 0.08:
        lbl.scale_to_fit_width(width - 0.08)
    lbl.move_to(box.get_center())
    g = VGroup(box, lbl)
    g.box = box
    g.lbl = lbl
    return g


# ===========================================================================
# 7:a1 — The vocabulary: every character in the text
# ===========================================================================
class Step7A1(BeatMovingCameraScene):
    step_id = "7:a1"
    step_title = "The vocabulary: every character in the text"

    NARRATION = [
        # Chapter 1: Raw Text to Characters
        {
            "id": "b1a_raw_text",
            "narration": "We start with Tiny Shakespeare, a single text string containing over one point one million characters.",
            "pause": 0.25,
        },
        {
            "id": "b1b_char_stream",
            "narration": "For a character-level language model, every single letter, space, newline, and punctuation mark is its own token.",
            "pause": 0.28,
        },
        {
            "id": "b1c_duplicates",
            "narration": "Scanning even two words like First Citizen reveals characters repeating again and again.",
            "pause": 0.30,
        },
        # Chapter 2: Deduplicating with set
        {
            "id": "b2a_set_dedup",
            "narration": "Passing the entire text into a Python set collapses all duplicates so every unique symbol appears just once.",
            "pause": 0.28,
        },
        {
            "id": "b2b_unordered_bag",
            "narration": "However, a set is an unordered bag of symbols, so its iteration order can shift from one run to another.",
            "pause": 0.28,
        },
        {
            "id": "b2c_sixty_five",
            "narration": "Across all one point one million characters of Tiny Shakespeare, only sixty-five unique symbols ever appear.",
            "pause": 0.32,
        },
        # Chapter 3: Sorting for Determinism
        {
            "id": "b3a_sort_ascii",
            "narration": "Converting that set into a list and calling sorted locks all sixty-five characters into canonical Unicode order.",
            "pause": 0.28,
        },
        {
            "id": "b3b_vocab_grid",
            "narration": "Punctuation and whitespace come first, followed by all twenty-six uppercase letters, and then all twenty-six lowercase letters.",
            "pause": 0.30,
        },
        {
            "id": "b3c_first_last",
            "narration": "Index zero is always the newline character, index one is the space, and index sixty-four is lowercase z.",
            "pause": 0.32,
        },
        # Chapter 4: Why Determinism Matters
        {
            "id": "b4a_fixed_ids",
            "narration": "Sorting guarantees that every run assigns the exact same integer index to every character.",
            "pause": 0.28,
        },
        {
            "id": "b4b_model_contract",
            "narration": "Because our embedding table indexes rows by token ID, a shuffled vocabulary would scramble every learned weight.",
            "pause": 0.30,
        },
        {
            "id": "b4c_ready",
            "narration": "With chars sorted and vocab size equal to sixty-five, we are ready to build our encoder and decoder.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Raw Text to Characters
        # -------------------------------------------------------------------
        with self.chapter(
            "Raw Text to Characters",
            "Tiny Shakespeare is a stream of 1,115,394 characters with heavy repetition.",
            slug="ch1_raw_text",
        ):
            with self.microbeat("b1a_raw_text"):
                hdr1 = MathTex(
                    r"\text{Tiny Shakespeare:}\quad 1{,}115{,}394 \text{ characters}",
                    font_size=32,
                    color=C_BLUE,
                )
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.24, lo=0.25, hi=0.50))
                self.set_shape_badge(
                    r"\text{len}(\text{text}) = 1{,}115{,}394",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.18, hi=0.32),
                )

                scroll_box = Rectangle(
                    width=10.6,
                    height=3.4,
                    fill_color="#070B10",
                    fill_opacity=1.0,
                    stroke_color=C_BLUE_D,
                    stroke_width=1.6,
                ).move_to([0.0, -0.10, 0.0])
                lines = VGroup(
                    MathTex(r"\text{First Citizen:}", font_size=30, color=C_GOLD),
                    MathTex(r"\text{Before we proceed any further, hear me speak.}", font_size=28, color=C_WHITE),
                    MathTex(r"\text{All:}", font_size=30, color=C_TEAL),
                    MathTex(r"\text{Speak, speak.}", font_size=28, color=C_SILVER),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to(scroll_box.get_center())

                self.play(
                    FadeIn(scroll_box),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.12) for ln in lines], lag_ratio=0.18),
                    run_time=self.cue_time(0.84, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_char_stream"):
                self.play(
                    FadeOut(scroll_box),
                    FadeOut(lines),
                    run_time=self.cue_time(0.24, lo=0.22, hi=0.45, leave=0.35),
                    rate_func=smooth,
                )

                sample = list("First Citizen:")
                xs14 = np.linspace(-5.46, 5.46, len(sample))
                char_tiles = VGroup()
                for i, ch in enumerate(sample):
                    col = C_TEAL if ch in (" ", ":") else C_BLUE
                    t = _tile(_tex_char(ch), width=0.72, height=0.68, color=col, font_size=26)
                    t.move_to([xs14[i], 0.35, 0.0])
                    char_tiles.add(t)

                sub_note = MathTex(
                    r"\text{Every letter, space, newline, and punctuation mark is a token}",
                    font_size=24,
                    color=C_SILVER,
                ).move_to([0.0, -1.05, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(t, shift=UP * 0.14) for t in char_tiles], lag_ratio=0.06),
                    FadeIn(sub_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.85, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_duplicates"):
                # Highlight duplicate 'i' (indices 1, 7, 9) and 't' (indices 4, 8)
                dup_i = [1, 7, 9]
                dup_t = [4, 8]
                anims = []
                for idx in dup_i:
                    anims.append(char_tiles[idx].box.animate.set_fill(C_YELLOW, opacity=1.0).set_stroke(C_YELLOW, width=2.0))
                    anims.append(char_tiles[idx].lbl.animate.set_color(BLACK))
                for idx in dup_t:
                    anims.append(char_tiles[idx].box.animate.set_fill(C_GOLD, opacity=1.0).set_stroke(C_GOLD, width=2.0))
                    anims.append(char_tiles[idx].lbl.animate.set_color(BLACK))

                dup_caption = MathTex(
                    r"\text{`i' appears } 3\times,\quad \text{`t' appears } 2\times \text{ in just 14 characters!}",
                    font_size=24,
                    color=C_YELLOW,
                ).move_to([0.0, -1.05, 0.0])

                self.play(
                    *anims,
                    FadeOut(sub_note),
                    FadeIn(dup_caption, shift=UP * 0.08),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Deduplicating with set
        # -------------------------------------------------------------------
        with self.chapter(
            "Deduplicating with set",
            "set(text) removes duplicates, yielding 65 unique symbols in arbitrary order.",
            slug="ch2_set_dedup",
        ):
            with self.microbeat("b2a_set_dedup"):
                hdr2 = MathTex(
                    r"\text{set}(\text{text})\; \longrightarrow \; \text{unique symbols only}",
                    font_size=31,
                    color=C_TEAL,
                )
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.24, lo=0.24, hi=0.48))

                # Fade duplicate copies (indices 7, 9, 8) and slide remaining 11 unique tiles into a tidy row
                dup_drop = VGroup(char_tiles[7], char_tiles[8], char_tiles[9])
                kept_indices = [i for i in range(len(sample)) if i not in (7, 8, 9)]
                xs11 = np.linspace(-4.6, 4.6, len(kept_indices))

                move_anims = []
                for pos_i, orig_i in enumerate(kept_indices):
                    t = char_tiles[orig_i]
                    move_anims.append(t.animate.move_to([xs11[pos_i], 0.35, 0.0]))
                    move_anims.append(t.box.animate.set_fill(lerp_hex("#060A10", C_TEAL, 0.22), opacity=1.0).set_stroke(C_TEAL, width=1.6))
                    move_anims.append(t.lbl.animate.set_color(C_WHITE))

                dedup_note = MathTex(
                    r"14 \text{ characters} \;\longrightarrow\; 11 \text{ unique characters}",
                    font_size=24,
                    color=C_TEAL,
                ).move_to([0.0, -1.05, 0.0])

                self.play(
                    FadeOut(dup_drop, shift=DOWN * 0.40),
                    FadeOut(dup_caption),
                    *move_anims,
                    FadeIn(dedup_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.86, lo=0.85, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                kept_tiles = VGroup(*[char_tiles[i] for i in kept_indices])

            with self.microbeat("b2b_unordered_bag"):
                # Scatter kept tiles into an unordered bag/box to show non-deterministic set order
                bag_box = Rectangle(
                    width=8.6,
                    height=3.0,
                    fill_opacity=0.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.8,
                ).move_to([0.0, 0.25, 0.0])
                bag_pts = [
                    [-3.2, 1.0, 0], [-1.3, -0.55, 0], [0.5, 0.95, 0], [2.4, -0.45, 0],
                    [-2.4, -0.35, 0], [-0.4, 0.15, 0], [1.6, 0.85, 0], [3.3, 0.55, 0],
                    [-1.5, 0.95, 0], [0.8, -0.60, 0], [2.9, -0.65, 0],
                ]
                bag_note = MathTex(
                    r"\text{Python }\text{set}\text{: unordered! Iteration order varies across runs.}",
                    font_size=23,
                    color=C_GOLD,
                ).move_to([0.0, -1.78, 0.0])

                self.play(
                    FadeIn(bag_box),
                    FadeOut(dedup_note),
                    *[kept_tiles[i].animate.move_to(bag_pts[i]) for i in range(len(kept_tiles))],
                    FadeIn(bag_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_sixty_five"):
                self.play(
                    FadeOut(VGroup(bag_box, kept_tiles, bag_note)),
                    run_time=self.cue_time(0.22, lo=0.22, hi=0.40, leave=0.35),
                    rate_func=smooth,
                )
                self.set_shape_badge(
                    r"\text{vocab\_size} = 65",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.15, lo=0.16, hi=0.30),
                )

                # Sharp bar comparison: 1,115,394 total chars vs 65 unique symbols (log-height visual with exact counts)
                base_y = -1.65
                base = Line([-4.6, base_y, 0.0], [4.6, base_y, 0.0], color=C_DIM, stroke_width=1.6)
                b_total = _sharp_bar(2.1, 3.10, C_BLUE).move_to([-2.1, base_y + 1.55, 0.0])
                b_uniq = _sharp_bar(2.1, 0.72, C_YELLOW).move_to([2.1, base_y + 0.36, 0.0])

                n_total = MathTex(r"1{,}115{,}394", font_size=28, color=C_BLUE).next_to(b_total, UP, buff=0.16)
                n_uniq = MathTex(r"65", font_size=30, color=C_YELLOW).next_to(b_uniq, UP, buff=0.16)
                l_total = MathTex(r"\text{len(text)}", font_size=22, color=C_SILVER).next_to(b_total, DOWN, buff=0.18)
                l_uniq = MathTex(r"\text{vocab\_size} = \text{len(set(text))}", font_size=22, color=C_YELLOW).next_to(b_uniq, DOWN, buff=0.18)
                arrow_comp = Arrow([-0.65, 0.05, 0.0], [0.75, -0.65, 0.0], color=C_TEAL, stroke_width=2.6)
                ratio_lbl = MathTex(r"\approx 17{,}160\times \text{ fewer}", font_size=20, color=C_TEAL).move_to([0.45, 0.55, 0.0])

                self.play(
                    FadeIn(base),
                    GrowFromEdge(b_total, DOWN),
                    GrowFromEdge(b_uniq, DOWN),
                    FadeIn(VGroup(n_total, n_uniq, l_total, l_uniq)),
                    GrowArrow(arrow_comp),
                    FadeIn(ratio_lbl),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch2_bars = VGroup(base, b_total, b_uniq, n_total, n_uniq, l_total, l_uniq, arrow_comp, ratio_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 3: Sorting for Determinism
        # -------------------------------------------------------------------
        with self.chapter(
            "Sorting for Determinism",
            "sorted(list(set(text))) places all 65 Tiny Shakespeare characters in canonical order.",
            slug="ch3_sorted_grid",
        ):
            with self.microbeat("b3a_sort_ascii"):
                hdr3 = MathTex(
                    r"\text{chars} = \text{sorted}(\text{list}(\text{set}(\text{text})))",
                    font_size=31,
                    color=C_YELLOW,
                )
                self.play(
                    FadeOut(ch2_bars),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.22, lo=0.22, hi=0.45))

                # Build 5 rows x 13 cols = 65 tiles
                grid_tiles = VGroup()
                cw, ch_h, gx, gy = 0.84, 0.72, 0.08, 0.14
                for idx, ch in enumerate(TS_CHARS):
                    r = idx // 13
                    c = idx % 13
                    if idx < 13:
                        col = C_TEAL
                    elif idx < 39:
                        col = C_BLUE
                    else:
                        col = C_PURPLE
                    box = Rectangle(
                        width=cw,
                        height=ch_h,
                        fill_color=lerp_hex("#060A10", col, 0.18),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.2,
                    )
                    x = (c - 6.0) * (cw + gx)
                    y = (2.0 - r) * (ch_h + gy) + 0.10
                    box.move_to([x, y, 0.0])
                    char_m = MathTex(_tex_char(ch), font_size=22, color=C_WHITE)
                    if char_m.width > cw - 0.12:
                        char_m.scale_to_fit_width(cw - 0.12)
                    char_m.move_to([x, y + 0.09, 0.0])
                    id_m = MathTex(str(idx), font_size=14, color=C_SILVER).move_to([x, y - 0.21, 0.0])
                    tile = VGroup(box, char_m, id_m)
                    tile.box = box
                    tile.char_m = char_m
                    tile.id_m = id_m
                    grid_tiles.add(tile)

                self.play(
                    LaggedStart(*[FadeIn(t, shift=UP * 0.08) for t in grid_tiles], lag_ratio=0.015),
                    run_time=self.cue_time(0.86, lo=0.90, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_vocab_grid"):
                # Color-coded legend along the bottom for the 3 regions
                leg1 = MathTex(r"0\text{--}12:\;\text{Whitespace \& Punctuation}", font_size=21, color=C_TEAL)
                leg2 = MathTex(r"13\text{--}38:\;\text{A--Z}", font_size=21, color=C_BLUE)
                leg3 = MathTex(r"39\text{--}64:\;\text{a--z}", font_size=21, color=C_PURPLE)
                legend = VGroup(leg1, leg2, leg3).arrange(RIGHT, buff=0.70).move_to([0.0, -2.55, 0.0])

                row0 = VGroup(*[grid_tiles[i] for i in range(13)])
                row12 = VGroup(*[grid_tiles[i] for i in range(13, 39)])
                row34 = VGroup(*[grid_tiles[i] for i in range(39, 65)])
                self.play(
                    FadeIn(legend, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(row0, color=C_TEAL, buff=0.05, stroke_width=2.2), time_width=0.5),
                    ShowPassingFlash(SurroundingRectangle(row12, color=C_BLUE, buff=0.05, stroke_width=2.2), time_width=0.5),
                    ShowPassingFlash(SurroundingRectangle(row34, color=C_PURPLE, buff=0.05, stroke_width=2.2), time_width=0.5),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3c_first_last"):
                # Highlight index 0 (\n), index 1 (space), index 64 (z) with crisp BLACK text on C_YELLOW
                hi_anims = []
                for idx in (0, 1, 64):
                    t = grid_tiles[idx]
                    hi_anims.append(t.box.animate.set_fill(C_YELLOW, opacity=1.0).set_stroke(C_YELLOW, width=2.2))
                    hi_anims.append(t.char_m.animate.set_color(BLACK))
                    hi_anims.append(t.id_m.animate.set_color(BLACK))

                pin_note = MathTex(
                    r"\text{chars}[0] = \text{\textbackslash n},\quad \text{chars}[1] = \text{\textvisiblespace},\quad \text{chars}[64] = \text{`z'}",
                    font_size=23,
                    color=C_YELLOW,
                ).move_to([0.0, -2.55, 0.0])

                self.play(
                    *hi_anims,
                    FadeOut(legend),
                    FadeIn(pin_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch3_all = VGroup(grid_tiles, pin_note)

        # -------------------------------------------------------------------
        # CHAPTER 4: Why Determinism Matters
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Determinism Matters",
            "Deterministic token IDs keep model weights aligned across training and inference.",
            slug="ch4_determinism",
        ):
            with self.microbeat("b4a_fixed_ids"):
                hdr4 = MathTex(
                    r"\text{Deterministic IDs across every run}",
                    font_size=31,
                    color=C_GREEN,
                )
                self.play(
                    FadeOut(ch3_all),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.22, lo=0.22, hi=0.45))

                def _run_col(cx: float, title_tex: str, pairs: list[tuple[int, str]], col: str) -> VGroup:
                    t = MathTex(title_tex, font_size=24, color=col).move_to([cx, 2.05, 0.0])
                    rows = VGroup()
                    for k, (idx, ch) in enumerate(pairs):
                        r_box = Rectangle(
                            width=2.85,
                            height=0.54,
                            fill_color=lerp_hex("#060A10", col, 0.16),
                            fill_opacity=1.0,
                            stroke_color=col,
                            stroke_width=1.4,
                        ).move_to([cx, 1.15 - k * 0.72, 0.0])
                        r_txt = MathTex(rf"{idx}\;\mapsto\;{_tex_char(ch)}", font_size=23, color=C_WHITE).move_to(r_box)
                        rows.add(VGroup(r_box, r_txt))
                    return VGroup(t, rows)

                fixed_pairs = [(0, "\n"), (1, " "), (18, "F"), (64, "z")]
                run1 = _run_col(-3.3, r"\text{Training Run 1}", fixed_pairs, C_BLUE)
                run2 = _run_col(3.3, r"\text{Inference Run 2}", fixed_pairs, C_GREEN)
                eq_arrows = VGroup(
                    *[
                        DoubleArrow(
                            run1[1][k].get_right() + RIGHT * 0.15,
                            run2[1][k].get_left() + LEFT * 0.15,
                            buff=0.06,
                            color=C_GREEN,
                            stroke_width=2.0,
                            tip_length=0.14,
                        )
                        for k in range(4)
                    ]
                )
                match_lbl = MathTex(r"\text{Identical IDs}\;\checkmark", font_size=24, color=C_GREEN).move_to([0.0, 2.05, 0.0])

                self.play(
                    FadeIn(run1),
                    FadeIn(run2),
                    LaggedStart(*[Create(a) for a in eq_arrows], lag_ratio=0.12),
                    FadeIn(match_lbl),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_model_contract"):
                warn_txt = MathTex(
                    r"\text{Without }\text{sorted():}\; \text{row } 18 \text{ of } W_{\text{emb}} \text{ could point to the wrong character!}",
                    font_size=23,
                    color=C_RED,
                ).move_to([0.0, -2.05, 0.0])
                self.play(
                    FadeIn(warn_txt, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(run1[1][2], color=C_YELLOW, buff=0.05, stroke_width=2.4), time_width=0.55),
                    ShowPassingFlash(SurroundingRectangle(run2[1][2], color=C_YELLOW, buff=0.05, stroke_width=2.4), time_width=0.55),
                    run_time=self.cue_time(0.85, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_ready"):
                final_eq = MathTex(
                    r"\text{chars} = \text{sorted}(\text{list}(\text{set}(\text{text}))),\qquad \text{vocab\_size} = 65",
                    font_size=27,
                    color=C_YELLOW,
                ).move_to([0.0, -2.05, 0.0])
                frame = SurroundingRectangle(final_eq, color=C_YELLOW, buff=0.16, stroke_width=1.8)
                self.play(
                    FadeOut(warn_txt),
                    FadeIn(final_eq, shift=UP * 0.08),
                    Create(frame),
                    run_time=self.cue_time(0.82, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 7:a2 — encode and decode
# ===========================================================================
class Step7A2(BeatMovingCameraScene):
    step_id = "7:a2"
    step_title = "encode and decode"

    NARRATION = [
        # Chapter 1: Two Inverse Tables
        {
            "id": "b1a_need_numbers",
            "narration": "A neural network cannot multiply raw text characters, so we need a clean bridge between strings and integers.",
            "pause": 0.25,
        },
        {
            "id": "b1b_stoi_table",
            "narration": "Using enumerate over chars, we build s to i, a dictionary mapping every character to its integer index.",
            "pause": 0.28,
        },
        {
            "id": "b1c_itos_table",
            "narration": "Alongside it we build i to s, the exact inverse table mapping every integer back to its character.",
            "pause": 0.30,
        },
        # Chapter 2: Encoding a String
        {
            "id": "b2a_input_str",
            "narration": "Now watch the encode function on the nine-character string hii there.",
            "pause": 0.26,
        },
        {
            "id": "b2b_lookup_flow",
            "narration": "Encode walks the string one character at a time and looks up each symbol inside s to i.",
            "pause": 0.28,
        },
        {
            "id": "b2c_int_list",
            "narration": "The result is a list of nine integers, where repeated letters like h and i always produce the exact same ID.",
            "pause": 0.32,
        },
        # Chapter 3: Decoding Back to Text
        {
            "id": "b3a_int_input",
            "narration": "To read what our model generates, decode runs the exact opposite pipeline on a list of integers.",
            "pause": 0.28,
        },
        {
            "id": "b3b_itos_join",
            "narration": "It looks up each integer in i to s to recover the characters and joins them into a single string.",
            "pause": 0.28,
        },
        {
            "id": "b3c_round_trip",
            "narration": "Because s to i and i to s are exact inverses, decode of encode of s always equals s with zero loss.",
            "pause": 0.34,
        },
        # Chapter 4: Character vs Subword Tradeoff
        {
            "id": "b4a_tradeoff",
            "narration": "This character-level tokenizer is one end of a fundamental tradeoff in language modeling.",
            "pause": 0.26,
        },
        {
            "id": "b4b_short_vs_long",
            "narration": "Character tokenizers keep the vocabulary tiny at sixty-five symbols but create longer integer sequences, while subword tokenizers like GPT-2 use fifty thousand tokens for much shorter sequences.",
            "pause": 0.32,
        },
        {
            "id": "b4c_ready",
            "narration": "For building GPT from scratch, a sixty-five token character codec is simple, lossless, and fast to inspect.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Two Inverse Tables
        # -------------------------------------------------------------------
        with self.chapter(
            "Two Inverse Tables",
            "stoi and itos form a bijection between characters and integer IDs.",
            slug="ch1_inverse_tables",
        ):
            with self.microbeat("b1a_need_numbers"):
                hdr1 = MathTex(
                    r"\text{String} \;\longleftrightarrow\; \text{List of Integers}\quad (\text{encode / decode})",
                    font_size=30,
                    color=C_BLUE,
                )
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.24, lo=0.25, hi=0.50))
                self.set_shape_badge(
                    r"\text{vocab\_size} = 65",
                    color=C_SILVER,
                    run_time=self.cue_time(0.15, lo=0.18, hi=0.30),
                )

                str_box = _tile(r"\text{``hii there''}", width=3.4, height=0.88, color=C_BLUE, font_size=28).move_to([-3.6, 0.20, 0.0])
                int_box = _tile(r"[46, 47, 47, 1, 58, \dots]", width=4.2, height=0.88, color=C_GOLD, font_size=25).move_to([3.4, 0.20, 0.0])
                arr_enc = Arrow([-1.75, 0.45, 0.0], [1.15, 0.45, 0.0], color=C_BLUE, stroke_width=2.6)
                arr_dec = Arrow([1.15, -0.05, 0.0], [-1.75, -0.05, 0.0], color=C_TEAL, stroke_width=2.6)
                l_enc = MathTex(r"\text{encode}", font_size=22, color=C_BLUE).next_to(arr_enc, UP, buff=0.10)
                l_dec = MathTex(r"\text{decode}", font_size=22, color=C_TEAL).next_to(arr_dec, DOWN, buff=0.10)

                self.play(
                    FadeIn(str_box),
                    FadeIn(int_box),
                    GrowArrow(arr_enc),
                    FadeIn(l_enc),
                    GrowArrow(arr_dec),
                    FadeIn(l_dec),
                    run_time=self.cue_time(0.85, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                intro_bridge = VGroup(str_box, int_box, arr_enc, arr_dec, l_enc, l_dec)

            with self.microbeat("b1b_stoi_table"):
                self.play(
                    FadeOut(intro_bridge),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                sample_pairs = [(" ", 1), ("e", 43), ("h", 46), ("i", 47), ("r", 56), ("t", 58)]

                def _make_dict_panel(cx: float, title_tex: str, entries: list[str], col: str) -> VGroup:
                    t = MathTex(title_tex, font_size=26, color=col).move_to([cx, 2.25, 0.0])
                    rows = VGroup()
                    for k, e_tex in enumerate(entries):
                        r_box = Rectangle(
                            width=3.25,
                            height=0.52,
                            fill_color=lerp_hex("#060A10", col, 0.16),
                            fill_opacity=1.0,
                            stroke_color=col,
                            stroke_width=1.4,
                        ).move_to([cx, 1.45 - k * 0.62, 0.0])
                        r_lbl = MathTex(e_tex, font_size=22, color=C_WHITE).move_to(r_box)
                        rows.add(VGroup(r_box, r_lbl))
                    frame = SurroundingRectangle(rows, color=col, buff=0.12, stroke_width=1.4)
                    return VGroup(t, frame, rows)

                stoi_entries = [rf"{_tex_char(ch)} \;\mapsto\; {idx}" for ch, idx in sample_pairs]
                stoi_panel = _make_dict_panel(-3.25, r"\text{stoi}\;(\text{char} \to \text{int})", stoi_entries, C_BLUE)

                self.play(
                    FadeIn(stoi_panel[0]),
                    Create(stoi_panel[1]),
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.12) for r in stoi_panel[2]], lag_ratio=0.10),
                    run_time=self.cue_time(0.85, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_itos_table"):
                itos_entries = [rf"{idx} \;\mapsto\; {_tex_char(ch)}" for ch, idx in sample_pairs]
                itos_panel = _make_dict_panel(3.25, r"\text{itos}\;(\text{int} \to \text{char})", itos_entries, C_TEAL)
                inv_arrows = VGroup(
                    *[
                        DoubleArrow(
                            stoi_panel[2][k].get_right() + RIGHT * 0.18,
                            itos_panel[2][k].get_left() + LEFT * 0.18,
                            buff=0.06,
                            color=C_SILVER,
                            stroke_width=1.6,
                            tip_length=0.12,
                        )
                        for k in range(len(sample_pairs))
                    ]
                )
                bi_lbl = MathTex(r"\text{Exact Inverses}", font_size=22, color=C_YELLOW).move_to([0.0, 2.25, 0.0])

                self.play(
                    FadeIn(itos_panel[0]),
                    Create(itos_panel[1]),
                    LaggedStart(*[FadeIn(r, shift=LEFT * 0.12) for r in itos_panel[2]], lag_ratio=0.08),
                    LaggedStart(*[Create(a) for a in inv_arrows], lag_ratio=0.08),
                    FadeIn(bi_lbl),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch1_tables = VGroup(stoi_panel, itos_panel, inv_arrows, bi_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: Encoding a String
        # -------------------------------------------------------------------
        with self.chapter(
            "Encoding a String",
            "encode(s) maps every character through stoi to build an integer list.",
            slug="ch2_encode",
        ):
            word = list("hii there")
            ids = [TS_STOI[ch] for ch in word]
            xs9 = np.linspace(-4.8, 4.8, len(word))

            with self.microbeat("b2a_input_str"):
                hdr2 = MathTex(
                    r"\text{encode}(s) = [\,\text{stoi}[c] \text{ for } c \text{ in } s\,]",
                    font_size=31,
                    color=C_BLUE,
                )
                self.play(
                    FadeOut(ch1_tables),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.22, lo=0.22, hi=0.45))

                char_row = VGroup()
                for i, ch in enumerate(word):
                    t = _tile(_tex_char(ch), width=0.92, height=0.72, color=C_BLUE, font_size=27)
                    t.move_to([xs9[i], 1.45, 0.0])
                    char_row.add(t)
                in_tag = MathTex(r"s", font_size=28, color=C_BLUE).next_to(char_row, LEFT, buff=0.35)

                self.play(
                    FadeIn(in_tag),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.14) for t in char_row], lag_ratio=0.07),
                    run_time=self.cue_time(0.85, lo=0.75, hi=1.95, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_lookup_flow"):
                down_arrows = VGroup()
                id_row = VGroup()
                for i, idx in enumerate(ids):
                    arr = Arrow(
                        char_row[i].get_bottom() + DOWN * 0.06,
                        [xs9[i], -0.45, 0.0],
                        buff=0.04,
                        color=C_SILVER,
                        stroke_width=2.0,
                        max_tip_length_to_length_ratio=0.18,
                    )
                    down_arrows.add(arr)
                    it = _tile(str(idx), width=0.92, height=0.72, color=C_GOLD, font_size=26)
                    it.move_to([xs9[i], -0.88, 0.0])
                    id_row.add(it)

                stoi_bar = Rectangle(
                    width=10.6,
                    height=0.44,
                    fill_color="#07111A",
                    fill_opacity=1.0,
                    stroke_color=C_BLUE_D,
                    stroke_width=1.4,
                ).move_to([0.0, 0.30, 0.0])
                stoi_lbl = MathTex(r"\text{stoi}[c]", font_size=22, color=C_BLUE).move_to(stoi_bar)

                self.play(
                    FadeIn(stoi_bar),
                    FadeIn(stoi_lbl),
                    LaggedStart(*[GrowArrow(a) for a in down_arrows], lag_ratio=0.06),
                    LaggedStart(*[FadeIn(it, shift=DOWN * 0.12) for it in id_row], lag_ratio=0.06),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_int_list"):
                # Highlight repeated 'h' (0, 5) in C_YELLOW and 'i' (1, 2) in C_TEAL
                hi_anims = []
                for idx in (0, 5):
                    hi_anims.append(id_row[idx].box.animate.set_fill(C_YELLOW, opacity=1.0).set_stroke(C_YELLOW, width=2.0))
                    hi_anims.append(id_row[idx].lbl.animate.set_color(BLACK))
                for idx in (1, 2):
                    hi_anims.append(id_row[idx].box.animate.set_fill(C_TEAL, opacity=1.0).set_stroke(C_TEAL, width=2.0))
                    hi_anims.append(id_row[idx].lbl.animate.set_color(BLACK))

                out_note = MathTex(
                    r"\text{encode}(\text{``hii there''}) = [46, 47, 47, 1, 58, 46, 43, 56, 43]",
                    font_size=24,
                    color=C_GOLD,
                ).move_to([0.0, -2.18, 0.0])

                self.play(
                    *hi_anims,
                    FadeIn(out_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch2_all = VGroup(in_tag, char_row, stoi_bar, stoi_lbl, down_arrows, id_row, out_note)

        # -------------------------------------------------------------------
        # CHAPTER 3: Decoding Back to Text
        # -------------------------------------------------------------------
        with self.chapter(
            "Decoding Back to Text",
            "decode(l) maps integers back through itos and joins them into the exact string.",
            slug="ch3_decode",
        ):
            with self.microbeat("b3a_int_input"):
                hdr3 = MathTex(
                    r"\text{decode}(l) = \text{``''}.\text{join}([\,\text{itos}[i] \text{ for } i \text{ in } l\,])",
                    font_size=30,
                    color=C_TEAL,
                )
                self.play(
                    FadeOut(ch2_all),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.22, lo=0.22, hi=0.45))

                dec_ids = VGroup()
                for i, idx in enumerate(ids):
                    it = _tile(str(idx), width=0.92, height=0.72, color=C_GOLD, font_size=26)
                    it.move_to([xs9[i], 1.45, 0.0])
                    dec_ids.add(it)
                l_tag = MathTex(r"l", font_size=28, color=C_GOLD).next_to(dec_ids, LEFT, buff=0.35)

                self.play(
                    FadeIn(l_tag),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.14) for t in dec_ids], lag_ratio=0.06),
                    run_time=self.cue_time(0.84, lo=0.75, hi=1.95, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_itos_join"):
                itos_bar = Rectangle(
                    width=10.6,
                    height=0.44,
                    fill_color="#061614",
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.4,
                ).move_to([0.0, 0.30, 0.0])
                itos_lbl = MathTex(r"\text{itos}[i]", font_size=22, color=C_TEAL).move_to(itos_bar)

                dec_arrows = VGroup()
                dec_chars = VGroup()
                for i, ch in enumerate(word):
                    arr = Arrow(
                        dec_ids[i].get_bottom() + DOWN * 0.06,
                        [xs9[i], -0.45, 0.0],
                        buff=0.04,
                        color=C_TEAL,
                        stroke_width=2.0,
                        max_tip_length_to_length_ratio=0.18,
                    )
                    dec_arrows.add(arr)
                    ct = _tile(_tex_char(ch), width=0.92, height=0.72, color=C_TEAL, font_size=27)
                    ct.move_to([xs9[i], -0.88, 0.0])
                    dec_chars.add(ct)

                self.play(
                    FadeIn(itos_bar),
                    FadeIn(itos_lbl),
                    LaggedStart(*[GrowArrow(a) for a in dec_arrows], lag_ratio=0.06),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.12) for c in dec_chars], lag_ratio=0.06),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3c_round_trip"):
                joined_box = _tile(
                    r"\text{``hii there''}",
                    width=3.8,
                    height=0.74,
                    color=C_GREEN,
                    fill_mix=0.24,
                    font_size=28,
                ).move_to([-2.4, -2.25, 0.0])
                identity_eq = MathTex(
                    r"\text{decode}(\text{encode}(s)) = s\;\checkmark",
                    font_size=26,
                    color=C_GREEN,
                ).move_to([2.45, -2.25, 0.0])
                id_frame = SurroundingRectangle(identity_eq, color=C_GREEN, buff=0.14, stroke_width=1.6)

                self.play(
                    FadeIn(joined_box, shift=UP * 0.10),
                    FadeIn(identity_eq, shift=UP * 0.10),
                    Create(id_frame),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch3_all = VGroup(l_tag, dec_ids, itos_bar, itos_lbl, dec_arrows, dec_chars, joined_box, identity_eq, id_frame)

        # -------------------------------------------------------------------
        # CHAPTER 4: Character vs Subword Tradeoff
        # -------------------------------------------------------------------
        with self.chapter(
            "Character vs Subword Tradeoff",
            "Small vocabulary means longer sequences; large BPE vocabulary means shorter sequences.",
            slug="ch4_tradeoff",
        ):
            with self.microbeat("b4a_tradeoff"):
                hdr4 = MathTex(
                    r"\text{Tokenizer Tradeoff: Vocabulary Size vs Sequence Length}",
                    font_size=29,
                    color=C_GOLD,
                )
                self.play(
                    FadeOut(ch3_all),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.22, lo=0.22, hi=0.45))

                # Two sharp-corner bar panels: Vocab Size (left) & Tokens for "hii there" (right)
                def _bar_pair(cx: float, title: str, h1: float, h2: float, s1: str, s2: str, c1: str, c2: str) -> VGroup:
                    t = MathTex(title, font_size=24, color=C_SILVER).move_to([cx, 2.05, 0.0])
                    base = Line([cx - 2.2, -1.55, 0.0], [cx + 2.2, -1.55, 0.0], color=C_DIM, stroke_width=1.5)
                    b1 = _sharp_bar(1.25, h1, c1).move_to([cx - 0.90, -1.55 + h1 / 2.0, 0.0])
                    b2 = _sharp_bar(1.25, h2, c2).move_to([cx + 0.90, -1.55 + h2 / 2.0, 0.0])
                    n1 = MathTex(s1, font_size=24, color=c1).next_to(b1, UP, buff=0.14)
                    n2 = MathTex(s2, font_size=24, color=c2).next_to(b2, UP, buff=0.14)
                    l1 = MathTex(r"\text{Char-level}", font_size=20, color=c1).next_to(b1, DOWN, buff=0.18)
                    l2 = MathTex(r"\text{GPT-2 BPE}", font_size=20, color=c2).next_to(b2, DOWN, buff=0.18)
                    return VGroup(t, base, b1, b2, n1, n2, l1, l2)

                p_vocab = _bar_pair(-3.2, r"\text{Vocabulary Size}", 0.55, 2.85, "65", "50{,}257", C_TEAL, C_PURPLE)
                p_seq = _bar_pair(3.2, r"\text{Tokens for ``hii there''}", 2.75, 0.95, "9", "3", C_TEAL, C_PURPLE)

                self.play(
                    FadeIn(VGroup(p_vocab[0], p_vocab[1], p_seq[0], p_seq[1])),
                    run_time=self.cue_time(0.80, lo=0.55, hi=1.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_short_vs_long"):
                self.play(
                    GrowFromEdge(p_vocab[2], DOWN),
                    GrowFromEdge(p_vocab[3], DOWN),
                    GrowFromEdge(p_seq[2], DOWN),
                    GrowFromEdge(p_seq[3], DOWN),
                    FadeIn(VGroup(p_vocab[4], p_vocab[5], p_vocab[6], p_vocab[7], p_seq[4], p_seq[5], p_seq[6], p_seq[7])),
                    run_time=self.cue_time(0.86, lo=0.85, hi=2.30, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_ready"):
                choice_box = SurroundingRectangle(VGroup(p_vocab[2], p_vocab[4], p_vocab[6]), color=C_YELLOW, buff=0.12, stroke_width=1.8)
                takeaway = MathTex(
                    r"\text{Char-level: } 65 \text{ tokens, } 2 \text{ lines of code, exact round-trip}",
                    font_size=24,
                    color=C_YELLOW,
                ).move_to([0.0, -2.55, 0.0])
                self.play(
                    Create(choice_box),
                    FadeIn(takeaway, shift=UP * 0.10),
                    run_time=self.cue_time(0.82, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 7:a3 — The whole text as a tensor, split 90/10
# ===========================================================================
class Step7A3(BeatMovingCameraScene):
    step_id = "7:a3"
    step_title = "The whole text as a tensor, split 90/10"

    NARRATION = [
        # Chapter 1: Encoding the Entire Corpus
        {
            "id": "b1a_full_corpus",
            "narration": "Now we encode the entire Tiny Shakespeare dataset in one shot, turning every character into its integer ID.",
            "pause": 0.25,
        },
        {
            "id": "b1b_long_tensor",
            "narration": "Wrapping that list with torch tensor produces a single one-dimensional tensor of length one million one hundred fifteen thousand three hundred ninety-four.",
            "pause": 0.28,
        },
        {
            "id": "b1c_why_long",
            "narration": "We store it as dtype torch long, sixty-four bit integers, because PyTorch embedding lookups and cross entropy loss require integer indices.",
            "pause": 0.30,
        },
        # Chapter 2: The Contiguous 90/10 Cut
        {
            "id": "b2a_cut_index",
            "narration": "Next, we compute a single split index n equal to ninety percent of the total token count.",
            "pause": 0.26,
        },
        {
            "id": "b2b_two_slices",
            "narration": "Everything before n becomes train data, and the final ten percent after n becomes val data.",
            "pause": 0.28,
        },
        {
            "id": "b2c_exact_counts",
            "narration": "That puts one million three thousand eight hundred fifty-four tokens in train, and one hundred eleven thousand five hundred forty contiguous tokens in validation.",
            "pause": 0.32,
        },
        # Chapter 3: Why Not Random Shuffling?
        {
            "id": "b3a_random_trap",
            "narration": "Why take a contiguous ninety-ten cut instead of randomly shuffling tokens into train and validation?",
            "pause": 0.26,
        },
        {
            "id": "b3b_chunk_leakage",
            "narration": "Because language models train on sliding windows, scattered validation tokens would overlap with neighboring training chunks and leak the answers.",
            "pause": 0.30,
        },
        {
            "id": "b3c_honest_val",
            "narration": "A clean contiguous cut ensures validation tests genuinely unseen Shakespeare text the model has never glimpsed.",
            "pause": 0.32,
        },
        # Chapter 4: Guarding Against Overfitting
        {
            "id": "b4a_loss_curves",
            "narration": "During training, we track both training loss and validation loss side by side.",
            "pause": 0.26,
        },
        {
            "id": "b4b_val_signal",
            "narration": "If training loss keeps falling while validation loss bends upward, we immediately know the model is memorizing rather than generalizing.",
            "pause": 0.30,
        },
        {
            "id": "b4c_ready",
            "narration": "With train data and val data cleanly separated as long tensors, we are ready to sample random training batches.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Encoding the Entire Corpus
        # -------------------------------------------------------------------
        with self.chapter(
            "Encoding the Entire Corpus",
            "Encode all 1,115,394 characters into a 1D torch.long tensor.",
            slug="ch1_long_tensor",
        ):
            with self.microbeat("b1a_full_corpus"):
                hdr1 = MathTex(
                    r"\text{data} = \text{torch.tensor}(\text{encode}(\text{text}),\; \text{dtype}=\text{torch.long})",
                    font_size=28,
                    color=C_BLUE,
                )
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.24, lo=0.25, hi=0.50))
                self.set_shape_badge(
                    r"\text{shape}:\;(1{,}115{,}394,)",
                    color=C_BLUE,
                    run_time=self.cue_time(0.15, lo=0.18, hi=0.30),
                )

                # First 10 chars of Tiny Shakespeare: "First Citi"
                head_chars = list("First Citi")
                head_ids = [TS_STOI[ch] for ch in head_chars]
                xs10 = np.linspace(-5.0, 5.0, 10)
                c_row = VGroup()
                for i, ch in enumerate(head_chars):
                    t = _tile(_tex_char(ch), width=0.90, height=0.64, color=C_BLUE, font_size=24)
                    t.move_to([xs10[i], 1.30, 0.0])
                    c_row.add(t)

                self.play(
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.12) for t in c_row], lag_ratio=0.06),
                    run_time=self.cue_time(0.84, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_long_tensor"):
                arrows = VGroup(
                    *[
                        Arrow(
                            c_row[i].get_bottom() + DOWN * 0.05,
                            [xs10[i], -0.22, 0.0],
                            buff=0.04,
                            color=C_SILVER,
                            stroke_width=1.8,
                            max_tip_length_to_length_ratio=0.20,
                        )
                        for i in range(10)
                    ]
                )
                id_row = VGroup()
                for i, idx in enumerate(head_ids):
                    it = _tile(str(idx), width=0.90, height=0.64, color=C_GOLD, font_size=24)
                    it.move_to([xs10[i], -0.62, 0.0])
                    id_row.add(it)
                dots = MathTex(r"\cdots", font_size=30, color=C_GOLD).next_to(id_row, RIGHT, buff=0.18)

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.05),
                    LaggedStart(*[FadeIn(it, shift=DOWN * 0.10) for it in id_row], lag_ratio=0.05),
                    FadeIn(dots),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_why_long"):
                dtype_note = MathTex(
                    r"\text{dtype}=\text{torch.long (int64)}\;\longrightarrow\;\text{required by }\text{nn.Embedding}\text{ \& }\text{F.cross\_entropy}",
                    font_size=22,
                    color=C_YELLOW,
                ).move_to([0.0, -2.05, 0.0])
                dtype_box = SurroundingRectangle(dtype_note, color=C_YELLOW, buff=0.14, stroke_width=1.6)

                self.play(
                    FadeIn(dtype_note, shift=UP * 0.10),
                    Create(dtype_box),
                    run_time=self.cue_time(0.84, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )
                ch1_all = VGroup(c_row, arrows, id_row, dots, dtype_note, dtype_box)

        # -------------------------------------------------------------------
        # CHAPTER 2: The Contiguous 90/10 Cut
        # -------------------------------------------------------------------
        with self.chapter(
            "The Contiguous 90/10 Cut",
            "Slice data[:n] for train (90%) and data[n:] for validation (10%).",
            slug="ch2_split_90_10",
        ):
            with self.microbeat("b2a_cut_index"):
                hdr2 = MathTex(
                    r"n = \text{int}(0.9 \times \text{len}(\text{data})) = 1{,}003{,}854",
                    font_size=30,
                    color=C_YELLOW,
                )
                self.play(
                    FadeOut(ch1_all),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.22, lo=0.22, hi=0.45))

                tape_w = 11.2
                tape_h = 0.92
                tape_x0 = -tape_w / 2.0
                cut_x = tape_x0 + 0.90 * tape_w  # 90% mark

                full_tape = Rectangle(
                    width=tape_w,
                    height=tape_h,
                    fill_color=lerp_hex("#060A10", C_BLUE, 0.25),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.8,
                ).move_to([0.0, 0.35, 0.0])
                t0_lbl = MathTex(r"0", font_size=21, color=C_SILVER).next_to(full_tape.get_left(), DOWN, buff=0.58)
                tend_lbl = MathTex(r"1{,}115{,}394", font_size=21, color=C_SILVER).next_to(full_tape.get_right(), DOWN, buff=0.58)

                cut_line = DashedLine([cut_x, 1.35, 0.0], [cut_x, -0.25, 0.0], color=C_YELLOW, stroke_width=2.6)
                cut_lbl = MathTex(r"n = 1{,}003{,}854", font_size=22, color=C_YELLOW).next_to(cut_line, UP, buff=0.14)

                self.play(
                    FadeIn(full_tape),
                    FadeIn(t0_lbl),
                    FadeIn(tend_lbl),
                    Create(cut_line),
                    FadeIn(cut_lbl, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_two_slices"):
                train_w = 0.90 * tape_w
                val_w = 0.10 * tape_w
                train_bar = Rectangle(
                    width=train_w,
                    height=tape_h,
                    fill_color=lerp_hex("#060A10", C_BLUE, 0.45),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=2.0,
                ).move_to([tape_x0 + train_w / 2.0 - 0.14, 0.35, 0.0])
                val_bar = Rectangle(
                    width=val_w,
                    height=tape_h,
                    fill_color=lerp_hex("#060A10", C_TEAL, 0.55),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=2.0,
                ).move_to([cut_x + val_w / 2.0 + 0.14, 0.35, 0.0])

                tr_txt = MathTex(r"\text{train\_data} = \text{data}[:n]\quad (90\%)", font_size=25, color=C_WHITE).move_to(train_bar)
                va_txt = MathTex(r"10\%", font_size=22, color=C_WHITE).move_to(val_bar)
                va_top = MathTex(r"\text{val\_data} = \text{data}[n:]", font_size=21, color=C_TEAL).next_to(val_bar, DOWN, buff=0.28)
                va_top.align_to(val_bar, RIGHT)

                self.play(
                    FadeOut(full_tape),
                    FadeOut(t0_lbl),
                    FadeOut(tend_lbl),
                    FadeIn(train_bar),
                    FadeIn(val_bar),
                    FadeIn(tr_txt),
                    FadeIn(va_txt),
                    FadeIn(va_top),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_exact_counts"):
                self.set_shape_badge(
                    r"1{,}003{,}854 \;+\; 111{,}540",
                    color=C_TEAL,
                    run_time=self.cue_time(0.18, lo=0.18, hi=0.35),
                )
                brace_tr = Brace(train_bar, DOWN, color=C_BLUE, buff=0.58)
                cnt_tr = MathTex(r"1{,}003{,}854 \text{ train tokens}", font_size=23, color=C_BLUE).next_to(brace_tr, DOWN, buff=0.12)
                cnt_va = MathTex(r"111{,}540 \text{ val tokens}", font_size=23, color=C_TEAL).move_to([4.45, -1.60, 0.0])
                seam_note = MathTex(
                    r"\text{Contiguous seam: }\text{val\_data}[0]\text{ immediately follows }\text{train\_data}[-1]",
                    font_size=21,
                    color=C_SILVER,
                ).move_to([0.0, -2.55, 0.0])

                self.play(
                    Create(brace_tr),
                    FadeIn(cnt_tr),
                    FadeIn(cnt_va),
                    FadeIn(seam_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.85, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch2_all = VGroup(cut_line, cut_lbl, train_bar, val_bar, tr_txt, va_txt, va_top, brace_tr, cnt_tr, cnt_va, seam_note)

        # -------------------------------------------------------------------
        # CHAPTER 3: Why Not Random Shuffling?
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Not Random Shuffling?",
            "Randomly scattering validation tokens causes sliding-window leakage across splits.",
            slug="ch3_no_leakage",
        ):
            with self.microbeat("b3a_random_trap"):
                hdr3 = MathTex(
                    r"\text{Random Split (Leakage)} \quad\text{vs}\quad \text{Contiguous Cut (Honest)}",
                    font_size=29,
                    color=C_WHITE,
                )
                self.play(
                    FadeOut(ch2_all),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.22, lo=0.22, hi=0.45))

                # Top strip: 20 blocks with scattered red val blocks
                top_lbl = MathTex(r"\text{Randomly scattered val}", font_size=22, color=C_RED).move_to([-4.2, 1.85, 0.0])
                top_blocks = VGroup()
                val_pos = {3, 8, 14}
                for i in range(20):
                    is_v = i in val_pos
                    b = Rectangle(
                        width=0.48,
                        height=0.58,
                        fill_color=lerp_hex("#060A10", C_RED if is_v else C_BLUE, 0.72 if is_v else 0.35),
                        fill_opacity=1.0,
                        stroke_color=C_RED if is_v else C_BLUE,
                        stroke_width=1.4,
                    ).move_to([-4.94 + i * 0.52, 1.10, 0.0])
                    top_blocks.add(b)

                self.play(
                    FadeIn(top_lbl),
                    LaggedStart(*[FadeIn(b) for b in top_blocks], lag_ratio=0.03),
                    run_time=self.cue_time(0.84, lo=0.75, hi=1.95, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_chunk_leakage"):
                # Draw overlapping red window frames crossing the scattered val tokens
                leak_win1 = SurroundingRectangle(VGroup(top_blocks[1], top_blocks[5]), color=C_YELLOW, buff=0.06, stroke_width=2.2)
                leak_win2 = SurroundingRectangle(VGroup(top_blocks[6], top_blocks[10]), color=C_YELLOW, buff=0.06, stroke_width=2.2)
                leak_txt = MathTex(
                    r"\text{Training chunks overlap val tokens!}",
                    font_size=22,
                    color=C_RED,
                ).move_to([2.6, 1.85, 0.0])

                self.play(
                    Create(leak_win1),
                    Create(leak_win2),
                    FadeIn(leak_txt, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.85, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3c_honest_val"):
                bot_lbl = MathTex(r"\text{Contiguous 90/10 cut}", font_size=22, color=C_GREEN).move_to([-4.2, -0.55, 0.0])
                bot_blocks = VGroup()
                for i in range(20):
                    is_v = i >= 18
                    b = Rectangle(
                        width=0.48,
                        height=0.58,
                        fill_color=lerp_hex("#060A10", C_TEAL if is_v else C_BLUE, 0.65 if is_v else 0.35),
                        fill_opacity=1.0,
                        stroke_color=C_TEAL if is_v else C_BLUE,
                        stroke_width=1.4,
                    ).move_to([-4.94 + i * 0.52, -1.30, 0.0])
                    bot_blocks.add(b)
                clean_win = SurroundingRectangle(VGroup(bot_blocks[4], bot_blocks[9]), color=C_GREEN, buff=0.06, stroke_width=2.2)
                clean_txt = MathTex(
                    r"\text{Zero overlap: unseen continuation}\;\checkmark",
                    font_size=22,
                    color=C_GREEN,
                ).move_to([2.55, -0.55, 0.0])

                self.play(
                    FadeIn(bot_lbl),
                    LaggedStart(*[FadeIn(b) for b in bot_blocks], lag_ratio=0.025),
                    Create(clean_win),
                    FadeIn(clean_txt, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch3_all = VGroup(top_lbl, top_blocks, leak_win1, leak_win2, leak_txt, bot_lbl, bot_blocks, clean_win, clean_txt)

        # -------------------------------------------------------------------
        # CHAPTER 4: Guarding Against Overfitting
        # -------------------------------------------------------------------
        with self.chapter(
            "Guarding Against Overfitting",
            "Val loss reveals when a model memorizes training text instead of generalizing.",
            slug="ch4_overfitting",
        ):
            with self.microbeat("b4a_loss_curves"):
                hdr4 = MathTex(
                    r"\text{Validation Loss: The Overfitting Detector}",
                    font_size=30,
                    color=C_TEAL,
                )
                self.play(
                    FadeOut(ch3_all),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.22, lo=0.22, hi=0.45))

                ax = Axes(
                    x_range=[0, 10, 2],
                    y_range=[1.0, 4.5, 1.0],
                    x_length=8.6,
                    y_length=3.5,
                    axis_config={"color": C_DIM, "include_tip": True, "stroke_width": 1.6},
                ).move_to([-0.45, 0.25, 0.0])
                x_lbl = MathTex(r"\text{Training Steps}", font_size=21, color=C_SILVER).next_to(ax.x_axis, DOWN, buff=0.22)
                y_lbl = MathTex(r"\text{Loss}", font_size=21, color=C_SILVER).next_to(ax.y_axis, LEFT, buff=0.20)

                tr_curve = ax.plot(lambda x: 1.15 + 2.8 * np.exp(-0.38 * x), x_range=[0.2, 9.6], color=C_BLUE, stroke_width=3.0)
                va_curve = ax.plot(
                    lambda x: 1.45 + 2.5 * np.exp(-0.42 * x) + 0.055 * max(0.0, x - 5.2) ** 2,
                    x_range=[0.2, 9.6],
                    color=C_TEAL,
                    stroke_width=3.0,
                )
                tr_tag = MathTex(r"\text{train loss}", font_size=22, color=C_BLUE).move_to(ax.c2p(8.8, 1.05))
                va_tag = MathTex(r"\text{val loss}", font_size=22, color=C_TEAL).move_to(ax.c2p(8.7, 3.05))

                self.play(
                    Create(ax),
                    FadeIn(x_lbl),
                    FadeIn(y_lbl),
                    Create(tr_curve),
                    Create(va_curve),
                    FadeIn(tr_tag),
                    FadeIn(va_tag),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_val_signal"):
                gap_line = DoubleArrow(
                    ax.c2p(8.6, 1.32),
                    ax.c2p(8.6, 2.15),
                    buff=0.04,
                    color=C_RED,
                    stroke_width=2.4,
                    tip_length=0.14,
                )
                overfit_lbl = MathTex(r"\text{Overfitting gap!}", font_size=23, color=C_RED).next_to(gap_line, RIGHT, buff=0.18)
                self.play(
                    GrowArrow(gap_line),
                    FadeIn(overfit_lbl, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.84, lo=0.70, hi=1.95, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_ready"):
                summary = MathTex(
                    r"\text{train\_data} = \text{data}[:n],\qquad \text{val\_data} = \text{data}[n:]",
                    font_size=26,
                    color=C_YELLOW,
                ).move_to([0.0, -2.55, 0.0])
                s_box = SurroundingRectangle(summary, color=C_YELLOW, buff=0.14, stroke_width=1.8)
                self.play(
                    FadeIn(summary, shift=UP * 0.10),
                    Create(s_box),
                    run_time=self.cue_time(0.82, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)


# ===========================================================================
# 7:a4 — get_batch: random chunks, targets shifted by one
# ===========================================================================
class Step7A4(BeatMovingCameraScene):
    step_id = "7:a4"
    step_title = "get_batch: random chunks, targets shifted by one"

    NARRATION = [
        # Chapter 1: Random Start Offsets
        {
            "id": "b1a_too_long",
            "narration": "We never feed all one million tokens into the Transformer at once, so we train on small random chunks of length block size.",
            "pause": 0.25,
        },
        {
            "id": "b1b_randint_ix",
            "narration": "In get batch, torch randint picks batch size random starting offsets anywhere along the data tensor.",
            "pause": 0.28,
        },
        {
            "id": "b1c_safe_bound",
            "narration": "We cap those offsets at len data minus block size so every slice has room for a full chunk plus its shifted target.",
            "pause": 0.30,
        },
        # Chapter 2: Stacking x and Shifted y
        {
            "id": "b2a_extract_x",
            "narration": "For each offset i, the input row x slices block size consecutive tokens from i to i plus block size.",
            "pause": 0.26,
        },
        {
            "id": "b2b_shift_y",
            "narration": "The target row y slices the exact same window shifted right by one token, from i plus one to i plus block size plus one.",
            "pause": 0.28,
        },
        {
            "id": "b2c_stack_bt",
            "narration": "Calling torch stack packs all four chunks into two four by eight tensors, x for inputs and y for next-token targets.",
            "pause": 0.32,
        },
        # Chapter 3: T Contexts in One Window
        {
            "id": "b3a_single_row",
            "narration": "Now zoom into a single row of length eight to see the clever secret hiding inside this layout.",
            "pause": 0.26,
        },
        {
            "id": "b3b_grow_ctx",
            "narration": "When the context is just token zero, the target is token one; when the context is tokens zero and one, the target is token two.",
            "pause": 0.30,
        },
        {
            "id": "b3c_all_eight",
            "narration": "Every position from length one up to length eight defines its own prediction task inside the exact same chunk.",
            "pause": 0.30,
        },
        {
            "id": "b3d_thirty_two",
            "narration": "So a single four by eight batch packs four times eight, or thirty-two independent training examples, all computed in parallel.",
            "pause": 0.32,
        },
        # Chapter 4: Ready for GPU Training
        {
            "id": "b4a_why_all_lengths",
            "narration": "Seeing every context length from one to block size teaches the Transformer to predict whether you give it one prompt character or a full window.",
            "pause": 0.28,
        },
        {
            "id": "b4b_to_device",
            "narration": "Finally, get batch moves x and y onto the target device so the GPU processes all thirty-two examples simultaneously.",
            "pause": 0.28,
        },
        {
            "id": "b4c_ready",
            "narration": "With data tokenized, split, and batched into B by T tensors, we are ready to build our first language model.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # Authentic Tiny Shakespeare token IDs for 4x8 example batch
        xb_vals = [
            [24, 43, 58, 5, 57, 1, 46, 43],
            [44, 53, 56, 1, 58, 46, 39, 58],
            [52, 58, 1, 58, 46, 39, 58, 1],
            [25, 17, 27, 10, 0, 21, 1, 54],
        ]
        yb_vals = [
            [43, 58, 5, 57, 1, 46, 43, 39],
            [53, 56, 1, 58, 46, 39, 58, 1],
            [58, 1, 58, 46, 39, 58, 1, 46],
            [17, 27, 10, 0, 21, 1, 54, 39],
        ]

        # -------------------------------------------------------------------
        # CHAPTER 1: Random Start Offsets
        # -------------------------------------------------------------------
        with self.chapter(
            "Random Start Offsets",
            "torch.randint picks B random start indices within len(data) - block_size.",
            slug="ch1_randint",
        ):
            with self.microbeat("b1a_too_long"):
                hdr1 = MathTex(
                    r"\text{ix} = \text{torch.randint}(\text{len}(\text{data}) - T,\; (B,))",
                    font_size=30,
                    color=C_BLUE,
                )
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.24, lo=0.25, hi=0.50))
                self.set_shape_badge(
                    r"B=4,\;T=8",
                    color=C_BLUE,
                    run_time=self.cue_time(0.15, lo=0.18, hi=0.30),
                )

                tape_w = 11.4
                tape = Rectangle(
                    width=tape_w,
                    height=0.82,
                    fill_color=lerp_hex("#060A10", C_BLUE, 0.24),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.8,
                ).move_to([0.0, 0.25, 0.0])
                tape_lbl = MathTex(r"\text{train\_data}\quad (1{,}003{,}854 \text{ tokens})", font_size=23, color=C_WHITE).move_to(tape)

                self.play(
                    FadeIn(tape),
                    FadeIn(tape_lbl),
                    run_time=self.cue_time(0.84, lo=0.75, hi=1.95, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_randint_ix"):
                # 4 random pins + chunk highlights along the tape
                pin_fracs = [0.12, 0.36, 0.61, 0.78]
                pin_cols = [C_YELLOW, C_TEAL, C_GOLD, C_PURPLE]
                pins = VGroup()
                chunks = VGroup()
                x_left = -tape_w / 2.0
                for k, (f, col) in enumerate(zip(pin_fracs, pin_cols)):
                    px = x_left + f * tape_w
                    arr = Arrow([px, 1.65, 0.0], [px, 0.72, 0.0], buff=0.04, color=col, stroke_width=2.4, max_tip_length_to_length_ratio=0.22)
                    lbl = MathTex(rf"i_{k}", font_size=22, color=col).next_to(arr, UP, buff=0.08)
                    pins.add(VGroup(arr, lbl))
                    ch_rect = Rectangle(
                        width=0.65,
                        height=0.82,
                        fill_color=lerp_hex("#060A10", col, 0.55),
                        fill_opacity=0.85,
                        stroke_color=col,
                        stroke_width=1.8,
                    ).move_to([px + 0.325, 0.25, 0.0])
                    chunks.add(ch_rect)

                self.play(
                    FadeOut(tape_lbl),
                    LaggedStart(*[FadeIn(p, shift=DOWN * 0.12) for p in pins], lag_ratio=0.12),
                    LaggedStart(*[FadeIn(c) for c in chunks], lag_ratio=0.12),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_safe_bound"):
                # Red no-start zone at the right tail of length block_size
                tail_w = 1.05
                tail_x = tape_w / 2.0 - tail_w / 2.0
                no_zone = Rectangle(
                    width=tail_w,
                    height=0.82,
                    fill_color=lerp_hex("#0A0606", C_RED, 0.55),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=2.0,
                ).move_to([tail_x, 0.25, 0.0])
                bound_line = DashedLine(
                    [tape_w / 2.0 - tail_w, 1.35, 0.0],
                    [tape_w / 2.0 - tail_w, -0.75, 0.0],
                    color=C_RED,
                    stroke_width=2.2,
                )
                bound_lbl = MathTex(r"\text{len}(\text{data}) - T", font_size=21, color=C_RED).next_to(bound_line, DOWN, buff=0.12)
                tail_note = MathTex(
                    r"\text{Safe upper bound leaves room for } T \text{ input tokens + } 1 \text{ shifted target}",
                    font_size=22,
                    color=C_SILVER,
                ).move_to([0.0, -2.05, 0.0])

                self.play(
                    FadeIn(no_zone),
                    Create(bound_line),
                    FadeIn(bound_lbl),
                    FadeIn(tail_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )
                ch1_all = VGroup(tape, pins, chunks, no_zone, bound_line, bound_lbl, tail_note)

        # -------------------------------------------------------------------
        # CHAPTER 2: Stacking x and Shifted y
        # -------------------------------------------------------------------
        with self.chapter(
            "Stacking x and Shifted y",
            "x slices [i : i+T] and y slices [i+1 : i+T+1], stacked into (B, T) tensors.",
            slug="ch2_stack_xy",
        ):
            row0_stream = [24, 43, 58, 5, 57, 1, 46, 43, 39]  # 9 tokens: 8 for x, shifted 8 for y
            xs9 = np.linspace(-4.4, 4.4, 9)

            with self.microbeat("b2a_extract_x"):
                hdr2 = MathTex(
                    r"x = \text{data}[i : i+T],\qquad y = \text{data}[i+1 : i+T+1]",
                    font_size=29,
                    color=C_WHITE,
                )
                self.play(
                    FadeOut(ch1_all),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.22, lo=0.22, hi=0.45))

                # Show 9-token slice of data at top, highlight first 8 as x
                stream_row = VGroup()
                for k, val in enumerate(row0_stream):
                    col = C_BLUE if k < 8 else C_DIM
                    t = _tile(str(val), width=0.92, height=0.68, color=col, font_size=24)
                    t.move_to([xs9[k], 1.15, 0.0])
                    stream_row.add(t)
                x_tag = MathTex(r"x", font_size=28, color=C_BLUE).move_to([-5.45, 1.15, 0.0])
                x_frame = SurroundingRectangle(VGroup(*stream_row[:8]), color=C_BLUE, buff=0.07, stroke_width=2.0)

                self.play(
                    FadeIn(x_tag),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.12) for t in stream_row], lag_ratio=0.05),
                    Create(x_frame),
                    run_time=self.cue_time(0.85, lo=0.80, hi=2.05, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_shift_y"):
                # Show y row directly below aligned with x[0..7], plus diagonal shift arrows from stream[1..8]
                y_row = VGroup()
                for k in range(8):
                    yt = _tile(str(row0_stream[k + 1]), width=0.92, height=0.68, color=C_GOLD, font_size=24)
                    yt.move_to([xs9[k], -0.75, 0.0])
                    y_row.add(yt)
                y_tag = MathTex(r"y", font_size=28, color=C_GOLD).move_to([-5.45, -0.75, 0.0])
                y_frame = SurroundingRectangle(y_row, color=C_GOLD, buff=0.07, stroke_width=2.0)
                shift_arrows = VGroup(
                    *[
                        Arrow(
                            stream_row[k + 1].get_bottom() + DOWN * 0.05,
                            y_row[k].get_top() + UP * 0.05,
                            buff=0.06,
                            color=C_GOLD,
                            stroke_width=1.8,
                            max_tip_length_to_length_ratio=0.16,
                        )
                        for k in range(8)
                    ]
                )
                shift_note = MathTex(
                    r"\text{Each target } y_t \text{ is the next token } x_{t+1} \text{ (shifted by } +1\text{)}",
                    font_size=22,
                    color=C_GOLD,
                ).move_to([0.0, -2.05, 0.0])

                self.play(
                    stream_row[8].box.animate.set_stroke(C_GOLD, width=1.8).set_fill(lerp_hex("#060A10", C_GOLD, 0.26), opacity=1.0),
                    FadeIn(y_tag),
                    LaggedStart(*[GrowArrow(a) for a in shift_arrows], lag_ratio=0.05),
                    LaggedStart(*[FadeIn(yt, shift=DOWN * 0.10) for yt in y_row], lag_ratio=0.05),
                    Create(y_frame),
                    FadeIn(shift_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.15, leave=0.25),
                    rate_func=smooth,
                )
                ch2_shift = VGroup(x_tag, stream_row, x_frame, y_tag, y_row, y_frame, shift_arrows, shift_note)

            with self.microbeat("b2c_stack_bt"):
                self.play(
                    FadeOut(ch2_shift),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_shape_badge(
                    r"x, y:\;(4,\,8)",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.15, lo=0.16, hi=0.30),
                )

                # Two side-by-side 4x8 grids for xb and yb
                gx = AttentionGrid(4, n_cols=8, cell_w=0.62, cell_h=0.52, gap=0.04).move_to([-3.25, -0.05, 0.0])
                gy = AttentionGrid(4, n_cols=8, cell_w=0.62, cell_h=0.52, gap=0.04).move_to([3.25, -0.05, 0.0])
                gx_lbls = VGroup()
                gy_lbls = VGroup()
                for r in range(4):
                    for c in range(8):
                        gx.rects[r][c].set_fill(lerp_hex("#060A10", C_BLUE, 0.24), opacity=1.0).set_stroke(C_BLUE_D, width=1.0)
                        gy.rects[r][c].set_fill(lerp_hex("#0B0905", C_GOLD, 0.22), opacity=1.0).set_stroke(C_GOLD, width=1.0)
                        gx_lbls.add(gx.make_cell_label(r, c, str(xb_vals[r][c]), color=C_WHITE, font_size=18))
                        gy_lbls.add(gy.make_cell_label(r, c, str(yb_vals[r][c]), color=C_WHITE, font_size=18))

                tx = MathTex(r"x_b\;\;(4 \times 8)", font_size=26, color=C_BLUE).next_to(gx, UP, buff=0.25)
                ty = MathTex(r"y_b\;\;(4 \times 8)", font_size=26, color=C_GOLD).next_to(gy, UP, buff=0.25)

                self.play(
                    FadeIn(tx),
                    FadeIn(gx),
                    FadeIn(gx_lbls),
                    FadeIn(ty),
                    FadeIn(gy),
                    FadeIn(gy_lbls),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.15, leave=0.25),
                    rate_func=smooth,
                )
                ch2_grids = VGroup(tx, gx, gx_lbls, ty, gy, gy_lbls)

        # -------------------------------------------------------------------
        # CHAPTER 3: T Contexts in One Window
        # -------------------------------------------------------------------
        with self.chapter(
            "T Contexts in One Window",
            "One T=8 chunk packs 8 independent training examples of context lengths 1..8.",
            slug="ch3_t_contexts",
        ):
            with self.microbeat("b3a_single_row"):
                hdr3 = MathTex(
                    r"\text{One } T=8 \text{ Chunk} = 8 \text{ Independent Training Examples}",
                    font_size=29,
                    color=C_YELLOW,
                )
                self.play(
                    FadeOut(ch2_grids),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.22, lo=0.22, hi=0.45))

                xs8 = np.linspace(-4.2, 4.2, 8)
                top_x = VGroup()
                for k, v in enumerate(xb_vals[0]):
                    t = _tile(str(v), width=0.92, height=0.58, color=C_BLUE, font_size=23)
                    t.move_to([xs8[k], 2.15, 0.0])
                    top_x.add(t)
                row0_lbl = MathTex(r"x_b[0]", font_size=24, color=C_BLUE).next_to(top_x, LEFT, buff=0.28)

                self.play(
                    FadeIn(row0_lbl),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.10) for t in top_x], lag_ratio=0.05),
                    run_time=self.cue_time(0.84, lo=0.70, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )

            # Build staircase rows for context lengths 1..8 (show 1, 2, 3 first, then 4..8)
            def _ctx_row(length: int, y_pos: float) -> VGroup:
                ctx_vals = xb_vals[0][:length]
                tgt_val = yb_vals[0][length - 1]
                boxes = VGroup()
                for k, v in enumerate(ctx_vals):
                    b = _tile(str(v), width=0.64, height=0.36, color=C_BLUE, font_size=18, stroke_width=1.2)
                    b.move_to([-4.2 + k * 0.72, y_pos, 0.0])
                    boxes.add(b)
                arr = Arrow(
                    boxes[-1].get_right() + RIGHT * 0.08,
                    boxes[-1].get_right() + RIGHT * 0.68,
                    buff=0.04,
                    color=C_GOLD,
                    stroke_width=2.0,
                    max_tip_length_to_length_ratio=0.26,
                )
                tgt = _tile(
                    str(tgt_val),
                    width=0.64,
                    height=0.36,
                    color=C_GOLD,
                    fill_mix=0.95,
                    text_color=BLACK,
                    font_size=18,
                    stroke_width=1.4,
                ).next_to(arr, RIGHT, buff=0.06)
                len_lbl = MathTex(rf"t={length}", font_size=18, color=C_SILVER).move_to([-5.35, y_pos, 0.0])
                return VGroup(len_lbl, boxes, arr, tgt)

            stair_rows = VGroup(*[_ctx_row(k + 1, 1.32 - k * 0.48) for k in range(8)])

            with self.microbeat("b3b_grow_ctx"):
                self.play(
                    LaggedStart(
                        FadeIn(stair_rows[0], shift=RIGHT * 0.12),
                        FadeIn(stair_rows[1], shift=RIGHT * 0.12),
                        FadeIn(stair_rows[2], shift=RIGHT * 0.12),
                        lag_ratio=0.25,
                    ),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.15, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3c_all_eight"):
                self.play(
                    LaggedStart(*[FadeIn(stair_rows[k], shift=RIGHT * 0.10) for k in range(3, 8)], lag_ratio=0.14),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.15, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3d_thirty_two"):
                badge_32 = MathTex(
                    r"B \times T = 4 \times 8 = 32 \text{ parallel examples}",
                    font_size=26,
                    color=C_YELLOW,
                ).move_to([3.35, 0.45, 0.0])
                box_32 = SurroundingRectangle(badge_32, color=C_YELLOW, buff=0.16, stroke_width=1.8)
                self.set_shape_badge(
                    r"B \cdot T = 32",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.16, lo=0.16, hi=0.30),
                )
                self.play(
                    FadeIn(badge_32, shift=UP * 0.10),
                    Create(box_32),
                    ShowPassingFlash(SurroundingRectangle(stair_rows, color=C_TEAL, buff=0.08, stroke_width=2.0), time_width=0.5),
                    run_time=self.cue_time(0.85, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )
                ch3_all = VGroup(row0_lbl, top_x, stair_rows, badge_32, box_32)

        # -------------------------------------------------------------------
        # CHAPTER 4: Ready for GPU Training
        # -------------------------------------------------------------------
        with self.chapter(
            "Ready for GPU Training",
            "Every context length 1..T trains simultaneously on GPU/MPS.",
            slug="ch4_ready_gpu",
        ):
            with self.microbeat("b4a_why_all_lengths"):
                hdr4 = MathTex(
                    r"\text{Context Lengths } 1 \dots T \;\longrightarrow\; \text{Smooth Generation}",
                    font_size=29,
                    color=C_TEAL,
                )
                self.play(
                    FadeOut(ch3_all),
                    run_time=self.cue_time(0.22, lo=0.20, hi=0.38, leave=0.35),
                    rate_func=smooth,
                )
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.22, lo=0.22, hi=0.45))

                # Left: prompt of length 1 growing to length T
                gen_steps = VGroup()
                labels_g = [
                    (r"\text{len } 1:", 1),
                    (r"\text{len } 2:", 2),
                    (r"\text{len } 4:", 4),
                    (r"\text{len } T:", 6),
                ]
                for idx_r, (l_tex, n_tok) in enumerate(labels_g):
                    y_r = 1.40 - idx_r * 0.85
                    rl = MathTex(l_tex, font_size=22, color=C_SILVER).move_to([-5.1, y_r, 0.0])
                    row_b = VGroup()
                    for j in range(n_tok):
                        b = Rectangle(
                            width=0.52,
                            height=0.44,
                            fill_color=lerp_hex("#060A10", C_BLUE, 0.35 + 0.08 * j),
                            fill_opacity=1.0,
                            stroke_color=C_BLUE,
                            stroke_width=1.4,
                        ).move_to([-3.8 + j * 0.58, y_r, 0.0])
                        row_b.add(b)
                    pred = Rectangle(
                        width=0.52,
                        height=0.44,
                        fill_color=C_YELLOW,
                        fill_opacity=1.0,
                        stroke_color=C_YELLOW,
                        stroke_width=1.6,
                    ).move_to([-3.8 + n_tok * 0.58 + 0.25, y_r, 0.0])
                    pred_t = MathTex(r"\hat{y}", font_size=22, color=BLACK).move_to(pred)
                    gen_steps.add(VGroup(rl, row_b, pred, pred_t))

                self.play(
                    LaggedStart(*[FadeIn(g, shift=RIGHT * 0.12) for g in gen_steps], lag_ratio=0.16),
                    run_time=self.cue_time(0.86, lo=0.80, hi=2.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_to_device"):
                gpu_box = Rectangle(
                    width=4.3,
                    height=3.2,
                    fill_color="#071216",
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=2.0,
                ).move_to([3.45, 0.12, 0.0])
                gpu_title = MathTex(r"\text{GPU / MPS Device}", font_size=25, color=C_TEAL).move_to([3.45, 1.25, 0.0])
                gpu_xy = MathTex(r"x, y \in \mathbb{Z}^{B \times T}", font_size=27, color=C_WHITE).move_to([3.45, 0.25, 0.0])
                gpu_sub = MathTex(r"\text{x.to(device), y.to(device)}", font_size=21, color=C_GOLD).move_to([3.45, -0.65, 0.0])
                move_arr = Arrow([0.55, 0.12, 0.0], [1.22, 0.12, 0.0], color=C_TEAL, stroke_width=2.6)

                self.play(
                    GrowArrow(move_arr),
                    FadeIn(gpu_box),
                    FadeIn(gpu_title),
                    FadeIn(gpu_xy),
                    FadeIn(gpu_sub),
                    run_time=self.cue_time(0.85, lo=0.75, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_ready"):
                ready_txt = MathTex(
                    r"\text{Part A Complete: Data } \to \text{ Tokenizer } \to \text{ 90/10 Split } \to \text{ Batches } (B, T)",
                    font_size=24,
                    color=C_YELLOW,
                ).move_to([0.0, -2.45, 0.0])
                r_box = SurroundingRectangle(ready_txt, color=C_YELLOW, buff=0.14, stroke_width=1.8)
                self.play(
                    FadeIn(ready_txt, shift=UP * 0.10),
                    Create(r_box),
                    run_time=self.cue_time(0.82, lo=0.65, hi=1.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.45)
