"""Video 8 Part D (8:d1, 8:d2, 8:d3) — 3Blue1Brown Manim CE 0.22.1 scenes.

Step8D1 (8:d1): Build the vocab from the merges (4 chapters, 12 microbeats).
Step8D2 (8:d2): decode: from ids to text (4 chapters, 12 microbeats).
Step8D3 (8:d3): encode: merge the earliest learned pair first (4 chapters, 13 microbeats).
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
    DashedLine,
    FadeIn,
    FadeOut,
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
# Shared Sharp-Corner 3b1b Helpers for Part D
# ---------------------------------------------------------------------------
def _id_tile(
    id_tex: str,
    sub_str: str = "",
    color: str = C_BLUE,
    width: float = 0.92,
    height: float = 0.56,
    solid_fill: bool = False,
    font_size: int = 24,
) -> VGroup:
    """Sharp-corner token/byte tile with unified MathTex ID and optional byte/char sub-label.

    Uses crisp BLACK text automatically whenever solid_fill is True on yellow/gold fills.
    """
    is_bright = solid_fill and color in (C_YELLOW, C_GOLD, C_TEAL, C_GREEN)
    fill_col = color if solid_fill else lerp_hex("#000000", color, 0.14)
    txt_col = BLACK if is_bright else C_WHITE
    box = Rectangle(
        width=width,
        height=height,
        fill_color=fill_col,
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.8 if solid_fill else 1.5,
    )
    id_mob = MathTex(id_tex, font_size=font_size, color=txt_col)
    if id_mob.width > width - 0.10:
        id_mob.scale_to_fit_width(width - 0.10)
    id_mob.move_to(box.get_center())
    items = [box, id_mob]
    sub_mob = None
    if sub_str:
        sub_mob = Text(sub_str, font=FONT_MONO, font_size=15, color=C_SILVER)
        sub_mob.next_to(box, DOWN, buff=0.08)
        items.append(sub_mob)
    grp = VGroup(*items)
    grp.box = box
    grp.id_mob = id_mob
    grp.sub_mob = sub_mob
    return grp


def _vocab_entry(
    id_tex: str,
    bytes_str: str,
    note_str: str = "",
    color: str = C_BLUE,
    width: float = 5.40,
    height: float = 0.48,
    solid_id: bool = False,
) -> VGroup:
    """Sharp-corner vocab table row: [ ID | bytes | note ]."""
    bg = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, 0.11),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.4,
    )
    id_w = 1.05
    id_box = Rectangle(
        width=id_w,
        height=height,
        fill_color=color if solid_id else lerp_hex("#000000", color, 0.22),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.2,
    )
    id_box.align_to(bg, LEFT)
    id_txt_col = BLACK if (solid_id and color in (C_YELLOW, C_GOLD, C_TEAL, C_GREEN)) else (C_WHITE if solid_id else color)
    id_mob = MathTex(id_tex, font_size=23, color=id_txt_col).move_to(id_box.get_center())

    bytes_mob = Text(bytes_str, font=FONT_MONO, font_size=18, color=C_WHITE)
    bytes_mob.move_to(bg.get_left() + RIGHT * (id_w + 1.25))

    items = [bg, id_box, id_mob, bytes_mob]
    if note_str:
        note_mob = Text(note_str, font=FONT_SANS, font_size=14, color=C_SILVER)
        note_mob.align_to(bg.get_right() + LEFT * 0.18, RIGHT).set_y(bg.get_y())
        items.append(note_mob)
    grp = VGroup(*items)
    grp.bg = bg
    grp.id_box = id_box
    grp.id_mob = id_mob
    grp.bytes_mob = bytes_mob
    return grp


def _tree_node(
    id_tex: str,
    bytes_str: str,
    color: str = C_BLUE,
    width: float = 1.56,
    height: float = 0.62,
    solid_fill: bool = False,
) -> VGroup:
    """Sharp-corner binary merge tree node showing token ID and byte string."""
    is_bright = solid_fill and color in (C_YELLOW, C_GOLD, C_TEAL, C_GREEN)
    fill_col = color if solid_fill else lerp_hex("#000000", color, 0.16)
    id_col = BLACK if is_bright else color
    bytes_col = BLACK if is_bright else C_WHITE
    box = Rectangle(
        width=width,
        height=height,
        fill_color=fill_col,
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.8 if solid_fill else 1.5,
    )
    id_mob = MathTex(id_tex, font_size=22, color=id_col)
    b_mob = Text(bytes_str, font=FONT_MONO, font_size=14, color=bytes_col)
    inner = VGroup(id_mob, b_mob).arrange(DOWN, buff=0.04)
    if inner.width > width - 0.12:
        inner.scale_to_fit_width(width - 0.12)
    inner.move_to(box.get_center())
    grp = VGroup(box, id_mob, b_mob)
    grp.box = box
    return grp


def _pair_rank_row(
    pair_tex: str,
    rank_tex: str,
    color: str = C_GREY,
    winner: bool = False,
    width: float = 3.50,
    height: float = 0.44,
) -> VGroup:
    """Sharp-corner row showing a candidate pair and its merges.get(p, inf) rank."""
    is_bright = winner and color in (C_YELLOW, C_GOLD)
    fill_col = color if is_bright else lerp_hex("#000000", color, 0.18 if winner else 0.08)
    stroke_col = color if winner else C_DIM
    txt_col = BLACK if is_bright else (C_WHITE if winner else C_SILVER)
    rank_col = BLACK if is_bright else color

    box = Rectangle(
        width=width,
        height=height,
        fill_color=fill_col,
        fill_opacity=1.0,
        stroke_color=stroke_col,
        stroke_width=2.0 if winner else 1.1,
    )
    p_mob = MathTex(pair_tex, font_size=22, color=txt_col)
    p_mob.align_to(box.get_left() + RIGHT * 0.20, LEFT).set_y(box.get_y())
    arr = MathTex(r"\rightarrow", font_size=20, color=txt_col).move_to(box.get_center() + RIGHT * 0.15)
    r_mob = MathTex(rank_tex, font_size=22, color=rank_col)
    r_mob.align_to(box.get_right() + LEFT * 0.22, RIGHT).set_y(box.get_y())
    grp = VGroup(box, p_mob, arr, r_mob)
    grp.box = box
    return grp


# ===========================================================================
# SCENE 1: Step8D1 (8:d1) — Build the vocab from the merges
# ===========================================================================
class Step8D1(BeatScene):
    step_id = "8:d1"
    step_title = "Build the vocab from the merges"

    NARRATION = [
        # Chapter 1: Seed the Base 256 Bytes (3 cues)
        {
            "id": "d1_c1a_need",
            "narration": "Training gave us a dictionary of merge rules, but decoding needs a direct map from each token ID to its raw bytes.",
            "pause": 0.26,
        },
        {
            "id": "d1_c1b_seed",
            "narration": "We start by seeding the vocabulary with all two hundred fifty six single byte values from zero through two fifty five.",
            "pause": 0.28,
        },
        {
            "id": "d1_c1c_range",
            "narration": "For example, ID thirty two maps to a space byte, ninety seven to lowercase a, and one hundred four to lowercase h.",
            "pause": 0.32,
        },
        # Chapter 2: Replay Merges in Order (3 cues)
        {
            "id": "d1_c2a_rule",
            "narration": "Next we loop through every learned merge in insertion order and concatenate the byte strings of its two children.",
            "pause": 0.28,
        },
        {
            "id": "d1_c2b_first",
            "narration": "The first merge joins ninety seven and one hundred sixteen, so token two fifty six becomes the two byte string a t.",
            "pause": 0.28,
        },
        {
            "id": "d1_c2c_chain",
            "narration": "Then one hundred sixteen and one hundred four form token two fifty seven for t h, which immediately feeds into two fifty eight for t h e.",
            "pause": 0.32,
        },
        # Chapter 3: Merge Dependency Tree (3 cues)
        {
            "id": "d1_c3a_tree",
            "narration": "Each higher token sits at the root of a binary merge tree whose leaves are always raw UTF eight bytes.",
            "pause": 0.28,
        },
        {
            "id": "d1_c3b_sat_o",
            "narration": "Follow token two sixty five all the way down: two sixty four plus o unfolds into s plus two sixty, and finally five raw bytes spelling s a t space o.",
            "pause": 0.32,
        },
        {
            "id": "d1_c3c_order",
            "narration": "Python dictionaries preserve insertion order, which guarantees both child IDs are already present before any parent is constructed.",
            "pause": 0.34,
        },
        # Chapter 4: Complete 266-Token Table (3 cues)
        {
            "id": "d1_c4a_size",
            "narration": "After all ten merges finish, the vocabulary holds two hundred sixty six entries: two hundred fifty six raw bytes plus ten merged chunks.",
            "pause": 0.28,
        },
        {
            "id": "d1_c4b_lookup",
            "narration": "Every token ID now resolves in constant time to its exact byte sequence with zero tree traversal at decode time.",
            "pause": 0.28,
        },
        {
            "id": "d1_c4c_ready",
            "narration": "With this flat byte table built once up front, turning any token sequence back into text becomes a single fast lookup.",
            "pause": 0.42,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Seed the Base 256 Bytes
        # -------------------------------------------------------------------
        with self.chapter(
            "Seed the Base 256 Bytes",
            "Initialize vocab[idx] = bytes([idx]) for every single byte 0..255.",
            slug="ch1_seed_bytes",
        ):
            with self.microbeat("d1_c1a_need"):
                hdr1 = MathTex(r"\texttt{vocab}: \text{token ID} \rightarrow \text{raw UTF-8 bytes}", font_size=32, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.48))
                self.set_shape_badge(r"\text{int} \rightarrow \text{bytes}", color=C_GREY, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                left_box = Rectangle(
                    width=4.40,
                    height=2.20,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.6,
                ).move_to([-3.45, 0.65, 0.0])
                left_t = Text("merges  (pair -> id)", font=FONT_MONO, font_size=18, color=C_GOLD).move_to([-3.45, 1.38, 0.0])
                left_lines = VGroup(
                    MathTex(r"(97, 116) \rightarrow 256", font_size=23, color=C_WHITE),
                    MathTex(r"(116, 104) \rightarrow 257", font_size=23, color=C_WHITE),
                    MathTex(r"(257, 101) \rightarrow 258", font_size=23, color=C_WHITE),
                ).arrange(DOWN, buff=0.14).move_to([-3.45, 0.35, 0.0])
                merges_card = VGroup(left_box, left_t, left_lines)

                mid_arr = Arrow([-1.05, 0.65, 0.0], [0.75, 0.65, 0.0], color=C_TEAL, stroke_width=3.0, buff=0.0)
                mid_lbl = Text("build once", font=FONT_SANS, font_size=16, color=C_TEAL).next_to(mid_arr, UP, buff=0.10)

                right_box = Rectangle(
                    width=4.40,
                    height=2.20,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.6,
                ).move_to([3.15, 0.65, 0.0])
                right_t = Text("vocab  (id -> bytes)", font=FONT_MONO, font_size=18, color=C_BLUE).move_to([3.15, 1.38, 0.0])
                right_q = MathTex(r"\text{idx} \mapsto \texttt{b'...'}", font_size=28, color=C_SILVER).move_to([3.15, 0.45, 0.0])
                vocab_card = VGroup(right_box, right_t, right_q)

                self.play(
                    FadeIn(merges_card, shift=RIGHT * 0.12),
                    Create(mid_arr),
                    FadeIn(mid_lbl),
                    FadeIn(vocab_card, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.84, lo=1.10, hi=5.80, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d1_c1b_seed"):
                seed_eq = MathTex(
                    r"\texttt{vocab} = \{\, \text{idx} : \texttt{bytes([idx])} \;\text{for idx in } 0..255 \,\}",
                    font_size=27,
                    color=C_BLUE,
                ).move_to([0.0, 2.28, 0.0])

                # Compact 0..255 byte range bar
                bar_bg = Rectangle(
                    width=11.40,
                    height=0.58,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.16),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.6,
                ).move_to([0.0, 1.25, 0.0])
                bar_ticks = VGroup()
                for k in range(1, 16):
                    tx = -5.70 + k * (11.40 / 16.0)
                    bar_ticks.add(Line([tx, 0.96, 0.0], [tx, 1.54, 0.0], color=C_BLUE, stroke_width=0.7, stroke_opacity=0.45))
                bar_lbl = MathTex(r"0,\; 1,\; 2,\; \dots,\; 255 \quad (256\text{ base bytes})", font_size=24, color=C_WHITE).move_to(bar_bg.get_center())
                byte_strip = VGroup(bar_bg, bar_ticks, bar_lbl)

                self.play(
                    FadeOut(VGroup(merges_card, mid_arr, mid_lbl, vocab_card)),
                    FadeIn(seed_eq, shift=DOWN * 0.10),
                    GrowFromEdge(bar_bg, LEFT),
                    FadeIn(bar_ticks),
                    FadeIn(bar_lbl),
                    run_time=self.cue_time(0.84, lo=1.10, hi=5.80, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d1_c1c_range"):
                sample_rows = VGroup(
                    _vocab_entry("0", "b'\\x00'", "null byte", C_GREY, width=5.50, height=0.46),
                    _vocab_entry("32", "b' '", "ASCII space", C_TEAL, width=5.50, height=0.46),
                    _vocab_entry("97", "b'a'", "lowercase a", C_BLUE, width=5.50, height=0.46),
                    _vocab_entry("104", "b'h'", "lowercase h", C_BLUE, width=5.50, height=0.46),
                    _vocab_entry("116", "b't'", "lowercase t", C_BLUE, width=5.50, height=0.46),
                    _vocab_entry("255", "b'\\xff'", "max single byte", C_GREY, width=5.50, height=0.46),
                )
                left_col = VGroup(*sample_rows[:3]).arrange(DOWN, buff=0.14).move_to([-2.95, -0.95, 0.0])
                right_col = VGroup(*sample_rows[3:]).arrange(DOWN, buff=0.14).move_to([2.95, -0.95, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(r, shift=DOWN * 0.12) for r in sample_rows], lag_ratio=0.12),
                    run_time=self.cue_time(0.84, lo=1.20, hi=6.20, leave=0.35),
                    rate_func=smooth,
                )

            ch1_group = VGroup(seed_eq, byte_strip, left_col, right_col)

        # -------------------------------------------------------------------
        # CHAPTER 2: Replay Merges in Order
        # -------------------------------------------------------------------
        with self.chapter(
            "Replay Merges in Order",
            "Each merged token concatenates the bytes of its two child IDs: vocab[idx] = vocab[p0] + vocab[p1].",
            slug="ch2_replay_merges",
        ):
            with self.microbeat("d1_c2a_rule"):
                hdr2 = MathTex(r"\texttt{vocab[idx]} = \texttt{vocab[}p_0\texttt{]} + \texttt{vocab[}p_1\texttt{]}", font_size=33, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.20, lo=0.22, hi=0.42))
                self.set_shape_badge(r"\text{insertion order}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.18, lo=0.20, hi=0.35), rate_func=smooth)

                loop_banner = Rectangle(
                    width=11.40,
                    height=0.64,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.5,
                ).move_to([0.0, 2.25, 0.0])
                loop_code = Text(
                    "for (p0, p1), idx in merges.items():  vocab[idx] = vocab[p0] + vocab[p1]",
                    font=FONT_MONO,
                    font_size=16,
                    color=C_WHITE,
                ).move_to(loop_banner.get_center())
                if loop_code.width > loop_banner.width - 0.45:
                    loop_code.scale_to_fit_width(loop_banner.width - 0.45)
                loop_grp = VGroup(loop_banner, loop_code)

                self.play(
                    FadeIn(loop_grp, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.82, lo=0.90, hi=5.00, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d1_c2b_first"):
                # Row 1: 97 (b'a') + 116 (b't') -> 256 (b'at')
                n97 = _tree_node("97", "b'a'", C_BLUE, width=1.45, height=0.62).move_to([-4.20, 0.85, 0.0])
                plus1 = MathTex("+", font_size=30, color=C_SILVER).move_to([-3.05, 0.85, 0.0])
                n116a = _tree_node("116", "b't'", C_BLUE, width=1.45, height=0.62).move_to([-1.90, 0.85, 0.0])
                arr1 = Arrow([-0.98, 0.85, 0.0], [0.35, 0.85, 0.0], color=C_GOLD, stroke_width=2.6, buff=0.0)
                n256 = _tree_node("256", "b'at'", C_GOLD, width=1.80, height=0.64, solid_fill=True).move_to([1.50, 0.85, 0.0])
                tag1 = Text("merge #1", font=FONT_SANS, font_size=16, color=C_GOLD).next_to(n256, RIGHT, buff=0.35)
                row1 = VGroup(n97, plus1, n116a, arr1, n256, tag1)

                self.play(
                    FadeIn(n97, shift=DOWN * 0.08),
                    FadeIn(plus1),
                    FadeIn(n116a, shift=DOWN * 0.08),
                    Create(arr1),
                    FadeIn(n256, shift=LEFT * 0.12),
                    FadeIn(tag1),
                    run_time=self.cue_time(0.84, lo=1.20, hi=5.80, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d1_c2c_chain"):
                # Row 2: 116 (b't') + 104 (b'h') -> 257 (b'th')
                n116b = _tree_node("116", "b't'", C_BLUE, width=1.45, height=0.62).move_to([-4.20, -0.35, 0.0])
                plus2 = MathTex("+", font_size=30, color=C_SILVER).move_to([-3.05, -0.35, 0.0])
                n104 = _tree_node("104", "b'h'", C_BLUE, width=1.45, height=0.62).move_to([-1.90, -0.35, 0.0])
                arr2 = Arrow([-0.98, -0.35, 0.0], [0.35, -0.35, 0.0], color=C_TEAL, stroke_width=2.6, buff=0.0)
                n257 = _tree_node("257", "b'th'", C_TEAL, width=1.80, height=0.64, solid_fill=True).move_to([1.50, -0.35, 0.0])
                tag2 = Text("merge #2", font=FONT_SANS, font_size=16, color=C_TEAL).next_to(n257, RIGHT, buff=0.35)
                row2 = VGroup(n116b, plus2, n104, arr2, n257, tag2)

                # Row 3: 257 (b'th') + 101 (b'e') -> 258 (b'the')
                n257_ref = _tree_node("257", "b'th'", C_TEAL, width=1.45, height=0.62).move_to([-4.20, -1.65, 0.0])
                plus3 = MathTex("+", font_size=30, color=C_SILVER).move_to([-3.05, -1.65, 0.0])
                n101 = _tree_node("101", "b'e'", C_BLUE, width=1.45, height=0.62).move_to([-1.90, -1.65, 0.0])
                arr3 = Arrow([-0.98, -1.65, 0.0], [0.35, -1.65, 0.0], color=C_YELLOW, stroke_width=2.6, buff=0.0)
                n258 = _tree_node("258", "b'the'", C_YELLOW, width=1.80, height=0.64, solid_fill=True).move_to([1.50, -1.65, 0.0])
                tag3 = Text("reuses 257!", font=FONT_SANS, font_size=16, color=C_YELLOW).next_to(n258, RIGHT, buff=0.35)
                row3 = VGroup(n257_ref, plus3, n101, arr3, n258, tag3)

                # Dashed dependency connector from n257 down-left to n257_ref
                dep_line = DashedLine(
                    n257.get_bottom() + DOWN * 0.04,
                    n257_ref.get_top() + UP * 0.04,
                    color=C_TEAL,
                    stroke_width=2.0,
                    dash_length=0.10,
                )

                self.play(
                    FadeIn(row2, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.42, lo=0.65, hi=3.20, leave=0.35),
                    rate_func=smooth,
                )
                self.play(
                    Create(dep_line),
                    FadeIn(row3, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.84, lo=0.90, hi=4.40, leave=0.35),
                    rate_func=smooth,
                )

            ch2_group = VGroup(loop_grp, row1, row2, dep_line, row3)

        # -------------------------------------------------------------------
        # CHAPTER 3: Merge Dependency Tree
        # -------------------------------------------------------------------
        with self.chapter(
            "Merge Dependency Tree",
            "Every merged token unfolds into a binary tree whose leaves are single UTF-8 bytes.",
            slug="ch3_merge_tree",
        ):
            with self.microbeat("d1_c3a_tree"):
                hdr3 = MathTex(r"\text{Binary Merge Tree for Token } 265", font_size=33, color=C_GOLD)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.20, lo=0.22, hi=0.42))
                self.set_shape_badge(r"265 \rightarrow \texttt{b'sat o'}", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.18, lo=0.20, hi=0.35), rate_func=smooth)

                # Build full tree for 265 = (264, 111), 264 = (115, 260), 260 = (256, 32), 256 = (97, 116)
                t265 = _tree_node("265", "b'sat o'", C_YELLOW, width=1.80, height=0.62, solid_fill=True).move_to([0.0, 2.15, 0.0])
                t264 = _tree_node("264", "b'sat '", C_GOLD, width=1.68, height=0.58).move_to([-2.15, 0.95, 0.0])
                t111 = _tree_node("111", "b'o'", C_BLUE, width=1.35, height=0.58).move_to([2.45, 0.95, 0.0])

                t115 = _tree_node("115", "b's'", C_BLUE, width=1.35, height=0.58).move_to([-4.25, -0.25, 0.0])
                t260 = _tree_node("260", "b'at '", C_TEAL, width=1.62, height=0.58).move_to([-0.25, -0.25, 0.0])

                t256 = _tree_node("256", "b'at'", C_TEAL, width=1.50, height=0.58).move_to([-1.65, -1.45, 0.0])
                t32 = _tree_node("32", "b' '", C_BLUE, width=1.30, height=0.58).move_to([1.35, -1.45, 0.0])

                t97 = _tree_node("97", "b'a'", C_BLUE, width=1.30, height=0.56).move_to([-3.05, -2.60, 0.0])
                t116 = _tree_node("116", "b't'", C_BLUE, width=1.30, height=0.56).move_to([-0.25, -2.60, 0.0])

                edges_lvl1 = VGroup(
                    Line(t265.get_bottom(), t264.get_top(), color=C_GOLD, stroke_width=1.8),
                    Line(t265.get_bottom(), t111.get_top(), color=C_BLUE, stroke_width=1.8),
                )
                edges_lvl2 = VGroup(
                    Line(t264.get_bottom(), t115.get_top(), color=C_BLUE, stroke_width=1.8),
                    Line(t264.get_bottom(), t260.get_top(), color=C_TEAL, stroke_width=1.8),
                )
                edges_lvl3 = VGroup(
                    Line(t260.get_bottom(), t256.get_top(), color=C_TEAL, stroke_width=1.8),
                    Line(t260.get_bottom(), t32.get_top(), color=C_BLUE, stroke_width=1.8),
                )
                edges_lvl4 = VGroup(
                    Line(t256.get_bottom(), t97.get_top(), color=C_BLUE, stroke_width=1.8),
                    Line(t256.get_bottom(), t116.get_top(), color=C_BLUE, stroke_width=1.8),
                )

                self.play(
                    FadeIn(t265, shift=DOWN * 0.12),
                    Create(edges_lvl1),
                    FadeIn(t264, shift=DOWN * 0.10),
                    FadeIn(t111, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.82, lo=1.00, hi=5.20, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d1_c3b_sat_o"):
                self.play(
                    Create(edges_lvl2),
                    FadeIn(t115, shift=DOWN * 0.10),
                    FadeIn(t260, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.42, lo=0.65, hi=3.80, leave=0.35),
                    rate_func=smooth,
                )
                self.play(
                    Create(edges_lvl3),
                    FadeIn(t256, shift=DOWN * 0.10),
                    FadeIn(t32, shift=DOWN * 0.10),
                    Create(edges_lvl4),
                    FadeIn(t97, shift=DOWN * 0.10),
                    FadeIn(t116, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.84, lo=0.90, hi=5.20, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d1_c3c_order"):
                order_box = Rectangle(
                    width=3.80,
                    height=2.35,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.5,
                ).move_to([4.15, -1.25, 0.0])
                order_t = Text("Build order (bottom-up)", font=FONT_SANS, font_size=16, color=C_GREEN).move_to([4.15, -0.45, 0.0])
                order_steps = VGroup(
                    MathTex(r"0..255 \;\text{(all leaves)}", font_size=20, color=C_BLUE),
                    MathTex(r"\rightarrow 256 \;\text{(\texttt{b'at'})}", font_size=20, color=C_TEAL),
                    MathTex(r"\rightarrow 260 \;\text{(\texttt{b'at '})}", font_size=20, color=C_TEAL),
                    MathTex(r"\rightarrow 264 \rightarrow 265", font_size=20, color=C_YELLOW),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([4.15, -1.48, 0.0])
                order_card = VGroup(order_box, order_t, order_steps)

                self.play(
                    FadeIn(order_card, shift=LEFT * 0.14),
                    LaggedStart(
                        ShowPassingFlash(SurroundingRectangle(t256, color=C_YELLOW, buff=0.04, stroke_width=2.6), time_width=0.5),
                        ShowPassingFlash(SurroundingRectangle(t260, color=C_YELLOW, buff=0.04, stroke_width=2.6), time_width=0.5),
                        ShowPassingFlash(SurroundingRectangle(t264, color=C_YELLOW, buff=0.04, stroke_width=2.6), time_width=0.5),
                        ShowPassingFlash(SurroundingRectangle(t265, color=C_GREEN, buff=0.04, stroke_width=2.8), time_width=0.5),
                        lag_ratio=0.22,
                    ),
                    run_time=self.cue_time(0.84, lo=1.20, hi=6.60, leave=0.35),
                    rate_func=smooth,
                )

            ch3_group = VGroup(
                t265, t264, t111, t115, t260, t256, t32, t97, t116,
                edges_lvl1, edges_lvl2, edges_lvl3, edges_lvl4, order_card,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Complete 266-Token Table
        # -------------------------------------------------------------------
        with self.chapter(
            "Complete 266-Token Table",
            "All 256 raw bytes and 10 merged tokens live in one flat O(1) lookup dictionary.",
            slug="ch4_complete_table",
        ):
            with self.microbeat("d1_c4a_size"):
                hdr4 = MathTex(r"\text{Flat Vocabulary Table: } 256 + 10 = 266\text{ tokens}", font_size=33, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.20, lo=0.22, hi=0.42))
                self.set_shape_badge(r"\text{len(vocab)} = 266", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                self.play(FadeOut(ch3_group), run_time=self.cue_time(0.18, lo=0.20, hi=0.35), rate_func=smooth)

                # Two-segment bar: 0..255 (blue) + 256..265 (gold)
                base_bar = Rectangle(
                    width=8.60,
                    height=0.68,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.25),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.8,
                ).move_to([-1.40, 1.95, 0.0])
                base_lbl = MathTex(r"0 \dots 255 \quad (256\text{ single bytes})", font_size=24, color=C_WHITE).move_to(base_bar.get_center())

                merged_bar = Rectangle(
                    width=2.80,
                    height=0.68,
                    fill_color=C_GOLD,
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.8,
                ).next_to(base_bar, RIGHT, buff=0.06)
                merged_lbl = MathTex(r"256 \dots 265", font_size=23, color=BLACK).move_to(merged_bar.get_center())
                merged_sub = Text("10 merged tokens", font=FONT_SANS, font_size=14, color=C_GOLD).next_to(merged_bar, DOWN, buff=0.10)

                bar_grp = VGroup(base_bar, base_lbl, merged_bar, merged_lbl, merged_sub)
                self.play(
                    GrowFromEdge(base_bar, LEFT),
                    FadeIn(base_lbl),
                    GrowFromEdge(merged_bar, LEFT),
                    FadeIn(merged_lbl),
                    FadeIn(merged_sub),
                    run_time=self.cue_time(0.84, lo=1.10, hi=6.80, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d1_c4b_lookup"):
                lookups = VGroup(
                    _vocab_entry("104", "b'h'", "O(1) base byte", C_BLUE, width=8.20, height=0.52),
                    _vocab_entry("256", "b'at'", "O(1) first merge", C_TEAL, width=8.20, height=0.52),
                    _vocab_entry("265", "b'sat o'", "O(1) deep merge", C_GOLD, width=8.20, height=0.52, solid_id=True),
                ).arrange(DOWN, buff=0.18).move_to([0.0, -0.35, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(r, shift=DOWN * 0.12) for r in lookups], lag_ratio=0.18),
                    run_time=self.cue_time(0.84, lo=1.10, hi=6.20, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d1_c4c_ready"):
                ready_bg = Rectangle(
                    width=10.60,
                    height=0.70,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.8,
                ).move_to([0.0, -2.42, 0.0])
                ready_txt = Text(
                    "Built once in insertion order  |  Ready for instant O(1) decode",
                    font=FONT_SANS,
                    font_size=19,
                    color=C_WHITE,
                ).move_to(ready_bg.get_center())
                ready_banner = VGroup(ready_bg, ready_txt)

                self.play(
                    FadeIn(ready_banner, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(lookups[2], color=C_YELLOW, buff=0.04, stroke_width=2.6), time_width=0.55),
                    run_time=self.cue_time(0.84, lo=1.10, hi=6.20, leave=0.35),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 2: Step8D2 (8:d2) — decode: from ids to text
# ===========================================================================
class Step8D2(BeatScene):
    step_id = "8:d2"
    step_title = "decode: from ids to text"

    NARRATION = [
        # Chapter 1: Lookup and Concatenate Bytes (3 cues)
        {
            "id": "d2_c1a_ids",
            "narration": "Decoding reverses tokenization by taking a list of integer token IDs and recovering a readable Python string.",
            "pause": 0.26,
        },
        {
            "id": "d2_c1b_lookup",
            "narration": "First we look up each integer ID in the vocabulary table to fetch its raw byte chunk.",
            "pause": 0.26,
        },
        {
            "id": "d2_c1c_join",
            "narration": "For example, IDs two sixty three and two sixty four map to cat space and sat space, which join into one flat byte stream.",
            "pause": 0.32,
        },
        # Chapter 2: Decode UTF-8 to Text (3 cues)
        {
            "id": "d2_c2a_utf8",
            "narration": "Next we call decode with UTF eight on the joined bytes, not on each token individually.",
            "pause": 0.26,
        },
        {
            "id": "d2_c2b_multi",
            "narration": "Joining first is essential because a single three byte Korean syllable or four byte emoji can be split across neighboring tokens.",
            "pause": 0.30,
        },
        {
            "id": "d2_c2c_string",
            "narration": "Once assembled, UTF eight reads the byte boundaries cleanly and returns the exact original string.",
            "pause": 0.32,
        },
        # Chapter 3: The Invalid UTF-8 Hazard (3 cues)
        {
            "id": "d2_c3a_llm",
            "narration": "There is a subtle catch: a language model outputs arbitrary token IDs, and not every byte sequence is valid UTF eight.",
            "pause": 0.28,
        },
        {
            "id": "d2_c3b_lone128",
            "narration": "Take the lone byte one hundred twenty eight, whose binary starts with one zero, marking it as a continuation byte with no lead byte.",
            "pause": 0.30,
        },
        {
            "id": "d2_c3c_crash",
            "narration": "With Python's default strict error mode, decoding byte one hundred twenty eight immediately throws a Unicode decode error and crashes.",
            "pause": 0.34,
        },
        # Chapter 4: Safe Fallback with errors="replace" (3 cues)
        {
            "id": "d2_c4a_replace",
            "narration": "Passing errors equals replace tells UTF eight to swap any malformed byte with the Unicode replacement character instead of crashing.",
            "pause": 0.28,
        },
        {
            "id": "d2_c4b_fffd",
            "narration": "Now token one hundred twenty eight decodes safely to U plus F F F D, the familiar diamond question mark symbol.",
            "pause": 0.30,
        },
        {
            "id": "d2_c4c_summary",
            "narration": "Just two lines of code, join the vocab bytes and decode with replace, make our tokenizer decode any token list reliably.",
            "pause": 0.42,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Lookup and Concatenate Bytes
        # -------------------------------------------------------------------
        with self.chapter(
            "Lookup and Concatenate Bytes",
            "Map each token ID through vocab[idx] and concatenate with b\"\".join(...).",
            slug="ch1_lookup_join",
        ):
            with self.microbeat("d2_c1a_ids"):
                hdr1 = MathTex(r"\texttt{decode(ids)}: \text{list[int]} \rightarrow \text{str}", font_size=33, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\texttt{b''.join(vocab[i])}", color=C_GREY, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                ids_lbl = Text("Input token IDs:", font=FONT_SANS, font_size=18, color=C_SILVER).move_to([-4.15, 1.95, 0.0])
                t263 = _id_tile("263", color=C_BLUE, width=1.45, height=0.64, font_size=28).move_to([-1.25, 1.95, 0.0])
                t264 = _id_tile("264", color=C_TEAL, width=1.45, height=0.64, font_size=28).move_to([1.25, 1.95, 0.0])
                br_l = MathTex("[", font_size=46, color=C_SILVER).next_to(t263, LEFT, buff=0.18)
                comma = MathTex(",", font_size=38, color=C_SILVER).move_to([0.0, 1.82, 0.0])
                br_r = MathTex("]", font_size=46, color=C_SILVER).next_to(t264, RIGHT, buff=0.18)
                ids_row = VGroup(ids_lbl, br_l, t263, comma, t264, br_r)

                self.play(
                    FadeIn(ids_row, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.84, lo=1.00, hi=5.80, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d2_c1b_lookup"):
                arr_l = Arrow(t263.get_bottom() + DOWN * 0.05, [-1.25, 0.58, 0.0], color=C_BLUE, stroke_width=2.6, buff=0.0)
                arr_r = Arrow(t264.get_bottom() + DOWN * 0.05, [1.25, 0.58, 0.0], color=C_TEAL, stroke_width=2.6, buff=0.0)
                lk_l = Text("vocab[263]", font=FONT_MONO, font_size=14, color=C_BLUE).next_to(arr_l, LEFT, buff=0.14)
                lk_r = Text("vocab[264]", font=FONT_MONO, font_size=14, color=C_TEAL).next_to(arr_r, RIGHT, buff=0.14)

                b_cat = Rectangle(
                    width=2.10,
                    height=0.64,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.18),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.6,
                ).move_to([-1.25, 0.18, 0.0])
                b_cat_t = Text("b'cat '", font=FONT_MONO, font_size=21, color=C_WHITE).move_to(b_cat.get_center())

                b_sat = Rectangle(
                    width=2.10,
                    height=0.64,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.18),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.6,
                ).move_to([1.25, 0.18, 0.0])
                b_sat_t = Text("b'sat '", font=FONT_MONO, font_size=21, color=C_WHITE).move_to(b_sat.get_center())

                chunks_grp = VGroup(arr_l, arr_r, lk_l, lk_r, b_cat, b_cat_t, b_sat, b_sat_t)
                self.play(
                    Create(arr_l), Create(arr_r),
                    FadeIn(lk_l), FadeIn(lk_r),
                    FadeIn(VGroup(b_cat, b_cat_t), shift=DOWN * 0.12),
                    FadeIn(VGroup(b_sat, b_sat_t), shift=DOWN * 0.12),
                    run_time=self.cue_time(0.84, lo=1.10, hi=4.40, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d2_c1c_join"):
                j_arr_l = Arrow(b_cat.get_bottom() + DOWN * 0.04, [-0.55, -1.18, 0.0], color=C_GOLD, stroke_width=2.4, buff=0.0)
                j_arr_r = Arrow(b_sat.get_bottom() + DOWN * 0.04, [0.55, -1.18, 0.0], color=C_GOLD, stroke_width=2.4, buff=0.0)
                j_lbl = Text('b"".join(...)', font=FONT_MONO, font_size=16, color=C_GOLD).move_to([2.35, -0.68, 0.0])

                joined_box = Rectangle(
                    width=4.60,
                    height=0.70,
                    fill_color=C_GOLD,
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.8,
                ).move_to([0.0, -1.62, 0.0])
                joined_txt = Text("b'cat sat '", font=FONT_MONO, font_size=24, color=BLACK).move_to(joined_box.get_center())
                joined_sub = Text("8 contiguous bytes ready for UTF-8 decode", font=FONT_SANS, font_size=16, color=C_SILVER).next_to(joined_box, DOWN, buff=0.18)

                join_grp = VGroup(j_arr_l, j_arr_r, j_lbl, joined_box, joined_txt, joined_sub)
                self.play(
                    Create(j_arr_l), Create(j_arr_r), FadeIn(j_lbl),
                    FadeIn(VGroup(joined_box, joined_txt), shift=DOWN * 0.10),
                    FadeIn(joined_sub),
                    run_time=self.cue_time(0.84, lo=1.20, hi=6.40, leave=0.35),
                    rate_func=smooth,
                )

            ch1_group = VGroup(ids_row, chunks_grp, join_grp)

        # -------------------------------------------------------------------
        # CHAPTER 2: Decode UTF-8 to Text
        # -------------------------------------------------------------------
        with self.chapter(
            "Decode UTF-8 to Text",
            "Join bytes before calling .decode('utf-8') so multi-byte characters stay intact.",
            slug="ch2_utf8_decode",
        ):
            with self.microbeat("d2_c2a_utf8"):
                hdr2 = MathTex(r"\text{Join First, Then } \texttt{.decode('utf-8')}", font_size=33, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.20, lo=0.22, hi=0.42))
                self.set_shape_badge(r"\text{multi-byte safe}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.18, lo=0.20, hi=0.35), rate_func=smooth)

                # Show two-step pipeline box at top
                pipe_b1 = Rectangle(width=3.60, height=0.62, fill_color=lerp_hex("#000000", C_BLUE, 0.14), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.5).move_to([-2.40, 2.15, 0.0])
                pipe_t1 = Text('1. b"".join(bytes)', font=FONT_MONO, font_size=17, color=C_WHITE).move_to(pipe_b1.get_center())
                pipe_arr = Arrow([-0.52, 2.15, 0.0], [0.52, 2.15, 0.0], color=C_TEAL, stroke_width=2.6, buff=0.0)
                pipe_b2 = Rectangle(width=3.60, height=0.62, fill_color=lerp_hex("#000000", C_TEAL, 0.16), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.5).move_to([2.40, 2.15, 0.0])
                pipe_t2 = Text('2. .decode("utf-8")', font=FONT_MONO, font_size=17, color=C_WHITE).move_to(pipe_b2.get_center())
                pipe_grp = VGroup(pipe_b1, pipe_t1, pipe_arr, pipe_b2, pipe_t2)

                self.play(
                    FadeIn(pipe_grp, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.82, lo=0.90, hi=4.50, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d2_c2b_multi"):
                # Show 3-byte Korean syllable split across two tokens: [236, 149] and [136]
                split_title = Text("3-byte Korean syllable split across 2 tokens:", font=FONT_SANS, font_size=18, color=C_SILVER).move_to([0.0, 1.15, 0.0])

                tok_a = Rectangle(width=2.55, height=0.72, fill_color=lerp_hex("#000000", C_PURPLE, 0.18), fill_opacity=1.0, stroke_color=C_PURPLE, stroke_width=1.6).move_to([-2.10, 0.30, 0.0])
                tok_a_t = Text("b'\\xec\\x95'", font=FONT_MONO, font_size=20, color=C_WHITE).move_to(tok_a.get_center())
                tok_a_sub = MathTex(r"236,\; 149", font_size=20, color=C_PURPLE).next_to(tok_a, UP, buff=0.08)

                tok_b = Rectangle(width=1.65, height=0.72, fill_color=lerp_hex("#000000", C_PURPLE, 0.18), fill_opacity=1.0, stroke_color=C_PURPLE, stroke_width=1.6).move_to([1.55, 0.30, 0.0])
                tok_b_t = Text("b'\\x88'", font=FONT_MONO, font_size=20, color=C_WHITE).move_to(tok_b.get_center())
                tok_b_sub = MathTex(r"136", font_size=20, color=C_PURPLE).next_to(tok_b, UP, buff=0.08)

                plus_s = MathTex("+", font_size=30, color=C_SILVER).move_to([-0.05, 0.30, 0.0])
                warn_s = Text("Neither token alone is valid UTF-8!", font=FONT_SANS, font_size=16, color=C_GOLD).move_to([0.0, -0.45, 0.0])
                split_grp = VGroup(split_title, tok_a, tok_a_t, tok_a_sub, plus_s, tok_b, tok_b_t, tok_b_sub, warn_s)

                self.play(
                    FadeIn(split_title),
                    FadeIn(VGroup(tok_a, tok_a_t, tok_a_sub), shift=RIGHT * 0.12),
                    FadeIn(plus_s),
                    FadeIn(VGroup(tok_b, tok_b_t, tok_b_sub), shift=LEFT * 0.12),
                    FadeIn(warn_s, shift=UP * 0.06),
                    run_time=self.cue_time(0.84, lo=1.10, hi=6.40, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d2_c2c_string"):
                down_arr = Arrow([0.0, -0.72, 0.0], [0.0, -1.45, 0.0], color=C_GREEN, stroke_width=2.8, buff=0.0)
                joined3 = Rectangle(width=3.60, height=0.68, fill_color=lerp_hex("#000000", C_TEAL, 0.18), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.6).move_to([-2.40, -1.95, 0.0])
                joined3_t = Text("b'\\xec\\x95\\x88'", font=FONT_MONO, font_size=20, color=C_WHITE).move_to(joined3.get_center())

                dec_arr = Arrow([-0.50, -1.95, 0.0], [0.75, -1.95, 0.0], color=C_GREEN, stroke_width=2.8, buff=0.0)
                dec_lbl = Text("UTF-8", font=FONT_SANS, font_size=15, color=C_GREEN).next_to(dec_arr, UP, buff=0.08)

                out_box = Rectangle(width=3.90, height=0.68, fill_color=C_GREEN, fill_opacity=1.0, stroke_color=C_GREEN, stroke_width=1.8).move_to([2.80, -1.95, 0.0])
                out_txt = Text("U+C548  (valid syllable)", font=FONT_MONO, font_size=17, color=BLACK).move_to(out_box.get_center())

                res_grp = VGroup(down_arr, joined3, joined3_t, dec_arr, dec_lbl, out_box, out_txt)
                self.play(
                    Create(down_arr),
                    FadeIn(VGroup(joined3, joined3_t), shift=DOWN * 0.10),
                    Create(dec_arr), FadeIn(dec_lbl),
                    FadeIn(VGroup(out_box, out_txt), shift=LEFT * 0.12),
                    run_time=self.cue_time(0.84, lo=1.10, hi=5.40, leave=0.35),
                    rate_func=smooth,
                )

            ch2_group = VGroup(pipe_grp, split_grp, res_grp)

        # -------------------------------------------------------------------
        # CHAPTER 3: The Invalid UTF-8 Hazard
        # -------------------------------------------------------------------
        with self.chapter(
            "The Invalid UTF-8 Hazard",
            "An LLM can emit lone continuation bytes like 128 (0x80) that crash strict UTF-8.",
            slug="ch3_invalid_utf8",
        ):
            with self.microbeat("d2_c3a_llm"):
                hdr3 = MathTex(r"\text{Hazard: Arbitrary Token IDs } \neq \text{ Valid UTF-8}", font_size=33, color=C_RED)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.20, lo=0.22, hi=0.42))
                self.set_shape_badge(r"\text{id } 128 = \texttt{0x80}", color=C_RED, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.18, lo=0.20, hi=0.35), rate_func=smooth)

                llm_box = Rectangle(width=3.00, height=0.72, fill_color=lerp_hex("#000000", C_BLUE, 0.14), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.6).move_to([-2.15, 1.75, 0.0])
                llm_t = Text("LLM samples ID", font=FONT_SANS, font_size=18, color=C_WHITE).move_to(llm_box.get_center())
                llm_arr = Arrow([-0.55, 1.75, 0.0], [0.85, 1.75, 0.0], color=C_RED, stroke_width=2.8, buff=0.0)
                tok128 = _id_tile("128", "b'\\x80'", color=C_RED, width=1.65, height=0.72, font_size=28).move_to([1.85, 1.75, 0.0])
                llm_note = Text("Valid token ID in 0..255, invalid alone in UTF-8", font=FONT_SANS, font_size=17, color=C_SILVER).move_to([0.0, 0.65, 0.0])
                llm_grp = VGroup(llm_box, llm_t, llm_arr, tok128, llm_note)

                self.play(
                    FadeIn(VGroup(llm_box, llm_t)),
                    Create(llm_arr),
                    FadeIn(tok128, shift=LEFT * 0.12),
                    FadeIn(llm_note, shift=UP * 0.06),
                    run_time=self.cue_time(0.84, lo=1.00, hi=6.40, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d2_c3b_lone128"):
                # 8-bit binary breakdown of 128 = 10000000
                bits = list("10000000")
                bit_tiles = VGroup()
                for i, b in enumerate(bits):
                    is_prefix = i < 2
                    col = C_RED if is_prefix else C_GREY
                    box = Rectangle(
                        width=0.62,
                        height=0.64,
                        fill_color=lerp_hex("#000000", col, 0.28 if is_prefix else 0.10),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.8 if is_prefix else 1.1,
                    )
                    lbl = MathTex(b, font_size=28, color=C_WHITE if is_prefix else C_SILVER).move_to(box.get_center())
                    bit_tiles.add(VGroup(box, lbl))
                bit_tiles.arrange(RIGHT, buff=0.08).move_to([0.0, -0.35, 0.0])

                prefix_rect = SurroundingRectangle(VGroup(bit_tiles[0], bit_tiles[1]), color=C_RED, buff=0.06, stroke_width=2.4)
                prefix_lbl = Text("10xxxxxx = continuation byte (missing lead byte!)", font=FONT_SANS, font_size=17, color=C_RED).next_to(bit_tiles, DOWN, buff=0.22)
                bits_grp = VGroup(bit_tiles, prefix_rect, prefix_lbl)

                self.play(
                    LaggedStart(*[FadeIn(bt, shift=DOWN * 0.08) for bt in bit_tiles], lag_ratio=0.05),
                    Create(prefix_rect),
                    FadeIn(prefix_lbl, shift=UP * 0.06),
                    run_time=self.cue_time(0.84, lo=1.10, hi=6.40, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d2_c3c_crash"):
                crash_bg = Rectangle(
                    width=10.60,
                    height=0.82,
                    fill_color=lerp_hex("#000000", C_RED, 0.22),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=2.0,
                ).move_to([0.0, -2.25, 0.0])
                crash_txt = Text(
                    'b"\\x80".decode("utf-8")  ->  UnicodeDecodeError: invalid start byte',
                    font=FONT_MONO,
                    font_size=18,
                    color=C_RED,
                ).move_to(crash_bg.get_center())
                crash_banner = VGroup(crash_bg, crash_txt)

                self.play(
                    FadeIn(crash_banner, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(crash_bg, color=C_YELLOW, buff=0.04, stroke_width=2.6), time_width=0.55),
                    run_time=self.cue_time(0.84, lo=1.10, hi=6.60, leave=0.35),
                    rate_func=smooth,
                )

            ch3_group = VGroup(llm_grp, bits_grp, crash_banner)

        # -------------------------------------------------------------------
        # CHAPTER 4: Safe Fallback with errors="replace"
        # -------------------------------------------------------------------
        with self.chapter(
            'Safe Fallback with errors="replace"',
            'Passing errors="replace" turns invalid UTF-8 bytes into U+FFFD without crashing.',
            slug="ch4_errors_replace",
        ):
            with self.microbeat("d2_c4a_replace"):
                hdr4 = MathTex(r"\texttt{tokens.decode('utf-8', errors='replace')}", font_size=31, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.20, lo=0.22, hi=0.42))
                self.set_shape_badge(r"\text{never crashes}", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                self.play(FadeOut(ch3_group), run_time=self.cue_time(0.18, lo=0.20, hi=0.35), rate_func=smooth)

                code_bg = Rectangle(
                    width=10.20,
                    height=1.18,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.6,
                ).move_to([0.0, 1.85, 0.0])
                code_l1 = Text('tokens = b"".join(vocab[idx] for idx in ids)', font=FONT_MONO, font_size=19, color=C_WHITE).move_to([0.0, 2.12, 0.0])
                code_l2 = Text('text   = tokens.decode("utf-8", errors="replace")', font=FONT_MONO, font_size=19, color=C_GREEN).move_to([0.0, 1.58, 0.0])
                code_card = VGroup(code_bg, code_l1, code_l2)

                self.play(
                    FadeIn(code_card, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.84, lo=1.00, hi=6.40, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d2_c4b_fffd"):
                # Visual replacement diamond for U+FFFD
                b128 = _id_tile("128", "b'\\x80'", color=C_RED, width=1.55, height=0.68, font_size=26).move_to([-3.65, 0.15, 0.0])
                rep_arr = Arrow([-2.72, 0.15, 0.0], [-0.45, 0.15, 0.0], color=C_GOLD, stroke_width=2.8, buff=0.0)
                rep_lbl = Text('errors="replace"', font=FONT_MONO, font_size=15, color=C_GOLD).next_to(rep_arr, UP, buff=0.10)

                # Crisp geometric diamond with '?' (never depends on font glyph for U+FFFD)
                diamond = Polygon(
                    [0.0, 0.44, 0.0],
                    [0.44, 0.0, 0.0],
                    [0.0, -0.44, 0.0],
                    [-0.44, 0.0, 0.0],
                    fill_color=C_YELLOW,
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=2.0,
                ).move_to([0.45, 0.15, 0.0])
                q_mark = MathTex("?", font_size=34, color=BLACK).move_to(diamond.get_center())
                fffd_txt = VGroup(
                    Text("U+FFFD", font=FONT_MONO, font_size=22, color=C_YELLOW),
                    Text("replacement character", font=FONT_SANS, font_size=16, color=C_SILVER),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.06).next_to(diamond, RIGHT, buff=0.30)

                fffd_grp = VGroup(b128, rep_arr, rep_lbl, diamond, q_mark, fffd_txt)
                self.play(
                    FadeIn(b128, shift=RIGHT * 0.10),
                    Create(rep_arr), FadeIn(rep_lbl),
                    FadeIn(VGroup(diamond, q_mark), shift=LEFT * 0.12),
                    FadeIn(fffd_txt, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.84, lo=1.10, hi=6.20, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d2_c4c_summary"):
                # Three verified check cards at bottom
                c1 = Rectangle(width=3.45, height=0.88, fill_color=lerp_hex("#000000", C_BLUE, 0.12), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.4).move_to([-3.85, -1.78, 0.0])
                c1_t = Text("[104, 105] -> 'hi'", font=FONT_MONO, font_size=17, color=C_WHITE).move_to(c1.get_center())

                c2 = Rectangle(width=3.85, height=0.88, fill_color=lerp_hex("#000000", C_TEAL, 0.12), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.4).move_to([0.0, -1.78, 0.0])
                c2_t = Text("[263, 264] -> 'cat sat '", font=FONT_MONO, font_size=17, color=C_WHITE).move_to(c2.get_center())

                c3 = Rectangle(width=3.45, height=0.88, fill_color=lerp_hex("#000000", C_YELLOW, 0.12), fill_opacity=1.0, stroke_color=C_YELLOW, stroke_width=1.4).move_to([3.85, -1.78, 0.0])
                c3_t = Text("[128] -> U+FFFD", font=FONT_MONO, font_size=17, color=C_YELLOW).move_to(c3.get_center())

                checks_grp = VGroup(VGroup(c1, c1_t), VGroup(c2, c2_t), VGroup(c3, c3_t))
                self.play(
                    LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in checks_grp], lag_ratio=0.16),
                    run_time=self.cue_time(0.84, lo=1.10, hi=6.40, leave=0.35),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 3: Step8D3 (8:d3) — encode: merge the earliest learned pair first
# ===========================================================================
class Step8D3(BeatScene):
    step_id = "8:d3"
    step_title = "encode: merge the earliest learned pair first"

    NARRATION = [
        # Chapter 1: Start from Raw UTF-8 Bytes (3 cues)
        {
            "id": "d3_c1a_goal",
            "narration": "Encoding turns any new text string into the exact sequence of token IDs our trained merges would produce.",
            "pause": 0.26,
        },
        {
            "id": "d3_c1b_bytes",
            "narration": "We begin by converting the string into its list of raw UTF eight byte integers, just like before training.",
            "pause": 0.26,
        },
        {
            "id": "d3_c1c_guard",
            "narration": "We only enter the merge loop while at least two tokens remain, so empty strings and single bytes return safely right away.",
            "pause": 0.30,
        },
        # Chapter 2: Rank Pairs by Merge Order (3 cues)
        {
            "id": "d3_c2a_stats",
            "narration": "In each pass we call get stats to collect every adjacent pair currently sitting in the token list.",
            "pause": 0.26,
        },
        {
            "id": "d3_c2b_min",
            "narration": "Instead of picking the most frequent pair, we select the pair with the lowest merge ID in our merges dictionary.",
            "pause": 0.28,
        },
        {
            "id": "d3_c2c_inf",
            "narration": "Any pair absent from merges gets a score of infinity, so if the minimum pair is not in merges, nothing left can merge and we break.",
            "pause": 0.32,
        },
        # Chapter 3: Step-by-Step Merge Replay (4 cues)
        {
            "id": "d3_c3a_m256",
            "narration": "Watch the loop replay on a t space t h e space: first, rank two fifty six merges a and t into token two fifty six.",
            "pause": 0.28,
        },
        {
            "id": "d3_c3b_m257_258",
            "narration": "Next, rank two fifty seven beats two sixty to merge t and h, which unlocks rank two fifty eight for t h e.",
            "pause": 0.28,
        },
        {
            "id": "d3_c3c_m259",
            "narration": "Then rank two fifty nine merges two fifty eight with the trailing space, leaving three tokens: two fifty six, thirty two, and two fifty nine.",
            "pause": 0.30,
        },
        {
            "id": "d3_c3d_overlap",
            "narration": "Now two valid merges overlap on the middle space: two sixty for a t space versus two sixty one for space t h e space, and the lower rank two sixty wins.",
            "pause": 0.34,
        },
        # Chapter 4: Why Lowest Rank Beats Frequency (3 cues)
        {
            "id": "d3_c4a_why",
            "narration": "Why must we use the earliest training rank rather than the highest count inside the new input string?",
            "pause": 0.26,
        },
        {
            "id": "d3_c4b_wrong",
            "narration": "Local counts vary from string to string and ignore parent dependencies, so merging out of order can split the same phrase into different token IDs.",
            "pause": 0.30,
        },
        {
            "id": "d3_c4c_roundtrip",
            "narration": "Always merging the lowest rank replays the exact training hierarchy, guaranteeing consistent tokens and a lossless decode round trip.",
            "pause": 0.42,
        },
    ]

    def _make_tok_strip(
        self,
        items: list[tuple[str, str, str, bool]],
        y: float,
        tile_w: float = 1.05,
        gap: float = 0.14,
    ) -> VGroup:
        """Row of sharp-corner token tiles centered horizontally at y."""
        grp = VGroup()
        for id_tex, sub, col, solid in items:
            grp.add(_id_tile(id_tex, sub, color=col, width=tile_w, height=0.58, solid_fill=solid, font_size=24))
        grp.arrange(RIGHT, buff=gap, aligned_edge=UP)
        grp.set_x(0.0).set_y(y)
        return grp

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Start from Raw UTF-8 Bytes
        # -------------------------------------------------------------------
        with self.chapter(
            "Start from Raw UTF-8 Bytes",
            'Convert text to list(text.encode("utf-8")) and loop while len(tokens) >= 2.',
            slug="ch1_raw_bytes",
        ):
            with self.microbeat("d3_c1a_goal"):
                hdr1 = MathTex(r"\texttt{encode(text)}: \text{str} \rightarrow \text{list[int]}", font_size=33, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.22, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\text{BPE encode}", color=C_GREY, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                str_box = Rectangle(
                    width=4.20,
                    height=0.72,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.6,
                ).move_to([0.0, 2.05, 0.0])
                str_txt = Text('text = "at the "', font=FONT_MONO, font_size=22, color=C_WHITE).move_to(str_box.get_center())
                str_grp = VGroup(str_box, str_txt)

                self.play(
                    FadeIn(str_grp, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.84, lo=1.00, hi=5.40, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d3_c1b_bytes"):
                enc_arr = Arrow([0.0, 1.62, 0.0], [0.0, 0.88, 0.0], color=C_TEAL, stroke_width=2.6, buff=0.0)
                enc_lbl = Text('list(text.encode("utf-8"))', font=FONT_MONO, font_size=16, color=C_TEAL).next_to(enc_arr, RIGHT, buff=0.20)

                raw_strip = self._make_tok_strip(
                    [
                        ("97", "'a'", C_BLUE, False),
                        ("116", "'t'", C_BLUE, False),
                        ("32", "' '", C_GREY, False),
                        ("116", "'t'", C_BLUE, False),
                        ("104", "'h'", C_BLUE, False),
                        ("101", "'e'", C_BLUE, False),
                        ("32", "' '", C_GREY, False),
                    ],
                    y=0.20,
                    tile_w=1.08,
                    gap=0.16,
                )
                self.play(
                    Create(enc_arr),
                    FadeIn(enc_lbl),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.12) for t in raw_strip], lag_ratio=0.08),
                    run_time=self.cue_time(0.84, lo=1.10, hi=5.60, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d3_c1c_guard"):
                guard_bg = Rectangle(
                    width=11.30,
                    height=1.08,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.5,
                ).move_to([0.0, -1.65, 0.0])
                guard_code = Text("while len(tokens) >= 2:", font=FONT_MONO, font_size=20, color=C_GREEN).move_to([0.0, -1.38, 0.0])
                guard_sub = Text('encode("") -> []      |      encode("a") -> [97]   (no crash on < 2 bytes)', font=FONT_MONO, font_size=15, color=C_SILVER).move_to([0.0, -1.88, 0.0])
                if guard_sub.width > guard_bg.width - 0.50:
                    guard_sub.scale_to_fit_width(guard_bg.width - 0.50)
                guard_grp = VGroup(guard_bg, guard_code, guard_sub)

                self.play(
                    FadeIn(guard_grp, shift=UP * 0.12),
                    run_time=self.cue_time(0.84, lo=1.00, hi=6.20, leave=0.35),
                    rate_func=smooth,
                )

            ch1_group = VGroup(str_grp, enc_arr, enc_lbl, raw_strip, guard_grp)

        # -------------------------------------------------------------------
        # CHAPTER 2: Rank Pairs by Merge Order
        # -------------------------------------------------------------------
        with self.chapter(
            "Rank Pairs by Merge Order",
            'Pick min(stats, key=lambda p: merges.get(p, float("inf"))) and break if not in merges.',
            slug="ch2_rank_pairs",
        ):
            with self.microbeat("d3_c2a_stats"):
                hdr2 = MathTex(r"\text{pair} = \min_{p \in \text{stats}} \texttt{merges.get}(p, \infty)", font_size=33, color=C_YELLOW)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.20, lo=0.22, hi=0.42))
                self.set_shape_badge(r"\text{lowest merge rank}", color=C_YELLOW, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.18, lo=0.20, hi=0.35), rate_func=smooth)

                strip2 = self._make_tok_strip(
                    [
                        ("97", "'a'", C_BLUE, False),
                        ("116", "'t'", C_BLUE, False),
                        ("32", "' '", C_GREY, False),
                        ("116", "'t'", C_BLUE, False),
                        ("104", "'h'", C_BLUE, False),
                        ("101", "'e'", C_BLUE, False),
                        ("32", "' '", C_GREY, False),
                    ],
                    y=2.08,
                    tile_w=1.06,
                    gap=0.16,
                )
                stats_lbl = Text("Adjacent pairs from get_stats(tokens):", font=FONT_SANS, font_size=17, color=C_SILVER).move_to([0.0, 1.05, 0.0])

                # 6 candidate pairs in 2 columns of 3
                p_rows = VGroup(
                    _pair_rank_row(r"(97, 116)", "256", color=C_YELLOW, winner=True, width=4.10, height=0.48),
                    _pair_rank_row(r"(116, 32)", r"\infty", color=C_GREY, winner=False, width=4.10, height=0.48),
                    _pair_rank_row(r"(32, 116)", r"\infty", color=C_GREY, winner=False, width=4.10, height=0.48),
                    _pair_rank_row(r"(116, 104)", "257", color=C_TEAL, winner=False, width=4.10, height=0.48),
                    _pair_rank_row(r"(104, 101)", r"\infty", color=C_GREY, winner=False, width=4.10, height=0.48),
                    _pair_rank_row(r"(101, 32)", r"\infty", color=C_GREY, winner=False, width=4.10, height=0.48),
                )
                col_l = VGroup(*p_rows[:3]).arrange(DOWN, buff=0.16).move_to([-2.45, -0.35, 0.0])
                col_r = VGroup(*p_rows[3:]).arrange(DOWN, buff=0.16).move_to([2.45, -0.35, 0.0])

                self.play(
                    FadeIn(strip2, shift=DOWN * 0.10),
                    FadeIn(stats_lbl),
                    run_time=self.cue_time(0.82, lo=0.90, hi=4.40, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d3_c2b_min"):
                win_rect = SurroundingRectangle(VGroup(strip2[0], strip2[1]), color=C_YELLOW, buff=0.06, stroke_width=2.6)
                self.play(
                    LaggedStart(*[FadeIn(r, shift=DOWN * 0.10) for r in p_rows], lag_ratio=0.10),
                    Create(win_rect),
                    run_time=self.cue_time(0.84, lo=1.10, hi=5.40, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d3_c2c_inf"):
                stop_bg = Rectangle(
                    width=11.40,
                    height=0.72,
                    fill_color=lerp_hex("#000000", C_RED, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.5,
                ).move_to([0.0, -2.25, 0.0])
                stop_txt = Text(
                    'if pair not in merges: break   (all remaining pairs score inf -> stop)',
                    font=FONT_MONO,
                    font_size=16,
                    color=C_WHITE,
                ).move_to(stop_bg.get_center())
                if stop_txt.width > stop_bg.width - 0.50:
                    stop_txt.scale_to_fit_width(stop_bg.width - 0.50)
                stop_grp = VGroup(stop_bg, stop_txt)

                self.play(
                    FadeIn(stop_grp, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(p_rows[0], color=C_WHITE, buff=0.04, stroke_width=2.4), time_width=0.5),
                    run_time=self.cue_time(0.84, lo=1.10, hi=6.80, leave=0.35),
                    rate_func=smooth,
                )

            ch2_group = VGroup(strip2, stats_lbl, col_l, col_r, win_rect, stop_grp)

        # -------------------------------------------------------------------
        # CHAPTER 3: Step-by-Step Merge Replay
        # -------------------------------------------------------------------
        with self.chapter(
            "Step-by-Step Merge Replay",
            'Replay merges in rank order on "at the ": 256 -> 257 -> 258 -> 259 -> 260.',
            slug="ch3_step_replay",
        ):
            with self.microbeat("d3_c3a_m256"):
                hdr3 = MathTex(r"\text{Replay on } \texttt{'at the '}: \text{ Lowest Rank First}", font_size=33, color=C_TEAL)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.20, lo=0.22, hi=0.42))
                self.set_shape_badge(r"256 \rightarrow 257 \rightarrow 258 \rightarrow 259 \rightarrow 260", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.18, lo=0.20, hi=0.35), rate_func=smooth)

                # Step 1: [256, 32, 116, 104, 101, 32]
                s1_tag = Text("Pass 1: merge (97, 116) -> 256", font=FONT_MONO, font_size=16, color=C_GOLD).move_to([0.0, 2.48, 0.0])
                s1_strip = self._make_tok_strip(
                    [
                        ("256", "'at'", C_GOLD, True),
                        ("32", "' '", C_GREY, False),
                        ("116", "'t'", C_BLUE, False),
                        ("104", "'h'", C_BLUE, False),
                        ("101", "'e'", C_BLUE, False),
                        ("32", "' '", C_GREY, False),
                    ],
                    y=1.78,
                    tile_w=1.18,
                    gap=0.16,
                )
                self.play(
                    FadeIn(s1_tag, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.10) for t in s1_strip], lag_ratio=0.08),
                    run_time=self.cue_time(0.84, lo=1.00, hi=6.20, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d3_c3b_m257_258"):
                # Step 2 & 3 combined smoothly: 257 ('th') then 258 ('the')
                s2_tag = Text("Pass 2 & 3: (116, 104) -> 257, then (257, 101) -> 258", font=FONT_MONO, font_size=16, color=C_TEAL).move_to([0.0, 0.72, 0.0])
                s2_strip = self._make_tok_strip(
                    [
                        ("256", "'at'", C_GOLD, False),
                        ("32", "' '", C_GREY, False),
                        ("258", "'the'", C_TEAL, True),
                        ("32", "' '", C_GREY, False),
                    ],
                    y=0.04,
                    tile_w=1.35,
                    gap=0.22,
                )
                self.play(
                    FadeIn(s2_tag, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.10) for t in s2_strip], lag_ratio=0.10),
                    run_time=self.cue_time(0.84, lo=1.10, hi=5.80, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d3_c3c_m259"):
                # Step 4: (258, 32) -> 259 ('the '), leaving [256, 32, 259]
                s3_tag = Text("Pass 4: (258, 32) -> 259   (3 tokens left)", font=FONT_MONO, font_size=16, color=C_BLUE).move_to([0.0, -0.95, 0.0])
                s3_strip = self._make_tok_strip(
                    [
                        ("256", "'at'", C_GOLD, False),
                        ("32", "' '", C_GREY, False),
                        ("259", "'the '", C_BLUE, False),
                    ],
                    y=-1.82,
                    tile_w=1.55,
                    gap=0.28,
                )
                self.play(
                    FadeIn(s3_tag, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.10) for t in s3_strip], lag_ratio=0.12),
                    run_time=self.cue_time(0.84, lo=1.10, hi=7.00, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d3_c3d_overlap"):
                # Highlight overlapping pairs cleanly around full tiles + sub-labels
                ov_left = SurroundingRectangle(VGroup(s3_strip[0], s3_strip[1]), color=C_YELLOW, buff=0.07, stroke_width=2.6)
                ov_right = SurroundingRectangle(VGroup(s3_strip[1], s3_strip[2]), color=C_RED, buff=0.15, stroke_width=2.2)
                lbl_260 = Text("rank 260 WINS", font=FONT_SANS, font_size=16, color=C_YELLOW).next_to(ov_left, LEFT, buff=0.24)
                lbl_261 = Text("rank 261 loses", font=FONT_SANS, font_size=16, color=C_RED).next_to(ov_right, RIGHT, buff=0.24)

                self.play(
                    Create(ov_left), FadeIn(lbl_260, shift=RIGHT * 0.08),
                    Create(ov_right), FadeIn(lbl_261, shift=LEFT * 0.08),
                    run_time=self.cue_time(0.84, lo=1.20, hi=8.80, leave=0.35),
                    rate_func=smooth,
                )

            ch3_group = VGroup(s1_tag, s1_strip, s2_tag, s2_strip, s3_tag, s3_strip, ov_left, ov_right, lbl_260, lbl_261)

        # -------------------------------------------------------------------
        # CHAPTER 4: Why Lowest Rank Beats Frequency
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Lowest Rank Beats Frequency",
            "Replaying lowest merge ID preserves training order and guarantees lossless round trips.",
            slug="ch4_why_rank",
        ):
            with self.microbeat("d3_c4a_why"):
                hdr4 = MathTex(r"\text{Lowest Merge Rank} \;\;vs.\;\; \text{Local Frequency}", font_size=33, color=C_YELLOW)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.20, lo=0.22, hi=0.42))
                self.set_shape_badge(r"\texttt{decode(encode(s)) == s}", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                self.play(FadeOut(ch3_group), run_time=self.cue_time(0.18, lo=0.20, hi=0.35), rate_func=smooth)

                q_banner = Rectangle(
                    width=10.80,
                    height=0.66,
                    fill_color=lerp_hex("#000000", C_YELLOW, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_YELLOW,
                    stroke_width=1.6,
                ).move_to([0.0, 2.22, 0.0])
                q_txt = Text(
                    'On [256, 32, 259], both pairs appear once: merge rank breaks ties deterministically',
                    font=FONT_SANS,
                    font_size=18,
                    color=C_WHITE,
                ).move_to(q_banner.get_center())
                q_grp = VGroup(q_banner, q_txt)

                self.play(
                    FadeIn(q_grp, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.82, lo=0.90, hi=4.60, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d3_c4b_wrong"):
                # Left panel: Correct lowest rank (260 < 261) -> [260, 259]
                good_bg = Rectangle(
                    width=5.40,
                    height=2.65,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.8,
                ).move_to([-2.95, 0.05, 0.0])
                good_t = Text("Lowest merge rank (260 < 261)", font=FONT_SANS, font_size=18, color=C_GREEN).move_to([-2.95, 0.98, 0.0])
                good_toks = VGroup(
                    _id_tile("260", "'at '", color=C_GREEN, width=1.45, height=0.62, solid_fill=True),
                    _id_tile("259", "'the '", color=C_TEAL, width=1.45, height=0.62, solid_fill=True),
                ).arrange(RIGHT, buff=0.35).move_to([-2.95, 0.02, 0.0])
                good_sub = Text("Matches exact training order", font=FONT_SANS, font_size=16, color=C_SILVER).move_to([-2.95, -0.92, 0.0])
                good_card = VGroup(good_bg, good_t, good_toks, good_sub)

                # Right panel: Wrong order (261 before 260) -> [256, 261]
                bad_bg = Rectangle(
                    width=5.40,
                    height=2.65,
                    fill_color=lerp_hex("#000000", C_RED, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.8,
                ).move_to([2.95, 0.05, 0.0])
                bad_t = Text("Wrong order (261 before 260)", font=FONT_SANS, font_size=18, color=C_RED).move_to([2.95, 0.98, 0.0])
                bad_toks = VGroup(
                    _id_tile("256", "'at'", color=C_RED, width=1.45, height=0.62),
                    _id_tile("261", "' the '", color=C_RED, width=1.45, height=0.62),
                ).arrange(RIGHT, buff=0.35).move_to([2.95, 0.02, 0.0])
                bad_sub = Text("Inconsistent token IDs!", font=FONT_SANS, font_size=16, color=C_RED).move_to([2.95, -0.92, 0.0])
                bad_card = VGroup(bad_bg, bad_t, bad_toks, bad_sub)

                self.play(
                    FadeIn(good_card, shift=RIGHT * 0.14),
                    FadeIn(bad_card, shift=LEFT * 0.14),
                    run_time=self.cue_time(0.84, lo=1.10, hi=7.20, leave=0.35),
                    rate_func=smooth,
                )

            with self.microbeat("d3_c4c_roundtrip"):
                rt_bg = Rectangle(
                    width=11.30,
                    height=0.78,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.15),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.8,
                ).move_to([0.0, -2.35, 0.0])
                rt_txt = Text(
                    'encode("at the ") == [260, 259]   |   decode(encode(text)) == text',
                    font=FONT_MONO,
                    font_size=18,
                    color=C_WHITE,
                ).move_to(rt_bg.get_center())
                rt_grp = VGroup(rt_bg, rt_txt)

                self.play(
                    FadeIn(rt_grp, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(good_bg, color=C_YELLOW, buff=0.04, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.84, lo=1.10, hi=6.80, leave=0.35),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
