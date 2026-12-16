"""Video 8 Parts E & F (8:e1, 8:e2, 8:e3, 8:f1, 8:f2) - 3Blue1Brown Manim CE 0.22.1 scenes.

Scenes:
  - Step8E1 (8:e1): The GPT-2 split pattern
  - Step8E2 (8:e2): tiktoken: GPT-2 and GPT-4 on the same string
  - Step8E3 (8:e3): Upgrade GPT-2 regex to GPT-4 (cl100k_base)
  - Step8F1 (8:f1): Encode text that holds the end-of-text token
  - Step8F2 (8:f2): Fork cl100k_base and add two special tokens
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
# Shared Sharp-Corner 3b1b Primitives
# ---------------------------------------------------------------------------
def _tile(
    label: str,
    color: str = C_BLUE,
    width: float = 0.62,
    height: float = 0.56,
    font_size: int = 20,
    fill_mix: float = 0.16,
    text_color: str = C_WHITE,
    solid: bool = False,
) -> VGroup:
    """Sharp-corner 3b1b character or token tile."""
    fill_col = color if solid else lerp_hex("#000000", color, fill_mix)
    box = Rectangle(
        width=width,
        height=height,
        fill_color=fill_col,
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


def _id_chip(
    token_str: str,
    id_str: str,
    color: str = C_BLUE,
    width: float = 1.48,
    height: float = 0.54,
    font_size: int = 19,
    solid_gold: bool = False,
) -> VGroup:
    """Sharp-corner token tile paired with a Computer Modern MathTex ID above it."""
    fill_col = color if solid_gold else lerp_hex("#000000", color, 0.16)
    txt_col = BLACK if solid_gold else C_WHITE
    box = Rectangle(
        width=width,
        height=height,
        fill_color=fill_col,
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.7,
    )
    tok = Text(token_str, font=FONT_MONO, font_size=font_size, color=txt_col)
    if tok.width > width - 0.12:
        tok.scale_to_fit_width(width - 0.12)
    tok.move_to(box.get_center())
    idx = MathTex(id_str, font_size=23, color=color)
    idx.next_to(box, UP, buff=0.10)
    grp = VGroup(box, tok, idx)
    grp.box = box
    grp.tok = tok
    grp.idx = idx
    return grp


def _chunk_strip(
    specs: list[tuple[str, str, float]],
    y: float = 0.0,
    gap: float = 0.22,
    height: float = 0.60,
    font_size: int = 20,
    with_walls: bool = True,
    wall_color: str = C_TEAL,
) -> tuple[VGroup, VGroup]:
    """Build a centered horizontal row of sharp-corner chunks with optional dashed regex walls."""
    chunks = VGroup()
    walls = VGroup()
    total_w = sum(w for _, _, w in specs) + gap * max(0, len(specs) - 1)
    cur_x = -total_w / 2.0
    for i, (lbl, col, w) in enumerate(specs):
        cx = cur_x + w / 2.0
        t = _tile(lbl, color=col, width=w, height=height, font_size=font_size)
        t.move_to([cx, y, 0.0])
        chunks.add(t)
        if with_walls and i < len(specs) - 1:
            wx = cur_x + w + gap / 2.0
            wall = DashedLine(
                [wx, y + height * 0.68, 0.0],
                [wx, y - height * 0.68, 0.0],
                color=wall_color,
                stroke_width=2.2,
                dash_length=0.09,
            )
            walls.add(wall)
        cur_x += w + gap
    return chunks, walls


def _hbar_row(
    label_text: str,
    val_tex: str,
    frac: float,
    color: str,
    max_w: float = 5.60,
    bar_h: float = 0.44,
    label_x: float = -5.85,
    bar_left_x: float = -1.95,
    y: float = 0.0,
    sub_text: str = "",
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
    val.next_to(track, RIGHT, buff=0.22)

    items.extend([track, bar, val])
    grp = VGroup(*items)
    grp.track = track
    grp.bar = bar
    grp.val = val
    return grp


def _banner(
    text: str,
    color: str = C_TEAL,
    y: float = -2.85,
    width: float = 11.40,
    height: float = 0.68,
    font_size: int = 18,
    solid_yellow: bool = False,
) -> VGroup:
    """Sharp-corner bottom takeaway banner."""
    fill_col = color if solid_yellow else lerp_hex("#000000", color, 0.14)
    txt_col = BLACK if solid_yellow else C_WHITE
    bg = Rectangle(
        width=width,
        height=height,
        fill_color=fill_col,
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.8,
    ).move_to([0.0, y, 0.0])
    lbl = Text(text, font=FONT_SANS, font_size=font_size, color=txt_col)
    if lbl.width > width - 0.36:
        lbl.scale_to_fit_width(width - 0.36)
    lbl.move_to(bg.get_center())
    return VGroup(bg, lbl)


# ===========================================================================
# SCENE 1: Step8E1 (8:e1) - The GPT-2 split pattern
# ===========================================================================
class Step8E1(BeatScene):
    step_id = "8:e1"
    step_title = "The GPT-2 split pattern"

    NARRATION = [
        # Chapter 1: Why Split Before BPE (3 cues)
        {
            "id": "e1_c1a_problem",
            "narration": "Before GPT two runs byte pair encoding, it slices raw text so merges can never cross character categories.",
            "pause": 0.25,
        },
        {
            "id": "e1_c1b_branches",
            "narration": "The compiled regex pattern routes every span into five branches: contractions, letters, numbers, punctuation, and whitespace.",
            "pause": 0.28,
        },
        {
            "id": "e1_c1c_walls",
            "narration": "Calling findall drops hard walls between those chunks so letters never fuse with digits or exclamation marks.",
            "pause": 0.30,
        },
        # Chapter 2: Category Branches in Action (3 cues)
        {
            "id": "e1_c2a_contractions",
            "narration": "First come the seven English apostrophe endings, peeling contractions like ve and s cleanly off their base words.",
            "pause": 0.28,
        },
        {
            "id": "e1_c2b_alnum_punct",
            "narration": "Next, runs of Unicode letters, runs of digits, and runs of punctuation each stay isolated inside their own chunk.",
            "pause": 0.28,
        },
        {
            "id": "e1_c2c_lead_space",
            "narration": "Notice the optional leading space before each word: space world stays together as one chunk while trailing spaces never stick.",
            "pause": 0.32,
        },
        # Chapter 3: The Whitespace Lookahead Trick (3 cues)
        {
            "id": "e1_c3a_four_spaces",
            "narration": "Now watch what happens when four spaces sit right in front of a word like hello.",
            "pause": 0.26,
        },
        {
            "id": "e1_c3b_lookahead",
            "narration": "A negative lookahead stops one space early, grouping the first three spaces together so the fourth space attaches to hello.",
            "pause": 0.30,
        },
        {
            "id": "e1_c3c_fallback",
            "narration": "When a lone newline sits directly before a word, that lookahead declines and the final whitespace fallback catches it.",
            "pause": 0.32,
        },
        # Chapter 4: Where GPT-2 Shows Cracks (3 cues)
        {
            "id": "e1_c4a_uppercase",
            "narration": "This pattern still has rough edges: because its contractions only match lowercase, uppercase HOW S breaks into three separate pieces.",
            "pause": 0.28,
        },
        {
            "id": "e1_c4b_digits_indent",
            "narration": "It also allows arbitrarily long digit runs and leaves code indentation unmerged in GPT two's vocabulary.",
            "pause": 0.28,
        },
        {
            "id": "e1_c4c_takeaway",
            "narration": "Even with those quirks, GPT two's regex walls keep BPE vocabularies clean and set the foundation for GPT four.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Why Split Before BPE
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Split Before BPE",
            "GPT-2 slices text into isolated category chunks before counting any byte pairs.",
            slug="ch1_why_split",
        ):
            with self.microbeat("e1_c1a_problem"):
                hdr1 = MathTex(r"\text{GPT-2 Pre-Split: }\texttt{regex.findall(gpt2pat, text)}", font_size=32, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.20, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\text{5 regex branches}", color=C_GREY, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                raw_box = Rectangle(
                    width=10.60,
                    height=0.84,
                    fill_color=C_CELL_BG,
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.6,
                ).move_to([0.0, 1.95, 0.0])
                raw_txt = Text(
                    "\"Hello've world123 how's are you!!!?\"",
                    font=FONT_MONO,
                    font_size=24,
                    color=C_WHITE,
                ).move_to(raw_box.get_center())
                raw_lbl = Text("Input string", font=FONT_SANS, font_size=16, color=C_SILVER)
                raw_lbl.next_to(raw_box, UP, buff=0.12)
                raw_grp = VGroup(raw_lbl, raw_box, raw_txt)

                self.play(
                    FadeIn(raw_grp, shift=DOWN * 0.14),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e1_c1b_branches"):
                branch_specs = [
                    ("1. Contractions", "'s|'t|'re|'ve|'m|'ll|'d", C_PURPLE),
                    ("2. Letters", " ?\\p{L}+", C_BLUE),
                    ("3. Numbers", " ?\\p{N}+", C_GOLD),
                    ("4. Punctuation", " ?[^\\s\\p{L}\\p{N}]+", C_RED),
                    ("5. Whitespace", "\\s+(?!\\S)|\\s+", C_TEAL),
                ]
                branch_cards = VGroup()
                for title, pat, col in branch_specs:
                    bg = Rectangle(
                        width=2.22,
                        height=1.02,
                        fill_color=lerp_hex("#000000", col, 0.14),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.5,
                    )
                    t1 = Text(title, font=FONT_SANS, font_size=15, color=col)
                    t2 = Text(pat, font=FONT_MONO, font_size=13, color=C_WHITE)
                    if t2.width > 2.02:
                        t2.scale_to_fit_width(2.02)
                    inner = VGroup(t1, t2).arrange(DOWN, buff=0.14).move_to(bg.get_center())
                    branch_cards.add(VGroup(bg, inner))
                branch_cards.arrange(RIGHT, buff=0.14).move_to([0.0, 0.35, 0.0])

                arr_down = Arrow(
                    [0.0, 1.48, 0.0],
                    [0.0, 0.92, 0.0],
                    buff=0.04,
                    color=C_SILVER,
                    stroke_width=2.4,
                    max_tip_length_to_length_ratio=0.25,
                )

                self.play(
                    Create(arr_down),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.14) for c in branch_cards], lag_ratio=0.14),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e1_c1c_walls"):
                chunks_spec = [
                    ("Hello", C_BLUE, 1.12),
                    ("'ve", C_PURPLE, 0.78),
                    ("␣world", C_BLUE, 1.32),
                    ("123", C_GOLD, 0.80),
                    ("␣how", C_BLUE, 1.02),
                    ("'s", C_PURPLE, 0.62),
                    ("␣are", C_BLUE, 0.96),
                    ("␣you", C_BLUE, 0.96),
                    ("!!!?", C_RED, 0.96),
                ]
                chunks1, walls1 = _chunk_strip(chunks_spec, y=-1.55, gap=0.24, height=0.66, font_size=19)
                count_lbl = MathTex(r"9\text{ isolated chunks}", font_size=24, color=C_TEAL).move_to([0.0, -2.42, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.14) for c in chunks1], lag_ratio=0.07),
                    LaggedStart(*[Create(w) for w in walls1], lag_ratio=0.07),
                    FadeIn(count_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            ch1_group = VGroup(raw_grp, arr_down, branch_cards, count_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: Category Branches in Action
        # -------------------------------------------------------------------
        with self.chapter(
            "Category Branches in Action",
            "Contractions, letters, digits, and punctuation stay in separate chunks, with one leading space attached.",
            slug="ch2_branches",
        ):
            with self.microbeat("e1_c2a_contractions"):
                hdr2 = MathTex(r"\text{Branch Priority: Contractions, Words, Digits, Marks}", font_size=31, color=C_PURPLE)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.18, lo=0.26, hi=0.45))

                self.play(
                    FadeOut(ch1_group),
                    VGroup(chunks1, walls1).animate.shift(UP * 3.15),
                    run_time=self.cue_time(0.32, lo=0.45, hi=0.75),
                    rate_func=smooth,
                )

                con_boxes = VGroup(
                    SurroundingRectangle(chunks1[1], color=C_PURPLE, buff=0.07, stroke_width=2.6),
                    SurroundingRectangle(chunks1[5], color=C_PURPLE, buff=0.07, stroke_width=2.6),
                )
                con_note = Rectangle(
                    width=10.20,
                    height=0.82,
                    fill_color=lerp_hex("#000000", C_PURPLE, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_PURPLE,
                    stroke_width=1.6,
                ).move_to([0.0, 0.05, 0.0])
                con_txt = Text(
                    "Contractions match first:  's  't  're  've  'm  'll  'd",
                    font=FONT_MONO,
                    font_size=20,
                    color=C_WHITE,
                ).move_to(con_note.get_center())
                con_panel = VGroup(con_note, con_txt)

                self.play(
                    Create(con_boxes),
                    FadeIn(con_panel, shift=UP * 0.10),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e1_c2b_alnum_punct"):
                cat_boxes = VGroup(
                    SurroundingRectangle(chunks1[3], color=C_GOLD, buff=0.07, stroke_width=2.6),
                    SurroundingRectangle(chunks1[8], color=C_RED, buff=0.07, stroke_width=2.6),
                )
                cat_row = VGroup(
                    _tile("world  (letters)", color=C_BLUE, width=3.10, height=0.66, font_size=18),
                    _tile("123  (digits)", color=C_GOLD, width=2.80, height=0.66, font_size=18),
                    _tile("!!!?  (punctuation)", color=C_RED, width=3.40, height=0.66, font_size=18),
                ).arrange(RIGHT, buff=0.35).move_to([0.0, -1.15, 0.0])

                self.play(
                    Create(cat_boxes),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.12) for c in cat_row], lag_ratio=0.18),
                    run_time=self.cue_time(0.90, lo=1.20, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e1_c2c_lead_space"):
                space_boxes = VGroup(
                    *[SurroundingRectangle(chunks1[i], color=C_TEAL, buff=0.06, stroke_width=2.4) for i in (2, 4, 6, 7)]
                )
                lead_banner = _banner(
                    "Optional single leading space ( ? ) binds to the word ahead, never trailing",
                    color=C_TEAL,
                    y=-2.45,
                )

                self.play(
                    LaggedStart(*[Create(b) for b in space_boxes], lag_ratio=0.12),
                    FadeIn(lead_banner, shift=UP * 0.10),
                    run_time=self.cue_time(0.90, lo=1.20, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            ch2_group = VGroup(chunks1, walls1, con_boxes, con_panel, cat_boxes, cat_row, space_boxes, lead_banner)

        # -------------------------------------------------------------------
        # CHAPTER 3: The Whitespace Lookahead Trick
        # -------------------------------------------------------------------
        with self.chapter(
            "The Whitespace Lookahead Trick",
            "Negative lookahead stops one space short so the final space still attaches to the word.",
            slug="ch3_whitespace",
        ):
            with self.microbeat("e1_c3a_four_spaces"):
                hdr3 = MathTex(r"\text{Whitespace Branches: }\texttt{\textbackslash s+(?!\textbackslash S)}\text{ vs }\texttt{\textbackslash s+}", font_size=31, color=C_TEAL)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.18, lo=0.26, hi=0.45))
                self.set_shape_badge(r"\text{negative lookahead}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                self.play(
                    FadeOut(ch2_group),
                    run_time=self.cue_time(0.18, lo=0.24, hi=0.40),
                    rate_func=smooth,
                )

                sp_chars = ["␣", "␣", "␣", "␣", "h", "e", "l", "l", "o"]
                sp_tiles = VGroup()
                for i, ch in enumerate(sp_chars):
                    col = C_TEAL if ch == "␣" else C_BLUE
                    t = _tile(ch, color=col, width=0.72, height=0.72, font_size=24)
                    sp_tiles.add(t)
                sp_tiles.arrange(RIGHT, buff=0.10).move_to([0.0, 1.85, 0.0])
                sp_lbl = Text("\"    hello\"   (4 leading spaces)", font=FONT_MONO, font_size=18, color=C_SILVER)
                sp_lbl.next_to(sp_tiles, UP, buff=0.18)

                self.play(
                    FadeIn(sp_lbl, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.12) for t in sp_tiles], lag_ratio=0.07),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e1_c3b_lookahead"):
                # Highlight first 3 spaces vs 4th space + hello
                g_first3 = VGroup(sp_tiles[0], sp_tiles[1], sp_tiles[2])
                g_word = VGroup(*[sp_tiles[k] for k in range(3, 9)])
                box_3 = SurroundingRectangle(g_first3, color=C_GOLD, buff=0.07, stroke_width=2.6)
                box_w = SurroundingRectangle(g_word, color=C_BLUE, buff=0.07, stroke_width=2.6)

                split_chunks, split_walls = _chunk_strip(
                    [("␣␣␣", C_GOLD, 2.05), ("␣hello", C_BLUE, 2.75)],
                    y=0.35,
                    gap=1.10,
                    height=0.68,
                    font_size=22,
                )
                note_3 = Text("3 spaces: \\s+(?!\\S)", font=FONT_MONO, font_size=15, color=C_GOLD)
                note_3.next_to(split_chunks[0], DOWN, buff=0.16)
                note_w = Text("1 space + word:  ?\\p{L}+", font=FONT_MONO, font_size=15, color=C_BLUE)
                note_w.next_to(split_chunks[1], DOWN, buff=0.16)

                self.play(
                    Create(box_3),
                    Create(box_w),
                    FadeIn(split_chunks, shift=DOWN * 0.12),
                    Create(split_walls),
                    FadeIn(note_3),
                    FadeIn(note_w),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e1_c3c_fallback"):
                fb_title = Text("Fallback \\s+ catches a lone newline before a word:", font=FONT_SANS, font_size=18, color=C_SILVER)
                fb_title.move_to([0.0, -1.08, 0.0])
                fb_chunks, fb_walls = _chunk_strip(
                    [("a", C_BLUE, 0.90), ("\\n", C_TEAL, 1.05), ("for", C_BLUE, 1.25)],
                    y=-1.95,
                    gap=0.34,
                    height=0.64,
                    font_size=21,
                )
                fb_tag = Text("matched by trailing \\s+", font=FONT_MONO, font_size=15, color=C_TEAL)
                fb_tag.next_to(fb_chunks[1], DOWN, buff=0.14)

                self.play(
                    FadeIn(fb_title, shift=DOWN * 0.08),
                    FadeIn(fb_chunks, shift=DOWN * 0.12),
                    Create(fb_walls),
                    FadeIn(fb_tag),
                    ShowPassingFlash(SurroundingRectangle(fb_chunks[1], color=C_YELLOW, buff=0.05, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            ch3_group = VGroup(sp_lbl, sp_tiles, box_3, box_w, split_chunks, split_walls, note_3, note_w, fb_title, fb_chunks, fb_walls, fb_tag)

        # -------------------------------------------------------------------
        # CHAPTER 4: Where GPT-2 Shows Cracks
        # -------------------------------------------------------------------
        with self.chapter(
            "Where GPT-2 Shows Cracks",
            "Uppercase contractions, unbounded digits, and unmerged spaces motivate GPT-4's pattern.",
            slug="ch4_cracks",
        ):
            with self.microbeat("e1_c4a_uppercase"):
                hdr4 = MathTex(r"\text{GPT-2 Limitations }\rightarrow\text{ Next: GPT-4}", font_size=32, color=C_GOLD)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.18, lo=0.26, hi=0.45))
                self.set_shape_badge(r"\text{gpt2pat limits}", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                self.play(
                    FadeOut(ch3_group),
                    run_time=self.cue_time(0.18, lo=0.24, hi=0.40),
                    rate_func=smooth,
                )

                up_lbl = Text("1. Case-sensitive contractions break uppercase:", font=FONT_SANS, font_size=19, color=C_WHITE)
                up_lbl.move_to([-2.40, 2.05, 0.0])
                up_in = _tile("HOW'S", color=C_SILVER, width=1.65, height=0.64, font_size=22).move_to([-4.20, 1.15, 0.0])
                up_arr = Arrow([-3.25, 1.15, 0.0], [-2.10, 1.15, 0.0], buff=0.05, color=C_RED, stroke_width=2.4)
                up_out, up_walls = _chunk_strip(
                    [("HOW", C_BLUE, 1.25), ("'", C_RED, 0.72), ("S", C_BLUE, 0.80)],
                    y=1.15,
                    gap=0.26,
                    height=0.64,
                    font_size=21,
                    wall_color=C_RED,
                )
                up_out.shift(RIGHT * 0.25)
                up_walls.shift(RIGHT * 0.25)
                up_badge = Text("3 fragments!", font=FONT_SANS, font_size=17, color=C_RED).move_to([3.65, 1.15, 0.0])

                self.play(
                    FadeIn(up_lbl, shift=DOWN * 0.08),
                    FadeIn(up_in),
                    Create(up_arr),
                    FadeIn(up_out, shift=RIGHT * 0.10),
                    Create(up_walls),
                    FadeIn(up_badge),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e1_c4b_digits_indent"):
                c_left = Rectangle(
                    width=5.40,
                    height=1.55,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.11),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.5,
                ).move_to([-2.95, -0.75, 0.0])
                cl_t1 = Text("2. Unbounded digit runs", font=FONT_SANS, font_size=18, color=C_GOLD).move_to([-2.95, -0.32, 0.0])
                cl_t2 = Text("\" 1234567\" stays 1 huge chunk", font=FONT_MONO, font_size=17, color=C_WHITE).move_to([-2.95, -0.82, 0.0])
                cl_t3 = Text("inconsistent number tokenization", font=FONT_SANS, font_size=15, color=C_SILVER).move_to([-2.95, -1.24, 0.0])

                c_right = Rectangle(
                    width=5.40,
                    height=1.55,
                    fill_color=lerp_hex("#000000", C_RED, 0.11),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.5,
                ).move_to([2.95, -0.75, 0.0])
                cr_t1 = Text("3. Unmerged indentation spaces", font=FONT_SANS, font_size=18, color=C_RED).move_to([2.95, -0.32, 0.0])
                cr_t2 = Text("\"    if\" -> 3x single space", font=FONT_MONO, font_size=17, color=C_WHITE).move_to([2.95, -0.82, 0.0])
                cr_t3 = Text("wastes tokens on Python code", font=FONT_SANS, font_size=15, color=C_SILVER).move_to([2.95, -1.24, 0.0])

                lim_cards = VGroup(c_left, cl_t1, cl_t2, cl_t3, c_right, cr_t1, cr_t2, cr_t3)
                self.play(
                    FadeIn(lim_cards, shift=UP * 0.12),
                    run_time=self.cue_time(0.90, lo=1.20, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e1_c4c_takeaway"):
                take = _banner(
                    "GPT-2 regex walls block cross-category merges; GPT-4 refines case, digits, and indents",
                    color=C_GREEN,
                    y=-2.55,
                )
                self.play(
                    FadeIn(take, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(take, color=C_YELLOW, buff=0.04, stroke_width=2.4), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 2: Step8E2 (8:e2) - tiktoken: GPT-2 and GPT-4 on the same string
# ===========================================================================
class Step8E2(BeatScene):
    step_id = "8:e2"
    step_title = "tiktoken: GPT-2 and GPT-4 on the same string"

    NARRATION = [
        # Chapter 1: One String, Two Tokenizers (3 cues)
        {
            "id": "e2_c1a_input",
            "narration": "Let us encode the exact same eighteen character string, four leading spaces followed by hello world and three exclamation marks.",
            "pause": 0.26,
        },
        {
            "id": "e2_c1b_tiktoken",
            "narration": "Using tiktoken, we load both the fifty thousand token GPT two encoding and GPT four's one hundred thousand token cl100k base.",
            "pause": 0.28,
        },
        {
            "id": "e2_c1c_counts",
            "narration": "Running encode on the same input produces six tokens in GPT two, but only four tokens in cl100k base.",
            "pause": 0.30,
        },
        # Chapter 2: The Leading-Space Split (3 cues)
        {
            "id": "e2_c2a_gpt2_ids",
            "narration": "Inspecting GPT two's output reveals three separate two hundred twenty tokens, one for each single leading space before space hello.",
            "pause": 0.28,
        },
        {
            "id": "e2_c2b_gpt4_ids",
            "narration": "In cl100k base, those three separate spaces collapse into a single token, id two hundred sixty two.",
            "pause": 0.28,
        },
        {
            "id": "e2_c2c_collapse",
            "narration": "That one merge alone cuts two tokens before the first word even begins, while space hello, space world, and the exclamation marks each take one token.",
            "pause": 0.32,
        },
        # Chapter 3: Python Indentation & Number Chunks (3 cues)
        {
            "id": "e2_c3a_python",
            "narration": "On indented Python code, this difference compounds fast: GPT two burns one token per space, whereas cl100k base packs four or eight spaces into one token.",
            "pause": 0.30,
        },
        {
            "id": "e2_c3b_numbers",
            "narration": "Long numbers also behave differently: GPT two splits digits inconsistently, while cl100k base cleanly chunks every number into groups of one to three digits.",
            "pause": 0.30,
        },
        {
            "id": "e2_c3c_arithmetic",
            "narration": "Regular three digit chunks give the transformer predictable place values and stop rare long numerals from wasting vocabulary slots.",
            "pause": 0.32,
        },
        # Chapter 4: Vocab Size vs Sequence Length (3 cues)
        {
            "id": "e2_c4a_vocab",
            "narration": "Doubling the vocabulary from fifty thousand two hundred fifty seven to one hundred thousand two hundred seventy seven buys much denser merges.",
            "pause": 0.28,
        },
        {
            "id": "e2_c4b_density",
            "narration": "Shorter token sequences mean more Python functions, more prose, and more reasoning fit inside the exact same attention window.",
            "pause": 0.28,
        },
        {
            "id": "e2_c4c_takeaway",
            "narration": "Same string, smarter vocabulary: cl100k base merges indentation and regularizes numbers so every token carries more information.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: One String, Two Tokenizers
        # -------------------------------------------------------------------
        with self.chapter(
            "One String, Two Tokenizers",
            "Compare tiktoken's gpt2 and cl100k_base encodings on the same leading-space string.",
            slug="ch1_two_tokenizers",
        ):
            with self.microbeat("e2_c1a_input"):
                hdr1 = MathTex(r"\texttt{tiktoken}\text{: }\texttt{gpt2}\text{ vs }\texttt{cl100k\_base}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.20, lo=0.28, hi=0.46))
                self.set_shape_badge(r"18\text{ chars}", color=C_GREY, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                chars = list("␣␣␣␣hello␣world!!!")
                char_tiles = VGroup()
                for i, ch in enumerate(chars):
                    col = C_GOLD if i < 4 else (C_RED if ch == "!" else (C_GREY if ch == "␣" else C_BLUE))
                    t = _tile(ch, color=col, width=0.56, height=0.60, font_size=22)
                    char_tiles.add(t)
                char_tiles.arrange(RIGHT, buff=0.06).move_to([0.0, 1.95, 0.0])
                in_lbl = Text("text = \"    hello world!!!\"   (4 leading spaces)", font=FONT_MONO, font_size=18, color=C_SILVER)
                in_lbl.next_to(char_tiles, UP, buff=0.16)

                self.play(
                    FadeIn(in_lbl, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.12) for t in char_tiles], lag_ratio=0.04),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e2_c1b_tiktoken"):
                box_g2 = Rectangle(
                    width=4.60,
                    height=1.18,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.7,
                ).move_to([-3.10, 0.05, 0.0])
                g2_t1 = Text("gpt2  (GPT-2)", font=FONT_MONO, font_size=21, color=C_GOLD).move_to([-3.10, 0.30, 0.0])
                g2_t2 = MathTex(r"\text{vocab} = 50{,}257", font_size=24, color=C_WHITE).move_to([-3.10, -0.22, 0.0])
                card_g2 = VGroup(box_g2, g2_t1, g2_t2)

                box_g4 = Rectangle(
                    width=4.60,
                    height=1.18,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.7,
                ).move_to([3.10, 0.05, 0.0])
                g4_t1 = Text("cl100k_base  (GPT-4)", font=FONT_MONO, font_size=21, color=C_TEAL).move_to([3.10, 0.30, 0.0])
                g4_t2 = MathTex(r"\text{vocab} = 100{,}277", font_size=24, color=C_WHITE).move_to([3.10, -0.22, 0.0])
                card_g4 = VGroup(box_g4, g4_t1, g4_t2)

                arr_l = Arrow([-0.60, 1.55, 0.0], [-2.50, 0.70, 0.0], buff=0.05, color=C_GOLD, stroke_width=2.2)
                arr_r = Arrow([0.60, 1.55, 0.0], [2.50, 0.70, 0.0], buff=0.05, color=C_TEAL, stroke_width=2.2)

                self.play(
                    Create(arr_l),
                    Create(arr_r),
                    FadeIn(card_g2, shift=DOWN * 0.12),
                    FadeIn(card_g4, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e2_c1c_counts"):
                cnt_g2 = MathTex(r"6\text{ tokens}", font_size=38, color=C_GOLD).move_to([-3.10, -1.55, 0.0])
                cnt_g4 = MathTex(r"4\text{ tokens}", font_size=38, color=C_TEAL).move_to([3.10, -1.55, 0.0])
                vs_lbl = MathTex(r"-33\%\text{ shorter}", font_size=28, color=C_GREEN).move_to([0.0, -1.55, 0.0])

                self.play(
                    FadeIn(cnt_g2, shift=UP * 0.12),
                    FadeIn(cnt_g4, shift=UP * 0.12),
                    FadeIn(vs_lbl, shift=UP * 0.12),
                    run_time=self.cue_time(0.90, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            ch1_group = VGroup(in_lbl, char_tiles, arr_l, arr_r, card_g2, card_g4, cnt_g2, cnt_g4, vs_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: The Leading-Space Split
        # -------------------------------------------------------------------
        with self.chapter(
            "The Leading-Space Split",
            "GPT-2 emits three separate 220 tokens for spaces; cl100k_base merges them into token 262.",
            slug="ch2_space_split",
        ):
            with self.microbeat("e2_c2a_gpt2_ids"):
                hdr2 = MathTex(r"\text{Token IDs on }\texttt{'    hello world!!!'}", font_size=33, color=C_GOLD)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.18, lo=0.26, hi=0.45))
                self.set_shape_badge(r"6\text{ vs }4\text{ tokens}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.18, lo=0.24, hi=0.40), rate_func=smooth)

                g2_tag = Text("gpt2 (6 tokens):", font=FONT_MONO, font_size=19, color=C_GOLD).move_to([-4.65, 2.15, 0.0])
                g2_chips = VGroup(
                    _id_chip("␣", "220", color=C_GOLD, width=0.88, solid_gold=True),
                    _id_chip("␣", "220", color=C_GOLD, width=0.88, solid_gold=True),
                    _id_chip("␣", "220", color=C_GOLD, width=0.88, solid_gold=True),
                    _id_chip("␣hello", "23748", color=C_BLUE, width=1.65),
                    _id_chip("␣world", "995", color=C_BLUE, width=1.65),
                    _id_chip("!!!", "10185", color=C_RED, width=1.18),
                ).arrange(RIGHT, buff=0.18).move_to([0.20, 1.25, 0.0])

                self.play(
                    FadeIn(g2_tag, shift=RIGHT * 0.10),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.14) for c in g2_chips], lag_ratio=0.12),
                    run_time=self.cue_time(0.88, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e2_c2b_gpt4_ids"):
                g4_tag = Text("cl100k_base (4 tokens):", font=FONT_MONO, font_size=19, color=C_TEAL).move_to([-4.25, -0.10, 0.0])
                g4_chips = VGroup(
                    _id_chip("␣␣␣", "262", color=C_TEAL, width=2.98),
                    _id_chip("␣hello", "24748", color=C_BLUE, width=1.65),
                    _id_chip("␣world", "1917", color=C_BLUE, width=1.65),
                    _id_chip("!!!", "12340", color=C_RED, width=1.18),
                ).arrange(RIGHT, buff=0.18)
                g4_chips.align_to(g2_chips, LEFT).set_y(-1.05)

                self.play(
                    FadeIn(g4_tag, shift=RIGHT * 0.10),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.14) for c in g4_chips], lag_ratio=0.15),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e2_c2c_collapse"):
                g2_sp_grp = VGroup(g2_chips[0].box, g2_chips[1].box, g2_chips[2].box)
                hi_g2 = SurroundingRectangle(g2_sp_grp, color=C_YELLOW, buff=0.08, stroke_width=2.5)
                hi_g4 = SurroundingRectangle(g4_chips[0].box, color=C_TEAL, buff=0.08, stroke_width=2.5)
                merge_arr = Arrow(
                    g2_sp_grp.get_bottom() + DOWN * 0.08,
                    g4_chips[0].idx.get_top() + UP * 0.06,
                    buff=0.04,
                    color=C_YELLOW,
                    stroke_width=2.6,
                )
                collapse_note = _banner(
                    "Three separate space tokens [220, 220, 220] collapse into one token [262]",
                    color=C_TEAL,
                    y=-2.50,
                )

                self.play(
                    Create(hi_g2),
                    Create(merge_arr),
                    Create(hi_g4),
                    FadeIn(collapse_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            ch2_group = VGroup(g2_tag, g2_chips, g4_tag, g4_chips, hi_g2, hi_g4, merge_arr, collapse_note)

        # -------------------------------------------------------------------
        # CHAPTER 3: Python Indentation & Number Chunks
        # -------------------------------------------------------------------
        with self.chapter(
            "Python Indentation & Numbers",
            "Merged spaces transform Python code density, and 1-to-3 digit chunks regularize numbers.",
            slug="ch3_python_numbers",
        ):
            with self.microbeat("e2_c3a_python"):
                hdr3 = MathTex(r"\text{Why }\texttt{cl100k\_base}\text{ Wins on Code \& Digits}", font_size=33, color=C_TEAL)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.18, lo=0.26, hi=0.45))
                self.set_shape_badge(r"\text{indents + 3-digit cap}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.18, lo=0.24, hi=0.40), rate_func=smooth)

                py_title = Text("Python 8-space indent:  \"        print(x)\"", font=FONT_MONO, font_size=19, color=C_WHITE)
                py_title.move_to([-1.65, 2.15, 0.0])

                # GPT-2: 7 single spaces + ' print'
                g2_ind_lbl = Text("gpt2:", font=FONT_MONO, font_size=18, color=C_GOLD).move_to([-5.30, 1.35, 0.0])
                g2_ind_tiles = VGroup(
                    *[_tile("␣", color=C_GOLD, width=0.48, height=0.48, font_size=18, solid=True, text_color=BLACK) for _ in range(7)],
                    _tile("␣print", color=C_BLUE, width=1.45, height=0.48, font_size=18),
                ).arrange(RIGHT, buff=0.08).align_to([-4.25, 1.35, 0.0], LEFT).set_y(1.35)
                g2_ind_cnt = MathTex(r"8\text{ tokens}", font_size=24, color=C_GOLD).next_to(g2_ind_tiles, RIGHT, buff=0.28)

                # GPT-4: 1 seven-space token + ' print'
                g4_ind_lbl = Text("cl100k:", font=FONT_MONO, font_size=18, color=C_TEAL).move_to([-5.15, 0.55, 0.0])
                g4_ind_tiles = VGroup(
                    _tile("␣␣␣␣␣␣␣", color=C_TEAL, width=3.84, height=0.48, font_size=18),
                    _tile("␣print", color=C_BLUE, width=1.45, height=0.48, font_size=18),
                ).arrange(RIGHT, buff=0.08).align_to([-4.25, 0.55, 0.0], LEFT).set_y(0.55)
                g4_ind_cnt = MathTex(r"2\text{ tokens}", font_size=24, color=C_TEAL).next_to(g4_ind_tiles, RIGHT, buff=0.28)

                py_grp = VGroup(py_title, g2_ind_lbl, g2_ind_tiles, g2_ind_cnt, g4_ind_lbl, g4_ind_tiles, g4_ind_cnt)

                self.play(
                    FadeIn(py_title, shift=DOWN * 0.08),
                    FadeIn(g2_ind_lbl),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.08) for t in g2_ind_tiles], lag_ratio=0.06),
                    FadeIn(g2_ind_cnt),
                    FadeIn(g4_ind_lbl),
                    FadeIn(g4_ind_tiles, shift=DOWN * 0.08),
                    FadeIn(g4_ind_cnt),
                    run_time=self.cue_time(0.88, lo=1.30, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e2_c3b_numbers"):
                num_title = Text("8-digit number:  \"20241231\"", font=FONT_MONO, font_size=19, color=C_WHITE)
                num_title.move_to([-2.95, -0.45, 0.0])

                g2_num_lbl = Text("gpt2:", font=FONT_MONO, font_size=18, color=C_GOLD).move_to([-5.30, -1.25, 0.0])
                g2_num = VGroup(
                    _tile("2024", color=C_GOLD, width=1.35, height=0.52, font_size=20),
                    _tile("1231", color=C_GOLD, width=1.35, height=0.52, font_size=20),
                ).arrange(RIGHT, buff=0.14).align_to([-4.25, -1.25, 0.0], LEFT).set_y(-1.25)
                g2_num_note = Text("arbitrary BPE splits", font=FONT_SANS, font_size=16, color=C_SILVER).next_to(g2_num, RIGHT, buff=0.30)

                g4_num_lbl = Text("cl100k:", font=FONT_MONO, font_size=18, color=C_TEAL).move_to([-5.15, -2.05, 0.0])
                g4_num = VGroup(
                    _tile("202", color=C_TEAL, width=1.08, height=0.52, font_size=20),
                    _tile("412", color=C_TEAL, width=1.08, height=0.52, font_size=20),
                    _tile("31", color=C_TEAL, width=0.86, height=0.52, font_size=20),
                ).arrange(RIGHT, buff=0.14).align_to([-4.25, -2.05, 0.0], LEFT).set_y(-2.05)
                g4_num_note = Text("capped at 1 to 3 digits", font=FONT_SANS, font_size=16, color=C_TEAL).next_to(g4_num, RIGHT, buff=0.30)

                num_grp = VGroup(num_title, g2_num_lbl, g2_num, g2_num_note, g4_num_lbl, g4_num, g4_num_note)

                self.play(
                    FadeIn(num_title, shift=DOWN * 0.08),
                    FadeIn(g2_num_lbl), FadeIn(g2_num, shift=DOWN * 0.08), FadeIn(g2_num_note),
                    FadeIn(g4_num_lbl), FadeIn(g4_num, shift=DOWN * 0.08), FadeIn(g4_num_note),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e2_c3c_arithmetic"):
                arith_box = _banner(
                    "Max 3-digit chunks bound numeric vocabulary to ~1,000 tokens & stabilize arithmetic",
                    color=C_BLUE,
                    y=-2.95,
                )
                self.play(
                    FadeIn(arith_box, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(g4_num, color=C_YELLOW, buff=0.06, stroke_width=2.4), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            ch3_group = VGroup(py_grp, num_grp, arith_box)

        # -------------------------------------------------------------------
        # CHAPTER 4: Vocab Size vs Sequence Length
        # -------------------------------------------------------------------
        with self.chapter(
            "Vocab Size vs Sequence Length",
            "A 2x larger vocabulary with merged whitespace compresses Python sequences by half.",
            slug="ch4_vocab_density",
        ):
            with self.microbeat("e2_c4a_vocab"):
                hdr4 = MathTex(r"\text{Vocabulary Size vs Token Efficiency}", font_size=34, color=C_BLUE)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.18, lo=0.26, hi=0.45))
                self.set_shape_badge(r"2\times\text{ vocab}", color=C_BLUE, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                self.play(FadeOut(ch3_group), run_time=self.cue_time(0.18, lo=0.24, hi=0.40), rate_func=smooth)

                v_title = Text("Vocabulary Size (number of token IDs)", font=FONT_SANS, font_size=19, color=C_SILVER).move_to([-2.45, 2.20, 0.0])
                bar_v2 = _hbar_row("gpt2", r"50{,}257", 50257 / 105000, C_GOLD, max_w=6.00, bar_h=0.44, label_x=-5.80, bar_left_x=-2.20, y=1.40)
                bar_v4 = _hbar_row("cl100k_base", r"100{,}277", 100277 / 105000, C_TEAL, max_w=6.00, bar_h=0.44, label_x=-5.80, bar_left_x=-2.20, y=0.65)

                self.play(
                    FadeIn(v_title, shift=DOWN * 0.08),
                    FadeIn(bar_v2[0]), FadeIn(bar_v2.track), GrowFromEdge(bar_v2.bar, LEFT), FadeIn(bar_v2.val),
                    FadeIn(bar_v4[0]), FadeIn(bar_v4.track), GrowFromEdge(bar_v4.bar, LEFT), FadeIn(bar_v4.val),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e2_c4b_density"):
                c_title = Text("Tokens Needed for Indented Python Function (fewer = better)", font=FONT_SANS, font_size=19, color=C_SILVER).move_to([-1.35, -0.30, 0.0])
                bar_p2 = _hbar_row("gpt2", r"419\text{ toks}", 419 / 450, C_GOLD, max_w=6.00, bar_h=0.44, label_x=-5.80, bar_left_x=-2.20, y=-1.05)
                bar_p4 = _hbar_row("cl100k_base", r"204\text{ toks}", 204 / 450, C_TEAL, max_w=6.00, bar_h=0.44, label_x=-5.80, bar_left_x=-2.20, y=-1.80)

                self.play(
                    FadeIn(c_title, shift=DOWN * 0.08),
                    FadeIn(bar_p2[0]), FadeIn(bar_p2.track), GrowFromEdge(bar_p2.bar, LEFT), FadeIn(bar_p2.val),
                    FadeIn(bar_p4[0]), FadeIn(bar_p4.track), GrowFromEdge(bar_p4.bar, LEFT), FadeIn(bar_p4.val),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e2_c4c_takeaway"):
                take = _banner(
                    "cl100k_base doubles vocab to 100k, merges indentation, and halves Python token counts",
                    color=C_GREEN,
                    y=-2.85,
                )
                self.play(
                    FadeIn(take, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(bar_p4.bar, color=C_YELLOW, buff=0.04, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 3: Step8E3 (8:e3) - Upgrade GPT-2 regex to GPT-4 (cl100k_base)
# ===========================================================================
class Step8E3(BeatScene):
    step_id = "8:e3"
    step_title = "Upgrade GPT-2 regex to GPT-4 (cl100k_base)"

    NARRATION = [
        # Chapter 1: Case-Insensitive Contractions & Word Prefixes (3 cues)
        {
            "id": "e3_c1a_overview",
            "narration": "GPT four's cl100k base tokenizer keeps GPT two's pre-splitting idea, but upgrades five key parts of the regex.",
            "pause": 0.26,
        },
        {
            "id": "e3_c1b_case_fix",
            "narration": "First, a case-insensitive flag makes contractions work in any case, so uppercase HOW S splits cleanly into HOW and apostrophe S.",
            "pause": 0.28,
        },
        {
            "id": "e3_c1c_prefix_fix",
            "narration": "Second, words now accept any single non-alphanumeric prefix, letting code tokens like dot bar and open paren baz stay intact.",
            "pause": 0.30,
        },
        # Chapter 2: The Three-Digit Number Cap (3 cues)
        {
            "id": "e3_c2a_unbounded",
            "narration": "Third, look at long numbers: GPT two lets any run of digits plus a leading space stay glued into one giant chunk.",
            "pause": 0.26,
        },
        {
            "id": "e3_c2b_capped",
            "narration": "GPT four drops the leading space on numbers and caps every digit chunk at one to three digits.",
            "pause": 0.28,
        },
        {
            "id": "e3_c2c_why_cap",
            "narration": "So one two three four five six seven slices predictably into one two three, four five six, and seven.",
            "pause": 0.30,
        },
        # Chapter 3: Newlines & Indentation Isolation (3 cues)
        {
            "id": "e3_c3a_punct_nl",
            "narration": "Fourth, punctuation can now absorb trailing line breaks, so a Python colon and its newline stay together as one clean chunk.",
            "pause": 0.28,
        },
        {
            "id": "e3_c3b_ws_nl",
            "narration": "Fifth, a dedicated newline branch splits right after each line break, separating trailing spaces on line one from the indent on line two.",
            "pause": 0.30,
        },
        {
            "id": "e3_c3c_indent_clean",
            "narration": "Because each line's indentation lands in its own pure whitespace chunk, BPE learns dedicated tokens for four and eight spaces.",
            "pause": 0.32,
        },
        # Chapter 4: Possessive Speed & Full Parity (3 cues)
        {
            "id": "e3_c4a_possessive",
            "narration": "GPT four also adds possessive quantifiers on word prefixes and punctuation to eliminate expensive regex backtracking.",
            "pause": 0.28,
        },
        {
            "id": "e3_c4b_diff_table",
            "narration": "Together, these five targeted changes fix uppercase text, code punctuation, multi-digit numbers, and Python indentation.",
            "pause": 0.28,
        },
        {
            "id": "e3_c4c_takeaway",
            "narration": "Compiled into gpt4pat, this single pattern matches tiktoken's cl100k base chunk for chunk on real Python code.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Case-Insensitive Contractions & Word Prefixes
        # -------------------------------------------------------------------
        with self.chapter(
            "Contractions & Prefixes",
            "Case-insensitive contractions and general non-alphanumeric word prefixes.",
            slug="ch1_case_prefix",
        ):
            with self.microbeat("e3_c1a_overview"):
                hdr1 = MathTex(r"\text{GPT-2 }\rightarrow\text{ GPT-4 (}\texttt{cl100k\_base}\text{) Regex}", font_size=33, color=C_TEAL)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.20, lo=0.28, hi=0.46))
                self.set_shape_badge(r"5\text{ regex upgrades}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                badges = VGroup(
                    _tile("1. (?i:...) case", color=C_PURPLE, width=2.22, height=0.68, font_size=16),
                    _tile("2. prefix ?+\\p{L}+", color=C_BLUE, width=2.36, height=0.68, font_size=16),
                    _tile("3. \\p{N}{1,3}", color=C_GOLD, width=2.00, height=0.68, font_size=16),
                    _tile("4. punct+[\\r\\n]*", color=C_RED, width=2.36, height=0.68, font_size=16),
                    _tile("5. \\s*[\\r\\n]", color=C_TEAL, width=2.00, height=0.68, font_size=16),
                ).arrange(RIGHT, buff=0.14).move_to([0.0, 2.05, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(b, shift=DOWN * 0.14) for b in badges], lag_ratio=0.12),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e3_c1b_case_fix"):
                hi1 = SurroundingRectangle(badges[0], color=C_YELLOW, buff=0.05, stroke_width=2.4)
                c_title = Text("Upgrade 1: Case-insensitive contractions  '(?i:[sdmt]|ll|ve|re)", font=FONT_MONO, font_size=17, color=C_PURPLE)
                c_title.move_to([0.0, 1.00, 0.0])

                g2_l = Text("GPT-2:", font=FONT_MONO, font_size=18, color=C_RED).move_to([-4.80, 0.20, 0.0])
                g2_c, g2_w = _chunk_strip(
                    [("HOW", C_BLUE, 1.05), ("'", C_RED, 0.62), ("S", C_BLUE, 0.68)],
                    y=0.20,
                    gap=0.22,
                    height=0.56,
                    font_size=20,
                    wall_color=C_RED,
                )
                g2_c.shift(LEFT * 2.15)
                g2_w.shift(LEFT * 2.15)

                g4_l = Text("GPT-4:", font=FONT_MONO, font_size=18, color=C_TEAL).move_to([0.75, 0.20, 0.0])
                g4_c, g4_w = _chunk_strip(
                    [("HOW", C_BLUE, 1.05), ("'S", C_PURPLE, 0.88)],
                    y=0.20,
                    gap=0.22,
                    height=0.56,
                    font_size=20,
                    wall_color=C_TEAL,
                )
                g4_c.shift(RIGHT * 2.95)
                g4_w.shift(RIGHT * 2.95)

                case_grp = VGroup(hi1, c_title, g2_l, g2_c, g2_w, g4_l, g4_c, g4_w)
                self.play(
                    Create(hi1),
                    FadeIn(c_title, shift=DOWN * 0.08),
                    FadeIn(g2_l), FadeIn(g2_c), Create(g2_w),
                    FadeIn(g4_l), FadeIn(g4_c), Create(g4_w),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e3_c1c_prefix_fix"):
                hi2 = SurroundingRectangle(badges[1], color=C_YELLOW, buff=0.05, stroke_width=2.4)
                p_title = Text("Upgrade 2: Any single non-alnum prefix on words  (foo.bar(baz))", font=FONT_MONO, font_size=17, color=C_BLUE)
                p_title.move_to([0.0, -0.95, 0.0])

                pf_c, pf_w = _chunk_strip(
                    [("foo", C_BLUE, 1.10), (".bar", C_TEAL, 1.25), ("(baz", C_TEAL, 1.25), (")", C_RED, 0.68)],
                    y=-1.82,
                    gap=0.30,
                    height=0.60,
                    font_size=21,
                    wall_color=C_TEAL,
                )
                pf_note = Text(".bar and (baz each stay 1 chunk", font=FONT_SANS, font_size=16, color=C_SILVER).move_to([0.0, -2.55, 0.0])

                self.play(
                    FadeOut(hi1),
                    Create(hi2),
                    FadeIn(p_title, shift=DOWN * 0.08),
                    FadeIn(pf_c, shift=DOWN * 0.10),
                    Create(pf_w),
                    FadeIn(pf_note),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            ch1_group = VGroup(badges, hi2, c_title, g2_l, g2_c, g2_w, g4_l, g4_c, g4_w, p_title, pf_c, pf_w, pf_note)

        # -------------------------------------------------------------------
        # CHAPTER 2: The Three-Digit Number Cap
        # -------------------------------------------------------------------
        with self.chapter(
            "Three-Digit Number Cap",
            "GPT-4 drops the leading space on numbers and caps chunks at 1 to 3 digits.",
            slug="ch2_digit_cap",
        ):
            with self.microbeat("e3_c2a_unbounded"):
                hdr2 = MathTex(r"\text{Upgrade 3: Digit Cap }\texttt{\textbackslash p\{N\}\{1,3\}}", font_size=34, color=C_GOLD)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.18, lo=0.26, hi=0.45))
                self.set_shape_badge(r"1\text{ to }3\text{ digits}", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.18, lo=0.24, hi=0.40), rate_func=smooth)

                g2_lbl = Text("GPT-2  ( ?\\p{N}+ )  on  \"a 1234567\":", font=FONT_MONO, font_size=19, color=C_RED).move_to([-1.80, 2.00, 0.0])
                g2_dc, g2_dw = _chunk_strip(
                    [("a", C_BLUE, 0.90), ("␣1234567", C_RED, 3.30)],
                    y=1.10,
                    gap=0.32,
                    height=0.68,
                    font_size=23,
                    wall_color=C_RED,
                )

                self.play(
                    FadeIn(g2_lbl, shift=DOWN * 0.08),
                    FadeIn(g2_dc, shift=DOWN * 0.12),
                    Create(g2_dw),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e3_c2b_capped"):
                g4_lbl = Text("GPT-4  ( \\p{N}{1,3} )  on  \"a 1234567\":", font=FONT_MONO, font_size=19, color=C_TEAL).move_to([-1.80, -0.15, 0.0])
                g4_dc, g4_dw = _chunk_strip(
                    [("a", C_BLUE, 0.90), ("␣", C_GREY, 0.72), ("123", C_GOLD, 1.25), ("456", C_GOLD, 1.25), ("7", C_GOLD, 0.84)],
                    y=-1.05,
                    gap=0.28,
                    height=0.68,
                    font_size=23,
                    wall_color=C_TEAL,
                )
                self.play(
                    FadeIn(g4_lbl, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.12) for c in g4_dc], lag_ratio=0.12),
                    LaggedStart(*[Create(w) for w in g4_dw], lag_ratio=0.12),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e3_c2c_why_cap"):
                flashes = [
                    ShowPassingFlash(SurroundingRectangle(g4_dc[k], color=C_YELLOW, buff=0.06, stroke_width=2.6), time_width=0.55)
                    for k in (2, 3, 4)
                ]
                cap_banner = _banner(
                    "No leading space + 3-digit max = predictable numeric chunks across all contexts",
                    color=C_GOLD,
                    y=-2.50,
                )
                self.play(
                    *flashes,
                    FadeIn(cap_banner, shift=UP * 0.10),
                    run_time=self.cue_time(0.90, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            ch2_group = VGroup(g2_lbl, g2_dc, g2_dw, g4_lbl, g4_dc, g4_dw, cap_banner)

        # -------------------------------------------------------------------
        # CHAPTER 3: Newlines & Indentation Isolation
        # -------------------------------------------------------------------
        with self.chapter(
            "Newlines & Indentation",
            "Punctuation eats trailing newlines, and pre-newline spaces split cleanly from next-line indents.",
            slug="ch3_newlines",
        ):
            with self.microbeat("e3_c3a_punct_nl"):
                hdr3 = MathTex(r"\text{Upgrades 4 \& 5: Newlines \& Indentation}", font_size=34, color=C_TEAL)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.18, lo=0.26, hi=0.45))
                self.set_shape_badge(r"\text{clean line breaks}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.18, lo=0.24, hi=0.40), rate_func=smooth)

                u4_lbl = Text("Upgrade 4: Punctuation eats trailing newlines  \"if x:\\n    y\"", font=FONT_MONO, font_size=18, color=C_RED)
                u4_lbl.move_to([0.0, 2.10, 0.0])
                u4_c, u4_w = _chunk_strip(
                    [("if", C_BLUE, 0.90), ("␣x", C_BLUE, 0.96), (":\\n", C_RED, 1.15), ("␣␣␣", C_TEAL, 1.35), ("␣y", C_BLUE, 0.96)],
                    y=1.20,
                    gap=0.28,
                    height=0.64,
                    font_size=21,
                    wall_color=C_TEAL,
                )
                u4_hi = SurroundingRectangle(u4_c[2], color=C_YELLOW, buff=0.06, stroke_width=2.4)

                self.play(
                    FadeIn(u4_lbl, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.10) for c in u4_c], lag_ratio=0.10),
                    Create(u4_w),
                    Create(u4_hi),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e3_c3b_ws_nl"):
                u5_lbl = Text("Upgrade 5: \\s*[\\r\\n] splits trailing spaces from next-line indent", font=FONT_MONO, font_size=18, color=C_TEAL)
                u5_lbl.move_to([0.0, -0.15, 0.0])
                u5_c, u5_w = _chunk_strip(
                    [("a", C_BLUE, 0.84), ("␣␣␣\\n", C_PURPLE, 1.72), ("␣␣␣", C_TEAL, 1.35), ("␣b", C_BLUE, 0.96)],
                    y=-1.05,
                    gap=0.30,
                    height=0.64,
                    font_size=21,
                    wall_color=C_TEAL,
                )
                line_cut = Line(
                    [u5_w[1].get_center()[0], -0.45, 0.0],
                    [u5_w[1].get_center()[0], -1.65, 0.0],
                    color=C_YELLOW,
                    stroke_width=3.2,
                )
                cut_lbl = Text("line break boundary", font=FONT_SANS, font_size=15, color=C_YELLOW).next_to(line_cut, DOWN, buff=0.10)

                self.play(
                    FadeIn(u5_lbl, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.10) for c in u5_c], lag_ratio=0.10),
                    Create(u5_w),
                    Create(line_cut),
                    FadeIn(cut_lbl),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e3_c3c_indent_clean"):
                ind_hi1 = SurroundingRectangle(u4_c[3], color=C_TEAL, buff=0.06, stroke_width=2.6)
                ind_hi2 = SurroundingRectangle(u5_c[2], color=C_TEAL, buff=0.06, stroke_width=2.6)
                ind_banner = _banner(
                    "Pure indent chunks let BPE learn single tokens for 4-space and 8-space indentation",
                    color=C_TEAL,
                    y=-2.65,
                )
                self.play(
                    Create(ind_hi1),
                    Create(ind_hi2),
                    FadeIn(ind_banner, shift=UP * 0.10),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            ch3_group = VGroup(u4_lbl, u4_c, u4_w, u4_hi, u5_lbl, u5_c, u5_w, line_cut, cut_lbl, ind_hi1, ind_hi2, ind_banner)

        # -------------------------------------------------------------------
        # CHAPTER 4: Possessive Speed & Full Parity
        # -------------------------------------------------------------------
        with self.chapter(
            "Possessive Speed & Parity",
            "Possessive quantifiers prevent backtracking, matching tiktoken cl100k_base exactly.",
            slug="ch4_parity",
        ):
            with self.microbeat("e3_c4a_possessive"):
                hdr4 = MathTex(r"\text{Complete }\texttt{cl100k\_base}\text{ Upgrade Summary}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.18, lo=0.26, hi=0.45))
                self.set_shape_badge(r"\text{exact parity}", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                self.play(FadeOut(ch3_group), run_time=self.cue_time(0.18, lo=0.24, hi=0.40), rate_func=smooth)

                pos_bg = Rectangle(
                    width=11.00,
                    height=0.86,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.6,
                ).move_to([0.0, 2.08, 0.0])
                pos_txt = Text(
                    "Possessive quantifiers (?+ and ++) lock matches in place: zero regex backtracking",
                    font=FONT_SANS,
                    font_size=19,
                    color=C_WHITE,
                ).move_to(pos_bg.get_center())
                pos_grp = VGroup(pos_bg, pos_txt)

                self.play(
                    FadeIn(pos_grp, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e3_c4b_diff_table"):
                rows_spec = [
                    ("1. Contractions", "lowercase only", "case-insensitive (?i:...)", C_PURPLE),
                    ("2. Word prefix", "optional space only", "any non-alnum char (?+)", C_BLUE),
                    ("3. Numbers", "unbounded + space", "1 to 3 digits, no space", C_GOLD),
                    ("4. Punctuation", "stops at newline", "absorbs trailing [\\r\\n]*", C_RED),
                    ("5. Line breaks", "merged across \\n", "\\s*[\\r\\n] isolates indents", C_TEAL),
                ]
                tbl = VGroup()
                for name, old_s, new_s, col in rows_spec:
                    bg = Rectangle(
                        width=11.00,
                        height=0.52,
                        fill_color=lerp_hex("#000000", col, 0.10),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.2,
                    )
                    c1 = Text(name, font=FONT_SANS, font_size=16, color=col).align_to(bg.get_left() + RIGHT * 0.22, LEFT).set_y(bg.get_y())
                    c2 = Text(old_s, font=FONT_MONO, font_size=15, color=C_GREY).align_to(bg.get_left() + RIGHT * 2.85, LEFT).set_y(bg.get_y())
                    arr = MathTex(r"\rightarrow", font_size=22, color=C_SILVER).move_to(bg.get_left() + RIGHT * 6.05)
                    c3 = Text(new_s, font=FONT_MONO, font_size=15, color=C_WHITE).align_to(bg.get_left() + RIGHT * 6.50, LEFT).set_y(bg.get_y())
                    tbl.add(VGroup(bg, c1, c2, arr, c3))
                tbl.arrange(DOWN, buff=0.10).move_to([0.0, -0.30, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(r, shift=DOWN * 0.10) for r in tbl], lag_ratio=0.12),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("e3_c4c_takeaway"):
                take = _banner(
                    "re.findall(gpt4pat, code) == re.findall(cl100k_base._pat_str, code)",
                    color=C_GREEN,
                    y=-2.78,
                )
                self.play(
                    FadeIn(take, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(take, color=C_YELLOW, buff=0.04, stroke_width=2.4), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 4: Step8F1 (8:f1) - Encode text that holds the end-of-text token
# ===========================================================================
class Step8F1(BeatScene):
    step_id = "8:f1"
    step_title = "Encode text that holds the end-of-text token"

    NARRATION = [
        # Chapter 1: Beyond Byte Pair Encoding (3 cues)
        {
            "id": "f1_c1a_vocab_map",
            "narration": "GPT two has fifty thousand two hundred fifty seven tokens: two hundred fifty six raw bytes, fifty thousand BPE merges, and one special token at id fifty thousand two hundred fifty six.",
            "pause": 0.28,
        },
        {
            "id": "f1_c1b_doc_boundary",
            "narration": "That final token, end of text, marks the boundary between unrelated training documents so the transformer resets its context.",
            "pause": 0.28,
        },
        {
            "id": "f1_c1c_input",
            "narration": "Now suppose we encode a string that literally contains end of text sandwiched between hello and world.",
            "pause": 0.28,
        },
        # Chapter 2: The Default Safety Guard (3 cues)
        {
            "id": "f1_c2a_default_call",
            "narration": "If you call tiktoken's encode with default arguments, the string immediately hits a strict safety gate.",
            "pause": 0.26,
        },
        {
            "id": "f1_c2b_value_error",
            "narration": "Tiktoken raises a ValueError instead of guessing whether you meant a real control token or ordinary literal text.",
            "pause": 0.28,
        },
        {
            "id": "f1_c2c_why_guard",
            "narration": "This guard prevents untrusted user prompts from sneaking special delimiter tokens into your model's input stream.",
            "pause": 0.30,
        },
        # Chapter 3: Mode A - Allow the Special Token (3 cues)
        {
            "id": "f1_c3a_allow_call",
            "narration": "To emit the real control token, pass allowed special with end of text, or pass the string all.",
            "pause": 0.28,
        },
        {
            "id": "f1_c3b_three_tokens",
            "narration": "Now encode returns just three tokens: hello, the single special id fifty thousand two hundred fifty six, and world.",
            "pause": 0.28,
        },
        {
            "id": "f1_c3c_bypass",
            "narration": "Special tokens bypass the BPE merge loop completely and jump straight to their reserved vocabulary id.",
            "pause": 0.30,
        },
        # Chapter 4: Mode B - Ordinary Text Fallback (3 cues)
        {
            "id": "f1_c4a_ordinary_call",
            "narration": "Alternatively, setting disallowed special to an empty tuple tells tiktoken to treat the marker as plain ordinary text.",
            "pause": 0.28,
        },
        {
            "id": "f1_c4b_seven_pieces",
            "narration": "Without the bypass, end of text shatters into seven ordinary BPE tokens, giving nine tokens in total.",
            "pause": 0.30,
        },
        {
            "id": "f1_c4c_summary",
            "narration": "Always choose explicitly: default raises an error, allowed special emits id fifty thousand two hundred fifty six, and empty disallowed splits it like ordinary text.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Beyond Byte Pair Encoding
        # -------------------------------------------------------------------
        with self.chapter(
            "Beyond Byte Pair Encoding",
            "GPT-2 reserves its final vocabulary slot 50256 for the <|endoftext|> delimiter.",
            slug="ch1_special_slot",
        ):
            with self.microbeat("f1_c1a_vocab_map"):
                hdr1 = MathTex(r"\text{GPT-2 Vocabulary Layout: }50{,}257\text{ Tokens}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.20, lo=0.28, hi=0.46))
                self.set_shape_badge(r"\text{ID }50256", color=C_YELLOW, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                # Segmented vocabulary bar
                b_raw = Rectangle(width=1.70, height=0.80, fill_color=lerp_hex("#000000", C_BLUE, 0.35), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.6)
                b_bpe = Rectangle(width=6.90, height=0.80, fill_color=lerp_hex("#000000", C_TEAL, 0.25), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.6)
                b_spc = Rectangle(width=2.10, height=0.80, fill_color=C_YELLOW, fill_opacity=1.0, stroke_color=C_YELLOW, stroke_width=1.8)
                vbar = VGroup(b_raw, b_bpe, b_spc).arrange(RIGHT, buff=0.06).move_to([0.0, 1.75, 0.0])

                t_raw = Text("256 bytes", font=FONT_SANS, font_size=16, color=C_WHITE).move_to(b_raw)
                t_bpe = Text("50,000 BPE merges  (256 .. 50255)", font=FONT_SANS, font_size=18, color=C_WHITE).move_to(b_bpe)
                t_spc = Text("<|endoftext|>", font=FONT_MONO, font_size=16, color=BLACK).move_to(b_spc)

                id_raw = MathTex(r"0\text{--}255", font_size=21, color=C_BLUE).next_to(b_raw, UP, buff=0.12)
                id_bpe = MathTex(r"256\text{--}50255", font_size=21, color=C_TEAL).next_to(b_bpe, UP, buff=0.12)
                id_spc = MathTex(r"50256", font_size=23, color=C_YELLOW).next_to(b_spc, UP, buff=0.12)

                vocab_grp = VGroup(vbar, t_raw, t_bpe, t_spc, id_raw, id_bpe, id_spc)

                self.play(
                    LaggedStart(
                        FadeIn(VGroup(b_raw, t_raw, id_raw), shift=DOWN * 0.12),
                        FadeIn(VGroup(b_bpe, t_bpe, id_bpe), shift=DOWN * 0.12),
                        FadeIn(VGroup(b_spc, t_spc, id_spc), shift=DOWN * 0.12),
                        lag_ratio=0.22,
                    ),
                    run_time=self.cue_time(0.88, lo=1.30, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f1_c1b_doc_boundary"):
                doc1 = _tile("Document A ...", color=C_BLUE, width=3.30, height=0.68, font_size=19)
                sep_tok = _tile("<|endoftext|>", color=C_YELLOW, width=2.45, height=0.68, font_size=18, solid=True, text_color=BLACK)
                doc2 = _tile("Document B ...", color=C_TEAL, width=3.30, height=0.68, font_size=19)
                doc_row = VGroup(doc1, sep_tok, doc2).arrange(RIGHT, buff=0.22).move_to([0.0, 0.05, 0.0])
                doc_note = Text("Signals the transformer to reset context between documents", font=FONT_SANS, font_size=17, color=C_SILVER)
                doc_note.next_to(doc_row, DOWN, buff=0.16)

                self.play(
                    FadeIn(doc_row, shift=UP * 0.12),
                    FadeIn(doc_note),
                    ShowPassingFlash(SurroundingRectangle(sep_tok, color=C_WHITE, buff=0.05, stroke_width=2.4), time_width=0.6),
                    run_time=self.cue_time(0.90, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f1_c1c_input"):
                in_box = Rectangle(
                    width=8.60,
                    height=0.78,
                    fill_color=C_CELL_BG,
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.7,
                ).move_to([0.0, -1.75, 0.0])
                in_txt = Text("\"hello<|endoftext|>world\"", font=FONT_MONO, font_size=24, color=C_WHITE).move_to(in_box)
                in_lbl = Text("Test string containing the special token:", font=FONT_SANS, font_size=16, color=C_GOLD)
                in_lbl.next_to(in_box, UP, buff=0.12)
                in_grp = VGroup(in_lbl, in_box, in_txt)

                self.play(
                    FadeIn(in_grp, shift=UP * 0.12),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            ch1_group = VGroup(vocab_grp, doc_row, doc_note, in_grp)

        # -------------------------------------------------------------------
        # CHAPTER 2: The Default Safety Guard
        # -------------------------------------------------------------------
        with self.chapter(
            "The Default Safety Guard",
            "Calling enc.encode() without allowing special tokens raises ValueError by default.",
            slug="ch2_safety_guard",
        ):
            with self.microbeat("f1_c2a_default_call"):
                hdr2 = MathTex(r"\text{Mode 1 (Default): }\texttt{disallowed\_special='all'}", font_size=32, color=C_RED)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.18, lo=0.26, hi=0.45))
                self.set_shape_badge(r"\text{ValueError}", color=C_RED, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.18, lo=0.24, hi=0.40), rate_func=smooth)

                call_box = Rectangle(
                    width=9.20,
                    height=0.78,
                    fill_color=C_CELL_BG,
                    fill_opacity=1.0,
                    stroke_color=C_SILVER,
                    stroke_width=1.5,
                ).move_to([0.0, 1.85, 0.0])
                call_txt = Text("enc.encode(\"hello<|endoftext|>world\")", font=FONT_MONO, font_size=22, color=C_WHITE).move_to(call_box)
                gate = Line([-5.0, 0.72, 0.0], [5.0, 0.72, 0.0], color=C_RED, stroke_width=3.6)
                gate_lbl = Text("SAFETY GATE: disallowed_special = \"all\"", font=FONT_MONO, font_size=16, color=C_RED).next_to(gate, UP, buff=0.10)

                self.play(
                    FadeIn(VGroup(call_box, call_txt), shift=DOWN * 0.12),
                    Create(gate),
                    FadeIn(gate_lbl),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f1_c2b_value_error"):
                err_bg = Rectangle(
                    width=9.80,
                    height=1.42,
                    fill_color=lerp_hex("#000000", C_RED, 0.16),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=2.0,
                ).move_to([0.0, -0.55, 0.0])
                err_t1 = Text("ValueError: Encountered text corresponding to disallowed special token '<|endoftext|>'", font=FONT_MONO, font_size=15, color=C_RED).move_to([0.0, -0.25, 0.0])
                if err_t1.width > 9.30:
                    err_t1.scale_to_fit_width(9.30)
                err_t2 = Text("Declare intent explicitly via allowed_special or disallowed_special", font=FONT_SANS, font_size=17, color=C_WHITE).move_to([0.0, -0.82, 0.0])
                err_grp = VGroup(err_bg, err_t1, err_t2)

                self.play(
                    FadeIn(err_grp, shift=DOWN * 0.14),
                    ShowPassingFlash(SurroundingRectangle(err_bg, color=C_YELLOW, buff=0.05, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.90, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f1_c2c_why_guard"):
                why_banner = _banner(
                    "Prevents untrusted user text from injecting hidden document-reset tokens",
                    color=C_RED,
                    y=-2.35,
                )
                self.play(
                    FadeIn(why_banner, shift=UP * 0.10),
                    run_time=self.cue_time(0.88, lo=1.00, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            ch2_group = VGroup(call_box, call_txt, gate, gate_lbl, err_grp, why_banner)

        # -------------------------------------------------------------------
        # CHAPTER 3: Mode A - Allow the Special Token
        # -------------------------------------------------------------------
        with self.chapter(
            "Allow the Special Token",
            "allowed_special={'<|endoftext|>'} bypasses BPE and emits single ID 50256.",
            slug="ch3_allow_special",
        ):
            with self.microbeat("f1_c3a_allow_call"):
                hdr3 = MathTex(r"\text{Mode 2: }\texttt{allowed\_special=\{'}\langle|\texttt{endoftext}|\rangle\texttt{'\}}", font_size=30, color=C_GREEN)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.18, lo=0.26, hi=0.45))
                self.set_shape_badge(r"3\text{ tokens}", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.18, lo=0.24, hi=0.40), rate_func=smooth)

                code_bg = Rectangle(
                    width=10.80,
                    height=0.72,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.6,
                ).move_to([0.0, 2.05, 0.0])
                code_t = Text("enc.encode(\"hello<|endoftext|>world\", allowed_special={\"<|endoftext|>\"})", font=FONT_MONO, font_size=18, color=C_WHITE).move_to(code_bg)
                if code_t.width > 10.30:
                    code_t.scale_to_fit_width(10.30)

                self.play(
                    FadeIn(VGroup(code_bg, code_t), shift=DOWN * 0.12),
                    run_time=self.cue_time(0.88, lo=1.00, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f1_c3b_three_tokens"):
                tok_chips = VGroup(
                    _id_chip("hello", "31373", color=C_BLUE, width=1.80, height=0.68, font_size=22),
                    _id_chip("<|endoftext|>", "50256", color=C_YELLOW, width=3.10, height=0.68, font_size=21, solid_gold=True),
                    _id_chip("world", "6894", color=C_BLUE, width=1.80, height=0.68, font_size=22),
                ).arrange(RIGHT, buff=0.42).move_to([0.0, 0.15, 0.0])
                res_eq = MathTex(r"\texttt{ids} = [31373,\; 50256,\; 6894]", font_size=30, color=C_GREEN).move_to([0.0, -1.05, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.14) for c in tok_chips], lag_ratio=0.18),
                    FadeIn(res_eq, shift=UP * 0.10),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f1_c3c_bypass"):
                bypass_banner = _banner(
                    "BPE bypass: '<|endoftext|>' is extracted before regex + BPE and mapped directly to 50256",
                    color=C_YELLOW,
                    y=-2.40,
                    solid_yellow=True,
                )
                self.play(
                    FadeIn(bypass_banner, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(tok_chips[1].box, color=C_WHITE, buff=0.06, stroke_width=2.8), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            ch3_group = VGroup(code_bg, code_t, tok_chips, res_eq, bypass_banner)

        # -------------------------------------------------------------------
        # CHAPTER 4: Mode B - Ordinary Text Fallback
        # -------------------------------------------------------------------
        with self.chapter(
            "Ordinary Text Fallback",
            "disallowed_special=() splits <|endoftext|> into 7 ordinary BPE tokens.",
            slug="ch4_ordinary",
        ):
            with self.microbeat("f1_c4a_ordinary_call"):
                hdr4 = MathTex(r"\text{Mode 3: }\texttt{disallowed\_special=()}", font_size=33, color=C_GOLD)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.18, lo=0.26, hi=0.45))
                self.set_shape_badge(r"9\text{ ordinary tokens}", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                self.play(FadeOut(ch3_group), run_time=self.cue_time(0.18, lo=0.24, hi=0.40), rate_func=smooth)

                ord_bg = Rectangle(
                    width=10.60,
                    height=0.68,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.6,
                ).move_to([0.0, 2.25, 0.0])
                ord_t = Text("enc.encode(\"hello<|endoftext|>world\", disallowed_special=())", font=FONT_MONO, font_size=19, color=C_WHITE).move_to(ord_bg)
                self.play(
                    FadeIn(VGroup(ord_bg, ord_t), shift=DOWN * 0.12),
                    run_time=self.cue_time(0.88, lo=1.00, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f1_c4b_seven_pieces"):
                pieces = [
                    ("hello", "31373", C_BLUE, 1.18),
                    ("<", "27", C_GOLD, 0.68),
                    ("|", "91", C_GOLD, 0.68),
                    ("end", "437", C_GOLD, 0.96),
                    ("of", "1659", C_GOLD, 0.84),
                    ("text", "5239", C_GOLD, 1.06),
                    ("|", "91", C_GOLD, 0.68),
                    (">", "29", C_GOLD, 0.68),
                    ("world", "6894", C_BLUE, 1.18),
                ]
                ord_chips = VGroup(
                    *[_id_chip(tok, tid, color=col, width=w, height=0.56, font_size=18) for tok, tid, col, w in pieces]
                ).arrange(RIGHT, buff=0.14).move_to([0.0, 0.85, 0.0])

                seven_brace = SurroundingRectangle(VGroup(*[ord_chips[i].box for i in range(1, 8)]), color=C_GOLD, buff=0.07, stroke_width=2.0)
                seven_lbl = MathTex(r"7\text{ ordinary tokens for }\langle|\texttt{endoftext}|\rangle", font_size=23, color=C_GOLD)
                seven_lbl.next_to(seven_brace, DOWN, buff=0.14)

                self.play(
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.12) for c in ord_chips], lag_ratio=0.07),
                    Create(seven_brace),
                    FadeIn(seven_lbl),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f1_c4c_summary"):
                sum_rows = VGroup()
                specs = [
                    ("Default", "disallowed_special='all'", "Raises ValueError", C_RED),
                    ("Allow", "allowed_special={'<|endoftext|>'}", "3 tokens  [31373, 50256, 6894]", C_GREEN),
                    ("Ordinary", "disallowed_special=()", "9 tokens  (7 pieces for marker)", C_GOLD),
                ]
                for mode, arg, res, col in specs:
                    bg = Rectangle(width=10.80, height=0.52, fill_color=lerp_hex("#000000", col, 0.12), fill_opacity=1.0, stroke_color=col, stroke_width=1.4)
                    m1 = Text(mode, font=FONT_SANS, font_size=16, color=col).align_to(bg.get_left() + RIGHT * 0.24, LEFT).set_y(bg.get_y())
                    m2 = Text(arg, font=FONT_MONO, font_size=15, color=C_SILVER).align_to(bg.get_left() + RIGHT * 1.80, LEFT).set_y(bg.get_y())
                    m3 = Text(res, font=FONT_MONO, font_size=15, color=C_WHITE).align_to(bg.get_left() + RIGHT * 6.45, LEFT).set_y(bg.get_y())
                    sum_rows.add(VGroup(bg, m1, m2, m3))
                sum_rows.arrange(DOWN, buff=0.10).move_to([0.0, -1.85, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(r, shift=UP * 0.10) for r in sum_rows], lag_ratio=0.16),
                    run_time=self.cue_time(0.90, lo=1.20, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 5: Step8F2 (8:f2) - Fork cl100k_base and add two special tokens
# ===========================================================================
class Step8F2(BeatScene):
    step_id = "8:f2"
    step_title = "Fork cl100k_base and add two special tokens"

    NARRATION = [
        # Chapter 1: Inside cl100k_base (3 cues)
        {
            "id": "f2_c1a_anatomy",
            "narration": "A tiktoken Encoding object holds three components: its regex split pattern, its BPE mergeable ranks, and its dictionary of special tokens.",
            "pause": 0.28,
        },
        {
            "id": "f2_c1b_why_fork",
            "narration": "When turning a base model into a chat assistant, we need new delimiter tokens like im start and im end without retraining BPE.",
            "pause": 0.28,
        },
        {
            "id": "f2_c1c_reuse",
            "narration": "So we fork cl100k base by copying its pattern and all one hundred thousand two hundred fifty six mergeable ranks unchanged.",
            "pause": 0.28,
        },
        # Chapter 2: Extending special_tokens (3 cues)
        {
            "id": "f2_c2a_unpack",
            "narration": "Inside special tokens, we unpack the original dictionary first so end of text stays at id one hundred thousand two hundred fifty seven.",
            "pause": 0.28,
        },
        {
            "id": "f2_c2b_add_two",
            "narration": "Then we register im start and im end, either in OpenAI's reserved chat slots or appended at the end as new ids one hundred thousand two hundred seventy seven and seventy eight.",
            "pause": 0.30,
        },
        {
            "id": "f2_c2c_encode_chat",
            "narration": "Encoding a chat turn with allowed special set to all now wraps user hi in two crisp atomic delimiter ids.",
            "pause": 0.30,
        },
        # Chapter 3: Model Surgery - Resizing Matrices (3 cues)
        {
            "id": "f2_c3a_mismatch",
            "narration": "Whenever new special tokens extend the vocabulary past its original size, the neural network weights must grow to match.",
            "pause": 0.26,
        },
        {
            "id": "f2_c3b_wte_grow",
            "narration": "First, we append two brand new rows to the token embedding table wte, preserving every existing embedding vector untouched.",
            "pause": 0.28,
        },
        {
            "id": "f2_c3c_lmhead_grow",
            "narration": "Second, we append two matching rows to the output head lm head so the transformer can predict im end when finishing a reply.",
            "pause": 0.30,
        },
        # Chapter 4: Fine-Tuning the New Rows (3 cues)
        {
            "id": "f2_c4a_init",
            "narration": "Those two freshly added rows start with small random values while the rest of the pretrained vocabulary stays anchored.",
            "pause": 0.28,
        },
        {
            "id": "f2_c4b_chat_flow",
            "narration": "During chat fine-tuning, gradients shape those two new rows so the model learns turn boundaries and stops cleanly on im end.",
            "pause": 0.30,
        },
        {
            "id": "f2_c4c_takeaway",
            "narration": "Fork the Encoding dictionary, resize wte and lm head by the same number of rows, and your tokenizer and model stay in exact lockstep.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Inside cl100k_base
        # -------------------------------------------------------------------
        with self.chapter(
            "Inside cl100k_base",
            "Fork cl100k_base by reusing pat_str and mergeable_ranks while extending special_tokens.",
            slug="ch1_fork_anatomy",
        ):
            with self.microbeat("f2_c1a_anatomy"):
                hdr1 = MathTex(r"\text{Anatomy of }\texttt{tiktoken.Encoding}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.20, lo=0.28, hi=0.46))
                self.set_shape_badge(r"V = 100{,}277", color=C_BLUE, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                comp_specs = [
                    ("1. pat_str", "GPT-4 regex split pattern", C_TEAL),
                    ("2. mergeable_ranks", "100,256 BPE byte merges (0..100255)", C_BLUE),
                    ("3. special_tokens", "5 built-in control tokens (100257..100276)", C_GOLD),
                ]
                comps = VGroup()
                for name, desc, col in comp_specs:
                    bg = Rectangle(width=9.20, height=0.82, fill_color=lerp_hex("#000000", col, 0.14), fill_opacity=1.0, stroke_color=col, stroke_width=1.6)
                    t1 = Text(name, font=FONT_MONO, font_size=20, color=col).align_to(bg.get_left() + RIGHT * 0.30, LEFT).set_y(bg.get_y())
                    t2 = Text(desc, font=FONT_SANS, font_size=18, color=C_WHITE).align_to(bg.get_left() + RIGHT * 3.55, LEFT).set_y(bg.get_y())
                    comps.add(VGroup(bg, t1, t2))
                comps.arrange(DOWN, buff=0.22).move_to([0.0, 1.05, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.12) for c in comps], lag_ratio=0.18),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f2_c1b_why_fork"):
                chat_need = VGroup(
                    _tile("<|im_start|>", color=C_YELLOW, width=2.30, height=0.62, font_size=18, solid=True, text_color=BLACK),
                    _tile("user  hi", color=C_BLUE, width=2.20, height=0.62, font_size=19),
                    _tile("<|im_end|>", color=C_YELLOW, width=2.10, height=0.62, font_size=18, solid=True, text_color=BLACK),
                ).arrange(RIGHT, buff=0.18).move_to([0.0, -1.25, 0.0])
                need_lbl = Text("Goal: add chat turn delimiters without retraining BPE", font=FONT_SANS, font_size=18, color=C_YELLOW)
                need_lbl.next_to(chat_need, DOWN, buff=0.18)

                self.play(
                    FadeIn(chat_need, shift=UP * 0.12),
                    FadeIn(need_lbl),
                    run_time=self.cue_time(0.90, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f2_c1c_reuse"):
                hi_keep = VGroup(
                    SurroundingRectangle(comps[0], color=C_GREEN, buff=0.05, stroke_width=2.4),
                    SurroundingRectangle(comps[1], color=C_GREEN, buff=0.05, stroke_width=2.4),
                )
                keep_lbl = Text("reused verbatim", font=FONT_SANS, font_size=16, color=C_GREEN).next_to(hi_keep, RIGHT, buff=0.18)

                self.play(
                    Create(hi_keep),
                    FadeIn(keep_lbl, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.88, lo=1.00, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            ch1_group = VGroup(comps, chat_need, need_lbl, hi_keep, keep_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: Extending special_tokens
        # -------------------------------------------------------------------
        with self.chapter(
            "Extending special_tokens",
            "Unpack cl100k_base._special_tokens and add <|im_start|> and <|im_end|>.",
            slug="ch2_extend_dict",
        ):
            with self.microbeat("f2_c2a_unpack"):
                hdr2 = MathTex(r"\text{Forking }\texttt{special\_tokens}", font_size=34, color=C_GOLD)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.18, lo=0.26, hi=0.45))
                self.set_shape_badge(r"+2\text{ special tokens}", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.18, lo=0.24, hi=0.40), rate_func=smooth)

                dict_frame = Rectangle(
                    width=10.60,
                    height=2.85,
                    fill_color=C_CELL_BG,
                    fill_opacity=1.0,
                    stroke_color=C_DIM,
                    stroke_width=1.4,
                ).move_to([0.0, 1.05, 0.0])

                orig_rows = VGroup(
                    Text("special_tokens = {", font=FONT_MONO, font_size=18, color=C_SILVER),
                    Text("    **cl100k_base._special_tokens,   # <|endoftext|>: 100257, ... 100276", font=FONT_MONO, font_size=16, color=C_TEAL),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
                orig_rows.align_to(dict_frame.get_left() + RIGHT * 0.35, LEFT).set_y(1.92)

                self.play(
                    FadeIn(dict_frame),
                    FadeIn(orig_rows, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f2_c2b_add_two"):
                new_r1 = Rectangle(width=9.90, height=0.52, fill_color=C_YELLOW, fill_opacity=1.0, stroke_color=C_YELLOW, stroke_width=1.6)
                new_t1 = Text("    \"<|im_start|>\": 100264,   # or 100277 when appending past end", font=FONT_MONO, font_size=16, color=BLACK).align_to(new_r1.get_left() + RIGHT * 0.15, LEFT).set_y(new_r1.get_y())
                new_r2 = Rectangle(width=9.90, height=0.52, fill_color=C_YELLOW, fill_opacity=1.0, stroke_color=C_YELLOW, stroke_width=1.6)
                new_t2 = Text("    \"<|im_end|>\":   100265,   # or 100278 when appending past end", font=FONT_MONO, font_size=16, color=BLACK).align_to(new_r2.get_left() + RIGHT * 0.15, LEFT).set_y(new_r2.get_y())
                close_b = Text("}", font=FONT_MONO, font_size=18, color=C_SILVER)

                new_block = VGroup(VGroup(new_r1, new_t1), VGroup(new_r2, new_t2)).arrange(DOWN, buff=0.12)
                new_block.move_to([0.0, 0.72, 0.0])
                close_b.align_to(orig_rows, LEFT).set_y(-0.10)

                self.play(
                    FadeIn(new_block[0], shift=RIGHT * 0.16),
                    FadeIn(new_block[1], shift=RIGHT * 0.16),
                    FadeIn(close_b),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f2_c2c_encode_chat"):
                chat_chips = VGroup(
                    _id_chip("<|im_start|>", "100264", color=C_YELLOW, width=2.45, height=0.58, font_size=18, solid_gold=True),
                    _id_chip("user", "882", color=C_BLUE, width=1.40, height=0.58, font_size=19),
                    _id_chip("␣hi", "13447", color=C_BLUE, width=1.40, height=0.58, font_size=19),
                    _id_chip("<|im_end|>", "100265", color=C_YELLOW, width=2.25, height=0.58, font_size=18, solid_gold=True),
                ).arrange(RIGHT, buff=0.28).move_to([0.0, -1.70, 0.0])

                enc_lbl = Text("enc.encode(\"<|im_start|>user hi<|im_end|>\", allowed_special=\"all\")", font=FONT_MONO, font_size=16, color=C_SILVER)
                enc_lbl.move_to([0.0, -2.55, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in chat_chips], lag_ratio=0.14),
                    FadeIn(enc_lbl),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            ch2_group = VGroup(dict_frame, orig_rows, new_block, close_b, chat_chips, enc_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 3: Model Surgery - Resizing Matrices
        # -------------------------------------------------------------------
        with self.chapter(
            "Model Surgery: Resizing Weights",
            "Appending IDs 100277 and 100278 requires adding 2 rows to both wte and lm_head.",
            slug="ch3_resize_matrices",
        ):
            with self.microbeat("f2_c3a_mismatch"):
                hdr3 = MathTex(r"\text{Model Surgery: }V = 100{,}277 \rightarrow 100{,}279", font_size=33, color=C_TEAL)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.18, lo=0.26, hi=0.45))
                self.set_shape_badge(r"(V+2,\; C)", color=C_YELLOW, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.18, lo=0.24, hi=0.40), rate_func=smooth)

                # Base wte matrix on left, base lm_head on right
                wte_base = Rectangle(width=3.60, height=2.20, fill_color=lerp_hex("#000000", C_BLUE, 0.18), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.7).move_to([-3.20, 0.70, 0.0])
                wte_title = MathTex(r"\texttt{wte}\;\;(100{,}277 \times C)", font_size=24, color=C_BLUE).next_to(wte_base, UP, buff=0.16)
                wte_inner = Text("rows 0 .. 100276\n(pretrained embeddings)", font=FONT_SANS, font_size=16, color=C_SILVER).move_to(wte_base)

                lm_base = Rectangle(width=3.60, height=2.20, fill_color=lerp_hex("#000000", C_TEAL, 0.18), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.7).move_to([3.20, 0.70, 0.0])
                lm_title = MathTex(r"\texttt{lm\_head}\;\;(100{,}277 \times C)", font_size=24, color=C_TEAL).next_to(lm_base, UP, buff=0.16)
                lm_inner = Text("rows 0 .. 100276\n(pretrained logit heads)", font=FONT_SANS, font_size=16, color=C_SILVER).move_to(lm_base)

                mid_block = Rectangle(width=1.80, height=1.10, fill_color=C_CELL_BG, fill_opacity=1.0, stroke_color=C_DIM, stroke_width=1.4).move_to([0.0, 0.70, 0.0])
                mid_txt = Text("Transformer\nBlocks", font=FONT_SANS, font_size=16, color=C_SILVER).move_to(mid_block)
                a1 = Arrow([-1.35, 0.70, 0.0], [-0.92, 0.70, 0.0], buff=0.04, color=C_SILVER, stroke_width=2.0)
                a2 = Arrow([0.92, 0.70, 0.0], [1.35, 0.70, 0.0], buff=0.04, color=C_SILVER, stroke_width=2.0)

                net_base = VGroup(wte_title, wte_base, wte_inner, a1, mid_block, mid_txt, a2, lm_title, lm_base, lm_inner)

                self.play(
                    FadeIn(net_base, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f2_c3b_wte_grow"):
                wte_r1 = Rectangle(width=3.60, height=0.42, fill_color=C_YELLOW, fill_opacity=1.0, stroke_color=C_YELLOW, stroke_width=1.6)
                wte_r2 = Rectangle(width=3.60, height=0.42, fill_color=C_GOLD, fill_opacity=1.0, stroke_color=C_GOLD, stroke_width=1.6)
                wte_r1.next_to(wte_base, DOWN, buff=0.06)
                wte_r2.next_to(wte_r1, DOWN, buff=0.06)
                wte_l1 = Text("100277: <|im_start|>", font=FONT_MONO, font_size=15, color=BLACK).move_to(wte_r1)
                wte_l2 = Text("100278: <|im_end|>", font=FONT_MONO, font_size=15, color=BLACK).move_to(wte_r2)
                wte_new = VGroup(wte_r1, wte_l1, wte_r2, wte_l2)

                wte_shape_new = MathTex(r"\texttt{wte}\;\;(100{,}279 \times C)", font_size=24, color=C_YELLOW).move_to(wte_title)

                self.play(
                    FadeOut(wte_title),
                    FadeIn(wte_shape_new),
                    GrowFromEdge(wte_r1, UP), FadeIn(wte_l1),
                    GrowFromEdge(wte_r2, UP), FadeIn(wte_l2),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f2_c3c_lmhead_grow"):
                lm_r1 = Rectangle(width=3.60, height=0.42, fill_color=C_YELLOW, fill_opacity=1.0, stroke_color=C_YELLOW, stroke_width=1.6)
                lm_r2 = Rectangle(width=3.60, height=0.42, fill_color=C_GOLD, fill_opacity=1.0, stroke_color=C_GOLD, stroke_width=1.6)
                lm_r1.next_to(lm_base, DOWN, buff=0.06)
                lm_r2.next_to(lm_r1, DOWN, buff=0.06)
                lm_l1 = Text("100277: <|im_start|>", font=FONT_MONO, font_size=15, color=BLACK).move_to(lm_r1)
                lm_l2 = Text("100278: <|im_end|>", font=FONT_MONO, font_size=15, color=BLACK).move_to(lm_r2)
                lm_new = VGroup(lm_r1, lm_l1, lm_r2, lm_l2)

                lm_shape_new = MathTex(r"\texttt{lm\_head}\;\;(100{,}279 \times C)", font_size=24, color=C_YELLOW).move_to(lm_title)

                self.play(
                    FadeOut(lm_title),
                    FadeIn(lm_shape_new),
                    GrowFromEdge(lm_r1, UP), FadeIn(lm_l1),
                    GrowFromEdge(lm_r2, UP), FadeIn(lm_l2),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            ch3_group = VGroup(wte_shape_new, wte_base, wte_inner, wte_new, a1, mid_block, mid_txt, a2, lm_shape_new, lm_base, lm_inner, lm_new)

        # -------------------------------------------------------------------
        # CHAPTER 4: Fine-Tuning the New Rows
        # -------------------------------------------------------------------
        with self.chapter(
            "Fine-Tuning the New Rows",
            "Initialize the 2 new rows and fine-tune so the model learns to emit <|im_end|>.",
            slug="ch4_finetune",
        ):
            with self.microbeat("f2_c4a_init"):
                hdr4 = MathTex(r"\text{Training the New Special Token Rows}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.18, lo=0.26, hi=0.45))
                self.set_shape_badge(r"\text{ready for SFT}", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                init_hi_l = SurroundingRectangle(wte_new, color=C_WHITE, buff=0.06, stroke_width=2.2)
                init_hi_r = SurroundingRectangle(lm_new, color=C_WHITE, buff=0.06, stroke_width=2.2)
                init_note = Text("Existing 100,277 rows copied; 2 new rows randomly initialized", font=FONT_SANS, font_size=18, color=C_SILVER)
                init_note.move_to([0.0, -1.85, 0.0])

                self.play(
                    Create(init_hi_l),
                    Create(init_hi_r),
                    FadeIn(init_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f2_c4b_chat_flow"):
                flow_flash1 = ShowPassingFlash(SurroundingRectangle(wte_r1, color=C_GREEN, buff=0.05, stroke_width=3.0), time_width=0.6)
                flow_flash2 = ShowPassingFlash(SurroundingRectangle(mid_block, color=C_GREEN, buff=0.06, stroke_width=3.0), time_width=0.6)
                flow_flash3 = ShowPassingFlash(SurroundingRectangle(lm_r2, color=C_GREEN, buff=0.05, stroke_width=3.0), time_width=0.6)
                stop_note = Text("Chat fine-tuning teaches lm_head to predict <|im_end|> to stop generation", font=FONT_SANS, font_size=18, color=C_GREEN)
                stop_note.move_to([0.0, -1.85, 0.0])

                self.play(
                    FadeOut(init_note),
                    FadeIn(stop_note, shift=UP * 0.08),
                    LaggedStart(flow_flash1, flow_flash2, flow_flash3, lag_ratio=0.35),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("f2_c4c_takeaway"):
                take = _banner(
                    "Fork tiktoken.Encoding + resize wte & lm_head rows = tokenizer & model in lockstep",
                    color=C_GREEN,
                    y=-2.80,
                )
                self.play(
                    FadeIn(take, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(take, color=C_YELLOW, buff=0.04, stroke_width=2.4), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
