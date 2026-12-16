"""Video 8 Part I (SentencePiece & Llama 2) - 3Blue1Brown Manim CE 0.22.1 scenes.

Three explainer scenes matching steps/v08.py (8:i1, 8:i2, 8:i3):
  - Step8I1 (8:i1): SentencePiece preprocess and Llama 2 vocab layout
  - Step8I2 (8:i2): CodePointTokenizer: train and encode with byte fallback
  - Step8I3 (8:i3): decode: stitch code-point pieces and UTF-8 byte runs
"""
from __future__ import annotations

from manim import (
    Arrow,
    BLACK,
    Create,
    CurvedArrow,
    DOWN,
    FadeIn,
    FadeOut,
    GrowArrow,
    GrowFromEdge,
    LEFT,
    LaggedStart,
    Line,
    MathTex,
    RIGHT,
    Rectangle,
    ShowPassingFlash,
    SurroundingRectangle,
    Text,
    UP,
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

SPACE = "\u2581"  # SentencePiece meta symbol '▁'


# ---------------------------------------------------------------------------
# Shared Sharp-Corner 3b1b Helpers
# ---------------------------------------------------------------------------
def _char_tile(
    label: str,
    color: str = C_BLUE,
    width: float = 0.62,
    height: float = 0.60,
    font_size: int = 22,
    fill_mix: float = 0.16,
    solid_fill: bool = False,
    text_color: str | None = None,
    sub_tex: str | None = None,
    sub_color: str = C_SILVER,
    sub_pos=DOWN,
) -> VGroup:
    """Sharp-corner 3b1b character/piece tile with optional MathTex id annotation."""
    fill = color if solid_fill else lerp_hex("#000000", color, fill_mix)
    if text_color is None:
        text_color = BLACK if (solid_fill and color in (C_YELLOW, C_GOLD)) else C_WHITE
    box = Rectangle(
        width=width,
        height=height,
        fill_color=fill,
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.7,
    )
    txt = Text(label, font=FONT_MONO, font_size=font_size, color=text_color)
    if txt.width > width - 0.10:
        txt.scale_to_fit_width(width - 0.10)
    txt.move_to(box.get_center())
    parts = [box, txt]
    sub = None
    if sub_tex is not None:
        sub = MathTex(sub_tex, font_size=20, color=sub_color)
        sub.next_to(box, sub_pos, buff=0.10)
        parts.append(sub)
    grp = VGroup(*parts)
    grp.box = box
    grp.txt = txt
    grp.sub = sub
    return grp


def _id_piece_tile(
    id_tex: str,
    piece_str: str,
    color: str = C_BLUE,
    width: float = 1.12,
    height: float = 0.84,
    solid_top: bool = False,
) -> VGroup:
    """Two-band sharp-corner tile: MathTex token id on top, mono piece string below."""
    box = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, 0.14),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    top_h = height * 0.44
    top_bg = Rectangle(
        width=width,
        height=top_h,
        fill_color=color if solid_top else lerp_hex("#000000", color, 0.28),
        fill_opacity=1.0,
        stroke_width=0,
    )
    top_bg.align_to(box, UP)
    id_col = BLACK if (solid_top and color in (C_YELLOW, C_GOLD)) else (C_WHITE if solid_top else color)
    id_mob = MathTex(id_tex, font_size=21, color=id_col)
    if id_mob.width > width - 0.10:
        id_mob.scale_to_fit_width(width - 0.10)
    id_mob.move_to(top_bg.get_center())

    div = Line(
        [box.get_left()[0], box.get_top()[1] - top_h, 0.0],
        [box.get_right()[0], box.get_top()[1] - top_h, 0.0],
        color=color,
        stroke_width=1.0,
        stroke_opacity=0.6,
    )
    piece_mob = Text(piece_str, font=FONT_MONO, font_size=18, color=C_WHITE)
    if piece_mob.width > width - 0.12:
        piece_mob.scale_to_fit_width(width - 0.12)
    piece_mob.move_to([box.get_center()[0], box.get_bottom()[1] + (height - top_h) / 2.0, 0.0])

    grp = VGroup(box, top_bg, div, id_mob, piece_mob)
    grp.box = box
    grp.id_mob = id_mob
    grp.piece_mob = piece_mob
    return grp


def _kv_row(
    key_tex: str,
    val_str: str,
    tag_str: str,
    color: str,
    width: float = 4.50,
    height: float = 0.44,
    key_is_tex: bool = True,
) -> VGroup:
    """Sharp-corner vocabulary table row with MathTex key, mono piece, and subtle tag."""
    bg = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, 0.12),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.4,
    )
    if key_is_tex:
        k_mob = MathTex(key_tex, font_size=22, color=color)
    else:
        k_mob = Text(key_tex, font=FONT_MONO, font_size=18, color=color)
    k_mob.move_to(bg.get_left() + RIGHT * 0.56)

    sep = Line(
        [bg.get_left()[0] + 1.12, bg.get_top()[1], 0.0],
        [bg.get_left()[0] + 1.12, bg.get_bottom()[1], 0.0],
        color=C_DIM,
        stroke_width=1.2,
    )
    v_mob = Text(val_str, font=FONT_MONO, font_size=18, color=C_WHITE)
    v_mob.move_to(bg.get_left() + RIGHT * 2.18)

    items = [bg, k_mob, sep, v_mob]
    if tag_str:
        t_mob = Text(tag_str, font=FONT_SANS, font_size=14, color=C_SILVER)
        t_mob.move_to(bg.get_right() + LEFT * 0.90)
        items.append(t_mob)
    return VGroup(*items)


def _banner(
    text: str,
    color: str = C_GREEN,
    width: float = 11.40,
    height: float = 0.64,
    y: float = -2.85,
    solid_fill: bool = False,
) -> VGroup:
    """Sharp-corner bottom takeaway banner with high-contrast text."""
    fill = color if solid_fill else lerp_hex("#000000", color, 0.14)
    txt_col = BLACK if (solid_fill and color in (C_YELLOW, C_GOLD)) else C_WHITE
    bg = Rectangle(
        width=width,
        height=height,
        fill_color=fill,
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.7,
    ).move_to([0.0, y, 0.0])
    lbl = Text(text, font=FONT_SANS, font_size=18, color=txt_col)
    if lbl.width > width - 0.40:
        lbl.scale_to_fit_width(width - 0.40)
    lbl.move_to(bg.get_center())
    return VGroup(bg, lbl)


# ===========================================================================
# SCENE 1: Step8I1 (8:i1) - SentencePiece preprocess & Llama 2 vocab layout
# ===========================================================================
class Step8I1(BeatScene):
    step_id = "8:i1"
    step_title = "SentencePiece preprocess and Llama 2 vocab layout"

    NARRATION = [
        # Chapter 1: The Space Boundary Problem (3 cues)
        {
            "id": "i1_c1a_mismatch",
            "narration": "In raw text, a word at the start of a sentence looks different from the same word after a space.",
            "pause": 0.25,
        },
        {
            "id": "i1_c1b_dummy",
            "narration": "SentencePiece solves this by prepending a single dummy space to every non empty input string.",
            "pause": 0.28,
        },
        {
            "id": "i1_c1c_meta",
            "narration": "Every space then becomes the meta symbol at Unicode two five eight one, making whitespace visible inside tokens.",
            "pause": 0.30,
        },
        # Chapter 2: Reversible Preprocessing (3 cues)
        {
            "id": "i1_c2a_same_tok",
            "narration": "Now world at the start of a string and world after hello both begin with the exact same space marker.",
            "pause": 0.28,
        },
        {
            "id": "i1_c2b_no_prefix",
            "narration": "Setting add dummy prefix to false skips that leading space while still converting every inner space, and empty input stays empty.",
            "pause": 0.30,
        },
        {
            "id": "i1_c2c_reversible",
            "narration": "Because every space is stored literally inside the pieces, decoding later restores the exact original string cleanly.",
            "pause": 0.32,
        },
        # Chapter 3: Llama 2 Vocabulary Layout (3 cues)
        {
            "id": "i1_c3a_bar",
            "narration": "Llama two organizes its thirty two thousand token vocabulary into three contiguous index regions.",
            "pause": 0.28,
        },
        {
            "id": "i1_c3b_special",
            "narration": "The first three slots hold the control tokens: unknown at zero, start of sequence at one, and end of sequence at two.",
            "pause": 0.30,
        },
        {
            "id": "i1_c3c_bytes",
            "narration": "Next come two hundred fifty six byte fallback tokens from index three through two hundred fifty eight, shifted up by three.",
            "pause": 0.32,
        },
        # Chapter 4: Code-Point Pieces at 259+ (3 cues)
        {
            "id": "i1_c4a_sorted",
            "narration": "Starting at index two hundred fifty nine, build sp vocab appends every unique character from the preprocessed training text in sorted order.",
            "pause": 0.30,
        },
        {
            "id": "i1_c4b_dual",
            "narration": "We store both id to piece for decoding and its inverse char to id for fast lookups during encoding.",
            "pause": 0.30,
        },
        {
            "id": "i1_c4c_summary",
            "narration": "With control tokens, byte fallbacks, and sorted code points aligned, the base vocabulary is ready for code point BPE.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The Space Boundary Problem
        # -------------------------------------------------------------------
        with self.chapter(
            "The Space Boundary Problem",
            "Prepend one dummy space and replace every space with the SentencePiece meta symbol.",
            slug="ch1_space_problem",
        ):
            with self.microbeat("i1_c1a_mismatch"):
                hdr1 = MathTex(r"\text{SentencePiece: Reversible Spaces}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\texttt{sp\_preprocess}", color=C_GREY, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                lbl_top = Text("Start of string:", font=FONT_SANS, font_size=19, color=C_SILVER).move_to([-4.25, 1.55, 0.0])
                lbl_bot = Text("Mid sentence:", font=FONT_SANS, font_size=19, color=C_SILVER).move_to([-4.25, 0.35, 0.0])

                row_top = VGroup(*[_char_tile(c, C_BLUE, width=0.66, height=0.62) for c in "world"])
                row_top.arrange(RIGHT, buff=0.08)
                row_top.align_to([-1.20, 1.55, 0.0], LEFT).set_y(1.55)

                row_bot_sp = _char_tile("␣", C_GREY, width=0.66, height=0.62)
                row_bot_w = VGroup(*[_char_tile(c, C_BLUE, width=0.66, height=0.62) for c in "world"])
                row_bot = VGroup(row_bot_sp, *row_bot_w)
                row_bot.arrange(RIGHT, buff=0.08)
                row_bot.align_to([-1.94, 0.35, 0.0], LEFT).set_y(0.35)

                mismatch_note = MathTex(r"\text{``world''} \neq \text{`` world''}", font_size=28, color=C_RED)
                mismatch_note.move_to([4.15, 0.95, 0.0])

                self.play(
                    FadeIn(lbl_top), FadeIn(lbl_bot),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.10) for t in row_top], lag_ratio=0.07),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.10) for t in row_bot], lag_ratio=0.07),
                    FadeIn(mismatch_note, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i1_c1b_dummy"):
                dummy_sp = _char_tile("␣", C_YELLOW, width=0.66, height=0.62, solid_fill=True, text_color=BLACK)
                dummy_sp.next_to(row_top[0], LEFT, buff=0.08)
                dummy_tag = Text("+ dummy prefix", font=FONT_SANS, font_size=16, color=C_YELLOW)
                dummy_tag.next_to(dummy_sp, UP, buff=0.18)

                match_note = MathTex(r"\text{`` world''} = \text{`` world''}", font_size=28, color=C_GREEN)
                match_note.move_to([4.15, 0.95, 0.0])

                self.play(
                    FadeIn(dummy_sp, shift=RIGHT * 0.45),
                    FadeIn(dummy_tag, shift=DOWN * 0.08),
                    FadeOut(mismatch_note),
                    FadeIn(match_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i1_c1c_meta"):
                meta_lbl = Text('replace(" ", "\\u2581")', font=FONT_MONO, font_size=18, color=C_YELLOW)
                meta_lbl.move_to([0.0, -0.68, 0.0])

                meta_chars = list(SPACE + "hello" + SPACE + "world")
                meta_row = VGroup()
                for ch in meta_chars:
                    is_sp = ch == SPACE
                    t = _char_tile(
                        ch,
                        color=C_YELLOW if is_sp else C_TEAL,
                        width=0.64,
                        height=0.64,
                        font_size=24 if is_sp else 22,
                        solid_fill=is_sp,
                        text_color=BLACK if is_sp else C_WHITE,
                    )
                    meta_row.add(t)
                meta_row.arrange(RIGHT, buff=0.08)
                meta_row.move_to([0.0, -1.65, 0.0])

                u_note = MathTex(r"\text{U+2581 (LOWER ONE EIGHTH BLOCK)}", font_size=22, color=C_GOLD)
                u_note.move_to([0.0, -2.55, 0.0])

                self.play(
                    FadeIn(meta_lbl, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(t, shift=UP * 0.12) for t in meta_row], lag_ratio=0.05),
                    FadeIn(u_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.88, lo=1.30, hi=3.00, leave=0.26),
                    rate_func=smooth,
                )

            ch1_grp = VGroup(
                lbl_top, lbl_bot, row_top, row_bot, dummy_sp, dummy_tag,
                match_note, meta_lbl, meta_row, u_note,
            )

        # -------------------------------------------------------------------
        # CHAPTER 2: Reversible Preprocessing
        # -------------------------------------------------------------------
        with self.chapter(
            "Reversible Preprocessing",
            "Dummy prefix unifies word-initial tokens while keeping spaces lossless.",
            slug="ch2_reversible",
        ):
            with self.microbeat("i1_c2a_same_tok"):
                hdr2 = MathTex(r"\text{Unified Word Tokens \& Edge Cases}", font_size=34, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\texttt{add\_dummy\_prefix}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))
                self.play(FadeOut(ch1_grp), run_time=self.cue_time(0.18, lo=0.22, hi=0.38), rate_func=smooth)

                left_in = Text('"world"', font=FONT_MONO, font_size=22, color=C_SILVER).move_to([-4.60, 1.75, 0.0])
                left_arr = Arrow([-3.60, 1.75, 0.0], [-2.55, 1.75, 0.0], buff=0.0, color=C_GREY, stroke_width=2.0)
                left_tok = _char_tile(SPACE + "world", C_TEAL, width=1.65, height=0.66, font_size=22, fill_mix=0.22)
                left_tok.move_to([-1.55, 1.75, 0.0])

                right_in = Text('"hello world"', font=FONT_MONO, font_size=22, color=C_SILVER).move_to([1.35, 1.75, 0.0])
                right_arr = Arrow([2.90, 1.75, 0.0], [3.65, 1.75, 0.0], buff=0.0, color=C_GREY, stroke_width=2.0)
                r_tok1 = _char_tile(SPACE + "hello", C_BLUE, width=1.50, height=0.66, font_size=21, fill_mix=0.18)
                r_tok2 = _char_tile(SPACE + "world", C_TEAL, width=1.55, height=0.66, font_size=21, fill_mix=0.22)
                r_toks = VGroup(r_tok1, r_tok2).arrange(RIGHT, buff=0.10).move_to([5.25, 1.75, 0.0])

                arc = CurvedArrow(
                    left_tok.get_bottom() + DOWN * 0.06,
                    r_tok2.get_bottom() + DOWN * 0.06,
                    angle=0.26,
                    color=C_YELLOW,
                    stroke_width=2.2,
                )
                same_lbl = Text("Exact same token piece!", font=FONT_SANS, font_size=18, color=C_YELLOW)
                same_lbl.next_to(arc, DOWN, buff=0.08)

                self.play(
                    FadeIn(left_in), GrowArrow(left_arr), FadeIn(left_tok, shift=DOWN * 0.10),
                    FadeIn(right_in), GrowArrow(right_arr), FadeIn(r_toks, shift=DOWN * 0.10),
                    Create(arc), FadeIn(same_lbl),
                    run_time=self.cue_time(0.86, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i1_c2b_no_prefix"):
                case1_bg = Rectangle(width=5.40, height=0.72, fill_color=C_CELL_BG, fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.4)
                case1_bg.move_to([-2.95, -0.55, 0.0])
                c1_txt = Text('add_dummy_prefix=False  ->  "hello' + SPACE + 'world"', font=FONT_MONO, font_size=15, color=C_WHITE)
                c1_txt.move_to(case1_bg.get_center())

                case2_bg = Rectangle(width=5.00, height=0.72, fill_color=C_CELL_BG, fill_opacity=1.0, stroke_color=C_GOLD, stroke_width=1.4)
                case2_bg.move_to([3.05, -0.55, 0.0])
                c2_txt = Text('sp_preprocess("")  ->  ""  (no dummy)', font=FONT_MONO, font_size=15, color=C_GOLD)
                c2_txt.move_to(case2_bg.get_center())

                cases_grp = VGroup(case1_bg, c1_txt, case2_bg, c2_txt)
                self.play(
                    FadeIn(case1_bg), FadeIn(c1_txt, shift=DOWN * 0.08),
                    FadeIn(case2_bg), FadeIn(c2_txt, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i1_c2c_reversible"):
                pipe_a = _char_tile(SPACE + "hello" + SPACE + "world", C_BLUE, width=2.60, height=0.66, font_size=20)
                pipe_arr1 = Arrow(LEFT * 0.55, RIGHT * 0.55, buff=0.0, color=C_SILVER, stroke_width=2.0)
                pipe_b = _char_tile("␣hello␣world", C_GOLD, width=2.60, height=0.66, font_size=20)
                pipe_arr2 = Arrow(LEFT * 0.55, RIGHT * 0.55, buff=0.0, color=C_SILVER, stroke_width=2.0)
                pipe_c = _char_tile("hello world", C_GREEN, width=2.40, height=0.66, font_size=20)
                rev_pipe = VGroup(pipe_a, pipe_arr1, pipe_b, pipe_arr2, pipe_c).arrange(RIGHT, buff=0.18)
                rev_pipe.move_to([0.0, -2.05, 0.0])

                lbl_step1 = Text(SPACE + " -> space", font=FONT_SANS, font_size=14, color=C_GOLD).next_to(pipe_arr1, UP, buff=0.20)
                lbl_step2 = Text("strip 1 dummy", font=FONT_SANS, font_size=14, color=C_GREEN).next_to(pipe_arr2, UP, buff=0.20)
                rev_grp = VGroup(rev_pipe, lbl_step1, lbl_step2)

                self.play(
                    LaggedStart(*[FadeIn(m, shift=RIGHT * 0.12) for m in rev_pipe], lag_ratio=0.12),
                    FadeIn(lbl_step1), FadeIn(lbl_step2),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            ch2_grp = VGroup(
                left_in, left_arr, left_tok, right_in, right_arr, r_toks,
                arc, same_lbl, cases_grp, rev_grp,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: Llama 2 Vocabulary Layout
        # -------------------------------------------------------------------
        with self.chapter(
            "Llama 2 Vocabulary Layout",
            "Contiguous id layout: 0..2 special tokens, 3..258 raw bytes, 259+ pieces.",
            slug="ch3_vocab_layout",
        ):
            with self.microbeat("i1_c3a_bar"):
                hdr3 = MathTex(r"\text{Llama 2 Vocabulary Layout } (V = 32{,}000)", font_size=34, color=C_GOLD)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.45))
                self.set_shape_badge(r"0..2 \mid 3..258 \mid 259+", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))
                self.play(FadeOut(ch2_grp), run_time=self.cue_time(0.18, lo=0.22, hi=0.38), rate_func=smooth)

                # Full-width segmented map bar at y = 2.00
                bar_y = 2.00
                bar_h = 0.72
                seg_sp = Rectangle(width=1.40, height=bar_h, fill_color=lerp_hex("#000000", C_RED, 0.35), fill_opacity=1.0, stroke_color=C_RED, stroke_width=1.8)
                seg_by = Rectangle(width=3.20, height=bar_h, fill_color=lerp_hex("#000000", C_GOLD, 0.30), fill_opacity=1.0, stroke_color=C_GOLD, stroke_width=1.8)
                seg_cp = Rectangle(width=7.00, height=bar_h, fill_color=lerp_hex("#000000", C_BLUE, 0.24), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.8)
                bar_segs = VGroup(seg_sp, seg_by, seg_cp).arrange(RIGHT, buff=0.0).move_to([0.0, bar_y, 0.0])

                t_sp = Text("Special (3)", font=FONT_SANS, font_size=15, color=C_WHITE).move_to(seg_sp)
                t_by = Text("Byte Fallback (256)", font=FONT_SANS, font_size=16, color=C_WHITE).move_to(seg_by)
                t_cp = Text("Code-Point Pieces & BPE Merges (31,741)", font=FONT_SANS, font_size=17, color=C_WHITE).move_to(seg_cp)

                tick0 = MathTex("0", font_size=22, color=C_RED).move_to([seg_sp.get_left()[0], bar_y - 0.56, 0.0])
                tick3 = MathTex("3", font_size=22, color=C_GOLD).move_to([seg_by.get_left()[0], bar_y - 0.56, 0.0])
                tick259 = MathTex("259", font_size=22, color=C_BLUE).move_to([seg_cp.get_left()[0], bar_y - 0.56, 0.0])
                tickend = MathTex(r"31{,}999", font_size=22, color=C_SILVER).move_to([seg_cp.get_right()[0] - 0.10, bar_y - 0.56, 0.0])

                vocab_bar = VGroup(bar_segs, t_sp, t_by, t_cp, tick0, tick3, tick259, tickend)

                self.play(
                    LaggedStart(
                        GrowFromEdge(seg_sp, LEFT),
                        GrowFromEdge(seg_by, LEFT),
                        GrowFromEdge(seg_cp, LEFT),
                        lag_ratio=0.22,
                    ),
                    FadeIn(t_sp), FadeIn(t_by), FadeIn(t_cp),
                    FadeIn(tick0), FadeIn(tick3), FadeIn(tick259), FadeIn(tickend),
                    run_time=self.cue_time(0.86, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i1_c3b_special"):
                sp_title = Text("Control Tokens (0..2)", font=FONT_SANS, font_size=18, color=C_RED).move_to([-3.65, 0.72, 0.0])
                sp_rows = VGroup(
                    _kv_row("0", "<unk>", "unknown", C_RED, width=4.40, height=0.48),
                    _kv_row("1", "<s>", "start seq", C_PURPLE, width=4.40, height=0.48),
                    _kv_row("2", "</s>", "end seq", C_PURPLE, width=4.40, height=0.48),
                ).arrange(DOWN, buff=0.14).move_to([-3.65, -0.58, 0.0])

                self.play(
                    FadeIn(sp_title, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(r, shift=DOWN * 0.10) for r in sp_rows], lag_ratio=0.16),
                    ShowPassingFlash(SurroundingRectangle(seg_sp, color=C_YELLOW, buff=0.04, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i1_c3c_bytes"):
                by_title = Text("Byte Fallback Tokens (3..258)", font=FONT_SANS, font_size=18, color=C_GOLD).move_to([2.45, 0.72, 0.0])
                by_rows = VGroup(
                    _kv_row("3", "<0x00>", "byte 0", C_GOLD, width=5.40, height=0.44),
                    _kv_row("68", "<0x41>", "byte 65 ('A')", C_GOLD, width=5.40, height=0.44),
                    _kv_row("258", "<0xFF>", "byte 255", C_GOLD, width=5.40, height=0.44),
                ).arrange(DOWN, buff=0.14).move_to([2.45, -0.45, 0.0])

                by_formula = MathTex(r"\text{id}(b) = 3 + b \quad (b \in \{0, \dots, 255\})", font_size=26, color=C_YELLOW)
                by_formula.move_to([2.45, -1.95, 0.0])

                self.play(
                    FadeIn(by_title, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(r, shift=DOWN * 0.10) for r in by_rows], lag_ratio=0.16),
                    FadeIn(by_formula, shift=UP * 0.08),
                    ShowPassingFlash(SurroundingRectangle(seg_by, color=C_YELLOW, buff=0.04, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            ch3_detail = VGroup(sp_title, sp_rows, by_title, by_rows, by_formula)

        # -------------------------------------------------------------------
        # CHAPTER 4: Code-Point Pieces at 259+
        # -------------------------------------------------------------------
        with self.chapter(
            "Code-Point Pieces at 259+",
            "Sorted unique seen characters fill ids 259+ in synchronized lookup dicts.",
            slug="ch4_codepoints",
        ):
            with self.microbeat("i1_c4a_sorted"):
                hdr4 = MathTex(r"\text{Base Code Points: } 259 \dots 271", font_size=34, color=C_BLUE)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\texttt{id\_to\_piece} \leftrightarrow \texttt{char\_to\_id}", color=C_BLUE, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))
                self.play(FadeOut(ch3_detail), run_time=self.cue_time(0.18, lo=0.22, hi=0.38), rate_func=smooth)

                seen_samples = [
                    ("259", ","),
                    ("260", "."),
                    ("261", "a"),
                    ("262", "c"),
                    ("263", "e"),
                    ("264", "h"),
                    ("270", "t"),
                    ("271", SPACE),
                ]
                cp_tiles = VGroup()
                for idx_s, ch in seen_samples:
                    is_sp = ch == SPACE
                    t = _id_piece_tile(
                        idx_s,
                        ch,
                        color=C_YELLOW if is_sp else C_BLUE,
                        width=1.08,
                        height=0.84,
                        solid_top=is_sp,
                    )
                    cp_tiles.add(t)
                cp_tiles.arrange(RIGHT, buff=0.14).move_to([0.0, 0.55, 0.0])

                sorted_note = Text(
                    "sorted(set(sp_preprocess(train_text)))  ->  13 seen characters",
                    font=FONT_MONO,
                    font_size=16,
                    color=C_SILVER,
                ).move_to([0.0, -0.25, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.12) for t in cp_tiles], lag_ratio=0.07),
                    FadeIn(sorted_note, shift=UP * 0.06),
                    ShowPassingFlash(SurroundingRectangle(seg_cp, color=C_YELLOW, buff=0.04, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.86, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i1_c4b_dual"):
                d_left_title = Text("id_to_piece (decode)", font=FONT_SANS, font_size=16, color=C_BLUE).move_to([-3.05, -0.82, 0.0])
                d_left = VGroup(
                    _kv_row("259", "','", "", C_BLUE, width=3.20, height=0.40),
                    _kv_row("261", "'a'", "", C_BLUE, width=3.20, height=0.40),
                    _kv_row("271", "'" + SPACE + "'", "", C_GOLD, width=3.20, height=0.40),
                ).arrange(DOWN, buff=0.08).move_to([-3.05, -1.72, 0.0])

                d_right_title = Text("char_to_id (encode)", font=FONT_SANS, font_size=16, color=C_TEAL).move_to([3.05, -0.82, 0.0])
                d_right = VGroup(
                    _kv_row("','", "259", "", C_TEAL, width=3.20, height=0.40, key_is_tex=False),
                    _kv_row("'a'", "261", "", C_TEAL, width=3.20, height=0.40, key_is_tex=False),
                    _kv_row("'" + SPACE + "'", "271", "", C_GOLD, width=3.20, height=0.40, key_is_tex=False),
                ).arrange(DOWN, buff=0.08).move_to([3.05, -1.72, 0.0])

                mid_arr = MathTex(r"\Longleftrightarrow", font_size=36, color=C_YELLOW).move_to([0.0, -1.72, 0.0])

                self.play(
                    FadeIn(d_left_title), FadeIn(d_right_title),
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.10) for r in d_left], lag_ratio=0.12),
                    LaggedStart(*[FadeIn(r, shift=LEFT * 0.10) for r in d_right], lag_ratio=0.12),
                    FadeIn(mid_arr),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i1_c4c_summary"):
                sum_ban = _banner(
                    "0..2 special   |   3..258 byte fallback (<0x00>..<0xFF>)   |   259+ seen code points & merges",
                    color=C_GREEN,
                    width=11.60,
                    height=0.58,
                    y=-2.95,
                )
                self.play(
                    FadeIn(sum_ban, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(seg_sp, color=C_YELLOW, buff=0.03, stroke_width=2.4), time_width=0.5),
                    ShowPassingFlash(SurroundingRectangle(seg_by, color=C_YELLOW, buff=0.03, stroke_width=2.4), time_width=0.5),
                    ShowPassingFlash(SurroundingRectangle(seg_cp, color=C_YELLOW, buff=0.03, stroke_width=2.4), time_width=0.5),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 2: Step8I2 (8:i2) - CodePointTokenizer: train & encode w/ byte fallback
# ===========================================================================
class Step8I2(BeatScene):
    step_id = "8:i2"
    step_title = "CodePointTokenizer: train and encode with byte fallback"

    NARRATION = [
        # Chapter 1: Code-Point BPE Training (3 cues)
        {
            "id": "i2_c1a_contrast",
            "narration": "Unlike tiktoken which runs BPE over raw UTF eight bytes, SentencePiece merges Unicode code points directly.",
            "pause": 0.25,
        },
        {
            "id": "i2_c1b_init_ids",
            "narration": "During training, every character in the preprocessed corpus maps straight into its base code point id.",
            "pause": 0.28,
        },
        {
            "id": "i2_c1c_train_loop",
            "narration": "Each round merges the most frequent neighbor pair into the next vocabulary id and concatenates the two strings.",
            "pause": 0.30,
        },
        # Chapter 2: Encoding Known Characters (3 cues)
        {
            "id": "i2_c2a_lookup",
            "narration": "To encode new text, we run sp preprocess and look up every seen character in char to id.",
            "pause": 0.28,
        },
        {
            "id": "i2_c2b_earliest",
            "narration": "Then we repeatedly merge the neighbor pair with the lowest learned merge id until no valid merge remains.",
            "pause": 0.30,
        },
        {
            "id": "i2_c2c_dummy_match",
            "narration": "Because of the dummy prefix, encoding cat at the start matches encoding space cat without the prefix.",
            "pause": 0.32,
        },
        # Chapter 3: Byte Fallback for Unseen Symbols (3 cues)
        {
            "id": "i2_c3a_unseen",
            "narration": "What happens when the tokenizer encounters an unseen Korean syllable that never appeared in the training corpus?",
            "pause": 0.28,
        },
        {
            "id": "i2_c3b_unk_fail",
            "narration": "When byte fallback is off, the unseen character collapses to unknown token zero, erasing the original symbol forever.",
            "pause": 0.30,
        },
        {
            "id": "i2_c3c_fallback",
            "narration": "With byte fallback enabled, we emit its UTF eight bytes shifted up by three into the byte token range.",
            "pause": 0.32,
        },
        # Chapter 4: Zero Unknowns, Exact Coverage (3 cues)
        {
            "id": "i2_c4a_mixed",
            "narration": "Mixed text seamlessly combines merged code point pieces for common words with shifted byte runs for rare characters.",
            "pause": 0.28,
        },
        {
            "id": "i2_c4b_no_merge_bytes",
            "narration": "Because byte fallback ids were never merged during training, the merge loop passes right over them unchanged.",
            "pause": 0.30,
        },
        {
            "id": "i2_c4c_takeaway",
            "narration": "Code point BPE with byte fallback keeps frequent text compact while guaranteeing that unknown token zero never triggers.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Code-Point BPE Training
        # -------------------------------------------------------------------
        with self.chapter(
            "Code-Point BPE Training",
            "SentencePiece runs BPE over Unicode code-point ids instead of raw UTF-8 bytes.",
            slug="ch1_cp_training",
        ):
            with self.microbeat("i2_c1a_contrast"):
                hdr1 = MathTex(r"\text{Code-Point BPE vs Byte-Level BPE}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.46))
                self.set_shape_badge(r"\texttt{CodePointTokenizer.train}", color=C_BLUE, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                # Two comparison lanes
                tk_lbl = Text("tiktoken:", font=FONT_SANS, font_size=18, color=C_GREY).move_to([-5.10, 1.85, 0.0])
                tk_boxes = VGroup(
                    _char_tile("text", C_GREY, width=1.40, height=0.58, font_size=18),
                    Arrow(LEFT * 0.35, RIGHT * 0.35, buff=0.0, color=C_GREY, stroke_width=1.8),
                    _char_tile("UTF-8 bytes (0..255)", C_GREY, width=3.10, height=0.58, font_size=17),
                    Arrow(LEFT * 0.35, RIGHT * 0.35, buff=0.0, color=C_GREY, stroke_width=1.8),
                    _char_tile("BPE merges", C_GREY, width=2.00, height=0.58, font_size=18),
                ).arrange(RIGHT, buff=0.18).align_to([-3.85, 1.85, 0.0], LEFT).set_y(1.85)

                sp_lbl = Text("SentencePiece:", font=FONT_SANS, font_size=18, color=C_BLUE).move_to([-5.10, 0.85, 0.0])
                sp_boxes = VGroup(
                    _char_tile("text", C_BLUE, width=1.40, height=0.58, font_size=18),
                    Arrow(LEFT * 0.35, RIGHT * 0.35, buff=0.0, color=C_BLUE, stroke_width=2.0),
                    _char_tile("code points (259+)", C_TEAL, width=3.10, height=0.58, font_size=17),
                    Arrow(LEFT * 0.35, RIGHT * 0.35, buff=0.0, color=C_BLUE, stroke_width=2.0),
                    _char_tile("BPE merges", C_BLUE, width=2.00, height=0.58, font_size=18),
                ).arrange(RIGHT, buff=0.18).align_to([-3.85, 0.85, 0.0], LEFT).set_y(0.85)

                lanes = VGroup(tk_lbl, tk_boxes, sp_lbl, sp_boxes)
                self.play(
                    FadeIn(tk_lbl), LaggedStart(*[FadeIn(m, shift=RIGHT * 0.08) for m in tk_boxes], lag_ratio=0.08),
                    FadeIn(sp_lbl), LaggedStart(*[FadeIn(m, shift=RIGHT * 0.08) for m in sp_boxes], lag_ratio=0.08),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i2_c1b_init_ids"):
                # "the cat" -> ▁ t h e ▁ c a t -> [271, 270, 264, 263, 271, 262, 261, 270]
                seq_data = [
                    (SPACE, "271", C_GOLD),
                    ("t", "270", C_BLUE),
                    ("h", "264", C_BLUE),
                    ("e", "263", C_BLUE),
                    (SPACE, "271", C_GOLD),
                    ("c", "262", C_BLUE),
                    ("a", "261", C_BLUE),
                    ("t", "270", C_BLUE),
                ]
                seq_tiles = VGroup(
                    *[_id_piece_tile(i_s, ch, color=col, width=0.96, height=0.80) for ch, i_s, col in seq_data]
                ).arrange(RIGHT, buff=0.12).move_to([0.0, -0.60, 0.0])

                seq_lbl = Text('sp_preprocess("the cat")  ->  base code-point ids', font=FONT_MONO, font_size=16, color=C_SILVER)
                seq_lbl.next_to(seq_tiles, UP, buff=0.18)

                self.play(
                    FadeIn(seq_lbl, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.12) for t in seq_tiles], lag_ratio=0.06),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i2_c1c_train_loop"):
                # Highlight top pair ('a', 't') = (261, 270) count=9 -> 272 ('at')
                pair_hi = SurroundingRectangle(VGroup(seq_tiles[6], seq_tiles[7]), color=C_YELLOW, buff=0.06, stroke_width=2.5)
                merge_card = Rectangle(
                    width=10.60,
                    height=0.92,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.6,
                ).move_to([0.0, -2.15, 0.0])

                m_eq = MathTex(
                    r"\text{top pair } (261, 270)\text{ [count 9]} \;\longrightarrow\; \texttt{id\_to\_piece}[272] = \text{``a''} + \text{``t''} = \text{``at''}",
                    font_size=24,
                    color=C_WHITE,
                ).move_to(merge_card.get_center())

                self.play(
                    Create(pair_hi),
                    FadeIn(merge_card, shift=UP * 0.10),
                    FadeIn(m_eq, shift=UP * 0.10),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            ch1_grp = VGroup(lanes, seq_lbl, seq_tiles, pair_hi, merge_card, m_eq)

        # -------------------------------------------------------------------
        # CHAPTER 2: Encoding Known Characters
        # -------------------------------------------------------------------
        with self.chapter(
            "Encoding Known Characters",
            "Look up characters in char_to_id and merge the earliest learned pair first.",
            slug="ch2_encode_seen",
        ):
            with self.microbeat("i2_c2a_lookup"):
                hdr2 = MathTex(r"\text{Encode: Lookup \& Earliest-Merge Loop}", font_size=34, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\texttt{encode('cat')}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))
                self.play(FadeOut(ch1_grp), run_time=self.cue_time(0.18, lo=0.22, hi=0.38), rate_func=smooth)

                in_str = Text('encode("cat")', font=FONT_MONO, font_size=22, color=C_WHITE).move_to([-4.55, 1.75, 0.0])
                arr_pre = Arrow([-3.10, 1.75, 0.0], [-2.05, 1.75, 0.0], buff=0.0, color=C_GREY, stroke_width=2.0)

                cat_init = VGroup(
                    _id_piece_tile("271", SPACE, C_GOLD, width=1.10, height=0.84),
                    _id_piece_tile("262", "c", C_BLUE, width=1.10, height=0.84),
                    _id_piece_tile("261", "a", C_BLUE, width=1.10, height=0.84),
                    _id_piece_tile("270", "t", C_BLUE, width=1.10, height=0.84),
                ).arrange(RIGHT, buff=0.18).move_to([0.85, 1.75, 0.0])

                self.play(
                    FadeIn(in_str), GrowArrow(arr_pre),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.12) for t in cat_init], lag_ratio=0.10),
                    run_time=self.cue_time(0.86, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i2_c2b_earliest"):
                # Show candidate pair ranks under cat_init
                rank_lbls = VGroup(
                    MathTex(r"(271,262)\to\infty", font_size=21, color=C_GREY).move_to([-0.40, 0.72, 0.0]),
                    MathTex(r"(262,261)\to\infty", font_size=21, color=C_GREY).move_to([1.30, 0.72, 0.0]),
                    MathTex(r"(261,270)\to 272", font_size=22, color=C_YELLOW).move_to([3.15, 0.72, 0.0]),
                )
                hi_at = SurroundingRectangle(VGroup(cat_init[2], cat_init[3]), color=C_YELLOW, buff=0.06, stroke_width=2.4)
                down_arr = Arrow([0.85, 0.30, 0.0], [0.85, -0.35, 0.0], buff=0.0, color=C_TEAL, stroke_width=2.2)

                cat_merged = VGroup(
                    _id_piece_tile("271", SPACE, C_GOLD, width=1.15, height=0.84),
                    _id_piece_tile("262", "c", C_BLUE, width=1.15, height=0.84),
                    _id_piece_tile("272", "at", C_TEAL, width=1.45, height=0.84),
                ).arrange(RIGHT, buff=0.18).move_to([0.85, -1.00, 0.0])

                stop_note = Text("next min rank = inf  ->  stop", font=FONT_MONO, font_size=15, color=C_SILVER)
                stop_note.next_to(cat_merged, RIGHT, buff=0.32)

                self.play(
                    FadeIn(rank_lbls), Create(hi_at), GrowArrow(down_arr),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.12) for t in cat_merged], lag_ratio=0.12),
                    FadeIn(stop_note),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i2_c2c_dummy_match"):
                eq_banner = _banner(
                    'encode("cat")  ==  encode(" cat", add_dummy_prefix=False)  ==  [271, 262, 272]',
                    color=C_TEAL,
                    width=11.40,
                    height=0.64,
                    y=-2.55,
                )
                self.play(
                    FadeIn(eq_banner, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(cat_merged, color=C_YELLOW, buff=0.06, stroke_width=2.5), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            ch2_grp = VGroup(in_str, arr_pre, cat_init, rank_lbls, hi_at, down_arr, cat_merged, stop_note, eq_banner)

        # -------------------------------------------------------------------
        # CHAPTER 3: Byte Fallback for Unseen Symbols
        # -------------------------------------------------------------------
        with self.chapter(
            "Byte Fallback for Unseen Symbols",
            "Unseen characters fall back to shifted UTF-8 byte tokens 3 + b instead of <unk>.",
            slug="ch3_byte_fallback",
        ):
            with self.microbeat("i2_c3a_unseen"):
                hdr3 = MathTex(r"\text{Unseen Character: }\langle\text{unk}\rangle\text{ vs Byte Fallback}", font_size=34, color=C_GOLD)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\texttt{byte\_fallback=True}", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))
                self.play(FadeOut(ch2_grp), run_time=self.cue_time(0.18, lo=0.22, hi=0.38), rate_func=smooth)

                t_sp = _id_piece_tile("271", SPACE, C_BLUE, width=1.10, height=0.84)
                t_ko = _id_piece_tile("?", "안", C_RED, width=1.10, height=0.84)
                unseen_pair = VGroup(t_sp, t_ko).arrange(RIGHT, buff=0.22).move_to([0.0, 1.80, 0.0])

                found_lbl = Text("in char_to_id", font=FONT_SANS, font_size=15, color=C_BLUE).next_to(t_sp, LEFT, buff=0.22)
                miss_lbl = Text("NOT in char_to_id!", font=FONT_SANS, font_size=16, color=C_RED).next_to(t_ko, RIGHT, buff=0.22)

                self.play(
                    FadeIn(t_sp, shift=DOWN * 0.10), FadeIn(found_lbl),
                    FadeIn(t_ko, shift=DOWN * 0.10), FadeIn(miss_lbl),
                    ShowPassingFlash(SurroundingRectangle(t_ko, color=C_RED, buff=0.06, stroke_width=2.8), time_width=0.6),
                    run_time=self.cue_time(0.86, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i2_c3b_unk_fail"):
                # Left branch: byte_fallback=False -> <unk> (0)
                unk_panel = Rectangle(
                    width=5.20, height=2.55,
                    fill_color=lerp_hex("#000000", C_RED, 0.08), fill_opacity=1.0,
                    stroke_color=C_RED, stroke_width=1.6,
                ).move_to([-3.10, -0.75, 0.0])
                unk_hdr = Text("byte_fallback = False", font=FONT_MONO, font_size=16, color=C_RED).move_to([-3.10, 0.18, 0.0])
                unk_tok = _id_piece_tile("0", "<unk>", C_RED, width=1.35, height=0.84).move_to([-3.10, -0.78, 0.0])
                unk_loss = Text("Original syllable lost forever", font=FONT_SANS, font_size=16, color=C_SILVER).move_to([-3.10, -1.62, 0.0])
                arr_l = Arrow([t_ko.get_bottom()[0] - 0.10, 1.32, 0.0], [-2.50, 0.56, 0.0], buff=0.0, color=C_RED, stroke_width=2.0)
                unk_grp = VGroup(unk_panel, unk_hdr, unk_tok, unk_loss, arr_l)

                self.play(
                    GrowArrow(arr_l), FadeIn(unk_panel), FadeIn(unk_hdr),
                    FadeIn(unk_tok, shift=DOWN * 0.12), FadeIn(unk_loss),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i2_c3c_fallback"):
                # Right branch: byte_fallback=True -> [236, 149, 136] + 3 -> [239, 152, 139]
                bf_panel = Rectangle(
                    width=6.00, height=2.55,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.08), fill_opacity=1.0,
                    stroke_color=C_GOLD, stroke_width=1.6,
                ).move_to([2.95, -0.75, 0.0])
                bf_hdr = Text("byte_fallback = True  (id = 3 + b)", font=FONT_MONO, font_size=16, color=C_GOLD).move_to([2.95, 0.18, 0.0])
                bf_raw = MathTex(r"\text{UTF-8: } [236,\; 149,\; 136] \;+\; 3", font_size=22, color=C_SILVER).move_to([2.95, -0.28, 0.0])

                bf_tiles = VGroup(
                    _id_piece_tile("239", "<0xEC>", C_GOLD, width=1.42, height=0.80, solid_top=True),
                    _id_piece_tile("152", "<0x95>", C_GOLD, width=1.42, height=0.80, solid_top=True),
                    _id_piece_tile("139", "<0x88>", C_GOLD, width=1.42, height=0.80, solid_top=True),
                ).arrange(RIGHT, buff=0.18).move_to([2.95, -1.22, 0.0])

                arr_r = Arrow([t_ko.get_bottom()[0] + 0.10, 1.32, 0.0], [2.40, 0.56, 0.0], buff=0.0, color=C_GOLD, stroke_width=2.0)
                bf_grp = VGroup(bf_panel, bf_hdr, bf_raw, bf_tiles, arr_r)

                self.play(
                    GrowArrow(arr_r), FadeIn(bf_panel), FadeIn(bf_hdr), FadeIn(bf_raw),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.12) for t in bf_tiles], lag_ratio=0.14),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            ch3_grp = VGroup(unseen_pair, found_lbl, miss_lbl, unk_grp, bf_grp)

        # -------------------------------------------------------------------
        # CHAPTER 4: Zero Unknowns, Exact Coverage
        # -------------------------------------------------------------------
        with self.chapter(
            "Zero Unknowns, Exact Coverage",
            "Mixed text merges known code points while keeping byte-fallback runs intact.",
            slug="ch4_zero_unk",
        ):
            with self.microbeat("i2_c4a_mixed"):
                hdr4 = MathTex(r"\text{Mixed Output: Pieces + Byte Fallback}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.45))
                self.set_shape_badge(r"0\;\langle\text{unk}\rangle\text{ tokens}", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))
                self.play(FadeOut(ch3_grp), run_time=self.cue_time(0.18, lo=0.22, hi=0.38), rate_func=smooth)

                mix_lbl = Text('encode("cat 안", byte_fallback=True)', font=FONT_MONO, font_size=20, color=C_WHITE)
                mix_lbl.move_to([0.0, 2.05, 0.0])

                # Exact ids: [271, 262, 277, 239, 152, 139] -> ['▁', 'c', 'at▁', '<0xEC>', '<0x95>', '<0x88>']
                mix_tiles = VGroup(
                    _id_piece_tile("271", SPACE, C_BLUE, width=1.12, height=0.88),
                    _id_piece_tile("262", "c", C_BLUE, width=1.12, height=0.88),
                    _id_piece_tile("277", "at" + SPACE, C_TEAL, width=1.28, height=0.88),
                    _id_piece_tile("239", "<0xEC>", C_GOLD, width=1.36, height=0.88, solid_top=True),
                    _id_piece_tile("152", "<0x95>", C_GOLD, width=1.36, height=0.88, solid_top=True),
                    _id_piece_tile("139", "<0x88>", C_GOLD, width=1.36, height=0.88, solid_top=True),
                ).arrange(RIGHT, buff=0.16).move_to([0.0, 0.85, 0.0])

                self.play(
                    FadeIn(mix_lbl, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.14) for t in mix_tiles], lag_ratio=0.09),
                    run_time=self.cue_time(0.86, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i2_c4b_no_merge_bytes"):
                left_br = SurroundingRectangle(VGroup(mix_tiles[0], mix_tiles[1], mix_tiles[2]), color=C_TEAL, buff=0.08, stroke_width=2.0)
                right_br = SurroundingRectangle(VGroup(mix_tiles[3], mix_tiles[4], mix_tiles[5]), color=C_GOLD, buff=0.08, stroke_width=2.0)

                l_cap = Text("Merged code-point pieces (>= 259)", font=FONT_SANS, font_size=16, color=C_TEAL).next_to(left_br, DOWN, buff=0.20)
                r_cap = Text("Untouched byte run (never in merges)", font=FONT_SANS, font_size=16, color=C_GOLD).next_to(right_br, DOWN, buff=0.20)

                inf_note = MathTex(r"\texttt{merges.get}((239, 152), \infty) = \infty", font_size=24, color=C_SILVER)
                inf_note.move_to([0.0, -1.15, 0.0])

                self.play(
                    Create(left_br), Create(right_br),
                    FadeIn(l_cap, shift=UP * 0.06), FadeIn(r_cap, shift=UP * 0.06),
                    FadeIn(inf_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i2_c4c_takeaway"):
                take = _banner(
                    "Common words compress as code points   |   Unseen Unicode falls back losslessly to 3 + b",
                    color=C_GREEN,
                    width=11.40,
                    height=0.64,
                    y=-2.45,
                )
                self.play(
                    FadeIn(take, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(mix_tiles, color=C_YELLOW, buff=0.10, stroke_width=2.4), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 3: Step8I3 (8:i3) - decode: stitch code-point pieces & UTF-8 byte runs
# ===========================================================================
class Step8I3(BeatScene):
    step_id = "8:i3"
    step_title = "decode: stitch code-point pieces and UTF-8 byte runs"

    NARRATION = [
        # Chapter 1: Two Kinds of Token IDs (3 cues)
        {
            "id": "i3_c1a_mixed_stream",
            "narration": "Decoding SentencePiece ids is subtle because one sequence mixes control markers, string pieces, and single raw byte tokens.",
            "pause": 0.25,
        },
        {
            "id": "i3_c1b_why_buffer",
            "narration": "A lone UTF eight byte like zero x E C is incomplete by itself, so we cannot decode byte tokens individually.",
            "pause": 0.28,
        },
        {
            "id": "i3_c1c_two_buckets",
            "narration": "Instead, decode keeps an output list for text pieces alongside a temporary byte array buffer for adjacent byte tokens.",
            "pause": 0.30,
        },
        # Chapter 2: Walking the Stream & Flushing Runs (3 cues)
        {
            "id": "i3_c2a_special_piece",
            "narration": "As we scan the ids, start and end markers one and two are skipped, while regular string pieces go straight into out.",
            "pause": 0.28,
        },
        {
            "id": "i3_c2b_accumulate",
            "narration": "Whenever an id lies between three and two hundred fifty eight, we subtract three and append that raw byte to the buffer.",
            "pause": 0.30,
        },
        {
            "id": "i3_c2c_flush",
            "narration": "As soon as a non byte token arrives, we flush the buffer as UTF eight with errors set to replace, then clear it.",
            "pause": 0.32,
        },
        # Chapter 3: Trailing Runs & Edge Cases (3 cues)
        {
            "id": "i3_c3a_trailing",
            "narration": "We also check if the buffer is non empty after the loop so a trailing multi byte character is never dropped.",
            "pause": 0.28,
        },
        {
            "id": "i3_c3b_invalid",
            "narration": "If a language model ever predicts a lone broken byte, errors equals replace turns it into the replacement glyph without crashing.",
            "pause": 0.30,
        },
        {
            "id": "i3_c3c_unk_skip",
            "narration": "Meanwhile unknown token zero still decodes literally as unknown, while start and end markers stay silent.",
            "pause": 0.32,
        },
        # Chapter 4: Restoring Spaces & Exact Round-Trip (3 cues)
        {
            "id": "i3_c4a_join_replace",
            "narration": "Next we join all pieces in out and replace every meta space symbol back with a regular space.",
            "pause": 0.28,
        },
        {
            "id": "i3_c4b_strip_one",
            "narration": "Finally we strip at most one leading dummy space with slicing, never lstrip, so real leading spaces survive intact.",
            "pause": 0.30,
        },
        {
            "id": "i3_c4c_roundtrip",
            "narration": "Every string piece, multi byte run, and leading space snaps back into place for an exact lossless round trip.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Two Kinds of Token IDs
        # -------------------------------------------------------------------
        with self.chapter(
            "Two Kinds of Token IDs",
            "SentencePiece streams mix special ids, string pieces, and single-byte tokens.",
            slug="ch1_two_kinds",
        ):
            with self.microbeat("i3_c1a_mixed_stream"):
                hdr1 = MathTex(r"\text{SentencePiece Decode: Pieces + Byte Runs}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.46))
                self.set_shape_badge(r"\texttt{CodePointTokenizer.decode}", color=C_BLUE, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))

                # Mixed stream: [1 (<s>), 271 (▁), 262 (c), 277 (at▁), 239 (<0xEC>), 152 (<0x95>), 139 (<0x88>), 2 (</s>)]
                stream_spec = [
                    ("1", "<s>", C_RED, False),
                    ("271", SPACE, C_BLUE, False),
                    ("262", "c", C_BLUE, False),
                    ("277", "at" + SPACE, C_TEAL, False),
                    ("239", "<0xEC>", C_GOLD, True),
                    ("152", "<0x95>", C_GOLD, True),
                    ("139", "<0x88>", C_GOLD, True),
                    ("2", "</s>", C_RED, False),
                ]
                stream = VGroup(
                    *[_id_piece_tile(i_s, p_s, col, width=1.18, height=0.84, solid_top=sol) for i_s, p_s, col, sol in stream_spec]
                ).arrange(RIGHT, buff=0.12).move_to([0.0, 1.85, 0.0])

                legend = VGroup(
                    Text("red = skip (1, 2)", font=FONT_SANS, font_size=15, color=C_RED),
                    Text("blue/teal = string piece (>= 259)", font=FONT_SANS, font_size=15, color=C_TEAL),
                    Text("gold = raw byte (3..258)", font=FONT_SANS, font_size=15, color=C_GOLD),
                ).arrange(RIGHT, buff=0.55).move_to([0.0, 0.95, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.12) for t in stream], lag_ratio=0.07),
                    FadeIn(legend, shift=UP * 0.06),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i3_c1b_why_buffer"):
                # Contrast single byte decode error vs 3-byte run decode
                bad_box = Rectangle(
                    width=5.10, height=1.30,
                    fill_color=lerp_hex("#000000", C_RED, 0.10), fill_opacity=1.0,
                    stroke_color=C_RED, stroke_width=1.5,
                ).move_to([-3.00, -0.55, 0.0])
                bad_t1 = Text("bytes([0xEC]).decode('utf-8')", font=FONT_MONO, font_size=15, color=C_SILVER).move_to([-3.00, -0.25, 0.0])
                bad_t2 = Text("->  U+FFFD  (broken partial byte!)", font=FONT_MONO, font_size=16, color=C_RED).move_to([-3.00, -0.82, 0.0])

                ok_box = Rectangle(
                    width=5.40, height=1.30,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.10), fill_opacity=1.0,
                    stroke_color=C_GREEN, stroke_width=1.5,
                ).move_to([2.95, -0.55, 0.0])
                ok_t1 = Text("bytes([0xEC, 0x95, 0x88]).decode('utf-8')", font=FONT_MONO, font_size=15, color=C_SILVER).move_to([2.95, -0.25, 0.0])
                ok_t2 = Text('->  "안"  (valid 3-byte UTF-8)', font=FONT_MONO, font_size=16, color=C_GREEN).move_to([2.95, -0.82, 0.0])

                why_grp = VGroup(bad_box, bad_t1, bad_t2, ok_box, ok_t1, ok_t2)
                self.play(
                    FadeIn(bad_box), FadeIn(bad_t1), FadeIn(bad_t2),
                    FadeIn(ok_box), FadeIn(ok_t1), FadeIn(ok_t2),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i3_c1c_two_buckets"):
                # Replace why_grp with the two state buckets: out = [] and buf = bytearray()
                out_box = Rectangle(
                    width=5.10, height=1.55,
                    fill_color=C_CELL_BG, fill_opacity=1.0,
                    stroke_color=C_TEAL, stroke_width=1.8,
                ).move_to([-3.35, -1.25, 0.0])
                out_lbl = Text("out = []   (string pieces)", font=FONT_MONO, font_size=16, color=C_TEAL)
                out_lbl.next_to(out_box, UP, buff=0.14)

                buf_box = Rectangle(
                    width=4.90, height=1.55,
                    fill_color=C_CELL_BG, fill_opacity=1.0,
                    stroke_color=C_GOLD, stroke_width=1.8,
                ).move_to([3.40, -1.25, 0.0])
                buf_lbl = Text("buf = bytearray()   (pending bytes)", font=FONT_MONO, font_size=16, color=C_GOLD)
                buf_lbl.next_to(buf_box, UP, buff=0.14)

                ptr = SurroundingRectangle(stream[0], color=C_YELLOW, buff=0.06, stroke_width=2.6)

                self.play(
                    FadeOut(why_grp), FadeOut(legend),
                    FadeIn(out_box), FadeIn(out_lbl),
                    FadeIn(buf_box), FadeIn(buf_lbl),
                    Create(ptr),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Walking the Stream & Flushing Runs
        # -------------------------------------------------------------------
        with self.chapter(
            "Walking the Stream & Flushing Runs",
            "Emit string pieces directly; buffer adjacent byte tokens and flush as UTF-8.",
            slug="ch2_walk_buffer",
        ):
            with self.microbeat("i3_c2a_special_piece"):
                hdr2 = MathTex(r"\text{Scan Loop: Pieces }\to\texttt{out}\text{, Bytes }\to\texttt{buf}", font_size=33, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.45))

                skip_x = Text("skip", font=FONT_SANS, font_size=14, color=C_RED).next_to(stream[0], DOWN, buff=0.08)
                out_p1 = _char_tile(SPACE, C_BLUE, width=0.86, height=0.58, font_size=22)
                out_p2 = _char_tile("c", C_BLUE, width=0.86, height=0.58, font_size=22)
                out_p3 = _char_tile("at" + SPACE, C_TEAL, width=1.18, height=0.58, font_size=20)
                out_items = VGroup(out_p1, out_p2, out_p3).arrange(RIGHT, buff=0.16)
                out_items.align_to(out_box.get_left() + RIGHT * 0.25, LEFT).set_y(out_box.get_center()[1])

                self.play(
                    FadeIn(skip_x),
                    ptr.animate.move_to(stream[3].get_center()),
                    LaggedStart(*[FadeIn(p, shift=DOWN * 0.16) for p in out_items], lag_ratio=0.18),
                    run_time=self.cue_time(0.86, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i3_c2b_accumulate"):
                # Step through 239, 152, 139 -> buf gets 0xEC, 0x95, 0x88
                buf_b1 = _char_tile("0xEC", C_GOLD, width=1.18, height=0.58, font_size=18, solid_fill=True, text_color=BLACK)
                buf_b2 = _char_tile("0x95", C_GOLD, width=1.18, height=0.58, font_size=18, solid_fill=True, text_color=BLACK)
                buf_b3 = _char_tile("0x88", C_GOLD, width=1.18, height=0.58, font_size=18, solid_fill=True, text_color=BLACK)
                buf_items = VGroup(buf_b1, buf_b2, buf_b3).arrange(RIGHT, buff=0.18).move_to(buf_box.get_center())

                sub3_note = MathTex(r"\texttt{buf.append}(\text{idx} - 3)", font_size=22, color=C_GOLD)
                sub3_note.next_to(buf_box, DOWN, buff=0.16)

                self.play(
                    ptr.animate.move_to(stream[6].get_center()),
                    LaggedStart(*[FadeIn(b, shift=DOWN * 0.16) for b in buf_items], lag_ratio=0.18),
                    FadeIn(sub3_note),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i3_c2c_flush"):
                # Hit </s> (id 2): flush buf -> "안" into out, clear buf
                skip_end = Text("skip", font=FONT_SANS, font_size=14, color=C_RED).next_to(stream[7], DOWN, buff=0.08)
                flush_arr = Arrow(
                    buf_box.get_left() + LEFT * 0.06,
                    out_box.get_right() + RIGHT * 0.06,
                    buff=0.0,
                    color=C_GREEN,
                    stroke_width=2.6,
                )
                flush_lbl = Text("UTF-8\ndecode", font=FONT_SANS, font_size=14, color=C_GREEN).next_to(flush_arr, UP, buff=0.14)

                out_p4 = _char_tile("안", C_GREEN, width=0.96, height=0.58, font_size=22)
                out_p4.next_to(out_p3, RIGHT, buff=0.16)
                cleared_lbl = Text("buf.clear() -> empty", font=FONT_MONO, font_size=16, color=C_GREY).move_to(buf_box.get_center())

                self.play(
                    ptr.animate.move_to(stream[7].get_center()),
                    FadeIn(skip_end),
                    Create(flush_arr), FadeIn(flush_lbl),
                    FadeOut(buf_items), FadeIn(cleared_lbl),
                    FadeIn(out_p4, shift=LEFT * 0.20),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            ch2_grp = VGroup(
                stream, ptr, skip_x, skip_end, out_box, out_lbl, out_items, out_p4,
                buf_box, buf_lbl, sub3_note, flush_arr, flush_lbl, cleared_lbl,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: Trailing Runs & Edge Cases
        # -------------------------------------------------------------------
        with self.chapter(
            "Trailing Runs & Edge Cases",
            "Flush trailing bytes after the loop, replace broken bytes, and handle 0, 1, 2.",
            slug="ch3_edge_cases",
        ):
            with self.microbeat("i3_c3a_trailing"):
                hdr3 = MathTex(r"\text{Edge Cases: Trailing Flush \& Broken Bytes}", font_size=34, color=C_GOLD)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\texttt{errors='replace'}", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))
                self.play(FadeOut(ch2_grp), run_time=self.cue_time(0.18, lo=0.22, hi=0.38), rate_func=smooth)

                tr_title = Text("1. Trailing byte run at end of ids (no token after 139)", font=FONT_SANS, font_size=18, color=C_GOLD)
                tr_title.align_to([-5.60, 2.25, 0.0], LEFT).set_y(2.25)

                tr_tiles = VGroup(
                    _id_piece_tile("277", "at" + SPACE, C_TEAL, width=1.18, height=0.76),
                    _id_piece_tile("239", "<0xEC>", C_GOLD, width=1.28, height=0.76, solid_top=True),
                    _id_piece_tile("152", "<0x95>", C_GOLD, width=1.28, height=0.76, solid_top=True),
                    _id_piece_tile("139", "<0x88>", C_GOLD, width=1.28, height=0.76, solid_top=True),
                ).arrange(RIGHT, buff=0.14).align_to([-5.60, 1.35, 0.0], LEFT).set_y(1.35)

                tr_arr = Arrow([0.15, 1.35, 0.0], [1.25, 1.35, 0.0], buff=0.0, color=C_GREEN, stroke_width=2.2)
                tr_code = Text("if buf: out.append(buf.decode(...))", font=FONT_MONO, font_size=15, color=C_GREEN)
                tr_code.align_to([1.45, 1.55, 0.0], LEFT).set_y(1.55)
                tr_res = Text('->  "안" rescued!', font=FONT_MONO, font_size=17, color=C_WHITE)
                tr_res.align_to([1.45, 1.12, 0.0], LEFT).set_y(1.12)

                tr_grp = VGroup(tr_title, tr_tiles, tr_arr, tr_code, tr_res)
                self.play(
                    FadeIn(tr_title),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.10) for t in tr_tiles], lag_ratio=0.09),
                    GrowArrow(tr_arr), FadeIn(tr_code), FadeIn(tr_res),
                    run_time=self.cue_time(0.86, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i3_c3b_invalid"):
                inv_panel = Rectangle(
                    width=5.55, height=2.20,
                    fill_color=lerp_hex("#000000", C_RED, 0.09), fill_opacity=1.0,
                    stroke_color=C_RED, stroke_width=1.5,
                ).move_to([-2.95, -1.05, 0.0])
                inv_hdr = Text("2. Lone invalid byte", font=FONT_SANS, font_size=18, color=C_RED).move_to([-2.95, -0.30, 0.0])
                inv_tok = _id_piece_tile("131", "<0x80>", C_RED, width=1.35, height=0.76).move_to([-4.35, -1.25, 0.0])
                inv_arr = Arrow([-3.50, -1.25, 0.0], [-2.55, -1.25, 0.0], buff=0.0, color=C_SILVER, stroke_width=2.0)
                inv_out = _char_tile("U+FFFD", C_YELLOW, width=1.65, height=0.68, font_size=18, solid_fill=True, text_color=BLACK)
                inv_out.move_to([-1.55, -1.25, 0.0])
                inv_sub = Text("No UnicodeDecodeError crash", font=FONT_SANS, font_size=15, color=C_SILVER).move_to([-2.95, -1.90, 0.0])
                inv_grp = VGroup(inv_panel, inv_hdr, inv_tok, inv_arr, inv_out, inv_sub)

                self.play(
                    FadeIn(inv_panel), FadeIn(inv_hdr),
                    FadeIn(inv_tok, shift=DOWN * 0.10), GrowArrow(inv_arr), FadeIn(inv_out, shift=RIGHT * 0.10),
                    FadeIn(inv_sub),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i3_c3c_unk_skip"):
                sp_panel = Rectangle(
                    width=5.55, height=2.20,
                    fill_color=C_CELL_BG, fill_opacity=1.0,
                    stroke_color=C_PURPLE, stroke_width=1.5,
                ).move_to([3.00, -1.05, 0.0])
                sp_hdr = Text("3. Control token rules", font=FONT_SANS, font_size=18, color=C_PURPLE).move_to([3.00, -0.30, 0.0])
                sp_rows = VGroup(
                    _kv_row("0", '"<unk>"', "kept", C_GOLD, width=4.90, height=0.40),
                    _kv_row("1", "<s>", "skipped", C_GREY, width=4.90, height=0.40),
                    _kv_row("2", "</s>", "skipped", C_GREY, width=4.90, height=0.40),
                ).arrange(DOWN, buff=0.08).move_to([3.00, -1.32, 0.0])
                sp_grp = VGroup(sp_panel, sp_hdr, sp_rows)

                self.play(
                    FadeIn(sp_panel), FadeIn(sp_hdr),
                    LaggedStart(*[FadeIn(r, shift=DOWN * 0.08) for r in sp_rows], lag_ratio=0.14),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            ch3_grp = VGroup(tr_grp, inv_grp, sp_grp)

        # -------------------------------------------------------------------
        # CHAPTER 4: Restoring Spaces & Exact Round-Trip
        # -------------------------------------------------------------------
        with self.chapter(
            "Restoring Spaces & Exact Round-Trip",
            "Replace meta spaces back to spaces and strip at most one dummy prefix space.",
            slug="ch4_restore_spaces",
        ):
            with self.microbeat("i3_c4a_join_replace"):
                hdr4 = MathTex(r"\text{Restore Spaces \& Strip One Dummy Prefix}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.45))
                self.set_shape_badge(r"\texttt{text[1:]} \neq \texttt{lstrip()}", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.16, hi=0.28))
                self.play(FadeOut(ch3_grp), run_time=self.cue_time(0.18, lo=0.22, hi=0.38), rate_func=smooth)

                j_a = _char_tile(SPACE + "cat" + SPACE + "안", C_BLUE, width=2.80, height=0.68, font_size=22)
                j_arr = Arrow(LEFT * 0.65, RIGHT * 0.65, buff=0.0, color=C_GOLD, stroke_width=2.2)
                j_b = _char_tile("␣cat␣안", C_YELLOW, width=2.80, height=0.68, font_size=22, solid_fill=True, text_color=BLACK)
                join_row = VGroup(j_a, j_arr, j_b).arrange(RIGHT, buff=0.24).move_to([0.0, 1.85, 0.0])

                j_cap = Text('"".join(out).replace("' + SPACE + '", " ")', font=FONT_MONO, font_size=16, color=C_GOLD)
                j_cap.next_to(join_row, UP, buff=0.24)

                self.play(
                    FadeIn(j_a, shift=RIGHT * 0.12),
                    GrowArrow(j_arr), FadeIn(j_cap),
                    FadeIn(j_b, shift=RIGHT * 0.12),
                    run_time=self.cue_time(0.86, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i3_c4b_strip_one"):
                # Contrast text[1:] vs lstrip() on " the cat" -> "  the cat"
                good_panel = Rectangle(
                    width=5.55, height=1.70,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.10), fill_opacity=1.0,
                    stroke_color=C_GREEN, stroke_width=1.6,
                ).move_to([-2.95, -0.25, 0.0])
                g_hdr = Text('Input: " the cat"  ->  text[1:]', font=FONT_MONO, font_size=16, color=C_GREEN).move_to([-2.95, 0.25, 0.0])
                g_tiles = VGroup(
                    _char_tile("␣", C_GREY, width=0.52, height=0.50, font_size=18),
                    _char_tile("␣", C_TEAL, width=0.52, height=0.50, font_size=18),
                    _char_tile("the cat", C_BLUE, width=1.80, height=0.50, font_size=18),
                ).arrange(RIGHT, buff=0.08).move_to([-2.95, -0.35, 0.0])
                g_note = Text("Strips ONLY 1 dummy space -> real space kept!", font=FONT_SANS, font_size=14, color=C_WHITE).move_to([-2.95, -0.85, 0.0])

                bad_panel = Rectangle(
                    width=5.55, height=1.70,
                    fill_color=lerp_hex("#000000", C_RED, 0.10), fill_opacity=1.0,
                    stroke_color=C_RED, stroke_width=1.6,
                ).move_to([3.00, -0.25, 0.0])
                b_hdr = Text('Buggy: text.lstrip(" ")', font=FONT_MONO, font_size=16, color=C_RED).move_to([3.00, 0.25, 0.0])
                b_tiles = VGroup(
                    _char_tile("the cat", C_RED, width=1.80, height=0.50, font_size=18),
                ).move_to([3.00, -0.35, 0.0])
                b_note = Text("Eats ALL leading spaces -> breaks round-trip!", font=FONT_SANS, font_size=14, color=C_SILVER).move_to([3.00, -0.85, 0.0])

                self.play(
                    FadeIn(good_panel), FadeIn(g_hdr), FadeIn(g_tiles), FadeIn(g_note),
                    FadeIn(bad_panel), FadeIn(b_hdr), FadeIn(b_tiles), FadeIn(b_note),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

            with self.microbeat("i3_c4c_roundtrip"):
                rt_ban = _banner(
                    "decode(encode(text)) == text   |   Lossless across English, Korean, emoji & leading spaces",
                    color=C_GREEN,
                    width=11.50,
                    height=0.66,
                    y=-2.25,
                )
                self.play(
                    FadeIn(rt_ban, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(good_panel, color=C_YELLOW, buff=0.05, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.26),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
