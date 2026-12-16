"""Video 8 Parts A & B (8:a1, 8:a2, 8:b1, 8:b2) -- 3Blue1Brown Manim CE 0.22.1 scenes.

Scenes:
  - Step8A1 (8:a1): The code point of every character (ord(ch), Unicode spectrum)
  - Step8A2 (8:a2): Encode the string to UTF-8 bytes (1-4 byte UTF-8 vs UTF-16/UTF-32)
  - Step8B1 (8:b1): Turn the text into a list of byte values (bytes -> list[int] in 0..255)
  - Step8B2 (8:b2): get_stats: count each consecutive pair (zip sliding window & counts)
"""
from __future__ import annotations

import numpy as np
from manim import (
    Arc,
    Arrow,
    BLACK,
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Create,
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
# Shared 3b1b Sharp-Corner Visual Helpers
# ---------------------------------------------------------------------------
def _char_tile(
    label: str,
    color: str = C_BLUE,
    width: float = 0.62,
    height: float = 0.62,
    font_size: int = 24,
    fill_mix: float = 0.14,
    text_color: str = C_WHITE,
    font: str = FONT_MONO,
) -> VGroup:
    """Sharp-corner 3b1b character or token tile."""
    box = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, fill_mix),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    txt = Text(label, font=font, font_size=font_size, color=text_color)
    if txt.width > width - 0.10:
        txt.scale_to_fit_width(width - 0.10)
    if txt.height > height - 0.10:
        txt.scale_to_fit_height(height - 0.10)
    txt.move_to(box.get_center())
    grp = VGroup(box, txt)
    grp.box = box
    grp.txt = txt
    return grp


def _wave_icon(color: str = C_GOLD, scale: float = 1.0) -> VGroup:
    """Crisp geometric waving-hand vector glyph (since Pango/Cairo drops bitmap emojis)."""
    palm = Polygon(
        [-0.12, -0.16, 0],
        [0.12, -0.16, 0],
        [0.15, 0.04, 0],
        [0.13, 0.19, 0],
        [0.06, 0.19, 0],
        [0.05, 0.06, 0],
        [0.03, 0.22, 0],
        [-0.04, 0.22, 0],
        [-0.05, 0.06, 0],
        [-0.08, 0.19, 0],
        [-0.14, 0.17, 0],
        [-0.14, 0.01, 0],
        [-0.21, 0.07, 0],
        [-0.24, 0.01, 0],
        fill_color=color,
        fill_opacity=0.95,
        stroke_color=color,
        stroke_width=1.0,
    )
    arc1 = Arc(radius=0.22, start_angle=0.15, angle=0.85, color=C_YELLOW, stroke_width=2.0).shift([0.08, 0.04, 0])
    arc2 = Arc(radius=0.30, start_angle=0.15, angle=0.85, color=C_YELLOW, stroke_width=1.6).shift([0.10, 0.04, 0])
    grp = VGroup(palm, arc1, arc2).scale(scale)
    return grp


def _emoji_tile(
    color: str = C_GOLD,
    width: float = 0.62,
    height: float = 0.62,
    fill_mix: float = 0.16,
) -> VGroup:
    """Sharp-corner tile containing the crisp vector waving-hand glyph."""
    box = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, fill_mix),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    icon = _wave_icon(color=color, scale=min(width, height) * 1.15)
    icon.move_to(box.get_center())
    grp = VGroup(box, icon)
    grp.box = box
    grp.icon = icon
    return grp


def _num_tile(
    tex: str,
    color: str = C_TEAL,
    width: float = 0.72,
    height: float = 0.50,
    font_size: int = 22,
    fill_mix: float = 0.14,
    text_color: str = C_WHITE,
    solid_gold: bool = False,
) -> VGroup:
    """Sharp-corner MathTex integer tile (crisp BLACK text on solid yellow/gold fills)."""
    if solid_gold:
        fill_c = color
        txt_c = BLACK
    else:
        fill_c = lerp_hex("#000000", color, fill_mix)
        txt_c = text_color
    box = Rectangle(
        width=width,
        height=height,
        fill_color=fill_c,
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    num = MathTex(tex, font_size=font_size, color=txt_c)
    if num.width > width - 0.08:
        num.scale_to_fit_width(width - 0.08)
    num.move_to(box.get_center())
    grp = VGroup(box, num)
    grp.box = box
    grp.num = num
    return grp


def _hbar(
    label_text: str,
    val_tex: str,
    frac: float,
    color: str,
    max_w: float = 5.80,
    bar_h: float = 0.44,
    label_x: float = -5.90,
    bar_left_x: float = -2.10,
    y: float = 0.0,
    sub_text: str = "",
    val_outside_track: bool = True,
) -> VGroup:
    """Sharp-corner horizontal bar with left label, track, filled bar, and MathTex value."""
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
    val.next_to(track if val_outside_track else bar, RIGHT, buff=0.22)

    items.extend([track, bar, val])
    grp = VGroup(*items)
    grp.track = track
    grp.bar = bar
    grp.val = val
    return grp


# ===========================================================================
# SCENE 1: Step8A1 (8:a1) -- The code point of every character
# ===========================================================================
class Step8A1(BeatScene):
    step_id = "8:a1"
    step_title = "The code point of every character"

    NARRATION = [
        # Chapter 1: Characters to Integers (3 cues)
        {
            "id": "a1_c1a_string",
            "narration": "A neural network only processes numbers, so we must first turn every character in a Python string into an integer.",
            "pause": 0.25,
        },
        {
            "id": "a1_c1b_ord",
            "narration": "Python's built in ord function looks up the official Unicode code point for any single character.",
            "pause": 0.25,
        },
        {
            "id": "a1_c1c_korean_str",
            "narration": "On our twenty six character Korean greeting, a list comprehension maps each symbol directly to its integer code point.",
            "pause": 0.30,
        },
        # Chapter 2: Across the Unicode Spectrum (3 cues)
        {
            "id": "a1_c2a_ascii",
            "narration": "Familiar English letters live at the very bottom of Unicode, with lowercase h at one hundred four and space at thirty two.",
            "pause": 0.25,
        },
        {
            "id": "a1_c2b_hangul",
            "narration": "Accented letters sit in the hundreds, while Korean Hangul syllables jump into the fifty thousands, starting with fifty thousand five hundred four.",
            "pause": 0.28,
        },
        {
            "id": "a1_c2c_emoji",
            "narration": "Modern emojis sit even higher, placing the waving hand at code point one hundred twenty eight thousand seventy five.",
            "pause": 0.30,
        },
        # Chapter 3: Why Not Train on Code Points? (3 cues)
        {
            "id": "a1_c3a_vocab_size",
            "narration": "Unicode defines over one hundred fifty thousand assigned characters, which is far too large for a clean embedding table.",
            "pause": 0.25,
        },
        {
            "id": "a1_c3b_unstable",
            "narration": "Even worse, the Unicode standard changes every year as new emojis and scripts are added, making raw code points an unstable vocabulary.",
            "pause": 0.28,
        },
        {
            "id": "a1_c3c_sparse",
            "narration": "Rare symbols would almost never appear during training, leaving tens of thousands of embedding rows starved of gradient updates.",
            "pause": 0.30,
        },
        # Chapter 4: Bridge to Bytes (3 cues)
        {
            "id": "a1_c4a_compress_range",
            "narration": "Instead of feeding raw code points straight to a transformer, we want a tiny, fixed base alphabet that never changes.",
            "pause": 0.25,
        },
        {
            "id": "a1_c4b_two_fifty_six",
            "narration": "Every code point can be encoded into a sequence of bytes, collapsing one hundred fifty thousand symbols down to just two hundred fifty six values.",
            "pause": 0.28,
        },
        {
            "id": "a1_c4c_bridge",
            "narration": "Next, we will encode these Unicode code points into UTF eight bytes so byte pair encoding can build a compact vocabulary on top.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Characters to Integers
        # -------------------------------------------------------------------
        with self.chapter(
            "Characters to Integers",
            "Every character in a Python string maps to a unique integer Unicode code point via ord().",
            slug="ch1_chars_to_ints",
        ):
            with self.microbeat("a1_c1a_string"):
                hdr1 = MathTex(r"\text{Python String} \;\longrightarrow\; \text{Unicode Code Points}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.45))
                self.set_shape_badge(r"\text{len}(s) = 26", color=C_GREY, run_time=self.cue_time(0.14, lo=0.18, hi=0.30))

                # Show representative slice of s: 안 녕 하 세 요 ␣ [wave] ␣ ( h e l l o ... )
                sample_specs = [
                    ("안", C_PURPLE, FONT_SANS, False),
                    ("녕", C_PURPLE, FONT_SANS, False),
                    ("하", C_PURPLE, FONT_SANS, False),
                    ("세", C_PURPLE, FONT_SANS, False),
                    ("요", C_PURPLE, FONT_SANS, False),
                    ("␣", C_GREY, FONT_MONO, False),
                    ("WAVE", C_GOLD, FONT_MONO, True),
                    ("␣", C_GREY, FONT_MONO, False),
                    ("(", C_SILVER, FONT_MONO, False),
                    ("h", C_BLUE, FONT_MONO, False),
                    ("e", C_BLUE, FONT_MONO, False),
                    ("l", C_BLUE, FONT_MONO, False),
                    ("l", C_BLUE, FONT_MONO, False),
                    ("o", C_BLUE, FONT_MONO, False),
                ]
                char_row = VGroup()
                for lbl, col, fnt, is_wave in sample_specs:
                    if is_wave:
                        t = _emoji_tile(color=col, width=0.72, height=0.72)
                    else:
                        t = _char_tile(lbl, color=col, width=0.72, height=0.72, font_size=26, font=fnt)
                    char_row.add(t)
                char_row.arrange(RIGHT, buff=0.09)
                char_row.move_to([0.0, 1.45, 0.0])

                str_tag = Text("s = \"안녕하세요  [wave]  (hello in Korean!)\"", font=FONT_SANS, font_size=18, color=C_SILVER)
                str_tag.move_to([0.0, 2.28, 0.0])

                self.play(
                    FadeIn(str_tag, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.14) for t in char_row], lag_ratio=0.05),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("a1_c1b_ord"):
                ord_box = Rectangle(
                    width=4.40,
                    height=0.66,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.16),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.8,
                ).move_to([0.0, 0.15, 0.0])
                ord_tex = MathTex(r"\texttt{ord}(x) \;\in\; \{0, \dots, 1{,}114{,}111\}", font_size=28, color=C_TEAL)
                ord_tex.move_to(ord_box.get_center())
                ord_gate = VGroup(ord_box, ord_tex)

                arr_in = Arrow([0.0, 1.02, 0.0], [0.0, 0.50, 0.0], color=C_SILVER, buff=0.04, stroke_width=2.2)
                arr_out = Arrow([0.0, -0.20, 0.0], [0.0, -0.72, 0.0], color=C_TEAL, buff=0.04, stroke_width=2.2)

                self.play(
                    GrowArrow(arr_in),
                    FadeIn(ord_gate, shift=DOWN * 0.10),
                    GrowArrow(arr_out),
                    run_time=self.cue_time(0.86, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("a1_c1c_korean_str"):
                cp_vals = [
                    ("50504", C_PURPLE),
                    ("45397", C_PURPLE),
                    ("54616", C_PURPLE),
                    ("49464", C_PURPLE),
                    ("50836", C_PURPLE),
                    ("32", C_GREY),
                    ("128075", C_GOLD),
                    ("32", C_GREY),
                    ("40", C_SILVER),
                    ("104", C_BLUE),
                    ("101", C_BLUE),
                    ("108", C_BLUE),
                    ("108", C_BLUE),
                    ("111", C_BLUE),
                ]
                cp_row = VGroup()
                for idx, (val_str, col) in enumerate(cp_vals):
                    nt = _num_tile(val_str, color=col, width=0.72, height=0.58, font_size=19)
                    nt.move_to([char_row[idx].get_x(), -1.18, 0.0])
                    cp_row.add(nt)

                code_lbl = MathTex(r"\texttt{cps} = [\,\texttt{ord}(x)\;\text{for}\;x\;\text{in}\;s\,]", font_size=26, color=C_YELLOW)
                code_lbl.move_to([0.0, -2.18, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(nt, shift=DOWN * 0.14) for nt in cp_row], lag_ratio=0.05),
                    FadeIn(code_lbl, shift=UP * 0.10),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            ch1_group = VGroup(str_tag, char_row, ord_gate, arr_in, arr_out, cp_row, code_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: Across the Unicode Spectrum
        # -------------------------------------------------------------------
        with self.chapter(
            "Across the Unicode Spectrum",
            "Code points span orders of magnitude from ASCII up to Hangul and modern emojis.",
            slug="ch2_spectrum",
        ):
            with self.microbeat("a1_c2a_ascii"):
                hdr2 = MathTex(r"\text{Unicode Number Line (Log Scale)}", font_size=34, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.42))
                self.set_shape_badge(r"0 \le \texttt{ord}(x) \le 1{,}114{,}111", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.28))

                # Log10 axis from 10^1 to 10^6 mapped to x in [-5.6, 5.6]
                ax_y = -0.55
                ax_line = Line([-5.6, ax_y, 0.0], [5.6, ax_y, 0.0], color=C_SILVER, stroke_width=2.0)
                ax_ticks = VGroup()
                for exp in range(1, 7):
                    tx = -5.6 + (exp - 1) / 5.0 * 11.2
                    tk = Line([tx, ax_y - 0.10, 0.0], [tx, ax_y + 0.10, 0.0], color=C_SILVER, stroke_width=1.6)
                    tl = MathTex(rf"10^{exp}", font_size=22, color=C_GREY).move_to([tx, ax_y - 0.38, 0.0])
                    ax_ticks.add(tk, tl)

                def _log_x(cp: int) -> float:
                    return -5.6 + (np.log10(max(10, cp)) - 1.0) / 5.0 * 11.2

                # ASCII pins: ' ' (32) and 'h' (104)
                x_sp = _log_x(32)
                x_h = _log_x(104)
                pin_sp = VGroup(
                    Dot([x_sp, ax_y, 0.0], radius=0.08, color=C_GREY),
                    Line([x_sp, ax_y, 0.0], [x_sp, ax_y + 1.05, 0.0], color=C_GREY, stroke_width=1.6),
                    _char_tile("␣", color=C_GREY, width=0.58, height=0.58, font_size=22).move_to([x_sp, ax_y + 1.45, 0.0]),
                    MathTex("32", font_size=22, color=C_GREY).move_to([x_sp, ax_y + 2.02, 0.0]),
                )
                pin_h = VGroup(
                    Dot([x_h, ax_y, 0.0], radius=0.08, color=C_BLUE),
                    Line([x_h, ax_y, 0.0], [x_h, ax_y + 1.55, 0.0], color=C_BLUE, stroke_width=1.8),
                    _char_tile("h", color=C_BLUE, width=0.58, height=0.58, font_size=24).move_to([x_h, ax_y + 1.95, 0.0]),
                    MathTex("104", font_size=22, color=C_BLUE).move_to([x_h, ax_y + 2.52, 0.0]),
                )
                ascii_zone = Rectangle(
                    width=_log_x(127) - _log_x(10),
                    height=0.22,
                    fill_color=C_BLUE,
                    fill_opacity=0.35,
                    stroke_color=C_BLUE,
                    stroke_width=1.2,
                ).align_to([_log_x(10), ax_y, 0.0], LEFT).set_y(ax_y)
                ascii_lbl = Text("ASCII (0..127)", font=FONT_SANS, font_size=15, color=C_BLUE).move_to([_log_x(35), ax_y - 0.85, 0.0])

                self.play(
                    FadeOut(ch1_group),
                    Create(ax_line),
                    FadeIn(ax_ticks),
                    FadeIn(ascii_zone),
                    FadeIn(ascii_lbl),
                    FadeIn(pin_sp, shift=UP * 0.12),
                    FadeIn(pin_h, shift=UP * 0.12),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("a1_c2b_hangul"):
                x_e = _log_x(233)
                x_an = _log_x(50504)
                pin_e = VGroup(
                    Dot([x_e, ax_y, 0.0], radius=0.08, color=C_TEAL),
                    Line([x_e, ax_y, 0.0], [x_e, ax_y + 0.95, 0.0], color=C_TEAL, stroke_width=1.8),
                    _char_tile("é", color=C_TEAL, width=0.58, height=0.58, font_size=24, font=FONT_SANS).move_to([x_e, ax_y + 1.35, 0.0]),
                    MathTex("233", font_size=22, color=C_TEAL).move_to([x_e, ax_y + 1.92, 0.0]),
                )
                pin_an = VGroup(
                    Dot([x_an, ax_y, 0.0], radius=0.09, color=C_PURPLE),
                    Line([x_an, ax_y, 0.0], [x_an, ax_y + 1.55, 0.0], color=C_PURPLE, stroke_width=1.8),
                    _char_tile("안", color=C_PURPLE, width=0.64, height=0.64, font_size=26, font=FONT_SANS).move_to([x_an, ax_y + 1.98, 0.0]),
                    MathTex("50{,}504", font_size=24, color=C_PURPLE).move_to([x_an, ax_y + 2.58, 0.0]),
                )
                hangul_lbl = Text("Korean Hangul", font=FONT_SANS, font_size=15, color=C_PURPLE).move_to([x_an - 0.65, ax_y - 0.85, 0.0])

                self.play(
                    FadeIn(pin_e, shift=UP * 0.14),
                    FadeIn(pin_an, shift=UP * 0.14),
                    FadeIn(hangul_lbl),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("a1_c2c_emoji"):
                x_w = _log_x(128075)
                pin_w = VGroup(
                    Dot([x_w, ax_y, 0.0], radius=0.09, color=C_GOLD),
                    Line([x_w, ax_y, 0.0], [x_w, ax_y + 1.05, 0.0], color=C_GOLD, stroke_width=1.8),
                    _emoji_tile(color=C_GOLD, width=0.64, height=0.64).move_to([x_w, ax_y + 1.48, 0.0]),
                    MathTex("128{,}075", font_size=24, color=C_GOLD).move_to([x_w, ax_y + 2.08, 0.0]),
                )
                emoji_lbl = Text("Emoji (U+1F44B)", font=FONT_SANS, font_size=15, color=C_GOLD).move_to([x_w + 0.72, ax_y - 0.85, 0.0])

                self.play(
                    FadeIn(pin_w, shift=UP * 0.14),
                    FadeIn(emoji_lbl),
                    ShowPassingFlash(SurroundingRectangle(pin_w[2], color=C_YELLOW, buff=0.05, stroke_width=2.4), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            ch2_group = VGroup(ax_line, ax_ticks, ascii_zone, ascii_lbl, pin_sp, pin_h, pin_e, pin_an, hangul_lbl, pin_w, emoji_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 3: Why Not Train on Code Points?
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Not Raw Code Points?",
            "150,000+ symbols make an oversized, unstable, and sparse embedding table.",
            slug="ch3_why_not_cp",
        ):
            with self.microbeat("a1_c3a_vocab_size"):
                hdr3 = MathTex(r"\text{Why Not Use Raw Code Points as Tokens?}", font_size=34, color=C_RED)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.42))
                self.set_shape_badge(r"|V_{\text{unicode}}| > 150{,}000", color=C_RED, run_time=self.cue_time(0.14, lo=0.18, hi=0.28))

                # Huge embedding matrix block on the left
                emb_box = Rectangle(
                    width=3.60,
                    height=3.60,
                    fill_color=lerp_hex("#000000", C_RED, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.8,
                ).move_to([-3.30, 0.15, 0.0])
                emb_lines = VGroup(
                    *[
                        Line(
                            [-5.08, 1.75 - i * 0.36, 0.0],
                            [-1.52, 1.75 - i * 0.36, 0.0],
                            color=C_DIM,
                            stroke_width=1.0,
                        )
                        for i in range(1, 10)
                    ]
                )
                emb_title = MathTex(r"W_E \in \mathbb{R}^{150{,}000 \times d}", font_size=26, color=C_RED).move_to([-3.30, 2.30, 0.0])
                emb_sub = Text("150,000+ rows just to start", font=FONT_SANS, font_size=16, color=C_SILVER).move_to([-3.30, -2.02, 0.0])
                emb_grp = VGroup(emb_box, emb_lines, emb_title, emb_sub)

                self.play(
                    FadeOut(ch2_group),
                    FadeIn(emb_grp, shift=RIGHT * 0.15),
                    run_time=self.cue_time(0.86, lo=1.10, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("a1_c3b_unstable"):
                card1_bg = Rectangle(
                    width=5.60,
                    height=1.45,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.6,
                ).move_to([2.40, 1.15, 0.0])
                c1_head = Text("1. Moving Target (Unicode Versions)", font=FONT_SANS, font_size=19, color=C_GOLD)
                c1_head.align_to([-0.15, 1.50, 0.0], LEFT).set_y(1.50)
                c1_body = MathTex(r"\text{v14} \rightarrow \text{v15} \rightarrow \text{v16}\;(\text{new symbols every year})", font_size=21, color=C_WHITE)
                c1_body.align_to([-0.15, 0.85, 0.0], LEFT).set_y(0.85)
                card1 = VGroup(card1_bg, c1_head, c1_body)

                self.play(
                    FadeIn(card1, shift=LEFT * 0.16),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("a1_c3c_sparse"):
                card2_bg = Rectangle(
                    width=5.60,
                    height=1.45,
                    fill_color=lerp_hex("#000000", C_RED, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.6,
                ).move_to([2.40, -0.85, 0.0])
                c2_head = Text("2. Starved Embedding Rows", font=FONT_SANS, font_size=19, color=C_RED)
                c2_head.align_to([-0.15, -0.50, 0.0], LEFT).set_y(-0.50)
                c2_body = Text("Rare code points see ~0 gradients during training", font=FONT_SANS, font_size=16, color=C_SILVER)
                c2_body.align_to([-0.15, -1.15, 0.0], LEFT).set_y(-1.15)
                card2 = VGroup(card2_bg, c2_head, c2_body)

                # Highlight a couple of dim dead rows in W_E
                dead_rows = VGroup(
                    Rectangle(width=3.56, height=0.34, fill_color=C_RED, fill_opacity=0.28, stroke_width=0).move_to([-3.30, -0.05, 0.0]),
                    Rectangle(width=3.56, height=0.34, fill_color=C_RED, fill_opacity=0.28, stroke_width=0).move_to([-3.30, -0.77, 0.0]),
                )

                self.play(
                    FadeIn(card2, shift=LEFT * 0.16),
                    FadeIn(dead_rows),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            ch3_group = VGroup(emb_grp, card1, card2, dead_rows)

        # -------------------------------------------------------------------
        # CHAPTER 4: Bridge to Bytes
        # -------------------------------------------------------------------
        with self.chapter(
            "Bridge to Bytes",
            "Encoding code points as UTF-8 bytes collapses the base alphabet to 256 fixed values.",
            slug="ch4_bridge_bytes",
        ):
            with self.microbeat("a1_c4a_compress_range"):
                hdr4 = MathTex(r"\text{Solution: Collapse to a Fixed Byte Alphabet}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.42))
                self.set_shape_badge(r"|V_{\text{base}}| = 256", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.18, hi=0.28))

                left_box = Rectangle(
                    width=4.10,
                    height=1.70,
                    fill_color=lerp_hex("#000000", C_RED, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.8,
                ).move_to([-3.50, 0.65, 0.0])
                left_num = MathTex(r"150{,}000+", font_size=42, color=C_RED).move_to([-3.50, 0.92, 0.0])
                left_sub = Text("Raw Unicode code points", font=FONT_SANS, font_size=17, color=C_SILVER).move_to([-3.50, 0.22, 0.0])
                left_card = VGroup(left_box, left_num, left_sub)

                self.play(
                    FadeOut(ch3_group),
                    FadeIn(left_card, shift=RIGHT * 0.14),
                    run_time=self.cue_time(0.86, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("a1_c4b_two_fifty_six"):
                mid_arr = Arrow([-1.30, 0.65, 0.0], [1.20, 0.65, 0.0], color=C_YELLOW, stroke_width=3.2, buff=0.08)
                mid_lbl = MathTex(r"\texttt{.encode('utf-8')}", font_size=24, color=C_YELLOW).next_to(mid_arr, UP, buff=0.14)

                right_box = Rectangle(
                    width=4.10,
                    height=1.70,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=2.0,
                ).move_to([3.50, 0.65, 0.0])
                right_num = MathTex(r"256", font_size=46, color=C_GREEN).move_to([3.50, 0.92, 0.0])
                right_sub = Text("Fixed byte values (0..255)", font=FONT_SANS, font_size=17, color=C_WHITE).move_to([3.50, 0.22, 0.0])
                right_card = VGroup(right_box, right_num, right_sub)

                self.play(
                    GrowArrow(mid_arr),
                    FadeIn(mid_lbl, shift=DOWN * 0.08),
                    FadeIn(right_card, shift=LEFT * 0.14),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("a1_c4c_bridge"):
                banner_bg = Rectangle(
                    width=11.0,
                    height=0.80,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.8,
                ).move_to([0.0, -1.65, 0.0])
                banner_txt = Text(
                    "Next: UTF-8 encoding turns every code point into 1 to 4 bytes in 0..255",
                    font=FONT_SANS,
                    font_size=20,
                    color=C_WHITE,
                ).move_to(banner_bg.get_center())
                banner = VGroup(banner_bg, banner_txt)

                self.play(
                    FadeIn(banner, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(right_box, color=C_YELLOW, buff=0.04, stroke_width=2.4), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 2: Step8A2 (8:a2) -- Encode the string to UTF-8 bytes
# ===========================================================================
class Step8A2(BeatScene):
    step_id = "8:a2"
    step_title = "Encode the string to UTF-8 bytes"

    NARRATION = [
        # Chapter 1: Variable-Width UTF-8 (3 cues)
        {
            "id": "a2_c1a_encode",
            "narration": "UTF eight turns every Unicode code point into between one and four bytes, each an integer from zero to two hundred fifty five.",
            "pause": 0.25,
        },
        {
            "id": "a2_c1b_tiers",
            "narration": "ASCII characters take just one byte, accented Latin takes two, Korean syllables take three, and emojis take four.",
            "pause": 0.28,
        },
        {
            "id": "a2_c1c_syllable",
            "narration": "For example, our first Korean syllable splits from code point fifty thousand five hundred four into the three bytes two thirty six, one forty nine, and one thirty six.",
            "pause": 0.30,
        },
        # Chapter 2: Byte Expansion in Action (3 cues)
        {
            "id": "a2_c2a_full_string",
            "narration": "When we call encode with UTF eight on our twenty six character greeting, the five Korean syllables expand to fifteen bytes.",
            "pause": 0.28,
        },
        {
            "id": "a2_c2b_emoji_ascii",
            "narration": "The waving hand emoji expands to four bytes, while the English letters and parentheses stay at one byte each.",
            "pause": 0.28,
        },
        {
            "id": "a2_c2c_total",
            "narration": "In total, twenty six characters become a clean list of thirty nine byte integers, every single one strictly below two hundred fifty six.",
            "pause": 0.30,
        },
        # Chapter 3: Why UTF-8 Beats UTF-16 and UTF-32 (3 cues)
        {
            "id": "a2_c3a_utf32",
            "narration": "UTF thirty two uses a fixed four bytes for every character, inflating our greeting to one hundred four bytes filled mostly with zeros.",
            "pause": 0.28,
        },
        {
            "id": "a2_c3b_utf16",
            "narration": "UTF sixteen still spends at least two bytes per character, padding every English letter with an extra zero byte and taking fifty four bytes.",
            "pause": 0.28,
        },
        {
            "id": "a2_c3c_utf8_wins",
            "narration": "UTF eight avoids all that zero padding on ASCII text, stays fully backward compatible with English, and shrinks our greeting to thirty nine bytes.",
            "pause": 0.32,
        },
        # Chapter 4: The Sequence-Length Tradeoff (3 cues)
        {
            "id": "a2_c4a_fixed_vocab",
            "narration": "Working in raw UTF eight bytes gives us a permanent vocabulary of just two hundred fifty six tokens.",
            "pause": 0.25,
        },
        {
            "id": "a2_c4b_too_long",
            "narration": "The catch is that raw byte sequences are very long, which shrinks how much text fits inside a transformer's fixed context window.",
            "pause": 0.28,
        },
        {
            "id": "a2_c4c_bpe_preview",
            "narration": "Byte pair encoding solves this tradeoff by starting from UTF eight bytes and iteratively merging frequent pairs into larger tokens.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Variable-Width UTF-8
        # -------------------------------------------------------------------
        with self.chapter(
            "Variable-Width UTF-8",
            "UTF-8 encodes each Unicode code point into 1, 2, 3, or 4 bytes in 0..255.",
            slug="ch1_utf8_tiers",
        ):
            with self.microbeat("a2_c1a_encode"):
                hdr1 = MathTex(r"\text{UTF-8: Variable-Width Encoding (1 to 4 Bytes)}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.42))
                self.set_shape_badge(r"\text{byte} \in \{0, \dots, 255\}", color=C_GREY, run_time=self.cue_time(0.14, lo=0.18, hi=0.28))

                col_headers = VGroup(
                    Text("Char", font=FONT_SANS, font_size=17, color=C_GREY).move_to([-4.80, 2.38, 0.0]),
                    Text("Code Point", font=FONT_SANS, font_size=17, color=C_GREY).move_to([-2.75, 2.38, 0.0]),
                    Text("UTF-8 Bytes", font=FONT_SANS, font_size=17, color=C_GREY).move_to([1.15, 2.38, 0.0]),
                    Text("Width", font=FONT_SANS, font_size=17, color=C_GREY).move_to([4.85, 2.38, 0.0]),
                )
                div_line = Line([-5.60, 2.10, 0.0], [5.60, 2.10, 0.0], color=C_DIM, stroke_width=1.4)

                self.play(
                    FadeIn(col_headers, shift=DOWN * 0.08),
                    Create(div_line),
                    run_time=self.cue_time(0.84, lo=1.00, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("a2_c1b_tiers"):
                tier_specs = [
                    ("h", "104", ["104"], "1 B", C_BLUE, False, 1.48),
                    ("é", "233", ["195", "169"], "2 B", C_TEAL, False, 0.56),
                    ("안", "50{,}504", ["236", "149", "136"], "3 B", C_PURPLE, False, -0.36),
                    ("WAVE", "128{,}075", ["240", "159", "145", "139"], "4 B", C_GOLD, True, -1.28),
                ]
                tier_rows = VGroup()
                for ch, cp_str, b_list, w_str, col, is_wave, y_pos in tier_specs:
                    if is_wave:
                        ct = _emoji_tile(color=col, width=0.62, height=0.62).move_to([-4.80, y_pos, 0.0])
                    else:
                        ct = _char_tile(ch, color=col, width=0.62, height=0.62, font_size=24, font=FONT_SANS).move_to([-4.80, y_pos, 0.0])
                    cp_m = MathTex(cp_str, font_size=24, color=C_SILVER).move_to([-2.75, y_pos, 0.0])
                    arr = MathTex(r"\rightarrow", font_size=26, color=C_GREY).move_to([-1.35, y_pos, 0.0])
                    btiles = VGroup(*[_num_tile(bv, color=col, width=0.76, height=0.52, font_size=22) for bv in b_list])
                    btiles.arrange(RIGHT, buff=0.10)
                    btiles.align_to([-0.75, y_pos, 0.0], LEFT).set_y(y_pos)
                    w_m = MathTex(rf"\text{{{w_str}}}", font_size=24, color=col).move_to([4.85, y_pos, 0.0])
                    row = VGroup(ct, cp_m, arr, btiles, w_m)
                    tier_rows.add(row)

                self.play(
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.14) for r in tier_rows], lag_ratio=0.18),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("a2_c1c_syllable"):
                hl_box = SurroundingRectangle(tier_rows[2], color=C_YELLOW, buff=0.10, stroke_width=2.2)
                syl_note = MathTex(
                    r"\texttt{list(s[0].encode('utf-8'))} = [236,\;149,\;136]",
                    font_size=26,
                    color=C_YELLOW,
                ).move_to([0.0, -2.42, 0.0])

                self.play(
                    Create(hl_box),
                    FadeIn(syl_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            ch1_group = VGroup(col_headers, div_line, tier_rows, hl_box, syl_note)

        # -------------------------------------------------------------------
        # CHAPTER 2: Byte Expansion in Action
        # -------------------------------------------------------------------
        with self.chapter(
            "Byte Expansion in Action",
            "Our 26-character greeting expands cleanly into 39 UTF-8 bytes.",
            slug="ch2_expansion",
        ):
            with self.microbeat("a2_c2a_full_string"):
                hdr2 = MathTex(r"\texttt{b = list(s.encode('utf-8'))}", font_size=34, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.42))
                self.set_shape_badge(r"26\text{ chars} \rightarrow 39\text{ bytes}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.28))

                # Breakdown strip: 3 blocks (Korean 5 chars -> 15 B, Emoji 1 char -> 4 B, ASCII 20 chars -> 20 B)
                ko_box = Rectangle(
                    width=3.60,
                    height=1.55,
                    fill_color=lerp_hex("#000000", C_PURPLE, 0.16),
                    fill_opacity=1.0,
                    stroke_color=C_PURPLE,
                    stroke_width=1.8,
                ).move_to([-3.85, 0.90, 0.0])
                ko_t1 = Text("안녕하세요", font=FONT_SANS, font_size=24, color=C_PURPLE).move_to([-3.85, 1.32, 0.0])
                ko_t2 = MathTex(r"5 \text{ chars} \times 3\text{ B} = 15\text{ B}", font_size=23, color=C_WHITE).move_to([-3.85, 0.56, 0.0])
                ko_card = VGroup(ko_box, ko_t1, ko_t2)

                self.play(
                    FadeOut(ch1_group),
                    FadeIn(ko_card, shift=DOWN * 0.14),
                    run_time=self.cue_time(0.86, lo=1.10, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("a2_c2b_emoji_ascii"):
                em_box = Rectangle(
                    width=3.10,
                    height=1.55,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.16),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.8,
                ).move_to([-0.15, 0.90, 0.0])
                em_icon = _wave_icon(color=C_GOLD, scale=0.82).move_to([-0.15, 1.30, 0.0])
                em_t2 = MathTex(r"1 \text{ char} \times 4\text{ B} = 4\text{ B}", font_size=23, color=C_WHITE).move_to([-0.15, 0.56, 0.0])
                em_card = VGroup(em_box, em_icon, em_t2)

                as_box = Rectangle(
                    width=3.80,
                    height=1.55,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.16),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.8,
                ).move_to([3.65, 0.90, 0.0])
                as_t1 = Text("(hello in Korean!) + 2 spaces", font=FONT_SANS, font_size=17, color=C_BLUE).move_to([3.65, 1.32, 0.0])
                as_t2 = MathTex(r"20 \text{ chars} \times 1\text{ B} = 20\text{ B}", font_size=23, color=C_WHITE).move_to([3.65, 0.56, 0.0])
                as_card = VGroup(as_box, as_t1, as_t2)

                self.play(
                    FadeIn(em_card, shift=DOWN * 0.14),
                    FadeIn(as_card, shift=DOWN * 0.14),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("a2_c2c_total"):
                sum_eq = MathTex(
                    r"15 + 4 + 20 = 39\text{ bytes}",
                    font_size=34,
                    color=C_GREEN,
                ).move_to([0.0, -0.75, 0.0])

                # Sample byte strip preview
                preview_bytes = [
                    ("236", C_PURPLE), ("149", C_PURPLE), ("136", C_PURPLE),
                    ("...", C_GREY),
                    ("240", C_GOLD), ("159", C_GOLD), ("145", C_GOLD), ("139", C_GOLD),
                    ("32", C_GREY), ("40", C_BLUE), ("104", C_BLUE), ("101", C_BLUE),
                ]
                b_strip = VGroup(*[_num_tile(v, color=c, width=0.72, height=0.52, font_size=20) for v, c in preview_bytes])
                b_strip.arrange(RIGHT, buff=0.07).move_to([0.0, -1.78, 0.0])
                range_note = MathTex(r"\forall\,x \in b:\; 0 \le x < 256", font_size=22, color=C_SILVER).move_to([0.0, -2.55, 0.0])

                self.play(
                    FadeIn(sum_eq, shift=UP * 0.08),
                    LaggedStart(*[FadeIn(bt, shift=UP * 0.10) for bt in b_strip], lag_ratio=0.04),
                    FadeIn(range_note),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            ch2_group = VGroup(ko_card, em_card, as_card, sum_eq, b_strip, range_note)

        # -------------------------------------------------------------------
        # CHAPTER 3: Why UTF-8 Beats UTF-16 and UTF-32
        # -------------------------------------------------------------------
        with self.chapter(
            "UTF-8 vs UTF-16 vs UTF-32",
            "UTF-8 avoids wasted zero bytes on ASCII and produces the shortest encoding.",
            slug="ch3_encoding_compare",
        ):
            with self.microbeat("a2_c3a_utf32"):
                hdr3 = MathTex(r"\text{Why UTF-8 Beats UTF-16 and UTF-32}", font_size=34, color=C_GOLD)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.42))
                self.set_shape_badge(r"\text{same 26-char string}", color=C_GREY, run_time=self.cue_time(0.14, lo=0.18, hi=0.28))

                row_32 = _hbar(
                    "UTF-32 (fixed 4 B)",
                    r"104\text{ B}",
                    frac=104 / 110,
                    color=C_RED,
                    max_w=5.80,
                    bar_h=0.48,
                    label_x=-5.90,
                    bar_left_x=-1.95,
                    y=1.55,
                    sub_text="'h' -> [104, 0, 0, 0]  (75% zero bytes)",
                )
                self.play(
                    FadeOut(ch2_group),
                    FadeIn(row_32[0]),
                    FadeIn(row_32[1]),
                    FadeIn(row_32.track),
                    GrowFromEdge(row_32.bar, LEFT),
                    FadeIn(row_32.val),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("a2_c3b_utf16"):
                row_16 = _hbar(
                    "UTF-16 (2 or 4 B)",
                    r"54\text{ B}",
                    frac=54 / 110,
                    color=C_GOLD,
                    max_w=5.80,
                    bar_h=0.48,
                    label_x=-5.90,
                    bar_left_x=-1.95,
                    y=0.25,
                    sub_text="'h' -> [104, 0]  (still pads ASCII)",
                )
                self.play(
                    FadeIn(row_16[0]),
                    FadeIn(row_16[1]),
                    FadeIn(row_16.track),
                    GrowFromEdge(row_16.bar, LEFT),
                    FadeIn(row_16.val),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("a2_c3c_utf8_wins"):
                row_8 = _hbar(
                    "UTF-8 (1 to 4 B)",
                    r"39\text{ B}",
                    frac=39 / 110,
                    color=C_GREEN,
                    max_w=5.80,
                    bar_h=0.48,
                    label_x=-5.90,
                    bar_left_x=-1.95,
                    y=-1.05,
                    sub_text="'h' -> [104]  (zero waste, ASCII-native)",
                )
                win_note = Text(
                    "UTF-8 is 2.67x shorter than UTF-32 and has zero wasted null bytes on ASCII",
                    font=FONT_SANS,
                    font_size=18,
                    color=C_GREEN,
                ).move_to([0.0, -2.35, 0.0])

                self.play(
                    FadeIn(row_8[0]),
                    FadeIn(row_8[1]),
                    FadeIn(row_8.track),
                    GrowFromEdge(row_8.bar, LEFT),
                    FadeIn(row_8.val),
                    FadeIn(win_note, shift=UP * 0.08),
                    ShowPassingFlash(SurroundingRectangle(row_8.bar, color=C_YELLOW, buff=0.04, stroke_width=2.4), time_width=0.6),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            ch3_group = VGroup(row_32, row_16, row_8, win_note)

        # -------------------------------------------------------------------
        # CHAPTER 4: The Sequence-Length Tradeoff
        # -------------------------------------------------------------------
        with self.chapter(
            "The Sequence-Length Tradeoff",
            "Raw UTF-8 keeps the vocabulary tiny (256), but sequences are too long without BPE.",
            slug="ch4_tradeoff",
        ):
            with self.microbeat("a2_c4a_fixed_vocab"):
                hdr4 = MathTex(r"\text{Why Raw UTF-8 Still Needs BPE}", font_size=34, color=C_YELLOW)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.42))
                self.set_shape_badge(r"|V| = 256 \rightarrow \text{BPE}", color=C_YELLOW, run_time=self.cue_time(0.14, lo=0.18, hi=0.28))

                pro_bg = Rectangle(
                    width=5.30,
                    height=2.20,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.8,
                ).move_to([-3.05, 0.65, 0.0])
                pro_h = Text("Advantage: Tiny Fixed Vocab", font=FONT_SANS, font_size=20, color=C_GREEN).move_to([-3.05, 1.32, 0.0])
                pro_n = MathTex(r"|V| = 256", font_size=40, color=C_WHITE).move_to([-3.05, 0.58, 0.0])
                pro_s = Text("Universal across every language & emoji", font=FONT_SANS, font_size=15, color=C_SILVER).move_to([-3.05, -0.10, 0.0])
                pro_card = VGroup(pro_bg, pro_h, pro_n, pro_s)

                self.play(
                    FadeOut(ch3_group),
                    FadeIn(pro_card, shift=RIGHT * 0.14),
                    run_time=self.cue_time(0.86, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("a2_c4b_too_long"):
                con_bg = Rectangle(
                    width=5.30,
                    height=2.20,
                    fill_color=lerp_hex("#000000", C_RED, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.8,
                ).move_to([3.05, 0.65, 0.0])
                con_h = Text("Problem: Long Byte Streams", font=FONT_SANS, font_size=20, color=C_RED).move_to([3.05, 1.32, 0.0])
                con_n = MathTex(r"O(T^2)\text{ attention}", font_size=34, color=C_WHITE).move_to([3.05, 0.58, 0.0])
                con_s = Text("Too many tokens eat up the context window", font=FONT_SANS, font_size=15, color=C_SILVER).move_to([3.05, -0.10, 0.0])
                con_card = VGroup(con_bg, con_h, con_n, con_s)

                self.play(
                    FadeIn(con_card, shift=LEFT * 0.14),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("a2_c4c_bpe_preview"):
                bpe_bg = Rectangle(
                    width=11.40,
                    height=1.15,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.8,
                ).move_to([0.0, -1.65, 0.0])
                bpe_eq = MathTex(
                    r"\text{UTF-8 Bytes (256 base)} \;\xrightarrow{\;\text{BPE merges}\;}\; \text{Short Token Sequences}",
                    font_size=27,
                    color=C_WHITE,
                ).move_to(bpe_bg.get_center())
                bpe_card = VGroup(bpe_bg, bpe_eq)

                self.play(
                    FadeIn(bpe_card, shift=UP * 0.14),
                    ShowPassingFlash(SurroundingRectangle(bpe_bg, color=C_YELLOW, buff=0.04, stroke_width=2.2), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 3: Step8B1 (8:b1) -- Turn the text into a list of byte values
# ===========================================================================
class Step8B1(BeatScene):
    step_id = "8:b1"
    step_title = "Turn the text into a list of byte values"

    NARRATION = [
        # Chapter 1: Our Training Corpus (3 cues)
        {
            "id": "b1_c1a_corpus",
            "narration": "To train our own byte pair tokenizer, we start with a short training text mixing repeated English phrases with Korean and an emoji.",
            "pause": 0.25,
        },
        {
            "id": "b1_c1b_chars",
            "narration": "The string contains eighty one characters in total, packed with repeating patterns like the, cat, sat, rat, and hat.",
            "pause": 0.28,
        },
        {
            "id": "b1_c1c_encode",
            "narration": "Calling encode with UTF eight converts this text into a raw Python bytes object of length ninety four.",
            "pause": 0.28,
        },
        # Chapter 2: From Raw Bytes to Integer Tokens (3 cues)
        {
            "id": "b1_c2a_map_int",
            "narration": "Mapping int over the bytes object turns each raw byte into a plain Python integer between zero and two hundred fifty five.",
            "pause": 0.28,
        },
        {
            "id": "b1_c2b_head",
            "narration": "The opening words the cat become the integer stream one sixteen, one oh four, one oh one, thirty two, ninety nine, ninety seven, one sixteen.",
            "pause": 0.30,
        },
        {
            "id": "b1_c2c_tail",
            "narration": "At the tail of the stream, the five Korean syllables and waving hand expand into nineteen high byte values above one hundred twenty seven.",
            "pause": 0.30,
        },
        # Chapter 3: Why a List of Integers? (3 cues)
        {
            "id": "b1_c3a_byte_limit",
            "narration": "A Python bytes object is strictly capped at two hundred fifty five and cannot store any token ID above one byte.",
            "pause": 0.28,
        },
        {
            "id": "b1_c3b_new_ids",
            "narration": "As soon as byte pair encoding merges its first pair, we need to write new token IDs starting at two fifty six, two fifty seven, and beyond.",
            "pause": 0.28,
        },
        {
            "id": "b1_c3c_mutable",
            "narration": "A plain Python list of integers holds both the original byte IDs and every newly minted merge ID in one uniform sequence.",
            "pause": 0.30,
        },
        # Chapter 4: Ready for Pair Counting (3 cues)
        {
            "id": "b1_c4a_vocab_base",
            "narration": "Right now our vocabulary consists solely of the two hundred fifty six base bytes, from zero through two fifty five.",
            "pause": 0.25,
        },
        {
            "id": "b1_c4b_length",
            "narration": "Our sequence sits at ninety four tokens long, longer than the eighty one characters we started with.",
            "pause": 0.28,
        },
        {
            "id": "b1_c4c_next",
            "narration": "Next, we will scan this integer stream to count which consecutive pair appears most often and deserves token ID two fifty six.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Our Training Corpus
        # -------------------------------------------------------------------
        with self.chapter(
            "Our Training Corpus",
            "Encode the 81-character training string into 94 raw UTF-8 bytes.",
            slug="ch1_corpus",
        ):
            with self.microbeat("b1_c1a_corpus"):
                hdr1 = MathTex(r"\text{Step 1: Text} \;\longrightarrow\; \text{UTF-8 Byte Stream}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.42))
                self.set_shape_badge(r"\text{len}(\text{text}) = 81", color=C_GREY, run_time=self.cue_time(0.14, lo=0.18, hi=0.28))

                corpus_bg = Rectangle(
                    width=11.60,
                    height=1.70,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.6,
                ).move_to([0.0, 1.45, 0.0])
                line1 = Text(
                    '"the cat sat on the mat. the cat ate the rat,',
                    font=FONT_MONO,
                    font_size=20,
                    color=C_WHITE,
                ).move_to([0.0, 1.78, 0.0])
                line2 = Text(
                    ' then the rat sat on the hat. 안녕하세요 [wave]"',
                    font=FONT_SANS,
                    font_size=20,
                    color=C_SILVER,
                ).move_to([0.0, 1.12, 0.0])
                corpus_card = VGroup(corpus_bg, line1, line2)

                self.play(
                    FadeIn(corpus_card, shift=DOWN * 0.14),
                    run_time=self.cue_time(0.86, lo=1.10, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1_c1b_chars"):
                # Highlight repeating words in a crisp row below
                motifs = ["the (x5)", "cat (x2)", "sat (x2)", "rat (x2)", "mat / hat", "안녕하세요 + wave"]
                m_colors = [C_BLUE, C_TEAL, C_TEAL, C_TEAL, C_GOLD, C_PURPLE]
                motif_grp = VGroup()
                for txt, col in zip(motifs, m_colors):
                    w = 2.55 if "안녕" in txt else 1.55
                    t = _char_tile(txt, color=col, width=w, height=0.52, font_size=16, font=FONT_SANS)
                    motif_grp.add(t)
                motif_grp.arrange(RIGHT, buff=0.14).move_to([0.0, -0.15, 0.0])
                len_lbl = MathTex(r"81\text{ characters total}", font_size=26, color=C_SILVER).move_to([0.0, -0.95, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(m, shift=UP * 0.10) for m in motif_grp], lag_ratio=0.10),
                    FadeIn(len_lbl),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1_c1c_encode"):
                enc_arr = Arrow([0.0, -1.25, 0.0], [0.0, -1.85, 0.0], color=C_YELLOW, stroke_width=2.6, buff=0.04)
                enc_box = Rectangle(
                    width=9.60,
                    height=0.78,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.8,
                ).move_to([0.0, -2.30, 0.0])
                enc_tex = MathTex(
                    r"\texttt{tokens = text.encode('utf-8')} \;\longrightarrow\; \text{94 raw bytes}",
                    font_size=25,
                    color=C_TEAL,
                ).move_to(enc_box.get_center())
                enc_grp = VGroup(enc_arr, enc_box, enc_tex)

                self.play(
                    GrowArrow(enc_arr),
                    FadeIn(enc_box),
                    FadeIn(enc_tex),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            ch1_group = VGroup(corpus_card, motif_grp, len_lbl, enc_grp)

        # -------------------------------------------------------------------
        # CHAPTER 2: From Raw Bytes to Integer Tokens
        # -------------------------------------------------------------------
        with self.chapter(
            "Raw Bytes to Integer Stream",
            "list(map(int, tokens)) turns each byte into a Python integer in 0..255.",
            slug="ch2_int_stream",
        ):
            with self.microbeat("b1_c2a_map_int"):
                hdr2 = MathTex(r"\texttt{tokens = list(map(int, tokens))}", font_size=34, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.42))
                self.set_shape_badge(r"\text{list[int]},\; N = 94", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.28))

                pipe_a = _char_tile("bytes (raw)", color=C_GREY, width=2.40, height=0.66, font_size=20, font=FONT_MONO).move_to([-3.60, 1.95, 0.0])
                pipe_arr = Arrow([-2.25, 1.95, 0.0], [2.15, 1.95, 0.0], color=C_TEAL, stroke_width=2.8, buff=0.06)
                pipe_fn = MathTex(r"\texttt{list(map(int, }\cdot\texttt{))}", font_size=24, color=C_YELLOW).next_to(pipe_arr, UP, buff=0.10)
                pipe_b = _char_tile("list[int] in 0..255", color=C_TEAL, width=3.10, height=0.66, font_size=20, font=FONT_MONO).move_to([3.85, 1.95, 0.0])
                pipe_grp = VGroup(pipe_a, pipe_arr, pipe_fn, pipe_b)

                self.play(
                    FadeOut(ch1_group),
                    FadeIn(pipe_a),
                    GrowArrow(pipe_arr),
                    FadeIn(pipe_fn),
                    FadeIn(pipe_b),
                    run_time=self.cue_time(0.86, lo=1.10, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1_c2b_head"):
                head_chars = ["t", "h", "e", "␣", "c", "a", "t"]
                head_ints = ["116", "104", "101", "32", "99", "97", "116"]
                head_lbl = Text("Head (ASCII: 0..127):", font=FONT_SANS, font_size=17, color=C_BLUE).move_to([-4.65, 0.40, 0.0])

                h_ctiles = VGroup()
                h_ntiles = VGroup()
                for idx, (ch, iv) in enumerate(zip(head_chars, head_ints)):
                    col = C_GREY if ch == "␣" else C_BLUE
                    x = -2.25 + idx * 1.05
                    ct = _char_tile(ch, color=col, width=0.84, height=0.52, font_size=22).move_to([x, 0.72, 0.0])
                    nt = _num_tile(iv, color=col, width=0.84, height=0.52, font_size=22).move_to([x, 0.02, 0.0])
                    h_ctiles.add(ct)
                    h_ntiles.add(nt)

                self.play(
                    FadeIn(head_lbl),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.10) for t in h_ctiles], lag_ratio=0.06),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.12) for t in h_ntiles], lag_ratio=0.06),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1_c2c_tail"):
                tail_lbl = Text("Tail (UTF-8 high bytes):", font=FONT_SANS, font_size=17, color=C_PURPLE).move_to([-4.65, -1.65, 0.0])
                tail_specs = [
                    ("236", C_PURPLE), ("149", C_PURPLE), ("136", C_PURPLE),
                    ("...", C_GREY),
                    ("240", C_GOLD), ("159", C_GOLD), ("145", C_GOLD), ("139", C_GOLD),
                ]
                t_ntiles = VGroup()
                for idx, (iv, col) in enumerate(tail_specs):
                    x = -2.25 + idx * 0.96
                    nt = _num_tile(iv, color=col, width=0.82, height=0.54, font_size=21).move_to([x, -1.65, 0.0])
                    t_ntiles.add(nt)

                an_br = Text("안 (3 B)", font=FONT_SANS, font_size=15, color=C_PURPLE).move_to([-1.29, -2.22, 0.0])
                wa_br = Text("wave emoji (4 B)", font=FONT_SANS, font_size=15, color=C_GOLD).move_to([3.03, -2.22, 0.0])

                self.play(
                    FadeIn(tail_lbl),
                    LaggedStart(*[FadeIn(t, shift=UP * 0.10) for t in t_ntiles], lag_ratio=0.06),
                    FadeIn(an_br),
                    FadeIn(wa_br),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            ch2_group = VGroup(pipe_grp, head_lbl, h_ctiles, h_ntiles, tail_lbl, t_ntiles, an_br, wa_br)

        # -------------------------------------------------------------------
        # CHAPTER 3: Why a List of Integers?
        # -------------------------------------------------------------------
        with self.chapter(
            "Why list[int] Instead of bytes?",
            "Merged BPE tokens start at ID 256, which overflows a single byte.",
            slug="ch3_why_list_int",
        ):
            with self.microbeat("b1_c3a_byte_limit"):
                hdr3 = MathTex(r"\text{Why Convert }\texttt{bytes}\text{ to }\texttt{list[int]}\text{?}", font_size=34, color=C_GOLD)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.42))
                self.set_shape_badge(r"\text{byte max} = 255", color=C_RED, run_time=self.cue_time(0.14, lo=0.18, hi=0.28))

                # Number line 0..255 with red wall at 255
                base_bar = Rectangle(
                    width=5.40,
                    height=0.72,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.22),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.8,
                ).move_to([-2.70, 0.85, 0.0])
                base_lbl = MathTex(r"\text{Base bytes: } 0 \dots 255", font_size=24, color=C_WHITE).move_to(base_bar.get_center())

                wall = DashedLine([0.10, 1.75, 0.0], [0.10, -0.05, 0.0], color=C_RED, stroke_width=2.6, dash_length=0.12)
                wall_lbl = Text("bytes ceiling (255)", font=FONT_SANS, font_size=16, color=C_RED).move_to([0.10, 2.02, 0.0])

                self.play(
                    FadeOut(ch2_group),
                    FadeIn(base_bar),
                    FadeIn(base_lbl),
                    Create(wall),
                    FadeIn(wall_lbl),
                    run_time=self.cue_time(0.86, lo=1.10, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1_c3b_new_ids"):
                merge_bar = Rectangle(
                    width=5.00,
                    height=0.72,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.22),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.8,
                ).move_to([2.80, 0.85, 0.0])
                merge_lbl = MathTex(r"\text{BPE merges: } 256, 257, 258, \dots", font_size=23, color=C_GOLD).move_to(merge_bar.get_center())

                err_txt = Text("bytes([256])  ->  ValueError: bytes must be in range(0, 256)", font=FONT_MONO, font_size=16, color=C_RED)
                err_txt.move_to([0.0, -0.55, 0.0])

                self.play(
                    GrowFromEdge(merge_bar, LEFT),
                    FadeIn(merge_lbl),
                    FadeIn(err_txt, shift=UP * 0.08),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1_c3c_mutable"):
                # Show unified list[int] holding both 116 and 256 seamlessly
                seq_items = [
                    ("116", C_BLUE, False),
                    ("104", C_BLUE, False),
                    ("101", C_BLUE, False),
                    ("32", C_GREY, False),
                    ("99", C_BLUE, False),
                    ("256", C_GOLD, True),
                    ("32", C_GREY, False),
                    ("115", C_BLUE, False),
                    ("256", C_GOLD, True),
                ]
                uni_row = VGroup()
                for val_s, col, is_new in seq_items:
                    uni_row.add(_num_tile(val_s, color=col, width=0.84, height=0.56, font_size=22, solid_gold=is_new))
                uni_row.arrange(RIGHT, buff=0.09).move_to([0.0, -1.65, 0.0])
                uni_note = Text(
                    "list[int] stores base bytes (0..255) and merged tokens (256+) side by side",
                    font=FONT_SANS,
                    font_size=17,
                    color=C_GREEN,
                ).move_to([0.0, -2.42, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(u, shift=UP * 0.10) for u in uni_row], lag_ratio=0.06),
                    FadeIn(uni_note),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            ch3_group = VGroup(base_bar, base_lbl, wall, wall_lbl, merge_bar, merge_lbl, err_txt, uni_row, uni_note)

        # -------------------------------------------------------------------
        # CHAPTER 4: Ready for Pair Counting
        # -------------------------------------------------------------------
        with self.chapter(
            "Ready for Pair Counting",
            "94 integer tokens in 0..255 are now ready for BPE pair counting.",
            slug="ch4_ready",
        ):
            with self.microbeat("b1_c4a_vocab_base"):
                hdr4 = MathTex(r"\text{Starting State Before BPE Training}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.42))
                self.set_shape_badge(r"|V_0| = 256,\; T_0 = 94", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.18, hi=0.28))

                c1_bg = Rectangle(
                    width=5.10,
                    height=2.05,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.13),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.8,
                ).move_to([-3.00, 0.75, 0.0])
                c1_n = MathTex("256", font_size=48, color=C_BLUE).move_to([-3.00, 1.05, 0.0])
                c1_t = Text("Base vocabulary IDs (0..255)", font=FONT_SANS, font_size=18, color=C_WHITE).move_to([-3.00, 0.18, 0.0])
                card_v = VGroup(c1_bg, c1_n, c1_t)

                self.play(
                    FadeOut(ch3_group),
                    FadeIn(card_v, shift=RIGHT * 0.14),
                    run_time=self.cue_time(0.86, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1_c4b_length"):
                c2_bg = Rectangle(
                    width=5.10,
                    height=2.05,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.13),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.8,
                ).move_to([3.00, 0.75, 0.0])
                c2_n = MathTex(r"81 \rightarrow 94", font_size=44, color=C_TEAL).move_to([3.00, 1.05, 0.0])
                c2_t = Text("Characters expanded to byte tokens", font=FONT_SANS, font_size=18, color=C_WHITE).move_to([3.00, 0.18, 0.0])
                card_t = VGroup(c2_bg, c2_n, c2_t)

                self.play(
                    FadeIn(card_t, shift=LEFT * 0.14),
                    run_time=self.cue_time(0.88, lo=1.10, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1_c4c_next"):
                nxt_bg = Rectangle(
                    width=11.10,
                    height=0.95,
                    fill_color=lerp_hex("#000000", C_YELLOW, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_YELLOW,
                    stroke_width=1.8,
                ).move_to([0.0, -1.55, 0.0])
                nxt_txt = Text(
                    "Next: get_stats(ids) counts every adjacent pair to find token 256",
                    font=FONT_SANS,
                    font_size=20,
                    color=C_WHITE,
                ).move_to(nxt_bg.get_center())
                nxt_card = VGroup(nxt_bg, nxt_txt)

                self.play(
                    FadeIn(nxt_card, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(nxt_bg, color=C_YELLOW, buff=0.04, stroke_width=2.4), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 4: Step8B2 (8:b2) -- get_stats: count each consecutive pair
# ===========================================================================
class Step8B2(BeatScene):
    step_id = "8:b2"
    step_title = "get_stats: count each consecutive pair"

    NARRATION = [
        # Chapter 1: Sliding Pair Window (3 cues)
        {
            "id": "b2_c1a_goal",
            "narration": "To decide which two tokens to merge first, we need to count how often every adjacent pair appears in our sequence.",
            "pause": 0.25,
        },
        {
            "id": "b2_c1b_zip",
            "narration": "In Python, zipping the list with a copy shifted left by one aligns every token with its immediate right neighbor.",
            "pause": 0.28,
        },
        {
            "id": "b2_c1c_n_minus_1",
            "narration": "For a five token list like one, two, three, one, two, this sliding window produces exactly four consecutive pairs.",
            "pause": 0.30,
        },
        # Chapter 2: Tallying Frequencies in a Dict (3 cues)
        {
            "id": "b2_c2a_dict",
            "narration": "As the window slides across the list, we increment each pair's tally inside a dictionary called counts.",
            "pause": 0.28,
        },
        {
            "id": "b2_c2b_get_zero",
            "narration": "Using counts dot get with a default of zero handles brand new pairs cleanly on their first appearance without raising a key error.",
            "pause": 0.28,
        },
        {
            "id": "b2_c2c_toy_result",
            "narration": "On our five token example, pair one two reaches a count of two, while pairs two three and three one each appear once.",
            "pause": 0.30,
        },
        # Chapter 3: Scanning the Full Corpus (3 cues)
        {
            "id": "b2_c3a_corpus_pairs",
            "narration": "Now we run get stats across all ninety four byte tokens of our training text, generating exactly ninety three adjacent pairs.",
            "pause": 0.28,
        },
        {
            "id": "b2_c3b_top_bars",
            "narration": "Common English bigrams jump straight to the top, with t h, h e, and e space each appearing seven times.",
            "pause": 0.28,
        },
        {
            "id": "b2_c3c_winner",
            "narration": "Right at number one sits pair ninety seven, one sixteen, the letters a and t, appearing nine times across cat, sat, mat, ate, rat, and hat.",
            "pause": 0.32,
        },
        # Chapter 4: Why Frequency Guides BPE (3 cues)
        {
            "id": "b2_c4a_savings",
            "narration": "Merging a pair that appears k times replaces two tokens with one in every match, immediately shrinking the sequence by k tokens.",
            "pause": 0.28,
        },
        {
            "id": "b2_c4b_greedy",
            "narration": "Picking the maximum count pair therefore gives the single biggest one step compression gain across the entire training corpus.",
            "pause": 0.28,
        },
        {
            "id": "b2_c4c_next",
            "narration": "With counts computed by get stats, we are ready to extract the top pair and swap every occurrence for token two fifty six.",
            "pause": 0.40,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Sliding Pair Window
        # -------------------------------------------------------------------
        with self.chapter(
            "Sliding Pair Window",
            "zip(ids, ids[1:]) pairs every token with its immediate right neighbor.",
            slug="ch1_zip_window",
        ):
            with self.microbeat("b2_c1a_goal"):
                hdr1 = MathTex(r"\texttt{get\_stats(ids)}: \;\text{Count Consecutive Pairs}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.42))
                self.set_shape_badge(r"\text{pairs} = N - 1", color=C_GREY, run_time=self.cue_time(0.14, lo=0.18, hi=0.28))

                # Row 1: ids = [1, 2, 3, 1, 2]
                lbl_ids = MathTex(r"\texttt{ids}", font_size=26, color=C_BLUE).move_to([-4.20, 1.55, 0.0])
                toy_vals = ["1", "2", "3", "1", "2"]
                row_top = VGroup()
                for idx, v in enumerate(toy_vals):
                    t = _num_tile(v, color=C_BLUE, width=1.05, height=0.68, font_size=28).move_to([-2.20 + idx * 1.35, 1.55, 0.0])
                    row_top.add(t)

                self.play(
                    FadeIn(lbl_ids),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.14) for t in row_top], lag_ratio=0.08),
                    run_time=self.cue_time(0.86, lo=1.10, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2_c1b_zip"):
                # Row 2: ids[1:] = [2, 3, 1, 2] aligned directly under indices 0..3
                lbl_shift = MathTex(r"\texttt{ids[1:]}", font_size=26, color=C_TEAL).move_to([-4.20, 0.35, 0.0])
                shift_vals = ["2", "3", "1", "2"]
                row_bot = VGroup()
                for idx, v in enumerate(shift_vals):
                    t = _num_tile(v, color=C_TEAL, width=1.05, height=0.68, font_size=28).move_to([-2.20 + idx * 1.35, 0.35, 0.0])
                    row_bot.add(t)

                # Vertical zip brackets for the 4 aligned columns
                col_boxes = VGroup()
                for idx in range(4):
                    col_grp = VGroup(row_top[idx], row_bot[idx])
                    col_boxes.add(SurroundingRectangle(col_grp, color=C_YELLOW, buff=0.08, stroke_width=2.0))

                self.play(
                    FadeIn(lbl_shift),
                    LaggedStart(*[FadeIn(t, shift=LEFT * 0.35) for t in row_bot], lag_ratio=0.08),
                    LaggedStart(*[Create(b) for b in col_boxes], lag_ratio=0.12),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2_c1c_n_minus_1"):
                pair_strs = ["(1, 2)", "(2, 3)", "(3, 1)", "(1, 2)"]
                pair_cols = [C_GOLD, C_SILVER, C_SILVER, C_GOLD]
                pair_tiles = VGroup()
                for idx, (ps, col) in enumerate(zip(pair_strs, pair_cols)):
                    pt = _num_tile(ps, color=col, width=1.15, height=0.58, font_size=23).move_to([-2.20 + idx * 1.35, -1.05, 0.0])
                    pair_tiles.add(pt)

                n_note = MathTex(r"5\text{ tokens} \;\longrightarrow\; 4\text{ adjacent pairs}", font_size=26, color=C_YELLOW).move_to([0.0, -2.18, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(pt, shift=DOWN * 0.14) for pt in pair_tiles], lag_ratio=0.10),
                    FadeIn(n_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            ch1_group = VGroup(lbl_ids, row_top, lbl_shift, row_bot, col_boxes, pair_tiles, n_note)

        # -------------------------------------------------------------------
        # CHAPTER 2: Tallying Frequencies in a Dict
        # -------------------------------------------------------------------
        with self.chapter(
            "Tallying Frequencies",
            "counts[pair] = counts.get(pair, 0) + 1 accumulates every pair cleanly.",
            slug="ch2_dict_tally",
        ):
            with self.microbeat("b2_c2a_dict"):
                hdr2 = MathTex(r"\texttt{counts[pair] = counts.get(pair, 0) + 1}", font_size=33, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.42))
                self.set_shape_badge(r"\text{dict: pair} \mapsto \text{count}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.28))

                # Top stream of the 4 extracted pairs
                p_list = [("(1, 2)", C_GOLD), ("(2, 3)", C_BLUE), ("(3, 1)", C_TEAL), ("(1, 2)", C_GOLD)]
                stream_p = VGroup(*[_num_tile(ps, color=col, width=1.45, height=0.58, font_size=24) for ps, col in p_list])
                stream_p.arrange(RIGHT, buff=0.35).move_to([0.0, 1.80, 0.0])

                dict_bg = Rectangle(
                    width=7.80,
                    height=2.80,
                    fill_color=C_CELL_BG,
                    fill_opacity=1.0,
                    stroke_color=C_DIM,
                    stroke_width=1.6,
                ).move_to([0.0, -0.55, 0.0])
                dict_hdr = Text("counts dictionary", font=FONT_SANS, font_size=18, color=C_SILVER).move_to([0.0, 0.55, 0.0])

                self.play(
                    FadeOut(ch1_group),
                    LaggedStart(*[FadeIn(sp, shift=DOWN * 0.12) for sp in stream_p], lag_ratio=0.08),
                    FadeIn(dict_bg),
                    FadeIn(dict_hdr),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2_c2b_get_zero"):
                # Show .get(pair, 0) + 1 callout on right/bottom
                get_box = Rectangle(
                    width=8.60,
                    height=0.66,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.6,
                ).move_to([0.0, -2.55, 0.0])
                get_tex = MathTex(
                    r"\text{First visit: }\texttt{get(pair, 0)} = 0 \;\xrightarrow{+1}\; 1 \qquad \text{Repeat: } 1 \;\xrightarrow{+1}\; 2",
                    font_size=23,
                    color=C_WHITE,
                ).move_to(get_box.get_center())
                get_callout = VGroup(get_box, get_tex)

                # Initial rows with count 1
                row_a = VGroup(
                    MathTex("(1, 2)", font_size=26, color=C_GOLD).move_to([-2.40, -0.05, 0.0]),
                    MathTex(r"\mapsto", font_size=24, color=C_GREY).move_to([-1.20, -0.05, 0.0]),
                    Rectangle(width=1.60, height=0.38, fill_color=C_GOLD, fill_opacity=0.85, stroke_color=C_GOLD, stroke_width=1.4).align_to([-0.65, -0.05, 0.0], LEFT).set_y(-0.05),
                    MathTex("1", font_size=26, color=C_GOLD).move_to([1.35, -0.05, 0.0]),
                )
                row_b = VGroup(
                    MathTex("(2, 3)", font_size=26, color=C_BLUE).move_to([-2.40, -0.75, 0.0]),
                    MathTex(r"\mapsto", font_size=24, color=C_GREY).move_to([-1.20, -0.75, 0.0]),
                    Rectangle(width=1.60, height=0.38, fill_color=C_BLUE, fill_opacity=0.80, stroke_color=C_BLUE, stroke_width=1.4).align_to([-0.65, -0.75, 0.0], LEFT).set_y(-0.75),
                    MathTex("1", font_size=26, color=C_BLUE).move_to([1.35, -0.75, 0.0]),
                )
                row_c = VGroup(
                    MathTex("(3, 1)", font_size=26, color=C_TEAL).move_to([-2.40, -1.45, 0.0]),
                    MathTex(r"\mapsto", font_size=24, color=C_GREY).move_to([-1.20, -1.45, 0.0]),
                    Rectangle(width=1.60, height=0.38, fill_color=C_TEAL, fill_opacity=0.80, stroke_color=C_TEAL, stroke_width=1.4).align_to([-0.65, -1.45, 0.0], LEFT).set_y(-1.45),
                    MathTex("1", font_size=26, color=C_TEAL).move_to([1.35, -1.45, 0.0]),
                )

                self.play(
                    FadeIn(get_callout, shift=UP * 0.10),
                    LaggedStart(FadeIn(row_a), FadeIn(row_b), FadeIn(row_c), lag_ratio=0.18),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2_c2c_toy_result"):
                # Second occurrence of (1, 2) doubles the gold bar cleanly (no mismatched ReplacementTransform!)
                bar_a2 = Rectangle(
                    width=3.20,
                    height=0.38,
                    fill_color=C_GOLD,
                    fill_opacity=0.95,
                    stroke_color=C_YELLOW,
                    stroke_width=1.8,
                ).align_to([-0.65, -0.05, 0.0], LEFT).set_y(-0.05)
                val_a2 = MathTex("2", font_size=28, color=C_YELLOW).move_to([2.95, -0.05, 0.0])

                self.play(
                    ShowPassingFlash(SurroundingRectangle(stream_p[3], color=C_YELLOW, buff=0.05, stroke_width=2.4), time_width=0.6),
                    FadeOut(row_a[2]),
                    FadeOut(row_a[3]),
                    GrowFromEdge(bar_a2, LEFT),
                    FadeIn(val_a2, shift=RIGHT * 0.10),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            ch2_group = VGroup(stream_p, dict_bg, dict_hdr, get_callout, row_a[0], row_a[1], bar_a2, val_a2, row_b, row_c)

        # -------------------------------------------------------------------
        # CHAPTER 3: Scanning the Full Corpus
        # -------------------------------------------------------------------
        with self.chapter(
            "Scanning the Training Corpus",
            "On 94 tokens (93 pairs), ('a', 't') wins with 9 occurrences.",
            slug="ch3_corpus_stats",
        ):
            with self.microbeat("b2_c3a_corpus_pairs"):
                hdr3 = MathTex(r"\texttt{stats = get\_stats(tokens)} \quad (93\text{ total pairs})", font_size=33, color=C_BLUE)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.42))
                self.set_shape_badge(r"\sum \text{counts} = 93", color=C_BLUE, run_time=self.cue_time(0.14, lo=0.18, hi=0.28))

                # Axis for bar chart (0..10)
                ax_x0 = -1.90
                ax_w = 6.20
                ax_y = -2.40
                ax_line = Line([ax_x0, ax_y, 0.0], [ax_x0 + ax_w, ax_y, 0.0], color=C_GREY, stroke_width=1.6)
                ax_ticks = VGroup()
                for v in (0, 2, 4, 6, 8, 10):
                    tx = ax_x0 + (v / 10.0) * ax_w
                    ax_ticks.add(
                        Line([tx, ax_y - 0.08, 0.0], [tx, ax_y + 0.08, 0.0], color=C_GREY, stroke_width=1.4),
                        MathTex(str(v), font_size=20, color=C_GREY).move_to([tx, ax_y - 0.30, 0.0]),
                    )
                ax_grp = VGroup(ax_line, ax_ticks)

                self.play(
                    FadeOut(ch2_group),
                    Create(ax_line),
                    FadeIn(ax_ticks),
                    run_time=self.cue_time(0.84, lo=1.00, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2_c3b_top_bars"):
                # Runners-up first: th(7), he(7), e␣(7), ␣t(6), t␣(5)
                runners = VGroup(
                    _hbar("(116, 104)  'th'", "7", 7 / 10, C_BLUE, max_w=ax_w, bar_h=0.42, label_x=-5.90, bar_left_x=ax_x0, y=0.95),
                    _hbar("(104, 101)  'he'", "7", 7 / 10, C_BLUE, max_w=ax_w, bar_h=0.42, label_x=-5.90, bar_left_x=ax_x0, y=0.25),
                    _hbar("(101, 32)   'e␣'", "7", 7 / 10, C_TEAL, max_w=ax_w, bar_h=0.42, label_x=-5.90, bar_left_x=ax_x0, y=-0.45),
                    _hbar("(32, 116)   '␣t'", "6", 6 / 10, C_TEAL, max_w=ax_w, bar_h=0.42, label_x=-5.90, bar_left_x=ax_x0, y=-1.15),
                    _hbar("(116, 32)   't␣'", "5", 5 / 10, C_GREY, max_w=ax_w, bar_h=0.42, label_x=-5.90, bar_left_x=ax_x0, y=-1.85),
                )

                self.play(
                    LaggedStart(*[FadeIn(r[0]) for r in runners], lag_ratio=0.08),
                    LaggedStart(*[FadeIn(r.track) for r in runners], lag_ratio=0.08),
                    LaggedStart(*[GrowFromEdge(r.bar, LEFT) for r in runners], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(r.val) for r in runners], lag_ratio=0.10),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2_c3c_winner"):
                winner_row = _hbar(
                    "(97, 116)   'at'",
                    "9",
                    9 / 10,
                    C_GOLD,
                    max_w=ax_w,
                    bar_h=0.48,
                    label_x=-5.90,
                    bar_left_x=ax_x0,
                    y=1.72,
                )
                win_tag = Text("cat, sat, mat, ate, rat, hat", font=FONT_SANS, font_size=15, color=C_YELLOW)
                win_tag.move_to([1.20, 2.24, 0.0])

                self.play(
                    FadeIn(winner_row[0]),
                    FadeIn(winner_row.track),
                    GrowFromEdge(winner_row.bar, LEFT),
                    FadeIn(winner_row.val),
                    FadeIn(win_tag, shift=DOWN * 0.08),
                    ShowPassingFlash(SurroundingRectangle(winner_row.bar, color=C_YELLOW, buff=0.04, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            ch3_group = VGroup(ax_grp, runners, winner_row, win_tag)

        # -------------------------------------------------------------------
        # CHAPTER 4: Why Frequency Guides BPE
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Frequency Guides BPE",
            "Merging a pair of frequency k cuts k tokens in one greedy step.",
            slug="ch4_greedy_gain",
        ):
            with self.microbeat("b2_c4a_savings"):
                hdr4 = MathTex(r"\text{Each Merge of Frequency } k \text{ Saves } k \text{ Tokens}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.20, lo=0.25, hi=0.42))
                self.set_shape_badge(r"94 - 9 = 85\text{ tokens}", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.18, hi=0.28))

                # Visual: (97, 116) -> [256] (solid gold with crisp BLACK text)
                pair_before = VGroup(
                    _num_tile("97", color=C_BLUE, width=0.92, height=0.64, font_size=26),
                    _num_tile("116", color=C_BLUE, width=0.92, height=0.64, font_size=26),
                ).arrange(RIGHT, buff=0.08).move_to([-2.70, 1.25, 0.0])
                lbl_before = Text("'a' + 't'  (2 tokens)", font=FONT_SANS, font_size=16, color=C_SILVER).next_to(pair_before, DOWN, buff=0.18)

                m_arr = Arrow([-1.35, 1.25, 0.0], [1.15, 1.25, 0.0], color=C_YELLOW, stroke_width=3.0, buff=0.08)
                m_lbl = MathTex(r"\times 9\text{ matches}", font_size=24, color=C_YELLOW).next_to(m_arr, UP, buff=0.12)

                tok_after = _num_tile("256", color=C_GOLD, width=1.18, height=0.64, font_size=28, solid_gold=True).move_to([2.40, 1.25, 0.0])
                lbl_after = Text("new ID 256  (1 token)", font=FONT_SANS, font_size=16, color=C_GOLD).next_to(tok_after, DOWN, buff=0.18)

                merge_diag = VGroup(pair_before, lbl_before, m_arr, m_lbl, tok_after, lbl_after)

                self.play(
                    FadeOut(ch3_group),
                    FadeIn(pair_before),
                    FadeIn(lbl_before),
                    GrowArrow(m_arr),
                    FadeIn(m_lbl),
                    FadeIn(tok_after, shift=LEFT * 0.14),
                    FadeIn(lbl_after),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2_c4b_greedy"):
                eq_box = Rectangle(
                    width=9.20,
                    height=1.05,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.8,
                ).move_to([0.0, -0.45, 0.0])
                eq_tex = MathTex(
                    r"\Delta T = -\max_{p}\;\text{counts}[p] = -9 \quad (94 \rightarrow 85\text{ tokens})",
                    font_size=28,
                    color=C_WHITE,
                ).move_to(eq_box.get_center())
                eq_card = VGroup(eq_box, eq_tex)

                self.play(
                    FadeIn(eq_card, shift=UP * 0.12),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2_c4c_next"):
                foot_bg = Rectangle(
                    width=10.60,
                    height=0.82,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.8,
                ).move_to([0.0, -2.05, 0.0])
                foot_txt = Text(
                    "Next: pick max(stats, key=stats.get) and merge every (97, 116) into 256",
                    font=FONT_SANS,
                    font_size=19,
                    color=C_WHITE,
                ).move_to(foot_bg.get_center())
                foot_card = VGroup(foot_bg, foot_txt)

                self.play(
                    FadeIn(foot_card, shift=UP * 0.12),
                    ShowPassingFlash(SurroundingRectangle(tok_after, color=C_YELLOW, buff=0.05, stroke_width=2.4), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
