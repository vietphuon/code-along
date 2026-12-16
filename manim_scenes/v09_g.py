"""Video 9 Part G: Speedrun Essentials — Grant Sanderson x Karpathy 3b1b Manim CE 0.22.1 scenes.

Four scenes illustrating the core GPT-2 speedrun essentials:
  - Step9G1 (9:g1): Pad vocab_size from 50257 to 50304
  - Step9G2 (9:g2): TF32 matmul precision and bfloat16 autocast
  - Step9G3 (9:g3): Tag residual c_proj layers with NANOGPT_SCALE_INIT
  - Step9G4 (9:g4): DDP: sync only on the last micro-step and all_reduce loss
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
    DashedVMobject,
    DoubleArrow,
    FadeIn,
    FadeOut,
    GrowArrow,
    GrowFromEdge,
    LaggedStart,
    Line,
    MathTex,
    Rectangle,
    ShowPassingFlash,
    SurroundingRectangle,
    VGroup,
    Write,
    smooth,
)

from style_3b1b import (
    BeatMovingCameraScene,
    C_BLUE,
    C_BLUE_D,
    C_CELL_BG,
    C_DIM,
    C_GOLD,
    C_GREEN,
    C_GREEN_D,
    C_GREY,
    C_PURPLE,
    C_RED,
    C_RED_D,
    C_SILVER,
    C_TEAL,
    C_TEAL_D,
    C_WHITE,
    C_YELLOW,
    lerp_hex,
    make_gate_box,
)


def _bar_row(
    label_tex: str,
    val_tex: str,
    bar_w: float,
    color: str,
    bar_h: float = 0.44,
    label_w: float = 3.0,
) -> VGroup:
    """Sharp-corner horizontal comparison bar with unified MathTex label and value."""
    lbl = MathTex(label_tex, font_size=24, color=C_SILVER)
    bar = Rectangle(
        width=max(0.18, bar_w),
        height=bar_h,
        fill_color=lerp_hex("#000000", color, 0.72),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    bar.move_to([bar_w / 2.0, 0.0, 0.0])
    lbl.move_to([-label_w / 2.0 - 0.25, 0.0, 0.0])
    lbl.align_to([-0.25, 0.0, 0.0], RIGHT)
    val = MathTex(val_tex, font_size=23, color=color)
    val.next_to(bar, RIGHT, buff=0.22)
    g = VGroup(lbl, bar, val)
    g.lbl = lbl
    g.bar = bar
    g.val = val
    return g


def _stack_bar_rows(rows: list[VGroup], buff: float = 0.28, center_x: float = 0.0, center_y: float = 0.0) -> VGroup:
    """Stack _bar_row groups vertically while keeping all bar left edges strictly aligned."""
    grp = VGroup(*rows)
    if not rows:
        return grp
    y = 0.0
    for i, row in enumerate(rows):
        row.shift(LEFT * row.bar.get_left()[0])
        if i > 0:
            prev = rows[i - 1]
            y = prev.get_bottom()[1] - buff - row.height / 2.0
            row.shift(UP * (y - row.get_center()[1]))
    grp.move_to([center_x, center_y, 0.0])
    return grp


def _yellow_callout(tex: str, font_size: int = 23, pad_x: float = 0.34, pad_y: float = 0.18) -> VGroup:
    """Sharp-corner high-contrast yellow highlight box with crisp BLACK Computer Modern text."""
    txt = MathTex(tex, font_size=font_size, color=BLACK)
    bg = Rectangle(
        width=txt.width + pad_x,
        height=txt.height + pad_y,
        fill_color=C_YELLOW,
        fill_opacity=1.0,
        stroke_color=C_GOLD,
        stroke_width=1.6,
    )
    txt.move_to(bg.get_center())
    g = VGroup(bg, txt)
    g.bg = bg
    g.txt = txt
    return g


# ===========================================================================
# 9:g1 — Pad vocab_size from 50257 to 50304
# ===========================================================================
class Step9G1(BeatMovingCameraScene):
    step_id = "9:g1"
    step_title = "Pad vocab_size from 50257 to 50304"

    NARRATION = [
        # Chapter 1: The Ugly Number 50,257
        {
            "id": "g1_1a_prime",
            "narration": "GPT two uses fifty thousand two hundred fifty seven tokens, built from fifty thousand merges, two hundred fifty six bytes, and one end of text token.",
            "pause": 0.25,
        },
        {
            "id": "g1_1b_divisors",
            "narration": "Notice that fifty thousand two hundred fifty seven is odd, so it has no factors of two, eight, sixty four, or one hundred twenty eight.",
            "pause": 0.25,
        },
        {
            "id": "g1_1c_jagged",
            "narration": "On NVIDIA Tensor Cores, matrix multiplies run in fixed tiles of one hundred twenty eight columns, leaving a jagged eighty one column tail.",
            "pause": 0.35,
        },
        # Chapter 2: Padding to 50,304
        {
            "id": "g1_2a_next128",
            "narration": "Rounding up to the next multiple of one hundred twenty eight adds forty seven dummy rows, bringing vocab size to fifty thousand three hundred four.",
            "pause": 0.25,
        },
        {
            "id": "g1_2b_powers",
            "narration": "Five zero three zero four divides cleanly by every power of two up to one hundred twenty eight, with three hundred ninety three full tiles.",
            "pause": 0.25,
        },
        {
            "id": "g1_2c_tiles",
            "narration": "Every warp and Tensor Core tile now fills to full width with zero ragged remainder kernels.",
            "pause": 0.35,
        },
        # Chapter 3: Why 47 Dummy Tokens Are Harmless
        {
            "id": "g1_3a_targets",
            "narration": "Those forty seven extra token indices never appear in any dataset, because real targets stay strictly below fifty thousand two hundred fifty seven.",
            "pause": 0.25,
        },
        {
            "id": "g1_3b_softmax",
            "narration": "Inside cross entropy, every logit still enters the softmax denominator, so the gradient pushes unused logits downward on every step.",
            "pause": 0.25,
        },
        {
            "id": "g1_3c_neginf",
            "narration": "Training rapidly drives all forty seven dummy logits toward negative infinity, giving them effectively zero probability.",
            "pause": 0.35,
        },
        # Chapter 4: More Work, Faster Runtime
        {
            "id": "g1_4a_paradox",
            "narration": "Padding forty seven columns actually adds about zero point one percent more floating point operations to the classifier.",
            "pause": 0.25,
        },
        {
            "id": "g1_4b_a100",
            "narration": "Yet removing jagged tail kernels on an NVIDIA A100 speeds up training by roughly four percent for free.",
            "pause": 0.30,
        },
        {
            "id": "g1_4c_code",
            "narration": "In code, it is a single vocab size argument in GPTConfig, turning an ugly dimension into a Tensor Core friendly multiple of one hundred twenty eight.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The Ugly Number 50,257
        # -------------------------------------------------------------------
        with self.chapter(
            "The Ugly Number 50,257",
            "50257 is odd and leaves a jagged 81-column remainder tile on 128-wide Tensor Cores.",
            slug="ch1_ugly",
        ):
            with self.microbeat("g1_1a_prime"):
                hdr1 = MathTex(r"\text{GPT-2 Vocab Size: } V = 50257", font_size=34, color=C_RED)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.28, lo=0.25, hi=0.55))
                self.set_shape_badge(
                    r"50000 + 256 + 1 = 50257",
                    color=C_GREY,
                    run_time=self.cue_time(0.20, lo=0.20, hi=0.35),
                )

                bpe_seg = Rectangle(
                    width=5.40, height=0.68,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.30), fill_opacity=1.0,
                    stroke_color=C_BLUE, stroke_width=1.6,
                )
                bpe_lbl = MathTex(r"50{,}000 \text{ BPE merges}", font_size=23, color=C_WHITE).move_to(bpe_seg)

                byte_seg = Rectangle(
                    width=2.10, height=0.68,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.30), fill_opacity=1.0,
                    stroke_color=C_TEAL, stroke_width=1.6,
                )
                byte_lbl = MathTex(r"256 \text{ bytes}", font_size=22, color=C_WHITE).move_to(byte_seg)

                eot_seg = Rectangle(
                    width=1.45, height=0.68,
                    fill_color=lerp_hex("#000000", C_RED, 0.36), fill_opacity=1.0,
                    stroke_color=C_RED, stroke_width=1.6,
                )
                eot_lbl = MathTex(r"+1 \text{ EOT}", font_size=21, color=C_WHITE).move_to(eot_seg)

                breakdown = VGroup(
                    VGroup(bpe_seg, bpe_lbl),
                    VGroup(byte_seg, byte_lbl),
                    VGroup(eot_seg, eot_lbl),
                ).arrange(RIGHT, buff=0.14).move_to([0.0, 2.02, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(seg, shift=DOWN * 0.12) for seg in breakdown], lag_ratio=0.18),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("g1_1b_divisors"):
                div_items = [
                    (r"\div\, 2", r"\text{rem } 1"),
                    (r"\div\, 8", r"\text{rem } 1"),
                    (r"\div\, 64", r"\text{rem } 17"),
                    (r"\div\, 128", r"\text{rem } 81"),
                ]
                div_cards = VGroup()
                for d_tex, r_tex in div_items:
                    box = Rectangle(
                        width=2.55, height=0.92,
                        fill_color=lerp_hex("#000000", C_RED, 0.14), fill_opacity=1.0,
                        stroke_color=C_RED, stroke_width=1.4,
                    )
                    top_t = MathTex(r"50257 " + d_tex, font_size=22, color=C_WHITE)
                    bot_t = MathTex(r"\times\;\; " + r_tex, font_size=21, color=C_RED)
                    VGroup(top_t, bot_t).arrange(DOWN, buff=0.08).move_to(box)
                    div_cards.add(VGroup(box, top_t, bot_t))
                div_cards.arrange(RIGHT, buff=0.24).move_to([0.0, 0.65, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=UP * 0.10) for c in div_cards], lag_ratio=0.15),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("g1_1c_jagged"):
                tile_title = MathTex(
                    r"\text{Tensor Core 128-Column Tiles: } 50257 = 392 \times 128 + 81",
                    font_size=24,
                    color=C_SILVER,
                ).move_to([0.0, -0.42, 0.0])

                tiles = VGroup()
                tile_specs = [("0", C_BLUE), ("1", C_BLUE), ("2", C_BLUE)]
                for idx_s, col in tile_specs:
                    r = Rectangle(
                        width=1.45, height=1.18,
                        fill_color=lerp_hex("#000000", col, 0.24), fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.5,
                    )
                    t = MathTex(rf"\text{{Tile }}_{{{idx_s}}}", font_size=20, color=C_WHITE)
                    s = MathTex(r"128", font_size=19, color=C_BLUE)
                    VGroup(t, s).arrange(DOWN, buff=0.08).move_to(r)
                    tiles.add(VGroup(r, t, s))

                dots = MathTex(r"\cdots", font_size=34, color=C_GREY)
                tiles.add(dots)

                t391 = Rectangle(
                    width=1.45, height=1.18,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.24), fill_opacity=1.0,
                    stroke_color=C_BLUE, stroke_width=1.5,
                )
                t391_lbl = VGroup(
                    MathTex(r"\text{Tile}_{391}", font_size=20, color=C_WHITE),
                    MathTex(r"128", font_size=19, color=C_BLUE),
                ).arrange(DOWN, buff=0.08).move_to(t391)
                tiles.add(VGroup(t391, t391_lbl))

                # Jagged partial tile: 81 active + 47 wasted empty slot
                rem_w = 1.45 * (81.0 / 128.0)
                pad_w = 1.45 - rem_w
                rem_rect = Rectangle(
                    width=rem_w, height=1.18,
                    fill_color=lerp_hex("#000000", C_RED, 0.42), fill_opacity=1.0,
                    stroke_color=C_RED, stroke_width=1.8,
                )
                rem_lbl = MathTex(r"81", font_size=20, color=C_WHITE).move_to(rem_rect)
                waste_rect = DashedVMobject(
                    Rectangle(width=pad_w, height=1.18, stroke_color=C_RED, stroke_width=1.4),
                    num_dashes=16,
                )
                waste_rect.next_to(rem_rect, RIGHT, buff=0.0)
                waste_lbl = MathTex(r"47", font_size=18, color=C_RED).move_to(waste_rect)
                jagged_tile = VGroup(rem_rect, rem_lbl, waste_rect, waste_lbl)
                tiles.add(jagged_tile)

                tiles.arrange(RIGHT, buff=0.22).move_to([0.0, -1.48, 0.0])

                jagged_note = MathTex(
                    r"\text{Partial tail } (81 / 128) \implies \text{slow cleanup kernel}",
                    font_size=22,
                    color=C_RED,
                ).move_to([0.0, -2.55, 0.0])

                self.play(
                    FadeIn(tile_title),
                    LaggedStart(*[FadeIn(t, shift=RIGHT * 0.08) for t in tiles], lag_ratio=0.10),
                    Write(jagged_note),
                    run_time=self.cue_time(0.80, lo=0.45, hi=2.10),
                    rate_func=smooth,
                )
                ch1_group = VGroup(breakdown, div_cards, tile_title, tiles, jagged_note)

        # -------------------------------------------------------------------
        # CHAPTER 2: Padding to 50,304
        # -------------------------------------------------------------------
        with self.chapter(
            "Padding to 50,304",
            "Adding 47 unused rows reaches 50304 = 128 * 393 for full Tensor Core tiles.",
            slug="ch2_pad",
        ):
            with self.microbeat("g1_2a_next128"):
                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.42))
                hdr2 = MathTex(r"50257 + 47 = 50304 = 128 \times 393", font_size=34, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.45))
                self.set_shape_badge(
                    r"50304 = 2^7 \times 3 \times 131",
                    color=C_TEAL,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.35),
                )

                # Weight matrix slab: 50257 real rows + 47 padded rows
                real_mat = Rectangle(
                    width=4.40, height=2.15,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.22), fill_opacity=1.0,
                    stroke_color=C_BLUE, stroke_width=1.6,
                ).move_to([-2.45, 0.72, 0.0])
                real_lbl = VGroup(
                    MathTex(r"\text{wte / lm\_head}", font_size=24, color=C_BLUE),
                    MathTex(r"50{,}257 \text{ real rows} \times C", font_size=21, color=C_WHITE),
                ).arrange(DOWN, buff=0.10).move_to(real_mat)

                pad_mat = Rectangle(
                    width=4.40, height=0.58,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.32), fill_opacity=1.0,
                    stroke_color=C_GOLD, stroke_width=1.8,
                ).next_to(real_mat, DOWN, buff=0.04)
                pad_lbl = MathTex(r"+47 \text{ padded dummy rows}", font_size=21, color=C_YELLOW).move_to(pad_mat)

                brace_txt = MathTex(r"V = 50{,}304", font_size=26, color=C_TEAL)
                brace_txt.next_to(VGroup(real_mat, pad_mat), LEFT, buff=0.25)

                self.play(
                    FadeIn(real_mat), Write(real_lbl),
                    GrowFromEdge(pad_mat, UP), Write(pad_lbl),
                    FadeIn(brace_txt, shift=RIGHT * 0.12),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("g1_2b_powers"):
                pow_title = MathTex(r"\text{Divisible by Powers of 2}", font_size=24, color=C_GREEN)
                pow_title.move_to([3.30, 1.98, 0.0])

                pow_vals = [2, 4, 8, 16, 32, 64, 128]
                pow_boxes = VGroup()
                for pv in pow_vals:
                    b = Rectangle(
                        width=0.72, height=0.66,
                        fill_color=lerp_hex("#000000", C_GREEN, 0.26), fill_opacity=1.0,
                        stroke_color=C_GREEN, stroke_width=1.5,
                    )
                    lbl = MathTex(str(pv), font_size=21, color=C_WHITE).move_to(b)
                    pow_boxes.add(VGroup(b, lbl))
                pow_boxes.arrange(RIGHT, buff=0.08).move_to([3.30, 1.12, 0.0])

                exact_eq = MathTex(r"50304 \div 128 = 393 \text{ (exact)}", font_size=23, color=C_TEAL)
                exact_eq.move_to([3.30, 0.25, 0.0])

                self.play(
                    FadeIn(pow_title),
                    LaggedStart(*[FadeIn(pb, shift=UP * 0.10) for pb in pow_boxes], lag_ratio=0.10),
                    Write(exact_eq),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("g1_2c_tiles"):
                clean_tiles = VGroup()
                for idx_s in ["0", "1", "2"]:
                    r = Rectangle(
                        width=1.55, height=0.96,
                        fill_color=lerp_hex("#000000", C_TEAL, 0.24), fill_opacity=1.0,
                        stroke_color=C_TEAL, stroke_width=1.5,
                    )
                    lbl = VGroup(
                        MathTex(rf"\text{{Tile }}_{{{idx_s}}}", font_size=19, color=C_WHITE),
                        MathTex(r"128", font_size=18, color=C_TEAL),
                    ).arrange(DOWN, buff=0.06).move_to(r)
                    clean_tiles.add(VGroup(r, lbl))
                clean_tiles.add(MathTex(r"\cdots", font_size=34, color=C_GREY))

                for idx_s, col in [("391", C_TEAL), ("392", C_GREEN)]:
                    r = Rectangle(
                        width=1.55, height=0.96,
                        fill_color=lerp_hex("#000000", col, 0.30 if col == C_GREEN else 0.24),
                        fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.8 if col == C_GREEN else 1.5,
                    )
                    sub = r"81 + 47 = 128" if idx_s == "392" else r"128"
                    lbl = VGroup(
                        MathTex(rf"\text{{Tile}}_{{{idx_s}}}", font_size=19, color=C_WHITE),
                        MathTex(sub, font_size=17, color=C_YELLOW if idx_s == "392" else C_TEAL),
                    ).arrange(DOWN, buff=0.06).move_to(r)
                    clean_tiles.add(VGroup(r, lbl))

                clean_tiles.arrange(RIGHT, buff=0.22).move_to([0.0, -1.85, 0.0])
                hi_box = SurroundingRectangle(clean_tiles, color=C_GREEN, buff=0.12, stroke_width=1.6)

                self.play(
                    LaggedStart(*[FadeIn(t, shift=RIGHT * 0.08) for t in clean_tiles], lag_ratio=0.10),
                    Create(hi_box),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )
                ch2_group = VGroup(
                    real_mat, real_lbl, pad_mat, pad_lbl, brace_txt,
                    pow_title, pow_boxes, exact_eq, clean_tiles, hi_box,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Why 47 Dummy Tokens Are Harmless
        # -------------------------------------------------------------------
        with self.chapter(
            "Why 47 Dummy Tokens Are Harmless",
            "Unused logits never appear as targets so cross-entropy drives them to -inf.",
            slug="ch3_harmless",
        ):
            with self.microbeat("g1_3a_targets"):
                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.42))
                hdr3 = MathTex(r"\text{Cross-Entropy on } V = 50304 \text{ Logits}", font_size=34, color=C_BLUE)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.45))
                self.set_shape_badge(
                    r"y \in [0, 50256],\;\; \text{pad} \in [50257, 50303]",
                    color=C_GREY,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.35),
                )

                # Sharp-corner logit spectrum: 16 real bars + divider + 6 padded bars
                base_y = -1.65
                baseline = Line([-5.85, base_y, 0.0], [5.85, base_y, 0.0], color=C_DIM, stroke_width=1.6)

                real_heights = [0.75, 1.05, 0.62, 1.35, 0.88, 2.35, 0.92, 0.70, 1.15, 0.82, 0.95, 0.68, 1.10, 0.78, 0.90, 0.74]
                real_bars = VGroup()
                bar_w = 0.34
                gap = 0.12
                x_start = -5.45
                for i, h in enumerate(real_heights):
                    is_tgt = i == 5
                    col = C_YELLOW if is_tgt else C_BLUE
                    bar = Rectangle(
                        width=bar_w, height=h,
                        fill_color=col if is_tgt else lerp_hex("#000000", C_BLUE, 0.48),
                        fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.6 if is_tgt else 1.0,
                    )
                    bar.move_to([x_start + i * (bar_w + gap), base_y + h / 2.0, 0.0])
                    real_bars.add(bar)

                tgt_lbl = MathTex(r"y \text{ (target)}", font_size=21, color=C_YELLOW)
                tgt_lbl.next_to(real_bars[5], UP, buff=0.12)

                div_x = x_start + 16 * (bar_w + gap) + 0.08
                divider = DashedLine([div_x, base_y - 0.15, 0.0], [div_x, base_y + 2.70, 0.0], color=C_GOLD, stroke_width=1.6)

                pad_heights = [1.05, 0.92, 1.18, 0.86, 1.10, 0.96]
                pad_bars = VGroup()
                pad_x0 = div_x + 0.42
                for j, h in enumerate(pad_heights):
                    bar = Rectangle(
                        width=bar_w, height=h,
                        fill_color=lerp_hex("#000000", C_GOLD, 0.52), fill_opacity=1.0,
                        stroke_color=C_GOLD, stroke_width=1.4,
                    )
                    bar.move_to([pad_x0 + j * (bar_w + gap), base_y + h / 2.0, 0.0])
                    pad_bars.add(bar)

                real_cap = MathTex(r"\text{Real tokens } (0 \dots 50256)", font_size=22, color=C_BLUE)
                real_cap.move_to([-1.95, base_y - 0.42, 0.0])
                pad_cap = MathTex(r"\text{47 Dummy tokens}", font_size=22, color=C_GOLD)
                pad_cap.move_to([pad_bars.get_center()[0], base_y - 0.42, 0.0])

                self.play(
                    Create(baseline),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in real_bars], lag_ratio=0.04),
                    FadeIn(tgt_lbl, shift=DOWN * 0.08),
                    Create(divider),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in pad_bars], lag_ratio=0.06),
                    FadeIn(real_cap), FadeIn(pad_cap),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("g1_3b_softmax"):
                loss_eq = MathTex(
                    r"\mathcal{L} = -z_y + \log \sum_{j=0}^{50303} e^{z_j}",
                    r"\qquad",
                    r"\frac{\partial \mathcal{L}}{\partial z_{\text{pad}}} = p_{\text{pad}} > 0",
                    font_size=27,
                    color=C_WHITE,
                ).move_to([0.0, 2.05, 0.0])
                loss_eq[2].set_color(C_RED)

                down_arrows = VGroup()
                for b in pad_bars:
                    arr = Arrow(
                        b.get_top() + UP * 0.58,
                        b.get_top() + UP * 0.06,
                        buff=0.0,
                        color=C_RED,
                        stroke_width=2.2,
                        max_tip_length_to_length_ratio=0.32,
                    )
                    down_arrows.add(arr)

                self.play(
                    Write(loss_eq),
                    LaggedStart(*[GrowArrow(a) for a in down_arrows], lag_ratio=0.08),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.95),
                    rate_func=smooth,
                )

            with self.microbeat("g1_3c_neginf"):
                shrunk_bars = VGroup()
                for b in pad_bars:
                    nb = Rectangle(
                        width=bar_w, height=0.08,
                        fill_color=lerp_hex("#000000", C_TEAL, 0.40), fill_opacity=1.0,
                        stroke_color=C_TEAL, stroke_width=1.2,
                    )
                    nb.move_to([b.get_center()[0], base_y + 0.04, 0.0])
                    shrunk_bars.add(nb)

                neginf_lbl = MathTex(
                    r"z_{\text{pad}} \to -\infty \implies p_{\text{pad}} \to 0",
                    font_size=20,
                    color=C_TEAL,
                ).move_to([pad_bars.get_center()[0] + 0.10, base_y + 1.08, 0.0])
                if neginf_lbl.get_left()[0] < div_x + 0.14:
                    neginf_lbl.shift(RIGHT * (div_x + 0.14 - neginf_lbl.get_left()[0]))

                self.play(
                    FadeOut(down_arrows),
                    *[b.animate.become(nb) for b, nb in zip(pad_bars, shrunk_bars)],
                    FadeIn(neginf_lbl, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )
                ch3_group = VGroup(
                    baseline, real_bars, tgt_lbl, divider, pad_bars,
                    real_cap, pad_cap, loss_eq, neginf_lbl,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: More Work, Faster Runtime
        # -------------------------------------------------------------------
        with self.chapter(
            "More Work, Faster Runtime",
            "0.09% more FLOPs eliminates tail kernels for ~4% faster training on A100.",
            slug="ch4_speedup",
        ):
            with self.microbeat("g1_4a_paradox"):
                self.play(FadeOut(ch3_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.42))
                hdr4 = MathTex(r"\text{The GPU Padding Paradox}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.45))
                self.set_shape_badge(
                    r"\text{vocab\_size} = 50304",
                    color=C_GREEN,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.35),
                )

                flops_hdr = MathTex(r"\text{Classifier Matmul FLOPs}", font_size=24, color=C_SILVER)
                flops_hdr.move_to([0.0, 2.28, 0.0])

                r_f1 = _bar_row(r"V = 50257", r"1.000\times", 4.10, C_BLUE, bar_h=0.42)
                r_f2 = _bar_row(r"V = 50304", r"1.0009\times \;(+0.09\%)", 4.14, C_GOLD, bar_h=0.42)
                flops_bars = _stack_bar_rows([r_f1, r_f2], buff=0.26, center_x=0.20, center_y=1.32)

                self.play(
                    FadeIn(flops_hdr),
                    FadeIn(r_f1.lbl), GrowFromEdge(r_f1.bar, LEFT), FadeIn(r_f1.val),
                    FadeIn(r_f2.lbl), GrowFromEdge(r_f2.bar, LEFT), FadeIn(r_f2.val),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("g1_4b_a100"):
                time_hdr = MathTex(r"\text{A100 Step Time (Wall Clock)}", font_size=24, color=C_SILVER)
                time_hdr.move_to([0.0, 0.12, 0.0])

                r_t1 = _bar_row(r"V = 50257 \text{ (jagged)}", r"96.0\,\text{ms}", 3.70, C_RED, bar_h=0.44)
                r_t2 = _bar_row(r"V = 50304 \text{ (clean)}", r"92.2\,\text{ms}", 3.54, C_GREEN, bar_h=0.44)
                time_bars = _stack_bar_rows([r_t1, r_t2], buff=0.26, center_x=-0.65, center_y=-0.82)

                win_tag = _yellow_callout(r"\sim 4\% \text{ faster on A100}", font_size=21)
                win_tag.next_to(r_t2.val, RIGHT, buff=0.24)

                self.play(
                    FadeIn(time_hdr),
                    FadeIn(r_t1.lbl), GrowFromEdge(r_t1.bar, LEFT), FadeIn(r_t1.val),
                    FadeIn(r_t2.lbl), GrowFromEdge(r_t2.bar, LEFT), FadeIn(r_t2.val),
                    FadeIn(win_tag, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.95),
                    rate_func=smooth,
                )

            with self.microbeat("g1_4c_code"):
                code_box = Rectangle(
                    width=10.6, height=0.92,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.16), fill_opacity=1.0,
                    stroke_color=C_TEAL, stroke_width=1.6,
                ).move_to([0.0, -2.42, 0.0])
                code_tex = MathTex(
                    r"\texttt{GPTConfig(vocab\_size=50304)} \;\longrightarrow\; \texttt{logits: }(B, T, 50304),\; y < 50257",
                    font_size=23,
                    color=C_WHITE,
                ).move_to(code_box)

                self.play(
                    FadeIn(code_box, shift=UP * 0.10),
                    Write(code_tex),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 9:g2 — TF32 matmul precision and bfloat16 autocast
# ===========================================================================
def _make_bit_bar(
    name_tex: str,
    s_bits: int,
    e_bits: int,
    m_bits: int,
    trimmed_bits: int = 0,
    e_color: str = C_GOLD,
    m_color: str = C_BLUE,
    unit_w: float = 0.28,
    bar_h: float = 0.56,
) -> VGroup:
    """Sharp-corner IEEE/TF32/BF16/FP16 bit-layout bar with exact proportional widths."""
    lbl = MathTex(name_tex, font_size=24, color=C_WHITE)

    s_rect = Rectangle(
        width=s_bits * unit_w, height=bar_h,
        fill_color=lerp_hex("#000000", C_RED, 0.62), fill_opacity=1.0,
        stroke_color=C_RED, stroke_width=1.4,
    )
    s_txt = MathTex(str(s_bits), font_size=18, color=C_WHITE).move_to(s_rect)

    e_rect = Rectangle(
        width=e_bits * unit_w, height=bar_h,
        fill_color=lerp_hex("#000000", e_color, 0.56), fill_opacity=1.0,
        stroke_color=e_color, stroke_width=1.5,
    )
    e_txt = MathTex(rf"{e_bits}\text{{ exp}}", font_size=19, color=C_WHITE).move_to(e_rect)

    m_rect = Rectangle(
        width=m_bits * unit_w, height=bar_h,
        fill_color=lerp_hex("#000000", m_color, 0.46), fill_opacity=1.0,
        stroke_color=m_color, stroke_width=1.5,
    )
    m_txt = MathTex(rf"{m_bits}\text{{ mantissa}}" if m_bits >= 10 else rf"{m_bits}\text{{ m}}", font_size=19, color=C_WHITE).move_to(m_rect)

    segs = VGroup(VGroup(s_rect, s_txt), VGroup(e_rect, e_txt), VGroup(m_rect, m_txt))

    trim_grp = None
    if trimmed_bits > 0:
        t_rect = DashedVMobject(
            Rectangle(width=trimmed_bits * unit_w, height=bar_h, stroke_color=C_DIM, stroke_width=1.3),
            num_dashes=24,
        )
        t_txt = MathTex(rf"{trimmed_bits}\text{{ cropped}}", font_size=18, color=C_GREY).move_to(t_rect)
        trim_grp = VGroup(t_rect, t_txt)
        segs.add(trim_grp)

    segs.arrange(RIGHT, buff=0.04)
    lbl.next_to(segs, LEFT, buff=0.28)
    g = VGroup(lbl, segs)
    g.lbl = lbl
    g.segs = segs
    g.e_rect = e_rect
    g.m_rect = m_rect
    g.trim_grp = trim_grp
    return g


class Step9G2(BeatMovingCameraScene):
    step_id = "9:g2"
    step_title = "TF32 matmul precision and bfloat16 autocast"

    NARRATION = [
        # Chapter 1: Anatomy of Float32
        {
            "id": "g2_1a_bits",
            "narration": "By default, PyTorch stores every weight and activation in IEEE float thirty two, using thirty two bits per number.",
            "pause": 0.25,
        },
        {
            "id": "g2_1b_range",
            "narration": "Eight exponent bits give huge dynamic range up to ten to the thirty eight, while twenty three mantissa bits hold fine decimal precision.",
            "pause": 0.25,
        },
        {
            "id": "g2_1c_overkill",
            "narration": "Neural network training is noisy and forgiving, so twenty three mantissa bits on every matrix multiply wastes Tensor Core silicon.",
            "pause": 0.35,
        },
        # Chapter 2: TensorFloat-32 (TF32)
        {
            "id": "g2_2a_truncate",
            "narration": "Calling set float thirty two matmul precision high switches matrix multiplies to TensorFloat thirty two on Ampere and newer GPUs.",
            "pause": 0.25,
        },
        {
            "id": "g2_2b_same_range",
            "narration": "TF32 keeps all eight exponent bits for identical dynamic range, while cropping the mantissa from twenty three bits down to ten.",
            "pause": 0.25,
        },
        {
            "id": "g2_2c_throughput",
            "narration": "Ten bit mantissas unlock up to eight times higher Tensor Core throughput while tensors still live as float thirty two in memory.",
            "pause": 0.35,
        },
        # Chapter 3: BFloat16 vs FP16
        {
            "id": "g2_3a_bf16",
            "narration": "To cut memory bandwidth in half as well, we drop activations to sixteen bits with brain float sixteen.",
            "pause": 0.25,
        },
        {
            "id": "g2_3b_fp16_danger",
            "narration": "Classic float sixteen shrinks the exponent to only five bits, so gradients easily underflow and require a complex GradScaler.",
            "pause": 0.25,
        },
        {
            "id": "g2_3c_bf16_safe",
            "narration": "BFloat sixteen preserves all eight exponent bits from float thirty two, halving memory traffic with zero GradScaler needed.",
            "pause": 0.35,
        },
        # Chapter 4: Mixed Precision Autocast
        {
            "id": "g2_4a_autocast",
            "narration": "Wrapping the forward pass in torch dot autocast runs matrix multiplies in bfloat sixteen while sensitive ops like LayerNorm stay float thirty two.",
            "pause": 0.25,
        },
        {
            "id": "g2_4b_master",
            "narration": "Meanwhile master weights remain float thirty two so tiny AdamW parameter updates never vanish under rounding.",
            "pause": 0.30,
        },
        {
            "id": "g2_4c_hardware",
            "narration": "Keep in mind that bfloat sixteen is a CUDA Tensor Core win, whereas on Apple M1 we run it on CPU simply to verify the autocast API.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Anatomy of Float32
        # -------------------------------------------------------------------
        with self.chapter(
            "Anatomy of Float32",
            "IEEE FP32 allocates 1 sign, 8 exponent, and 23 mantissa bits per scalar.",
            slug="ch1_fp32",
        ):
            with self.microbeat("g2_1a_bits"):
                hdr1 = MathTex(r"\text{IEEE Float32 (FP32): } 32 \text{ Bits}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.28, lo=0.25, hi=0.55))
                self.set_shape_badge(
                    r"1 + 8 + 23 = 32\text{ bits}",
                    color=C_GREY,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.35),
                )

                fp32 = _make_bit_bar(r"\text{FP32}", 1, 8, 23, unit_w=0.28, bar_h=0.68)
                fp32.move_to([0.10, 1.35, 0.0])

                s_cap = MathTex(r"\text{Sign}", font_size=20, color=C_RED).next_to(fp32.segs[0], UP, buff=0.18)
                e_cap = MathTex(r"\text{Exponent (Range)}", font_size=21, color=C_GOLD).next_to(fp32.segs[1], UP, buff=0.18)
                m_cap = MathTex(r"\text{Mantissa (Precision)}", font_size=21, color=C_BLUE).next_to(fp32.segs[2], UP, buff=0.18)

                self.play(
                    FadeIn(fp32.lbl),
                    LaggedStart(*[FadeIn(seg, shift=RIGHT * 0.08) for seg in fp32.segs], lag_ratio=0.15),
                    FadeIn(s_cap), FadeIn(e_cap), FadeIn(m_cap),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("g2_1b_range"):
                range_card = Rectangle(
                    width=4.85, height=1.22,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.14), fill_opacity=1.0,
                    stroke_color=C_GOLD, stroke_width=1.5,
                ).move_to([-2.75, -0.55, 0.0])
                range_txt = VGroup(
                    MathTex(r"8 \text{ Exponent Bits}", font_size=23, color=C_GOLD),
                    MathTex(r"\text{Dynamic Range: } \pm 3.4 \times 10^{38}", font_size=21, color=C_WHITE),
                ).arrange(DOWN, buff=0.10).move_to(range_card)

                prec_card = Rectangle(
                    width=4.85, height=1.22,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.14), fill_opacity=1.0,
                    stroke_color=C_BLUE, stroke_width=1.5,
                ).move_to([2.75, -0.55, 0.0])
                prec_txt = VGroup(
                    MathTex(r"23 \text{ Mantissa Bits}", font_size=23, color=C_BLUE),
                    MathTex(r"\sim 7 \text{ Decimal Digits}", font_size=21, color=C_WHITE),
                ).arrange(DOWN, buff=0.10).move_to(prec_card)

                self.play(
                    FadeIn(range_card, shift=UP * 0.10), Write(range_txt),
                    FadeIn(prec_card, shift=UP * 0.10), Write(prec_txt),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("g2_1c_overkill"):
                overkill_note = MathTex(
                    r"\text{Deep nets tolerate low mantissa precision } \implies \text{ 23 bits wastes Tensor Cores}",
                    font_size=23,
                    color=C_RED,
                ).move_to([0.0, -2.15, 0.0])
                hi_m = SurroundingRectangle(fp32.segs[2], color=C_RED, buff=0.06, stroke_width=1.8)

                self.play(
                    Create(hi_m),
                    Write(overkill_note),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )
                ch1_extras = VGroup(s_cap, e_cap, m_cap, range_card, range_txt, prec_card, prec_txt, overkill_note, hi_m)

        # -------------------------------------------------------------------
        # CHAPTER 2: TensorFloat-32 (TF32)
        # -------------------------------------------------------------------
        with self.chapter(
            "TensorFloat-32 (TF32)",
            "set_float32_matmul_precision('high') crops mantissa to 10 bits for 8x A100 TFLOPS.",
            slug="ch2_tf32",
        ):
            with self.microbeat("g2_2a_truncate"):
                self.play(
                    FadeOut(ch1_extras),
                    fp32.animate.move_to([0.10, 1.92, 0.0]),
                    run_time=self.cue_time(0.28, lo=0.22, hi=0.50),
                )
                hdr2 = MathTex(r"\texttt{set\_float32\_matmul\_precision('high')}", font_size=31, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.45))
                self.set_shape_badge(
                    r"\text{TF32: } 1 + 8 + 10 = 19\text{ active bits}",
                    color=C_TEAL,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.35),
                )

                tf32 = _make_bit_bar(
                    r"\text{TF32}", 1, 8, 10, trimmed_bits=13,
                    e_color=C_GOLD, m_color=C_TEAL, unit_w=0.28, bar_h=0.68,
                )
                tf32.move_to([0.10, 0.85, 0.0])
                tf32.segs.align_to(fp32.segs, LEFT)
                tf32.lbl.next_to(tf32.segs, LEFT, buff=0.28)

                self.play(
                    FadeIn(tf32.lbl),
                    LaggedStart(*[FadeIn(seg, shift=DOWN * 0.12) for seg in tf32.segs], lag_ratio=0.14),
                    run_time=self.cue_time(0.74, lo=0.40, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("g2_2b_same_range"):
                l_guide = DashedLine(
                    fp32.e_rect.get_corner(DOWN + LEFT),
                    tf32.e_rect.get_corner(UP + LEFT),
                    color=C_GOLD, stroke_width=1.6,
                )
                r_guide = DashedLine(
                    fp32.e_rect.get_corner(DOWN + RIGHT),
                    tf32.e_rect.get_corner(UP + RIGHT),
                    color=C_GOLD, stroke_width=1.6,
                )
                same_lbl = MathTex(
                    r"\text{Same 8-bit exponent } \implies \text{ exact same dynamic range}",
                    font_size=23,
                    color=C_GOLD,
                ).move_to([0.0, -0.08, 0.0])

                self.play(
                    Create(l_guide), Create(r_guide),
                    Write(same_lbl),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("g2_2c_throughput"):
                b_fp32 = _bar_row(r"\text{FP32 (highest)}", r"19.5 \text{ TFLOPS}", 0.90, C_BLUE, bar_h=0.42)
                b_tf32 = _bar_row(r"\text{TF32 (high)}", r"156 \text{ TFLOPS}", 5.40, C_TEAL, bar_h=0.42)
                tflops_bars = _stack_bar_rows([b_fp32, b_tf32], buff=0.24, center_x=-0.10, center_y=-1.35)

                x8_tag = _yellow_callout(r"8\times \text{ A100 Tensor Core}", font_size=21)
                x8_tag.move_to([3.35, -2.42, 0.0])
                mem_note = MathTex(r"\text{Tensors still 32-bit in VRAM}", font_size=21, color=C_SILVER)
                mem_note.move_to([-2.35, -2.42, 0.0])

                self.play(
                    FadeIn(b_fp32.lbl), GrowFromEdge(b_fp32.bar, LEFT), FadeIn(b_fp32.val),
                    FadeIn(b_tf32.lbl), GrowFromEdge(b_tf32.bar, LEFT), FadeIn(b_tf32.val),
                    FadeIn(x8_tag, shift=UP * 0.08),
                    FadeIn(mem_note),
                    run_time=self.cue_time(0.78, lo=0.42, hi=1.95),
                    rate_func=smooth,
                )
                ch2_extras = VGroup(tf32, l_guide, r_guide, same_lbl, tflops_bars, x8_tag, mem_note)

        # -------------------------------------------------------------------
        # CHAPTER 3: BFloat16 vs FP16
        # -------------------------------------------------------------------
        with self.chapter(
            "BFloat16 vs FP16",
            "BF16 keeps FP32's 8-bit exponent for half bandwidth without needing GradScaler.",
            slug="ch3_bf16",
        ):
            with self.microbeat("g2_3a_bf16"):
                self.play(
                    FadeOut(ch2_extras),
                    fp32.animate.set_opacity(0.45).move_to([0.10, 2.05, 0.0]),
                    run_time=self.cue_time(0.26, lo=0.20, hi=0.45),
                )
                hdr3 = MathTex(r"\text{BF16 vs FP16: } 16 \text{ Bits, Half Bandwidth}", font_size=34, color=C_GREEN)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.45))
                self.set_shape_badge(
                    r"\text{BF16: } 1 + 8 + 7 = 16\text{ bits}",
                    color=C_GREEN,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.35),
                )

                bf16 = _make_bit_bar(
                    r"\text{BF16}", 1, 8, 7,
                    e_color=C_GREEN, m_color=C_TEAL, unit_w=0.28, bar_h=0.66,
                )
                bf16.move_to([0.10, 0.90, 0.0])
                bf16.segs.align_to(fp32.segs, LEFT)
                bf16.lbl.next_to(bf16.segs, LEFT, buff=0.28)

                bf_note = MathTex(r"2\times \text{ less VRAM traffic}", font_size=22, color=C_GREEN)
                bf_note.next_to(bf16.segs, RIGHT, buff=0.35)

                self.play(
                    FadeIn(bf16.lbl),
                    LaggedStart(*[FadeIn(seg, shift=RIGHT * 0.08) for seg in bf16.segs], lag_ratio=0.14),
                    FadeIn(bf_note, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.40, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("g2_3b_fp16_danger"):
                fp16 = _make_bit_bar(
                    r"\text{FP16}", 1, 5, 10,
                    e_color=C_RED, m_color=C_PURPLE, unit_w=0.28, bar_h=0.66,
                )
                fp16.move_to([0.10, -0.35, 0.0])
                fp16.segs.align_to(fp32.segs, LEFT)
                fp16.lbl.next_to(fp16.segs, LEFT, buff=0.28)

                fp16_warn = VGroup(
                    MathTex(r"\text{Only 5 exp bits } (\max 65{,}504)", font_size=21, color=C_RED),
                    MathTex(r"\implies \text{needs } \texttt{GradScaler}", font_size=21, color=C_RED),
                ).arrange(DOWN, buff=0.06, aligned_edge=LEFT).next_to(fp16.segs, RIGHT, buff=0.35)

                hi_fp16_e = SurroundingRectangle(fp16.e_rect, color=C_RED, buff=0.05, stroke_width=1.8)

                self.play(
                    FadeIn(fp16.lbl),
                    LaggedStart(*[FadeIn(seg, shift=RIGHT * 0.08) for seg in fp16.segs], lag_ratio=0.14),
                    Create(hi_fp16_e),
                    Write(fp16_warn),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.95),
                    rate_func=smooth,
                )

            with self.microbeat("g2_3c_bf16_safe"):
                hi_bf16_e = SurroundingRectangle(bf16.e_rect, color=C_GREEN, buff=0.05, stroke_width=2.0)
                safe_callout = _yellow_callout(
                    r"\text{BF16: Same 8-bit range as FP32} \;\longrightarrow\; \text{Zero GradScaler needed!}",
                    font_size=23,
                ).move_to([0.0, -2.05, 0.0])

                self.play(
                    Create(hi_bf16_e),
                    FadeIn(safe_callout, shift=UP * 0.12),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )
                ch3_group = VGroup(fp32, bf16, bf_note, fp16, fp16_warn, hi_fp16_e, hi_bf16_e, safe_callout)

        # -------------------------------------------------------------------
        # CHAPTER 4: Mixed Precision Autocast
        # -------------------------------------------------------------------
        with self.chapter(
            "Mixed Precision Autocast",
            "torch.autocast runs matmuls in bfloat16 while keeping master weights in float32.",
            slug="ch4_autocast",
        ):
            with self.microbeat("g2_4a_autocast"):
                self.play(FadeOut(ch3_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.42))
                hdr4 = MathTex(r"\texttt{with torch.autocast(device\_type, dtype=torch.bfloat16):}", font_size=28, color=C_BLUE)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.45))
                self.set_shape_badge(
                    r"\text{weights: fp32} \;\vert\; \text{logits: bf16}",
                    color=C_TEAL,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.35),
                )

                w_box = make_gate_box(r"\text{Weights}", r"\text{FP32 master}", color=C_BLUE, width=2.25, height=1.08)
                w_box.move_to([-4.65, 0.95, 0.0])

                mm_box = make_gate_box(r"\text{Matmuls}", r"\text{BF16 Tensor Core}", color=C_GREEN, width=2.65, height=1.08)
                mm_box.move_to([-0.85, 0.95, 0.0])

                ln_box = make_gate_box(r"\text{LN / Softmax}", r"\text{FP32 stable}", color=C_GOLD, width=2.35, height=1.08)
                ln_box.move_to([2.45, 0.95, 0.0])

                out_box = make_gate_box(r"\text{logits}", r"\text{BF16}", color=C_TEAL, width=1.65, height=1.08)
                out_box.move_to([5.15, 0.95, 0.0])

                a1 = Arrow(w_box.get_right(), mm_box.get_left(), buff=0.10, color=C_SILVER, stroke_width=2.0)
                a2 = Arrow(mm_box.get_right(), ln_box.get_left(), buff=0.10, color=C_SILVER, stroke_width=2.0)
                a3 = Arrow(ln_box.get_right(), out_box.get_left(), buff=0.10, color=C_SILVER, stroke_width=2.0)

                ac_frame = DashedVMobject(
                    Rectangle(width=8.65, height=1.72, stroke_color=C_TEAL, stroke_width=1.6),
                    num_dashes=42,
                ).move_to([1.95, 0.95, 0.0])
                ac_lbl = MathTex(r"\texttt{torch.autocast}", font_size=21, color=C_TEAL).next_to(ac_frame, UP, buff=0.10)

                self.play(
                    FadeIn(w_box, shift=RIGHT * 0.10),
                    Create(ac_frame), FadeIn(ac_lbl),
                    GrowArrow(a1), FadeIn(mm_box, shift=RIGHT * 0.10),
                    GrowArrow(a2), FadeIn(ln_box, shift=RIGHT * 0.10),
                    GrowArrow(a3), FadeIn(out_box, shift=RIGHT * 0.10),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.95),
                    rate_func=smooth,
                )

            with self.microbeat("g2_4b_master"):
                hi_w = SurroundingRectangle(w_box, color=C_YELLOW, buff=0.08, stroke_width=1.8)
                master_note = MathTex(
                    r"\texttt{lm\_head.weight.dtype == float32} \quad\text{so small AdamW steps never round to zero}",
                    font_size=22,
                    color=C_SILVER,
                ).move_to([0.0, -0.58, 0.0])

                self.play(
                    Create(hi_w),
                    Write(master_note),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("g2_4c_hardware"):
                cuda_box = Rectangle(
                    width=5.45, height=1.18,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.16), fill_opacity=1.0,
                    stroke_color=C_GREEN, stroke_width=1.6,
                ).move_to([-2.95, -2.02, 0.0])
                cuda_txt = VGroup(
                    MathTex(r"\text{NVIDIA Ampere+ CUDA}", font_size=22, color=C_GREEN),
                    MathTex(r"\text{Real } 8\times \text{ TF32 + } 2\times \text{ BF16 win}", font_size=20, color=C_WHITE),
                ).arrange(DOWN, buff=0.08).move_to(cuda_box)

                m1_box = Rectangle(
                    width=5.45, height=1.18,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.14), fill_opacity=1.0,
                    stroke_color=C_GOLD, stroke_width=1.5,
                ).move_to([2.95, -2.02, 0.0])
                m1_txt = VGroup(
                    MathTex(r"\text{Apple M1 (CPU autocast)}", font_size=22, color=C_GOLD),
                    MathTex(r"\text{No BF16 Tensor Cores; API check only}", font_size=20, color=C_SILVER),
                ).arrange(DOWN, buff=0.08).move_to(m1_box)

                self.play(
                    FadeIn(cuda_box, shift=UP * 0.10), Write(cuda_txt),
                    FadeIn(m1_box, shift=UP * 0.10), Write(m1_txt),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.95),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 9:g3 — Tag residual c_proj layers with NANOGPT_SCALE_INIT
# ===========================================================================
class Step9G3(BeatMovingCameraScene):
    step_id = "9:g3"
    step_title = "Tag residual c_proj layers with NANOGPT_SCALE_INIT"

    NARRATION = [
        # Chapter 1: Variance Growth in the Residual Stream
        {
            "id": "g3_1a_highway",
            "narration": "In GPT two, every transformer block adds two branches directly onto the residual stream: self attention and the MLP.",
            "pause": 0.25,
        },
        {
            "id": "g3_1b_drift",
            "narration": "Without scaling, each residual addition injects extra variance, so after L blocks the stream standard deviation grows like square root of two L.",
            "pause": 0.25,
        },
        {
            "id": "g3_1c_surgical",
            "narration": "To keep variance stable, we must shrink only the layers that write directly into the residual highway, not every linear layer.",
            "pause": 0.35,
        },
        # Chapter 2: Tagging c_proj in Attention & MLP
        {
            "id": "g3_2a_attn_tag",
            "narration": "Inside CausalSelfAttention, we leave c_attn untagged and attach NANOGPT_SCALE_INIT equals one directly onto self dot c_proj.",
            "pause": 0.25,
        },
        {
            "id": "g3_2b_mlp_tag",
            "narration": "Inside MLP, we leave c_fc untagged and attach the exact same NANOGPT_SCALE_INIT equals one flag onto its output projection c_proj.",
            "pause": 0.25,
        },
        {
            "id": "g3_2c_tree",
            "narration": "Across our two layer tiny model, exactly four modules carry the flag: attention c_proj and MLP c_proj in blocks zero and one.",
            "pause": 0.35,
        },
        # Chapter 3: _init_weights Inspection Pass
        {
            "id": "g3_3a_apply",
            "narration": "When GPT initializes, self dot apply walks every module in the network and invokes underscore init weights.",
            "pause": 0.25,
        },
        {
            "id": "g3_3b_untagged",
            "narration": "For untagged linear layers like c_attn and c_fc, and for embeddings like wte, standard deviation stays at the base value zero point zero two.",
            "pause": 0.25,
        },
        {
            "id": "g3_3c_tagged",
            "narration": "Whenever hasattr finds NANOGPT_SCALE_INIT, it multiplies std by two times n_layer to the minus zero point five.",
            "pause": 0.35,
        },
        # Chapter 4: Exact Numbers & Clean Decoupling
        {
            "id": "g3_4a_tiny",
            "narration": "With two layers, two times n_layer is four, so the factor is one half, shrinking c_proj std from zero point zero two down to zero point zero one.",
            "pause": 0.25,
        },
        {
            "id": "g3_4b_gpt2",
            "narration": "At full GPT two depth of twelve layers, twenty four residual exits scale by one over square root of twenty four, keeping total stream variance near one.",
            "pause": 0.30,
        },
        {
            "id": "g3_4c_clean",
            "narration": "Tagging modules with a plain Python attribute scales residual exits surgically without ever shrinking c_attn, c_fc, or wte.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Variance Growth in the Residual Stream
        # -------------------------------------------------------------------
        with self.chapter(
            "Variance Growth in the Residual Stream",
            "Each block adds two branches (attn + MLP) onto the residual highway.",
            slug="ch1_stream",
        ):
            with self.microbeat("g3_1a_highway"):
                hdr1 = MathTex(r"\text{Residual Stream: } 2 n_{\text{layer}} \text{ Additions}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.28, lo=0.25, hi=0.55))
                self.set_shape_badge(
                    r"x = x + \text{attn}(\text{ln}_1(x)),\;\; x = x + \text{mlp}(\text{ln}_2(x))",
                    color=C_GREY,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.35),
                )

                # Horizontal residual highway across top-middle
                y_hw = 1.45
                highway = Arrow([-5.75, y_hw, 0.0], [5.75, y_hw, 0.0], buff=0.0, color=C_BLUE, stroke_width=3.2)
                x0_lbl = MathTex(r"x_0", font_size=26, color=C_WHITE).next_to(highway.get_start(), LEFT, buff=0.14)
                xL_lbl = MathTex(r"x_L", font_size=26, color=C_WHITE).next_to(highway.get_end(), RIGHT, buff=0.14)

                plus_xs = [-3.35, -0.95, 1.45, 3.85]
                branch_names = [
                    (r"\text{B0 Attn}", r"\text{c\_proj}", C_TEAL),
                    (r"\text{B0 MLP}", r"\text{c\_proj}", C_GOLD),
                    (r"\text{B1 Attn}", r"\text{c\_proj}", C_TEAL),
                    (r"\text{B1 MLP}", r"\text{c\_proj}", C_GOLD),
                ]
                plus_nodes = VGroup()
                branch_boxes = VGroup()
                branch_arrows = VGroup()
                for px, (bname, sub, col) in zip(plus_xs, branch_names):
                    pbox = Rectangle(
                        width=0.46, height=0.46,
                        fill_color="#000000", fill_opacity=1.0,
                        stroke_color=C_WHITE, stroke_width=1.6,
                    ).move_to([px, y_hw, 0.0])
                    ptxt = MathTex(r"+", font_size=26, color=C_WHITE).move_to(pbox)
                    plus_nodes.add(VGroup(pbox, ptxt))

                    bbox = make_gate_box(bname, sub, color=col, width=1.88, height=0.88)
                    bbox.move_to([px, -0.10, 0.0])
                    branch_boxes.add(bbox)

                    barr = Arrow(bbox.get_top(), pbox.get_bottom(), buff=0.06, color=col, stroke_width=2.0)
                    branch_arrows.add(barr)

                self.play(
                    GrowArrow(highway), FadeIn(x0_lbl), FadeIn(xL_lbl),
                    LaggedStart(*[FadeIn(p) for p in plus_nodes], lag_ratio=0.12),
                    LaggedStart(*[FadeIn(b, shift=UP * 0.12) for b in branch_boxes], lag_ratio=0.12),
                    LaggedStart(*[GrowArrow(a) for a in branch_arrows], lag_ratio=0.12),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.95),
                    rate_func=smooth,
                )

            with self.microbeat("g3_1b_drift"):
                # Variance bars growing at each stage
                var_xs = [-4.65, -2.15, 0.25, 2.65, 5.05]
                var_hs = [0.30, 0.56, 0.82, 1.08, 1.34]
                var_bars = VGroup()
                base_y = -2.55
                for i, (vx, vh) in enumerate(zip(var_xs, var_hs)):
                    col = lerp_hex(C_BLUE, C_RED, i / 4.0)
                    bar = Rectangle(
                        width=0.56, height=vh,
                        fill_color=lerp_hex("#000000", col, 0.65), fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.5,
                    )
                    bar.move_to([vx, base_y + vh / 2.0, 0.0])
                    vlbl = MathTex(rf"\text{{Var}}={i+1}", font_size=19, color=col).next_to(bar, DOWN, buff=0.08)
                    var_bars.add(VGroup(bar, vlbl))

                drift_eq = MathTex(r"\text{Unscaled: } \sigma(x_L) \propto \sqrt{1 + 2L}", font_size=24, color=C_RED)
                drift_eq.move_to([0.0, 2.38, 0.0])

                self.play(
                    Write(drift_eq),
                    LaggedStart(*[FadeIn(vb, shift=UP * 0.10) for vb in var_bars], lag_ratio=0.12),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.95),
                    rate_func=smooth,
                )

            with self.microbeat("g3_1c_surgical"):
                hi_exits = VGroup(*[
                    SurroundingRectangle(b, color=C_YELLOW, buff=0.07, stroke_width=1.8)
                    for b in branch_boxes
                ])
                exit_tag = _yellow_callout(r"\text{Scale ONLY the } 2L \text{ exit projections (c\_proj)}", font_size=22)
                exit_tag.move_to([0.0, -1.10, 0.0])

                self.play(
                    FadeOut(var_bars),
                    LaggedStart(*[Create(h) for h in hi_exits], lag_ratio=0.10),
                    FadeIn(exit_tag, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )
                ch1_group = VGroup(
                    highway, x0_lbl, xL_lbl, plus_nodes, branch_boxes, branch_arrows,
                    drift_eq, hi_exits, exit_tag,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Tagging c_proj in Attention & MLP
        # -------------------------------------------------------------------
        with self.chapter(
            "Tagging c_proj in Attention & MLP",
            "Attach NANOGPT_SCALE_INIT = 1 directly on CausalSelfAttention.c_proj and MLP.c_proj.",
            slug="ch2_tag",
        ):
            with self.microbeat("g3_2a_attn_tag"):
                self.play(FadeOut(ch1_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.42))
                hdr2 = MathTex(r"\texttt{self.c\_proj.NANOGPT\_SCALE\_INIT = 1}", font_size=32, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.45))
                self.set_shape_badge(
                    r"\text{2 tags per Block} \implies 4\text{ tags for } n_{\text{layer}}=2",
                    color=C_TEAL,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.35),
                )

                # Left card: CausalSelfAttention
                attn_frame = Rectangle(
                    width=5.45, height=3.15,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.08), fill_opacity=1.0,
                    stroke_color=C_BLUE, stroke_width=1.5,
                ).move_to([-3.10, 0.72, 0.0])
                attn_title = MathTex(r"\texttt{CausalSelfAttention}", font_size=24, color=C_BLUE)
                attn_title.move_to([-3.10, 1.98, 0.0])

                c_attn_b = make_gate_box(r"\texttt{c\_attn}", r"C \to 3C", color=C_BLUE, width=1.62, height=0.82)
                c_attn_b.move_to([-4.78, 0.72, 0.0])
                sdpa_b = make_gate_box(r"\text{SDPA}", r"\text{causal}", color=C_SILVER, width=1.32, height=0.82)
                sdpa_b.move_to([-3.10, 0.72, 0.0])
                acproj_b = make_gate_box(r"\texttt{c\_proj}", r"C \to C", color=C_GOLD, width=1.62, height=0.82)
                acproj_b.move_to([-1.42, 0.72, 0.0])

                aa1 = Arrow(c_attn_b.get_right(), sdpa_b.get_left(), buff=0.05, color=C_SILVER, stroke_width=1.8)
                aa2 = Arrow(sdpa_b.get_right(), acproj_b.get_left(), buff=0.05, color=C_SILVER, stroke_width=1.8)

                attn_tag = _yellow_callout(r"\texttt{NANOGPT\_SCALE\_INIT = 1}", font_size=18, pad_x=0.20, pad_y=0.12)
                attn_tag.move_to([-2.45, -0.32, 0.0])
                attn_tag_arr = Arrow(attn_tag.get_top() + RIGHT * 0.65, acproj_b.get_bottom(), buff=0.05, color=C_YELLOW, stroke_width=2.0)

                self.play(
                    FadeIn(attn_frame), FadeIn(attn_title),
                    FadeIn(c_attn_b), GrowArrow(aa1), FadeIn(sdpa_b), GrowArrow(aa2), FadeIn(acproj_b),
                    FadeIn(attn_tag, shift=UP * 0.10), GrowArrow(attn_tag_arr),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.95),
                    rate_func=smooth,
                )

            with self.microbeat("g3_2b_mlp_tag"):
                # Right card: MLP
                mlp_frame = Rectangle(
                    width=5.45, height=3.15,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.08), fill_opacity=1.0,
                    stroke_color=C_TEAL, stroke_width=1.5,
                ).move_to([3.10, 0.72, 0.0])
                mlp_title = MathTex(r"\texttt{MLP}", font_size=24, color=C_TEAL)
                mlp_title.move_to([3.10, 1.98, 0.0])

                cfc_b = make_gate_box(r"\texttt{c\_fc}", r"C \to 4C", color=C_BLUE, width=1.62, height=0.82)
                cfc_b.move_to([1.42, 0.72, 0.0])
                gelu_b = make_gate_box(r"\text{GELU}", r"\text{tanh}", color=C_SILVER, width=1.32, height=0.82)
                gelu_b.move_to([3.10, 0.72, 0.0])
                mcproj_b = make_gate_box(r"\texttt{c\_proj}", r"4C \to C", color=C_GOLD, width=1.62, height=0.82)
                mcproj_b.move_to([4.78, 0.72, 0.0])

                ma1 = Arrow(cfc_b.get_right(), gelu_b.get_left(), buff=0.05, color=C_SILVER, stroke_width=1.8)
                ma2 = Arrow(gelu_b.get_right(), mcproj_b.get_left(), buff=0.05, color=C_SILVER, stroke_width=1.8)

                mlp_tag = _yellow_callout(r"\texttt{NANOGPT\_SCALE\_INIT = 1}", font_size=18, pad_x=0.20, pad_y=0.12)
                mlp_tag.move_to([3.75, -0.32, 0.0])
                mlp_tag_arr = Arrow(mlp_tag.get_top() + RIGHT * 0.65, mcproj_b.get_bottom(), buff=0.05, color=C_YELLOW, stroke_width=2.0)

                self.play(
                    FadeIn(mlp_frame), FadeIn(mlp_title),
                    FadeIn(cfc_b), GrowArrow(ma1), FadeIn(gelu_b), GrowArrow(ma2), FadeIn(mcproj_b),
                    FadeIn(mlp_tag, shift=UP * 0.10), GrowArrow(mlp_tag_arr),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.95),
                    rate_func=smooth,
                )

            with self.microbeat("g3_2c_tree"):
                paths = [
                    r"\texttt{h.0.attn.c\_proj}",
                    r"\texttt{h.0.mlp.c\_proj}",
                    r"\texttt{h.1.attn.c\_proj}",
                    r"\texttt{h.1.mlp.c\_proj}",
                ]
                path_boxes = VGroup()
                for p in paths:
                    pb = Rectangle(
                        width=2.82, height=0.56,
                        fill_color=lerp_hex("#000000", C_GOLD, 0.22), fill_opacity=1.0,
                        stroke_color=C_GOLD, stroke_width=1.4,
                    )
                    pt = MathTex(p, font_size=19, color=C_YELLOW).move_to(pb)
                    path_boxes.add(VGroup(pb, pt))
                path_boxes.arrange(RIGHT, buff=0.18).move_to([0.0, -2.02, 0.0])

                tree_lbl = MathTex(r"\text{Tagged modules in } n_{\text{layer}}=2 \text{ model (exactly 4):}", font_size=21, color=C_SILVER)
                tree_lbl.next_to(path_boxes, UP, buff=0.18)

                self.play(
                    FadeIn(tree_lbl),
                    LaggedStart(*[FadeIn(pb, shift=UP * 0.10) for pb in path_boxes], lag_ratio=0.12),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )
                ch2_group = VGroup(
                    attn_frame, attn_title, c_attn_b, sdpa_b, acproj_b, aa1, aa2, attn_tag, attn_tag_arr,
                    mlp_frame, mlp_title, cfc_b, gelu_b, mcproj_b, ma1, ma2, mlp_tag, mlp_tag_arr,
                    tree_lbl, path_boxes,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: _init_weights Inspection Pass
        # -------------------------------------------------------------------
        with self.chapter(
            "_init_weights Inspection Pass",
            "self.apply(_init_weights) checks hasattr(module, 'NANOGPT_SCALE_INIT') on each layer.",
            slug="ch3_init",
        ):
            with self.microbeat("g3_3a_apply"):
                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.42))
                hdr3 = MathTex(r"\texttt{self.apply(self.\_init\_weights)}", font_size=34, color=C_BLUE)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.45))
                self.set_shape_badge(
                    r"\text{base } \sigma = 0.02",
                    color=C_GREY,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.35),
                )

                mods_spec = [
                    (r"\texttt{wte}", False),
                    (r"\texttt{c\_attn}", False),
                    (r"\texttt{attn.c\_proj}", True),
                    (r"\texttt{c\_fc}", False),
                    (r"\texttt{mlp.c\_proj}", True),
                    (r"\texttt{lm\_head}", False),
                ]
                mod_cards = VGroup()
                for mtex, is_tagged in mods_spec:
                    col = C_GOLD if is_tagged else C_BLUE
                    box = Rectangle(
                        width=1.82, height=1.08,
                        fill_color=lerp_hex("#000000", col, 0.22 if is_tagged else 0.14),
                        fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.8 if is_tagged else 1.4,
                    )
                    lbl = MathTex(mtex, font_size=20, color=C_WHITE)
                    tag = MathTex(r"\text{[TAG]}", font_size=18, color=C_YELLOW) if is_tagged else MathTex(r"\text{untagged}", font_size=17, color=C_GREY)
                    VGroup(lbl, tag).arrange(DOWN, buff=0.08).move_to(box)
                    mod_cards.add(VGroup(box, lbl, tag))
                mod_cards.arrange(RIGHT, buff=0.20).move_to([0.0, 1.32, 0.0])

                inspect_eq = MathTex(
                    r"\texttt{if hasattr(module, 'NANOGPT\_SCALE\_INIT'):}\quad \sigma \leftarrow \sigma \cdot (2 n_{\text{layer}})^{-0.5}",
                    font_size=24,
                    color=C_SILVER,
                ).move_to([0.0, -0.05, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.10) for c in mod_cards], lag_ratio=0.09),
                    Write(inspect_eq),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("g3_3b_untagged"):
                untagged_indices = [0, 1, 3, 5]
                untagged_bars = VGroup()
                for idx in untagged_indices:
                    cx = mod_cards[idx].get_center()[0]
                    bar = Rectangle(
                        width=1.35, height=1.10,
                        fill_color=lerp_hex("#000000", C_BLUE, 0.44), fill_opacity=1.0,
                        stroke_color=C_BLUE, stroke_width=1.5,
                    )
                    bar.move_to([cx, -2.25 + 0.55, 0.0])
                    blbl = MathTex(r"0.02", font_size=20, color=C_BLUE).next_to(bar, UP, buff=0.08)
                    untagged_bars.add(VGroup(bar, blbl))

                self.play(
                    LaggedStart(*[GrowFromEdge(u[0], DOWN) for u in untagged_bars], lag_ratio=0.12),
                    LaggedStart(*[FadeIn(u[1]) for u in untagged_bars], lag_ratio=0.12),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("g3_3c_tagged"):
                tagged_indices = [2, 4]
                tagged_bars = VGroup()
                tagged_rings = VGroup()
                for idx in tagged_indices:
                    cx = mod_cards[idx].get_center()[0]
                    ring = SurroundingRectangle(mod_cards[idx], color=C_YELLOW, buff=0.07, stroke_width=2.0)
                    tagged_rings.add(ring)
                    bar = Rectangle(
                        width=1.35, height=0.55,
                        fill_color=lerp_hex("#000000", C_GREEN, 0.56), fill_opacity=1.0,
                        stroke_color=C_GREEN, stroke_width=1.8,
                    )
                    bar.move_to([cx, -2.25 + 0.275, 0.0])
                    blbl = MathTex(r"0.01", font_size=21, color=C_GREEN).next_to(bar, UP, buff=0.08)
                    tagged_bars.add(VGroup(bar, blbl))

                scale_lbl = MathTex(r"\times (2 \cdot 2)^{-0.5} = \times 0.5", font_size=22, color=C_GREEN)
                scale_lbl.move_to([0.0, -2.72, 0.0])

                self.play(
                    LaggedStart(*[Create(r) for r in tagged_rings], lag_ratio=0.15),
                    LaggedStart(*[GrowFromEdge(t[0], DOWN) for t in tagged_bars], lag_ratio=0.15),
                    LaggedStart(*[FadeIn(t[1]) for t in tagged_bars], lag_ratio=0.15),
                    Write(scale_lbl),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.95),
                    rate_func=smooth,
                )
                ch3_group = VGroup(mod_cards, inspect_eq, untagged_bars, tagged_bars, tagged_rings, scale_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 4: Exact Numbers & Clean Decoupling
        # -------------------------------------------------------------------
        with self.chapter(
            "Exact Numbers & Clean Decoupling",
            "Tiny L=2 scales c_proj to 0.01; full GPT-2 L=12 scales to 0.0041.",
            slug="ch4_numbers",
        ):
            with self.microbeat("g3_4a_tiny"):
                self.play(FadeOut(ch3_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.42))
                hdr4 = MathTex(r"\sigma_{\text{proj}} = 0.02 \cdot (2 n_{\text{layer}})^{-1/2}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.45))
                self.set_shape_badge(
                    r"L=2 \to 0.01 \;\vert\; L=12 \to 0.0041",
                    color=C_GREEN,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.35),
                )

                r1 = _bar_row(r"\text{Untagged } (\texttt{c\_attn, c\_fc, wte})", r"0.0200", 5.00, C_BLUE, bar_h=0.46)
                r2 = _bar_row(r"\text{Tagged } \texttt{c\_proj} \; (L=2)", r"0.0100 \;\;(\div \sqrt{4})", 2.50, C_TEAL, bar_h=0.46)
                r3 = _bar_row(r"\text{Tagged } \texttt{c\_proj} \; (L=12\text{ GPT-2})", r"0.0041 \;\;(\div \sqrt{24})", 1.02, C_GREEN, bar_h=0.46)
                _stack_bar_rows([r1, r2, r3], buff=0.34, center_x=0.10, center_y=0.98)

                self.play(
                    FadeIn(r1.lbl), GrowFromEdge(r1.bar, LEFT), FadeIn(r1.val),
                    FadeIn(r2.lbl), GrowFromEdge(r2.bar, LEFT), FadeIn(r2.val),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("g3_4b_gpt2"):
                var_cancel = MathTex(
                    r"24 \text{ residual exits} \times \left(\frac{1}{\sqrt{24}}\right)^2 = 1.0 \quad \text{(variance stays bounded!)}",
                    font_size=24,
                    color=C_TEAL,
                ).move_to([0.0, -0.78, 0.0])

                self.play(
                    FadeIn(r3.lbl), GrowFromEdge(r3.bar, LEFT), FadeIn(r3.val),
                    Write(var_cancel),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.95),
                    rate_func=smooth,
                )

            with self.microbeat("g3_4c_clean"):
                summary = _yellow_callout(
                    r"\text{Surgical scaling: } \texttt{c\_proj} \text{ shrinks, while } \texttt{c\_attn, c\_fc, wte} \text{ stay at } 0.02",
                    font_size=22,
                ).move_to([0.0, -2.08, 0.0])

                self.play(
                    FadeIn(summary, shift=UP * 0.12),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.85),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 9:g4 — DDP: sync only on the last micro-step and all_reduce loss
# ===========================================================================
class Step9G4(BeatMovingCameraScene):
    step_id = "9:g4"
    step_title = "DDP: sync only on the last micro-step and all_reduce loss"

    NARRATION = [
        # Chapter 1: 8-GPU DDP + Gradient Accumulation
        {
            "id": "g4_1a_ranks",
            "narration": "With DistributedDataParallel across eight GPUs, every rank holds a full model replica and processes its own data shard.",
            "pause": 0.25,
        },
        {
            "id": "g4_1b_naive",
            "narration": "By default, DDP fires a full AllReduce gradient synchronization across NVLink and PCIe at the end of every backward call.",
            "pause": 0.25,
        },
        {
            "id": "g4_1c_waste",
            "narration": "When accumulating K micro batches before one optimizer step, syncing on the first K minus one micro steps wastes massive interconnect bandwidth.",
            "pause": 0.35,
        },
        # Chapter 2: Deferring Sync Until the Final Micro-Step
        {
            "id": "g4_2a_flag",
            "narration": "PyTorch exposes model dot require_backward_grad_sync, which we set to true only when micro step equals grad accum steps minus one.",
            "pause": 0.25,
        },
        {
            "id": "g4_2b_local",
            "narration": "For micro steps zero through K minus two, every GPU accumulates gradients locally in VRAM with zero network chatter.",
            "pause": 0.25,
        },
        {
            "id": "g4_2c_final",
            "narration": "Only on the final micro step does backward flip the flag to true and trigger one single AllReduce average across all eight ranks.",
            "pause": 0.35,
        },
        # Chapter 3: Exact Mathematical Equivalence
        {
            "id": "g4_3a_linearity",
            "narration": "Because averaging across ranks and summing across micro batches are both linear, deferring sync produces the exact same gradient.",
            "pause": 0.25,
        },
        {
            "id": "g4_3b_savings",
            "narration": "Instead of K AllReduce rounds per optimizer step, we pay for exactly one, cutting communication traffic by a factor of K.",
            "pause": 0.25,
        },
        {
            "id": "g4_3c_verify",
            "narration": "In our four micro step check, the backward hook records false, false, false, true, proving only the final backward communicates.",
            "pause": 0.35,
        },
        # Chapter 4: all_reduce on loss_accum for True Logging
        {
            "id": "g4_4a_local_loss",
            "narration": "One subtle detail remains: each rank's loss_accum only reflects the loss on its own local shard of the batch.",
            "pause": 0.25,
        },
        {
            "id": "g4_4b_allreduce",
            "narration": "After the micro step loop ends, calling dist dot all_reduce with ReduceOp dot AVG averages loss_accum in place across all ranks.",
            "pause": 0.30,
        },
        {
            "id": "g4_4c_rank0",
            "narration": "Now Rank zero logs the true cluster wide loss while staying detached from autograd, completing our distributed speedrun loop.",
            "pause": 0.45,
        },
    ]

    def _make_gpu_row(self, y: float = 1.65, color: str = C_BLUE) -> VGroup:
        gpus = VGroup()
        for r in range(8):
            box = Rectangle(
                width=1.24, height=0.76,
                fill_color=lerp_hex("#000000", color, 0.20), fill_opacity=1.0,
                stroke_color=color, stroke_width=1.5,
            )
            lbl = MathTex(rf"\text{{GPU}}_{{{r}}}", font_size=20, color=C_WHITE).move_to(box)
            gpus.add(VGroup(box, lbl))
        gpus.arrange(RIGHT, buff=0.20).move_to([0.0, y, 0.0])
        return gpus

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: 8-GPU DDP + Gradient Accumulation
        # -------------------------------------------------------------------
        with self.chapter(
            "8-GPU DDP + Gradient Accumulation",
            "Naive DDP triggers a costly AllReduce on every micro-step backward call.",
            slug="ch1_ddp",
        ):
            with self.microbeat("g4_1a_ranks"):
                hdr1 = MathTex(r"\text{DDP: } 8 \text{ Parallel GPU Ranks}", font_size=34, color=C_BLUE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.28, lo=0.25, hi=0.55))
                self.set_shape_badge(
                    r"\text{world\_size} = 8,\;\; K = 4\text{ micro-steps}",
                    color=C_GREY,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.35),
                )

                gpus = self._make_gpu_row(y=1.95, color=C_BLUE)
                shard_lbls = VGroup(*[
                    MathTex(rf"\text{{shard}}_{{{r}}}", font_size=16, color=C_SILVER).next_to(gpus[r], UP, buff=0.08)
                    for r in range(8)
                ])

                self.play(
                    LaggedStart(*[FadeIn(g, shift=DOWN * 0.12) for g in gpus], lag_ratio=0.07),
                    LaggedStart(*[FadeIn(s) for s in shard_lbls], lag_ratio=0.07),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("g4_1b_naive"):
                # 4 micro-step rows showing naive AllReduce on EVERY step
                naive_rows = VGroup()
                for m in range(4):
                    y_m = 0.72 - m * 0.78
                    m_lbl = MathTex(rf"m={m}", font_size=21, color=C_SILVER).move_to([-5.65, y_m, 0.0])
                    bus = DoubleArrow([-4.95, y_m, 0.0], [4.95, y_m, 0.0], buff=0.0, color=C_RED, stroke_width=2.4)
                    tag = MathTex(r"\text{AllReduce (NVLink/PCIe)}", font_size=19, color=C_RED)
                    tag_bg = Rectangle(width=tag.width + 0.24, height=0.34, fill_color="#000000", fill_opacity=0.92, stroke_color=C_RED, stroke_width=1.0)
                    tag_bg.move_to([0.0, y_m, 0.0])
                    tag.move_to(tag_bg)
                    naive_rows.add(VGroup(m_lbl, bus, tag_bg, tag))

                self.play(
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.10) for r in naive_rows], lag_ratio=0.18),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.95),
                    rate_func=smooth,
                )

            with self.microbeat("g4_1c_waste"):
                waste_ring = SurroundingRectangle(VGroup(naive_rows[0], naive_rows[1], naive_rows[2]), color=C_RED, buff=0.10, stroke_width=1.8)
                waste_lbl = MathTex(
                    r"K - 1 = 3 \text{ wasted AllReduces before } \texttt{optimizer.step()}",
                    font_size=23,
                    color=C_RED,
                ).move_to([0.0, -2.52, 0.0])

                self.play(
                    Create(waste_ring),
                    Write(waste_lbl),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )
                ch1_extras = VGroup(shard_lbls, naive_rows, waste_ring, waste_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: Deferring Sync Until the Final Micro-Step
        # -------------------------------------------------------------------
        with self.chapter(
            "Deferring Sync Until the Final Micro-Step",
            "Set require_backward_grad_sync = (micro_step == K - 1) for zero chatter until the end.",
            slug="ch2_defer",
        ):
            with self.microbeat("g4_2a_flag"):
                self.play(FadeOut(ch1_extras), run_time=self.cue_time(0.22, lo=0.18, hi=0.42))
                hdr2 = MathTex(
                    r"\texttt{require\_backward\_grad\_sync = (micro\_step == K - 1)}",
                    font_size=28,
                    color=C_TEAL,
                )
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.45))

                flag_rows = VGroup()
                for m in range(4):
                    y_m = 0.80 - m * 0.80
                    is_last = m == 3
                    m_lbl = MathTex(rf"m={m}", font_size=21, color=C_WHITE if is_last else C_SILVER).move_to([-5.65, y_m, 0.0])
                    if is_last:
                        f_chip = _yellow_callout(r"\texttt{True}", font_size=19, pad_x=0.24, pad_y=0.10)
                    else:
                        ftxt = MathTex(r"\texttt{False}", font_size=19, color=C_GREY)
                        fbg = Rectangle(width=1.08, height=0.38, fill_color=C_CELL_BG, fill_opacity=1.0, stroke_color=C_DIM, stroke_width=1.2)
                        ftxt.move_to(fbg)
                        f_chip = VGroup(fbg, ftxt)
                    f_chip.move_to([-4.35, y_m, 0.0])
                    flag_rows.add(VGroup(m_lbl, f_chip))

                self.play(
                    LaggedStart(*[FadeIn(fr, shift=RIGHT * 0.10) for fr in flag_rows], lag_ratio=0.14),
                    run_time=self.cue_time(0.74, lo=0.40, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("g4_2b_local"):
                # Local VRAM accumulation blocks on m=0,1,2 with ZERO interconnect traffic
                local_rows = VGroup()
                for m in range(3):
                    y_m = 0.80 - m * 0.80
                    quiet_line = DashedLine([-3.55, y_m, 0.0], [5.45, y_m, 0.0], color=C_DIM, stroke_width=1.4)
                    q_lbl = MathTex(r"\text{Local VRAM } g \mathrel{+}= \nabla \mathcal{L}_m \;\;(\text{0 sync})", font_size=20, color=C_TEAL)
                    q_bg = Rectangle(
                        width=q_lbl.width + 0.34, height=0.40,
                        fill_color=lerp_hex("#000000", C_TEAL, 0.14), fill_opacity=1.0,
                        stroke_color=C_TEAL, stroke_width=1.3,
                    )
                    q_bg.move_to([0.95, y_m, 0.0])
                    q_lbl.move_to(q_bg)
                    local_rows.add(VGroup(quiet_line, q_bg, q_lbl))

                self.play(
                    LaggedStart(*[FadeIn(lr, shift=DOWN * 0.08) for lr in local_rows], lag_ratio=0.18),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.95),
                    rate_func=smooth,
                )

            with self.microbeat("g4_2c_final"):
                y_last = 0.80 - 3 * 0.80
                sync_bus = DoubleArrow([-3.55, y_last, 0.0], [5.45, y_last, 0.0], buff=0.0, color=C_GREEN, stroke_width=3.2)
                sync_tag = _yellow_callout(r"\text{ONE AllReduce (AVG) across all 8 GPUs!}", font_size=20, pad_x=0.26, pad_y=0.12)
                sync_tag.move_to([1.15, y_last, 0.0])

                flash_bus = sync_bus.copy().set_color(C_YELLOW).set_stroke(width=5.0)
                self.play(
                    GrowArrow(sync_bus),
                    FadeIn(sync_tag, shift=UP * 0.08),
                    ShowPassingFlash(flash_bus, time_width=0.5),
                    run_time=self.cue_time(0.78, lo=0.42, hi=1.95),
                    rate_func=smooth,
                )
                ch2_group = VGroup(gpus, flag_rows, local_rows, sync_bus, sync_tag)

        # -------------------------------------------------------------------
        # CHAPTER 3: Exact Mathematical Equivalence
        # -------------------------------------------------------------------
        with self.chapter(
            "Exact Mathematical Equivalence",
            "Linearity makes 1 deferred AllReduce mathematically identical to K syncs.",
            slug="ch3_equiv",
        ):
            with self.microbeat("g4_3a_linearity"):
                self.play(FadeOut(ch2_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.42))
                hdr3 = MathTex(r"\text{Linearity of Sum and Average}", font_size=34, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.45))
                self.set_shape_badge(
                    r"W = 8\text{ ranks},\;\; K = 4\text{ micro-steps}",
                    color=C_GOLD,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.35),
                )

                lin_eq = MathTex(
                    r"\frac{1}{W} \sum_{r=0}^{W-1} \left( \sum_{k=0}^{K-1} \frac{g_{r,k}}{K} \right)",
                    r"\;=\;",
                    r"\sum_{k=0}^{K-1} \left( \frac{1}{W} \sum_{r=0}^{W-1} \frac{g_{r,k}}{K} \right)",
                    font_size=32,
                    color=C_WHITE,
                ).move_to([0.0, 1.75, 0.0])
                lin_eq[0].set_color(C_GREEN)
                lin_eq[2].set_color(C_RED)

                lbl_l = MathTex(r"\text{1 AllReduce at end}", font_size=21, color=C_GREEN).next_to(lin_eq[0], DOWN, buff=0.16)
                lbl_r = MathTex(r"K \text{ AllReduces (naive)}", font_size=21, color=C_RED).next_to(lin_eq[2], DOWN, buff=0.16)

                self.play(
                    Write(lin_eq),
                    FadeIn(lbl_l, shift=UP * 0.08),
                    FadeIn(lbl_r, shift=UP * 0.08),
                    run_time=self.cue_time(0.78, lo=0.42, hi=1.95),
                    rate_func=smooth,
                )

            with self.microbeat("g4_3b_savings"):
                s_naive = _bar_row(r"\text{Naive DDP}", r"K \text{ AllReduces}", 5.20, C_RED, bar_h=0.42)
                s_defer = _bar_row(r"\text{Deferred sync}", r"1 \text{ AllReduce } (K\times \text{ less})", 1.30, C_GREEN, bar_h=0.42)
                sav_bars = _stack_bar_rows([s_naive, s_defer], buff=0.26, center_x=-0.10, center_y=-0.35)

                self.play(
                    FadeIn(s_naive.lbl), GrowFromEdge(s_naive.bar, LEFT), FadeIn(s_naive.val),
                    FadeIn(s_defer.lbl), GrowFromEdge(s_defer.bar, LEFT), FadeIn(s_defer.val),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("g4_3c_verify"):
                hook_lbl = MathTex(r"\texttt{sync\_log} =", font_size=24, color=C_SILVER)
                log_vals = [("False", C_DIM, C_GREY), ("False", C_DIM, C_GREY), ("False", C_DIM, C_GREY), ("True", C_GREEN, C_WHITE)]
                log_cells = VGroup()
                for txt, sc, tc in log_vals:
                    b = Rectangle(
                        width=1.42, height=0.56,
                        fill_color=lerp_hex("#000000", sc, 0.45 if txt == "True" else 0.16),
                        fill_opacity=1.0,
                        stroke_color=sc, stroke_width=1.8 if txt == "True" else 1.2,
                    )
                    t = MathTex(rf"\texttt{{{txt}}}", font_size=21, color=tc).move_to(b)
                    log_cells.add(VGroup(b, t))
                log_cells.arrange(RIGHT, buff=0.16)
                hook_grp = VGroup(hook_lbl, log_cells).arrange(RIGHT, buff=0.22).move_to([0.0, -2.05, 0.0])

                self.play(
                    FadeIn(hook_lbl),
                    LaggedStart(*[FadeIn(c, shift=UP * 0.10) for c in log_cells], lag_ratio=0.14),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )
                ch3_group = VGroup(lin_eq, lbl_l, lbl_r, sav_bars, hook_grp)

        # -------------------------------------------------------------------
        # CHAPTER 4: all_reduce on loss_accum for True Logging
        # -------------------------------------------------------------------
        with self.chapter(
            "all_reduce on loss_accum",
            "dist.all_reduce(loss_accum, op=ReduceOp.AVG) lets Rank 0 log the true cluster loss.",
            slug="ch4_loss",
        ):
            with self.microbeat("g4_4a_local_loss"):
                self.play(FadeOut(ch3_group), run_time=self.cue_time(0.22, lo=0.18, hi=0.42))
                hdr4 = MathTex(r"\texttt{dist.all\_reduce(loss\_accum, op=dist.ReduceOp.AVG)}", font_size=27, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.45))
                self.set_shape_badge(
                    r"\text{in-place AVG, detached}",
                    color=C_GREEN,
                    run_time=self.cue_time(0.20, lo=0.18, hi=0.35),
                )

                local_losses = [3.42, 3.18, 3.31, 3.09, 3.25, 3.37, 3.14, 3.28]
                rank_cards = VGroup()
                for r, lv in enumerate(local_losses):
                    col = C_RED if r == 0 else C_BLUE
                    box = Rectangle(
                        width=1.28, height=1.08,
                        fill_color=lerp_hex("#000000", col, 0.22), fill_opacity=1.0,
                        stroke_color=col, stroke_width=1.7 if r == 0 else 1.4,
                    )
                    rl = MathTex(rf"\text{{GPU}}_{{{r}}}", font_size=18, color=C_SILVER)
                    vl = MathTex(f"{lv:.2f}", font_size=23, color=C_RED if r == 0 else C_WHITE)
                    VGroup(rl, vl).arrange(DOWN, buff=0.10).move_to(box)
                    rank_cards.add(VGroup(box, rl, vl))
                rank_cards.arrange(RIGHT, buff=0.18).move_to([0.0, 1.68, 0.0])

                r0_warn = MathTex(r"\text{Rank 0 alone sees } 3.42 \text{ (local shard only!)}", font_size=22, color=C_RED)
                r0_warn.move_to([-2.35, 0.72, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(rc, shift=DOWN * 0.12) for rc in rank_cards], lag_ratio=0.07),
                    Write(r0_warn),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("g4_4b_allreduce"):
                ar_box = make_gate_box(r"\texttt{all\_reduce}", r"\texttt{ReduceOp.AVG}", color=C_TEAL, width=3.10, height=0.96)
                ar_box.move_to([0.0, -0.42, 0.0])

                in_lines = VGroup(*[
                    Line(rc.get_bottom() + DOWN * 0.04, ar_box.get_top() + UP * 0.04, color=C_TEAL, stroke_width=1.4, stroke_opacity=0.75)
                    for rc in rank_cards
                ])

                mean_val = _yellow_callout(r"\text{Cluster Avg } \texttt{loss\_accum} = 3.255", font_size=23)
                mean_val.move_to([0.0, -1.68, 0.0])
                out_arr = Arrow(ar_box.get_bottom(), mean_val.get_top(), buff=0.08, color=C_GREEN, stroke_width=2.4)

                self.play(
                    FadeOut(r0_warn),
                    Create(in_lines),
                    FadeIn(ar_box, shift=UP * 0.08),
                    GrowArrow(out_arr),
                    FadeIn(mean_val, shift=UP * 0.10),
                    run_time=self.cue_time(0.78, lo=0.42, hi=1.95),
                    rate_func=smooth,
                )

            with self.microbeat("g4_4c_rank0"):
                final_bar = Rectangle(
                    width=10.4, height=0.72,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.18), fill_opacity=1.0,
                    stroke_color=C_GREEN, stroke_width=1.6,
                ).move_to([0.0, -2.68, 0.0])
                final_txt = MathTex(
                    r"\text{Rank 0 logs true loss } 3.255 \;\vert\; \texttt{requires\_grad=False} \;\vert\; 1\text{ sync / step}",
                    font_size=22,
                    color=C_WHITE,
                ).move_to(final_bar)

                self.play(
                    FadeIn(final_bar, shift=UP * 0.10),
                    Write(final_txt),
                    run_time=self.cue_time(0.76, lo=0.40, hi=1.90),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
