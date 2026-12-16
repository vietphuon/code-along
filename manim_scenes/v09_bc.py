"""Video 9 Parts B & C — Grant Sanderson x Karpathy 3b1b Manim CE 0.22.1 scenes.

Four scenes illustrating GPT-2 sampling, batch construction, cross-entropy loss,
and single-batch AdamW overfitting:
  - Step9B1 (9:b1): The sampling loop with top-k 50
  - Step9C1 (9:c1): Make a (B, T) batch and its targets
  - Step9C2 (9:c2): Add the loss to forward
  - Step9C3 (9:c3): Overfit one batch with AdamW
"""
from __future__ import annotations

import math
import numpy as np
from manim import (
    BLACK,
    DOWN,
    LEFT,
    RIGHT,
    UL,
    UP,
    UR,
    Arrow,
    Axes,
    Brace,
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
    ShowPassingFlash,
    SurroundingRectangle,
    VGroup,
    Write,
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
    make_brackets,
    make_gate_box,
    make_numeric_vector,
    make_vocab_spectrum,
)


def _cell(
    tex: str,
    w: float,
    h: float,
    color: str,
    fill_t: float = 0.14,
    text_color: str = C_WHITE,
    font_size: int = 20,
    stroke_width: float = 1.2,
) -> VGroup:
    """Sharp-corner 3b1b tensor cell with unified Computer Modern MathTex."""
    box = Rectangle(
        width=w,
        height=h,
        fill_color=lerp_hex("#000000", color, fill_t),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=stroke_width,
    )
    lbl = MathTex(tex, font_size=font_size, color=text_color)
    if lbl.width > w - 0.08:
        lbl.scale_to_fit_width(w - 0.08)
    lbl.move_to(box.get_center())
    g = VGroup(box, lbl)
    g.box = box
    g.lbl = lbl
    return g


# ===========================================================================
# 9:b1 — The sampling loop with top-k 50
# ===========================================================================
class Step9B1(BeatMovingCameraScene):
    step_id = "9:b1"
    step_title = "The sampling loop with top-k 50"

    NARRATION = [
        # Chapter 1: Slicing the Last-Position Logits
        {
            "id": "b1_1a_prefix",
            "narration": "To generate text, we replicate our eight token prompt into a batch x of shape five by eight.",
            "pause": 0.25,
        },
        {
            "id": "b1_1b_forward",
            "narration": "Inside torch no grad, the model scores every position and returns a three dimensional logits tensor of shape B by T by fifty thousand two hundred fifty seven.",
            "pause": 0.25,
        },
        {
            "id": "b1_1c_slice",
            "narration": "Because only the final position predicts the next token, we slice logits at index minus one to get a B by V matrix.",
            "pause": 0.35,
        },
        # Chapter 2: Softmax and the Top-50 Cutoff
        {
            "id": "b1_2a_softmax",
            "narration": "Applying softmax along the last dimension converts those raw scores into a probability distribution over all fifty thousand two hundred fifty seven tokens.",
            "pause": 0.25,
        },
        {
            "id": "b1_2b_longtail",
            "narration": "Sampling from the entire vocabulary risks picking rare nonsense from the fifty thousand two hundred seven token long tail.",
            "pause": 0.25,
        },
        {
            "id": "b1_2c_topk",
            "narration": "Calling torch topk with k equal to fifty chops off that noisy tail and returns both topk probs and their original vocabulary indices.",
            "pause": 0.35,
        },
        # Chapter 3: Multinomial Draw and Gather
        {
            "id": "b1_3a_multinomial",
            "narration": "Next, torch multinomial draws one random sample ix from the fifty surviving probabilities for each row in the batch.",
            "pause": 0.25,
        },
        {
            "id": "b1_3b_indirection",
            "narration": "Notice that ix is only a rank between zero and forty nine, not an actual GPT two vocabulary token id.",
            "pause": 0.25,
        },
        {
            "id": "b1_3c_gather",
            "narration": "So torch gather indexes into topk indices at position ix to recover the real vocabulary token column xcol.",
            "pause": 0.35,
        },
        # Chapter 4: Appending and Looping
        {
            "id": "b1_4a_cat",
            "narration": "We append xcol onto the right edge of x with torch cat along dimension one, growing the sequence length by one.",
            "pause": 0.25,
        },
        {
            "id": "b1_4b_loop",
            "narration": "The while loop feeds this longer sequence back into the model, repeating one token at a time until length reaches thirty.",
            "pause": 0.30,
        },
        {
            "id": "b1_4c_five_streams",
            "narration": "Because each row samples independently from its top fifty candidates, all five sequences diverge into distinct coherent continuations.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Slicing the Last-Position Logits
        # -------------------------------------------------------------------
        with self.chapter(
            "Slicing the Last-Position Logits",
            "Model returns (B, T, 50257); slice logits[:, -1, :] for the next-token prediction.",
            slug="ch1_slice",
        ):
            with self.microbeat("b1_1a_prefix"):
                hdr = MathTex(r"\text{Sampling Loop: } x \in \mathbb{Z}^{B \times T}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.50))
                self.set_shape_badge(
                    r"B=5,\; T=8,\; V=50257",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.18, hi=0.35),
                )

                # Prompt token chips along top-left + 5x8 batch grid
                prompt_toks = ["Hello", ",", "I", "'m", "a", "lang", "model", ","]
                x_grid = AttentionGrid(n=5, n_cols=8, cell_w=0.46, cell_h=0.38, gap=0.04, stroke_color=C_BLUE_D)
                x_grid.move_to([-3.55, -0.05, 0.0])
                x_lbl = MathTex(r"x \; (5, 8)", font_size=24, color=C_BLUE).next_to(x_grid, DOWN, buff=0.20)

                col_hdrs = VGroup()
                for c, tok in enumerate(prompt_toks):
                    t_m = MathTex(rf"\text{{{tok}}}", font_size=15, color=C_SILVER)
                    t_m.next_to(x_grid.rects[0][c], UP, buff=0.16)
                    col_hdrs.add(t_m)

                row_hdrs = VGroup()
                for r in range(5):
                    r_m = MathTex(rf"b_{r}", font_size=18, color=C_GREY)
                    r_m.next_to(x_grid.rects[r][0], LEFT, buff=0.22)
                    row_hdrs.add(r_m)
                    for c in range(8):
                        x_grid.rects[r][c].set_fill(lerp_hex("#000000", C_BLUE, 0.16 + 0.03 * c), opacity=1.0)

                self.play(
                    FadeIn(x_grid, shift=RIGHT * 0.12),
                    FadeIn(x_lbl),
                    FadeIn(col_hdrs, shift=DOWN * 0.08),
                    FadeIn(row_hdrs, shift=RIGHT * 0.08),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("b1_1b_forward"):
                model_box = make_gate_box(r"\text{model}(x)", r"\text{no\_grad}", color=C_TEAL, width=1.95, height=1.05)
                model_box.move_to([0.25, -0.05, 0.0])
                arr_xm = Arrow(x_grid.get_right(), model_box.get_left(), buff=0.14, color=C_SILVER, stroke_width=2.0)

                # 8 time-slices stacked left-to-right representing (B, T, 50257)
                logit_slices = VGroup()
                for t in range(8):
                    sl = Rectangle(
                        width=0.32,
                        height=2.20,
                        fill_color=lerp_hex("#000000", C_PURPLE, 0.18 + 0.05 * t),
                        fill_opacity=0.95,
                        stroke_color=C_PURPLE,
                        stroke_width=1.2,
                    )
                    sl.move_to([2.40 + t * 0.38, -0.05, 0.0])
                    logit_slices.add(sl)
                logits_lbl = MathTex(r"\text{logits}\; (5, 8, 50257)", font_size=23, color=C_PURPLE)
                logits_lbl.next_to(logit_slices, DOWN, buff=0.20)
                t_axis = MathTex(r"t = 0 \;\cdots\; 7", font_size=19, color=C_SILVER)
                t_axis.next_to(logit_slices, UP, buff=0.14)
                arr_ml = Arrow(model_box.get_right(), logit_slices.get_left(), buff=0.14, color=C_SILVER, stroke_width=2.0)

                self.play(
                    GrowArrow(arr_xm),
                    FadeIn(model_box, shift=RIGHT * 0.10),
                    GrowArrow(arr_ml),
                    LaggedStart(*[FadeIn(sl, shift=RIGHT * 0.08) for sl in logit_slices], lag_ratio=0.07),
                    FadeIn(logits_lbl),
                    FadeIn(t_axis),
                    run_time=self.cue_time(0.80, lo=0.40, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b1_1c_slice"):
                last_sl = logit_slices[-1]
                hi_ring = SurroundingRectangle(last_sl, color=C_YELLOW, buff=0.06, stroke_width=2.2)
                slice_tag = MathTex(r"\text{logits}[:, -1, :]", font_size=24, color=C_YELLOW)
                slice_tag.next_to(hi_ring, UP, buff=0.44).shift(LEFT * 0.55)
                tag_arr = Arrow(slice_tag.get_bottom(), hi_ring.get_top(), buff=0.06, color=C_YELLOW, stroke_width=1.8)
                shape_out = MathTex(r"(5, 50257)", font_size=22, color=C_YELLOW)
                shape_out.next_to(hi_ring, RIGHT, buff=0.14)

                self.play(
                    *[sl.animate.set_opacity(0.22) for sl in logit_slices[:-1]],
                    last_sl.animate.set_fill(lerp_hex("#000000", C_YELLOW, 0.35), opacity=1.0).set_stroke(C_YELLOW, width=2.0),
                    Create(hi_ring),
                    FadeIn(slice_tag, shift=DOWN * 0.08),
                    GrowArrow(tag_arr),
                    FadeIn(shape_out, shift=RIGHT * 0.08),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )
                ch1_grp = VGroup(
                    x_grid, x_lbl, col_hdrs, row_hdrs, model_box, arr_xm, arr_ml,
                    logit_slices, logits_lbl, t_axis, hi_ring, slice_tag, tag_arr, shape_out,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Softmax and the Top-50 Cutoff
        # -------------------------------------------------------------------
        with self.chapter(
            "Softmax and the Top-50 Cutoff",
            "torch.topk(probs, 50, dim=-1) removes the noisy 50,207-token long tail.",
            slug="ch2_topk",
        ):
            with self.microbeat("b1_2a_softmax"):
                hdr2 = MathTex(r"\text{probs} = \text{softmax}(\text{logits}[:, -1, :],\; \text{dim}=-1)", font_size=31, color=C_TEAL)
                self.play(FadeOut(ch1_grp), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                # 48 sorted bars representing the 50,257-token distribution
                n_bars = 48
                k_cut = 14  # visual boundary representing k=50
                heights = [2.45 * math.exp(-0.20 * i) + 0.07 for i in range(n_bars)]
                spec = make_vocab_spectrum(
                    heights,
                    highlight_idx=-1,
                    bar_w=0.16,
                    gap=0.055,
                    max_h=2.45,
                    base_color=C_TEAL,
                    hi_color=C_YELLOW,
                )
                spec.move_to([0.0, 0.35, 0.0])
                y_lbl = MathTex(r"p_i", font_size=24, color=C_TEAL).next_to(spec.bars[0], LEFT, buff=0.25).shift(UP * 0.9)
                x_lbl2 = MathTex(r"\text{50,257 vocabulary tokens (sorted by probability)}", font_size=22, color=C_SILVER)
                x_lbl2.next_to(spec.baseline, DOWN, buff=0.24)

                self.play(
                    Create(spec.baseline),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in spec.bars], lag_ratio=0.025),
                    FadeIn(y_lbl),
                    FadeIn(x_lbl2),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("b1_2b_longtail"):
                cut_x = 0.5 * (spec.bars[k_cut - 1].get_right()[0] + spec.bars[k_cut].get_left()[0])
                cut_line = DashedLine(
                    [cut_x, spec.baseline.get_y() - 0.12, 0.0],
                    [cut_x, spec.baseline.get_y() + 2.65, 0.0],
                    color=C_RED,
                    stroke_width=2.0,
                    dash_length=0.10,
                )
                k_lbl = MathTex(r"k = 50", font_size=24, color=C_YELLOW).next_to(cut_line, UP, buff=0.10)
                tail_bars = VGroup(*spec.bars[k_cut:])
                tail_brace = Brace(tail_bars, UP, color=C_RED, buff=0.28)
                tail_txt = MathTex(r"50{,}207 \text{ long-tail tokens}", font_size=23, color=C_RED)
                tail_txt.next_to(tail_brace, UP, buff=0.12)

                self.play(
                    Create(cut_line),
                    FadeIn(k_lbl, shift=DOWN * 0.08),
                    *[b.animate.set_fill(lerp_hex("#000000", C_RED, 0.48), opacity=1.0).set_stroke(C_RED, width=0.8) for b in tail_bars],
                    FadeIn(tail_brace),
                    Write(tail_txt),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("b1_2c_topk"):
                keep_bars = VGroup(*spec.bars[:k_cut])
                keep_box = SurroundingRectangle(keep_bars, color=C_TEAL, buff=0.10, stroke_width=1.8)

                out_probs = make_gate_box(r"\text{topk\_probs}", r"(B, 50)", color=C_TEAL, width=2.55, height=0.88)
                out_idx = make_gate_box(r"\text{topk\_indices}", r"(B, 50)", color=C_GOLD, width=2.55, height=0.88)
                out_pair = VGroup(out_probs, out_idx).arrange(RIGHT, buff=0.65).move_to([0.0, -2.35, 0.0])

                self.play(
                    *[b.animate.set_opacity(0.14) for b in tail_bars],
                    tail_brace.animate.set_opacity(0.25),
                    tail_txt.animate.set_opacity(0.25),
                    Create(keep_box),
                    FadeIn(out_probs, shift=UP * 0.12),
                    FadeIn(out_idx, shift=UP * 0.12),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.95),
                    rate_func=smooth,
                )
                ch2_grp = VGroup(
                    spec, y_lbl, x_lbl2, cut_line, k_lbl, tail_brace, tail_txt, keep_box, out_pair,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Multinomial Draw and Gather
        # -------------------------------------------------------------------
        with self.chapter(
            "Multinomial Draw and Gather",
            "multinomial picks a local rank ix in 0..49; gather maps it back to a vocab ID.",
            slug="ch3_gather",
        ):
            with self.microbeat("b1_3a_multinomial"):
                hdr3 = MathTex(r"\text{ix} = \text{multinomial}(\text{topk\_probs}, 1)", font_size=33, color=C_YELLOW)
                self.play(FadeOut(ch2_grp), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                # Two aligned 6-slot strips (ranks 0, 1, 2, 3, ..., 49)
                ranks = ["0", "1", "2", "3", r"\cdots", "49"]
                probs_str = ["0.31", "0.22", "0.14", "0.09", r"\cdots", "0.002"]
                ids_str = ["314", "290", "881", "464", r"\cdots", "12904"]

                rank_hdrs = VGroup()
                prob_cells = VGroup()
                idx_cells = VGroup()
                cw, ch, gap = 1.24, 0.64, 0.10
                for i in range(6):
                    is_dots = i == 4
                    pc = _cell(
                        probs_str[i], cw, ch,
                        C_DIM if is_dots else C_TEAL,
                        fill_t=0.05 if is_dots else 0.16,
                        text_color=C_GREY if is_dots else C_WHITE,
                        font_size=22,
                    )
                    ic = _cell(
                        ids_str[i], cw, ch,
                        C_DIM if is_dots else C_GOLD,
                        fill_t=0.05 if is_dots else 0.16,
                        text_color=C_GREY if is_dots else C_WHITE,
                        font_size=22,
                    )
                    prob_cells.add(pc)
                    idx_cells.add(ic)
                prob_cells.arrange(RIGHT, buff=gap).move_to([0.95, 1.10, 0.0])
                idx_cells.arrange(RIGHT, buff=gap).move_to([0.95, -0.45, 0.0])

                for i in range(6):
                    rk = MathTex(ranks[i], font_size=21, color=C_SILVER)
                    rk.next_to(prob_cells[i], UP, buff=0.16)
                    rank_hdrs.add(rk)
                rank_title = MathTex(r"\text{local rank}", font_size=21, color=C_GREY)
                rank_title.next_to(rank_hdrs[0], LEFT, buff=0.55)

                p_row_lbl = MathTex(r"\text{topk\_probs}", font_size=24, color=C_TEAL)
                p_row_lbl.next_to(prob_cells, LEFT, buff=0.35)
                i_row_lbl = MathTex(r"\text{topk\_indices}", font_size=24, color=C_GOLD)
                i_row_lbl.next_to(idx_cells, LEFT, buff=0.35)

                # Highlight sampled rank ix = 2 with yellow fill and crisp BLACK text
                sampled_p = prob_cells[2]
                ix_badge = _cell(r"\text{ix} = 2", 1.35, 0.50, C_YELLOW, fill_t=1.0, text_color=BLACK, font_size=23)
                ix_badge.next_to(rank_hdrs[2], UP, buff=0.45)
                ix_arr = Arrow(ix_badge.get_bottom(), rank_hdrs[2].get_top(), buff=0.06, color=C_YELLOW, stroke_width=2.0)

                self.play(
                    FadeIn(prob_cells, shift=RIGHT * 0.12),
                    FadeIn(p_row_lbl),
                    FadeIn(rank_hdrs),
                    FadeIn(rank_title),
                    run_time=self.cue_time(0.42, lo=0.25, hi=1.00),
                    rate_func=smooth,
                )
                self.play(
                    sampled_p.box.animate.set_fill(C_YELLOW, opacity=1.0).set_stroke(C_YELLOW, width=2.2),
                    sampled_p.lbl.animate.set_color(BLACK),
                    FadeIn(ix_badge, shift=DOWN * 0.10),
                    GrowArrow(ix_arr),
                    run_time=self.cue_time(0.70, lo=0.30, hi=1.20),
                    rate_func=smooth,
                )

            with self.microbeat("b1_3b_indirection"):
                warn_txt = MathTex(r"\text{rank } 2 \in \{0,\dots,49\} \;\neq\; \text{vocab token ID}", font_size=24, color=C_RED)
                warn_txt.move_to([0.95, 0.32, 0.0])

                self.play(
                    FadeIn(idx_cells, shift=UP * 0.12),
                    FadeIn(i_row_lbl),
                    Write(warn_txt),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("b1_3c_gather"):
                hdr3b = MathTex(r"\text{xcol} = \text{torch.gather}(\text{topk\_indices},\; -1,\; \text{ix})", font_size=31, color=C_GOLD)
                self.set_header(hdr3b, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                gather_arr = Arrow(
                    prob_cells[2].get_bottom(),
                    idx_cells[2].get_top(),
                    buff=0.06,
                    color=C_YELLOW,
                    stroke_width=2.6,
                )
                xcol_box = _cell(r"\text{xcol} = 881 \;\; (\text{``and''})", 3.30, 0.62, C_YELLOW, fill_t=1.0, text_color=BLACK, font_size=24)
                xcol_box.move_to([idx_cells[2].get_x(), -2.05, 0.0])
                out_arr = Arrow(idx_cells[2].get_bottom(), xcol_box.get_top(), buff=0.10, color=C_YELLOW, stroke_width=2.4)
                xcol_shape = MathTex(r"\text{shape } (B, 1)", font_size=21, color=C_SILVER).next_to(xcol_box, RIGHT, buff=0.25)

                self.play(
                    FadeOut(warn_txt),
                    GrowArrow(gather_arr),
                    idx_cells[2].box.animate.set_fill(C_YELLOW, opacity=1.0).set_stroke(C_YELLOW, width=2.2),
                    idx_cells[2].lbl.animate.set_color(BLACK),
                    GrowArrow(out_arr),
                    FadeIn(xcol_box, shift=UP * 0.10),
                    FadeIn(xcol_shape),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
                ch3_grp = VGroup(
                    prob_cells, idx_cells, rank_hdrs, rank_title, p_row_lbl, i_row_lbl,
                    ix_badge, ix_arr, gather_arr, out_arr, xcol_box, xcol_shape,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Appending and Looping
        # -------------------------------------------------------------------
        with self.chapter(
            "Appending and Looping",
            "torch.cat((x, xcol), dim=1) appends each new column until T = max_length.",
            slug="ch4_loop",
        ):
            with self.microbeat("b1_4a_cat"):
                hdr4 = MathTex(r"x = \text{torch.cat}((x,\; \text{xcol}),\; \text{dim}=1)", font_size=33, color=C_GREEN)
                self.play(FadeOut(ch3_grp), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                seq_grid = AttentionGrid(n=5, n_cols=8, cell_w=0.44, cell_h=0.44, gap=0.05, stroke_color=C_BLUE_D)
                seq_grid.move_to([-2.40, 0.20, 0.0])
                for r in range(5):
                    for c in range(8):
                        seq_grid.rects[r][c].set_fill(lerp_hex("#000000", C_BLUE, 0.22), opacity=1.0)
                seq_lbl = MathTex(r"x \; (5, 8)", font_size=24, color=C_BLUE).next_to(seq_grid, UP, buff=0.18)

                # xcol column sliding onto the right of seq_grid
                new_ids = ["881", "314", "290", "881", "464"]
                col1 = VGroup()
                for r in range(5):
                    c_mob = _cell(new_ids[r], 0.44, 0.44, C_YELLOW, fill_t=1.0, text_color=BLACK, font_size=15)
                    c_mob.move_to([seq_grid.get_right()[0] + 1.55, seq_grid.rects[r][0].get_y(), 0.0])
                    col1.add(c_mob)
                col1_lbl = MathTex(r"\text{xcol}\; (5, 1)", font_size=22, color=C_YELLOW).next_to(col1, UP, buff=0.18)
                col1_lbl.set_y(seq_lbl.get_y())

                self.play(
                    FadeIn(seq_grid),
                    FadeIn(seq_lbl),
                    FadeIn(col1, shift=LEFT * 0.20),
                    FadeIn(col1_lbl),
                    run_time=self.cue_time(0.40, lo=0.22, hi=0.90),
                    rate_func=smooth,
                )
                target_x1 = seq_grid.get_right()[0] + 0.10 + 0.22
                shift_dx = target_x1 - col1[0].get_x()
                self.play(
                    col1.animate.shift(RIGHT * shift_dx),
                    col1_lbl.animate.shift(RIGHT * shift_dx),
                    run_time=self.cue_time(0.75, lo=0.30, hi=1.20),
                    rate_func=smooth,
                )

            with self.microbeat("b1_4b_loop"):
                # Append 3 more columns representing autoregressive ticks -> T=30
                extra_cols = VGroup()
                step_colors = [C_TEAL, C_GREEN, C_GOLD]
                for step_i in range(3):
                    col = VGroup()
                    cx = target_x1 + (step_i + 1) * (0.44 + 0.05)
                    for r in range(5):
                        c_mob = _cell(
                            rf"t_{{{9 + step_i}}}",
                            0.44,
                            0.44,
                            step_colors[step_i],
                            fill_t=0.28,
                            text_color=C_WHITE,
                            font_size=15,
                        )
                        c_mob.move_to([cx, seq_grid.rects[r][0].get_y(), 0.0])
                        col.add(c_mob)
                    extra_cols.add(col)

                dots_tail = MathTex(r"\cdots \;\; T = 30", font_size=26, color=C_GREEN)
                dots_tail.next_to(extra_cols, RIGHT, buff=0.25)

                loop_arc = CurvedArrow(
                    start_point=[extra_cols.get_right()[0] - 0.2, seq_grid.get_bottom()[1] - 0.18, 0.0],
                    end_point=[seq_grid.get_left()[0] + 0.2, seq_grid.get_bottom()[1] - 0.18, 0.0],
                    angle=-0.42,
                    color=C_TEAL,
                    stroke_width=2.0,
                )
                loop_lbl = MathTex(r"\text{while } x.\text{size}(1) < 30", font_size=23, color=C_TEAL)
                loop_lbl.next_to(loop_arc, DOWN, buff=0.14)

                self.play(
                    LaggedStart(*[FadeIn(col, shift=LEFT * 0.18) for col in extra_cols], lag_ratio=0.32),
                    FadeIn(dots_tail, shift=RIGHT * 0.10),
                    Create(loop_arc),
                    FadeIn(loop_lbl),
                    run_time=self.cue_time(0.82, lo=0.40, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("b1_4c_five_streams"):
                self.set_shape_badge(
                    r"x_{\text{out}} : (5, 30),\; \text{all tokens} \in \text{top-}50",
                    color=C_GREEN,
                    run_time=self.cue_time(0.22, lo=0.18, hi=0.38),
                )
                out_frame = SurroundingRectangle(VGroup(seq_grid, col1, extra_cols), color=C_GREEN, buff=0.12, stroke_width=1.8)
                self.play(
                    Create(out_frame),
                    ShowPassingFlash(loop_arc.copy().set_color(C_YELLOW).set_stroke(width=3.6), time_width=0.5),
                    run_time=self.cue_time(0.72, lo=0.35, hi=1.60),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 9:c1 — Make a (B, T) batch and its targets
# ===========================================================================
class Step9C1(BeatMovingCameraScene):
    step_id = "9:c1"
    step_title = "Make a (B, T) batch and its targets"

    NARRATION = [
        # Chapter 1: One Extra Token in the Stream
        {
            "id": "c1_1a_stream",
            "narration": "To build a training batch of B rows by T columns, we start with a flat one dimensional stream of token ids.",
            "pause": 0.25,
        },
        {
            "id": "c1_1b_plus_one",
            "narration": "Instead of taking B times T tokens, we slice one extra token to get B times T plus one elements in buf.",
            "pause": 0.25,
        },
        {
            "id": "c1_1c_why_extra",
            "narration": "That extra final token guarantees even the very last input position has a true next token to predict.",
            "pause": 0.35,
        },
        # Chapter 2: Slicing with a One-Token Shift
        {
            "id": "c1_2a_x_slice",
            "narration": "Taking buf up to minus one drops the final token and forms the input sequence x.",
            "pause": 0.25,
        },
        {
            "id": "c1_2b_y_slice",
            "narration": "Taking buf from index one onward drops the first token and forms the target sequence y.",
            "pause": 0.25,
        },
        {
            "id": "c1_2c_offset",
            "narration": "Aligning both slices side by side shows every single input token paired directly with its immediate successor.",
            "pause": 0.35,
        },
        # Chapter 3: Reshaping Both into (B, T) Matrices
        {
            "id": "c1_3a_fold_x",
            "narration": "Calling view B comma T folds the flat input slice into a B by T matrix x row by row.",
            "pause": 0.25,
        },
        {
            "id": "c1_3b_fold_y",
            "narration": "Applying the same view B comma T to the shifted slice produces the matching target matrix y.",
            "pause": 0.25,
        },
        {
            "id": "c1_3c_pairs",
            "narration": "Now every cell at row b and column t in x predicts the exact next token sitting at row b and column t in y.",
            "pause": 0.35,
        },
        # Chapter 4: No Cross-Row Leakage
        {
            "id": "c1_4a_row_end",
            "narration": "At the end of row zero, token three predicts token four, which is also where row one cleanly begins.",
            "pause": 0.25,
        },
        {
            "id": "c1_4b_independent",
            "narration": "During attention, each row runs independently as its own sequence, so information never leaks across batch rows.",
            "pause": 0.30,
        },
        {
            "id": "c1_4c_summary",
            "narration": "For our real batch of four by thirty two, one hundred twenty nine tokens pack one hundred twenty eight next token examples with zero waste.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # Miniature visual model: B=4, T=4 -> B*T+1 = 17 tokens
        n_tok = 17
        cw, ch, gap = 0.62, 0.56, 0.055

        # -------------------------------------------------------------------
        # CHAPTER 1: One Extra Token in the Stream
        # -------------------------------------------------------------------
        with self.chapter(
            "One Extra Token in the Stream",
            "Slice B * T + 1 tokens into buf so the last input still has a next-token target.",
            slug="ch1_buf",
        ):
            with self.microbeat("c1_1a_stream"):
                hdr = MathTex(r"\text{buf} = \text{torch.tensor}(\text{tokens}[:B \cdot T + 1])", font_size=32, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.50))
                self.set_shape_badge(
                    r"\text{Real: } B=4,\; T=32 \implies 129 \text{ tokens}",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.18, hi=0.35),
                )

                buf_cells = VGroup()
                for i in range(n_tok):
                    c = _cell(rf"t_{{{i}}}", cw, ch, C_BLUE, fill_t=0.16, text_color=C_WHITE, font_size=19)
                    buf_cells.add(c)
                buf_cells.arrange(RIGHT, buff=gap).move_to([0.0, 1.35, 0.0])
                buf_lbl = MathTex(r"\text{buf}", font_size=24, color=C_BLUE).next_to(buf_cells, LEFT, buff=0.22)
                mini_note = MathTex(r"\text{Visual model: } B=4,\; T=4 \implies B\cdot T + 1 = 17", font_size=21, color=C_SILVER)
                mini_note.move_to([0.0, 2.32, 0.0])

                self.play(
                    FadeIn(mini_note, shift=DOWN * 0.08),
                    FadeIn(buf_lbl),
                    LaggedStart(*[FadeIn(c, shift=UP * 0.10) for c in buf_cells], lag_ratio=0.03),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("c1_1b_plus_one"):
                bt_brace = Brace(VGroup(*buf_cells[:16]), DOWN, color=C_BLUE, buff=0.14)
                bt_lbl = MathTex(r"B \cdot T = 16", font_size=23, color=C_BLUE).next_to(bt_brace, DOWN, buff=0.10)
                plus1_lbl = MathTex(r"+1", font_size=25, color=C_YELLOW).next_to(buf_cells[16], DOWN, buff=0.22)

                self.play(
                    FadeIn(bt_brace),
                    Write(bt_lbl),
                    buf_cells[16].box.animate.set_fill(C_YELLOW, opacity=1.0).set_stroke(C_YELLOW, width=2.2),
                    buf_cells[16].lbl.animate.set_color(BLACK),
                    FadeIn(plus1_lbl, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("c1_1c_why_extra"):
                last_arc = CurvedArrow(
                    buf_cells[15].get_top() + UP * 0.06,
                    buf_cells[16].get_top() + UP * 0.06,
                    angle=-0.65,
                    color=C_YELLOW,
                    stroke_width=2.2,
                )
                why_txt = MathTex(r"t_{15} \text{ predicts } t_{16}", font_size=23, color=C_YELLOW)
                why_txt.next_to(last_arc, UP, buff=0.10).shift(LEFT * 0.35)
                self.play(
                    Create(last_arc),
                    FadeIn(why_txt, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.70),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Slicing with a One-Token Shift
        # -------------------------------------------------------------------
        with self.chapter(
            "Slicing with a One-Token Shift",
            "x = buf[:-1] and y = buf[1:] align every input token with its immediate successor.",
            slug="ch2_shift",
        ):
            with self.microbeat("c1_2a_x_slice"):
                hdr2 = MathTex(r"x = \text{buf}[:-1], \qquad y = \text{buf}[1:]", font_size=33, color=C_TEAL)
                self.play(
                    FadeOut(VGroup(bt_brace, bt_lbl, plus1_lbl, last_arc, why_txt, mini_note)),
                    run_time=self.cue_time(0.22, lo=0.18, hi=0.40),
                )
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                x_strip = VGroup()
                for i in range(16):
                    c = _cell(rf"t_{{{i}}}", cw, ch, C_BLUE, fill_t=0.22, text_color=C_WHITE, font_size=19)
                    x_strip.add(c)
                x_strip.arrange(RIGHT, buff=gap).move_to([0.0, -0.05, 0.0])
                x_strip_lbl = MathTex(r"\text{buf}[:-1]", font_size=22, color=C_BLUE).next_to(x_strip, LEFT, buff=0.22)

                self.play(
                    buf_cells[16].animate.set_opacity(0.25),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.35) for c in x_strip], lag_ratio=0.025),
                    FadeIn(x_strip_lbl),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("c1_2b_y_slice"):
                y_strip = VGroup()
                for i in range(1, 17):
                    c = _cell(rf"t_{{{i}}}", cw, ch, C_TEAL, fill_t=0.22, text_color=C_WHITE, font_size=19)
                    y_strip.add(c)
                y_strip.arrange(RIGHT, buff=gap).move_to([0.0, -1.45, 0.0])
                y_strip_lbl = MathTex(r"\text{buf}[1:]", font_size=22, color=C_TEAL).next_to(y_strip, LEFT, buff=0.22)

                self.play(
                    buf_cells[16].animate.set_opacity(1.0),
                    buf_cells[0].animate.set_opacity(0.25),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.35) for c in y_strip], lag_ratio=0.025),
                    FadeIn(y_strip_lbl),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("c1_2c_offset"):
                pair_arrows = VGroup()
                for i in range(16):
                    a = Arrow(
                        x_strip[i].get_bottom(),
                        y_strip[i].get_top(),
                        buff=0.06,
                        color=C_GOLD,
                        stroke_width=1.6,
                        max_tip_length_to_length_ratio=0.28,
                    )
                    pair_arrows.add(a)
                shift_note = MathTex(r"\text{exact } +1 \text{ token offset at every position}", font_size=23, color=C_GOLD)
                shift_note.move_to([0.0, -2.42, 0.0])

                self.play(
                    buf_cells[0].animate.set_opacity(1.0),
                    LaggedStart(*[GrowArrow(a) for a in pair_arrows], lag_ratio=0.03),
                    FadeIn(shift_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.85),
                    rate_func=smooth,
                )
                ch2_grp = VGroup(buf_cells, buf_lbl, x_strip, x_strip_lbl, y_strip, y_strip_lbl, pair_arrows, shift_note)

        # -------------------------------------------------------------------
        # CHAPTER 3: Reshaping Both into (B, T) Matrices
        # -------------------------------------------------------------------
        with self.chapter(
            "Reshaping Both into (B, T) Matrices",
            "view(B, T) packs both strips into parallel 2D batch matrices.",
            slug="ch3_view",
        ):
            with self.microbeat("c1_3a_fold_x"):
                hdr3 = MathTex(r"x = \text{buf}[:-1].\text{view}(B, T), \quad y = \text{buf}[1:].\text{view}(B, T)", font_size=30, color=C_BLUE)
                self.play(FadeOut(ch2_grp), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                x_grid = AttentionGrid(n=4, n_cols=4, cell_w=0.92, cell_h=0.66, gap=0.06, stroke_color=C_BLUE_D)
                x_grid.move_to([-2.95, 0.05, 0.0])
                x_txts = VGroup()
                for r in range(4):
                    for c in range(4):
                        idx = r * 4 + c
                        x_grid.rects[r][c].set_fill(lerp_hex("#000000", C_BLUE, 0.16 + 0.04 * r), opacity=1.0)
                        m = x_grid.make_cell_label(r, c, rf"t_{{{idx}}}", color=C_WHITE, font_size=22)
                        x_txts.add(m)
                x_title = MathTex(r"x \;\; (B, T)", font_size=26, color=C_BLUE).next_to(x_grid, UP, buff=0.22)
                b_labels = VGroup(*[
                    MathTex(rf"b={r}", font_size=19, color=C_GREY).next_to(x_grid.rects[r][0], LEFT, buff=0.26)
                    for r in range(4)
                ])

                self.play(
                    FadeIn(x_grid),
                    LaggedStart(*[FadeIn(m, scale=0.85) for m in x_txts], lag_ratio=0.03),
                    FadeIn(x_title),
                    FadeIn(b_labels),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("c1_3b_fold_y"):
                y_grid = AttentionGrid(n=4, n_cols=4, cell_w=0.92, cell_h=0.66, gap=0.06, stroke_color=C_TEAL_D)
                y_grid.move_to([2.95, 0.05, 0.0])
                y_txts = VGroup()
                for r in range(4):
                    for c in range(4):
                        idx = r * 4 + c + 1
                        y_grid.rects[r][c].set_fill(lerp_hex("#000000", C_TEAL, 0.16 + 0.04 * r), opacity=1.0)
                        m = y_grid.make_cell_label(r, c, rf"t_{{{idx}}}", color=C_WHITE, font_size=22)
                        y_txts.add(m)
                y_title = MathTex(r"y \;\; (B, T)", font_size=26, color=C_TEAL).next_to(y_grid, UP, buff=0.22)

                self.play(
                    FadeIn(y_grid),
                    LaggedStart(*[FadeIn(m, scale=0.85) for m in y_txts], lag_ratio=0.03),
                    FadeIn(y_title),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("c1_3c_pairs"):
                # Highlight (0,0) -> (0,0) and (3,3) -> (3,3)
                p1_l = SurroundingRectangle(x_grid.rects[0][0], color=C_YELLOW, buff=0.02, stroke_width=2.2)
                p1_r = SurroundingRectangle(y_grid.rects[0][0], color=C_YELLOW, buff=0.02, stroke_width=2.2)
                p2_l = SurroundingRectangle(x_grid.rects[3][3], color=C_GOLD, buff=0.02, stroke_width=2.2)
                p2_r = SurroundingRectangle(y_grid.rects[3][3], color=C_GOLD, buff=0.02, stroke_width=2.2)
                mid_arr = Arrow(x_grid.get_right() + RIGHT * 0.18, y_grid.get_left() + LEFT * 0.18, color=C_YELLOW, stroke_width=2.2)
                mid_lbl = MathTex(r"\text{predicts}", font_size=21, color=C_YELLOW).next_to(mid_arr, UP, buff=0.10)
                pair_cap = MathTex(r"x[b, t] \;\longrightarrow\; y[b, t] = \text{next token}", font_size=24, color=C_GOLD)
                pair_cap.move_to([0.0, -2.35, 0.0])

                self.play(
                    Create(p1_l), Create(p1_r),
                    Create(p2_l), Create(p2_r),
                    GrowArrow(mid_arr),
                    FadeIn(mid_lbl),
                    Write(pair_cap),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.85),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: No Cross-Row Leakage
        # -------------------------------------------------------------------
        with self.chapter(
            "No Cross-Row Leakage",
            "Row boundaries stay cleanly isolated while packing B * T parallel examples.",
            slug="ch4_isolated",
        ):
            with self.microbeat("c1_4a_row_end"):
                self.play(
                    FadeOut(VGroup(p1_l, p1_r, p2_l, p2_r, pair_cap)),
                    run_time=self.cue_time(0.22, lo=0.18, hi=0.40),
                )
                b0_end = SurroundingRectangle(x_grid.rects[0][3], color=C_YELLOW, buff=0.02, stroke_width=2.2)
                b0_tgt = SurroundingRectangle(y_grid.rects[0][3], color=C_YELLOW, buff=0.02, stroke_width=2.2)
                b1_start = SurroundingRectangle(x_grid.rects[1][0], color=C_GREEN, buff=0.02, stroke_width=2.2)
                boundary_note = MathTex(r"x[0, 3]=t_3 \to y[0, 3]=t_4, \quad x[1, 0]=t_4", font_size=24, color=C_YELLOW)
                boundary_note.move_to([0.0, -2.35, 0.0])

                self.play(
                    Create(b0_end), Create(b0_tgt), Create(b1_start),
                    Write(boundary_note),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("c1_4b_independent"):
                # Crisp horizontal dashed dividers between rows in x_grid
                dividers = VGroup()
                for r in range(3):
                    ym = 0.5 * (x_grid.rects[r][0].get_bottom()[1] + x_grid.rects[r + 1][0].get_top()[1])
                    d = DashedLine(
                        [x_grid.get_left()[0] - 0.12, ym, 0.0],
                        [x_grid.get_right()[0] + 0.12, ym, 0.0],
                        color=C_RED,
                        stroke_width=1.6,
                        dash_length=0.08,
                    )
                    dividers.add(d)
                iso_note = MathTex(r"\text{causal attention stays strictly inside each row } b", font_size=23, color=C_RED)
                iso_note.move_to([0.0, -2.92, 0.0])

                self.play(
                    LaggedStart(*[Create(d) for d in dividers], lag_ratio=0.15),
                    FadeIn(iso_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("c1_4c_summary"):
                self.set_shape_badge(
                    r"x, y : (4, 32) = 128 \text{ targets from } 129 \text{ tokens}",
                    color=C_GREEN,
                    run_time=self.cue_time(0.24, lo=0.20, hi=0.40),
                )
                all_box = SurroundingRectangle(VGroup(x_grid, y_grid, x_title, y_title), color=C_GREEN, buff=0.16, stroke_width=1.6)
                self.play(
                    Create(all_box),
                    run_time=self.cue_time(0.68, lo=0.35, hi=1.40),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 9:c2 — Add the loss to forward
# ===========================================================================
class Step9C2(BeatMovingCameraScene):
    step_id = "9:c2"
    step_title = "Add the loss to forward"

    NARRATION = [
        # Chapter 1: Dual-Mode Forward with Optional Targets
        {
            "id": "c2_1a_sig",
            "narration": "We extend GPT forward with an optional targets argument defaulting to None so the same method serves both generation and training.",
            "pause": 0.25,
        },
        {
            "id": "c2_1b_inference",
            "narration": "When targets is None during sampling, forward skips the loss computation and returns logits alongside None.",
            "pause": 0.25,
        },
        {
            "id": "c2_1c_training",
            "narration": "When targets are provided during training, forward computes the exact cross entropy loss against every target token.",
            "pause": 0.35,
        },
        # Chapter 2: Flattening 3D Logits and 2D Targets
        {
            "id": "c2_2a_mismatch",
            "narration": "PyTorch cross entropy expects two dimensional logits and one dimensional targets, not our three dimensional B by T by V tensor.",
            "pause": 0.25,
        },
        {
            "id": "c2_2b_view_logits",
            "narration": "Calling logits view minus one comma V stacks all B batches and T positions into one tall B times T by V matrix.",
            "pause": 0.25,
        },
        {
            "id": "c2_2c_view_targets",
            "narration": "Calling targets view minus one flattens the B by T target grid into a matching one dimensional vector of B times T token ids.",
            "pause": 0.35,
        },
        # Chapter 3: Cross-Entropy Across Every Token
        {
            "id": "c2_3a_row_nll",
            "narration": "Each row in the flattened logits matrix now pairs directly with one ground truth target id in the flattened vector.",
            "pause": 0.25,
        },
        {
            "id": "c2_3b_softmax_pick",
            "narration": "Cross entropy applies log softmax across the fifty thousand two hundred fifty seven vocabulary columns and plucks the negative log probability of the true target.",
            "pause": 0.25,
        },
        {
            "id": "c2_3c_mean",
            "narration": "Averaging those one hundred twenty eight token losses yields a single scalar loss ready for backpropagation.",
            "pause": 0.35,
        },
        # Chapter 4: Karpathy's Init Sanity Check
        {
            "id": "c2_4a_uniform",
            "narration": "Before training a single step, Karpathy checks that random initialization gives roughly uniform probabilities near one over fifty thousand two hundred fifty seven.",
            "pause": 0.25,
        },
        {
            "id": "c2_4b_formula",
            "narration": "Plugging that uniform probability into minus natural log of p gives ten point eight two.",
            "pause": 0.30,
        },
        {
            "id": "c2_4c_check",
            "narration": "Seeing an initial loss right near ten point eight two confirms our logits are well scaled and unbiased from step zero.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Dual-Mode Forward with Optional Targets
        # -------------------------------------------------------------------
        with self.chapter(
            "Dual-Mode Forward",
            "Optional targets=None lets GPT.forward serve both sampling and training.",
            slug="ch1_dual",
        ):
            with self.microbeat("c2_1a_sig"):
                hdr = MathTex(r"\text{forward}(\text{idx},\; \text{targets}=\text{None}) \;\to\; (\text{logits},\; \text{loss})", font_size=31, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.50))
                self.set_shape_badge(
                    r"B=4,\; T=32,\; V=50257",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.18, hi=0.35),
                )

                idx_box = make_gate_box(r"\text{idx}", r"(B, T)", color=C_BLUE, width=1.65, height=0.88).move_to([-4.85, 0.20, 0.0])
                gpt_box = make_gate_box(r"\text{GPT}", r"\text{lm\_head}", color=C_TEAL, width=2.05, height=1.10).move_to([-2.05, 0.20, 0.0])
                log_box = make_gate_box(r"\text{logits}", r"(B, T, V)", color=C_PURPLE, width=1.95, height=0.92).move_to([0.90, 0.20, 0.0])
                a1 = Arrow(idx_box.get_right(), gpt_box.get_left(), buff=0.12, color=C_SILVER, stroke_width=2.0)
                a2 = Arrow(gpt_box.get_right(), log_box.get_left(), buff=0.12, color=C_SILVER, stroke_width=2.0)

                self.play(
                    FadeIn(idx_box, shift=RIGHT * 0.12),
                    GrowArrow(a1),
                    FadeIn(gpt_box, shift=RIGHT * 0.12),
                    GrowArrow(a2),
                    FadeIn(log_box, shift=RIGHT * 0.12),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("c2_1b_inference"):
                inf_box = make_gate_box(r"\text{loss} = \text{None}", r"\text{sampling mode}", color=C_GREY, width=2.45, height=0.84)
                inf_box.move_to([4.25, 1.35, 0.0])
                a_inf = Arrow(log_box.get_right(), inf_box.get_left(), buff=0.12, color=C_GREY, stroke_width=1.8)
                inf_cond = MathTex(r"\text{targets is None}", font_size=18, color=C_GREY).next_to(a_inf, UP, buff=0.10).shift(LEFT * 0.2)

                self.play(
                    GrowArrow(a_inf),
                    FadeIn(inf_cond),
                    FadeIn(inf_box, shift=RIGHT * 0.10),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("c2_1c_training"):
                trn_box = make_gate_box(r"\text{cross\_entropy}", r"\text{training mode}", color=C_YELLOW, width=2.45, height=0.88)
                trn_box.move_to([4.25, -1.05, 0.0])
                a_trn = Arrow(log_box.get_right(), trn_box.get_left(), buff=0.12, color=C_YELLOW, stroke_width=2.2)
                trn_cond = MathTex(r"\text{targets is not None}", font_size=18, color=C_YELLOW).next_to(a_trn, DOWN, buff=0.12).shift(LEFT * 0.25)

                self.play(
                    inf_box.animate.set_opacity(0.32),
                    a_inf.animate.set_opacity(0.32),
                    inf_cond.animate.set_opacity(0.32),
                    GrowArrow(a_trn),
                    FadeIn(trn_cond),
                    FadeIn(trn_box, shift=RIGHT * 0.10),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
                ch1_grp = VGroup(idx_box, gpt_box, log_box, a1, a2, inf_box, a_inf, inf_cond, trn_box, a_trn, trn_cond)

        # -------------------------------------------------------------------
        # CHAPTER 2: Flattening 3D Logits and 2D Targets
        # -------------------------------------------------------------------
        with self.chapter(
            "Flattening 3D Logits and 2D Targets",
            "logits.view(-1, V) and targets.view(-1) align (B*T, V) with (B*T,).",
            slug="ch2_flatten",
        ):
            with self.microbeat("c2_2a_mismatch"):
                hdr2 = MathTex(r"\text{F.cross\_entropy}(\text{logits.view}(-1, V),\; \text{targets.view}(-1))", font_size=29, color=C_PURPLE)
                self.play(FadeOut(ch1_grp), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                # Show 4 stacked (T, V) slabs on the left
                slabs_3d = VGroup()
                for b in range(4):
                    s = Rectangle(
                        width=2.55,
                        height=0.68,
                        fill_color=lerp_hex("#000000", C_PURPLE, 0.22 + 0.08 * b),
                        fill_opacity=0.95,
                        stroke_color=C_PURPLE,
                        stroke_width=1.4,
                    )
                    lbl = MathTex(rf"b={b} \; (T, V)", font_size=19, color=C_WHITE).move_to(s)
                    slab = VGroup(s, lbl)
                    slab.move_to([-4.25 + b * 0.14, 0.95 - b * 0.56, 0.0])
                    slabs_3d.add(slab)
                lbl_3d = MathTex(r"\text{logits } (4, 32, 50257)", font_size=22, color=C_PURPLE).move_to([-4.05, -2.05, 0.0])

                req_box = make_gate_box(r"\text{expects } (N, V)\text{ \& }(N,)", r"N = B \cdot T = 128", color=C_RED, width=3.20, height=0.95)
                req_box.move_to([0.20, 0.15, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(s, shift=RIGHT * 0.10) for s in slabs_3d], lag_ratio=0.10),
                    FadeIn(lbl_3d),
                    FadeIn(req_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("c2_2b_view_logits"):
                flat_logits = VGroup()
                for b in range(4):
                    s = Rectangle(
                        width=2.65,
                        height=0.66,
                        fill_color=lerp_hex("#000000", C_PURPLE, 0.22 + 0.08 * b),
                        fill_opacity=0.95,
                        stroke_color=C_PURPLE,
                        stroke_width=1.4,
                    )
                    lbl = MathTex(rf"\text{{batch }} {b} \; (32, V)", font_size=19, color=C_WHITE).move_to(s)
                    flat_logits.add(VGroup(s, lbl))
                flat_logits.arrange(DOWN, buff=0.04).move_to([2.35, 0.15, 0.0])
                flat_brackets = make_brackets(flat_logits, color=C_PURPLE, buff=0.08, tick=0.10, stroke_width=1.8)
                flat_lbl = MathTex(r"(128, 50257)", font_size=23, color=C_PURPLE).next_to(flat_logits, DOWN, buff=0.24)
                arr_v1 = Arrow([-2.55, 0.15, 0.0], [0.85, 0.15, 0.0], color=C_SILVER, stroke_width=2.0)
                v1_lbl = MathTex(r"\text{.view}(-1, V)", font_size=20, color=C_SILVER).next_to(arr_v1, UP, buff=0.10)

                self.play(
                    FadeOut(req_box),
                    GrowArrow(arr_v1),
                    FadeIn(v1_lbl),
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.15) for r in flat_logits], lag_ratio=0.10),
                    Create(flat_brackets),
                    FadeIn(flat_lbl),
                    run_time=self.cue_time(0.80, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("c2_2c_view_targets"):
                flat_tgts = VGroup()
                for b in range(4):
                    s = Rectangle(
                        width=0.92,
                        height=0.66,
                        fill_color=lerp_hex("#000000", C_TEAL, 0.22 + 0.08 * b),
                        fill_opacity=0.95,
                        stroke_color=C_TEAL,
                        stroke_width=1.4,
                    )
                    lbl = MathTex(rf"y_{{{b}}}", font_size=20, color=C_WHITE).move_to(s)
                    flat_tgts.add(VGroup(s, lbl))
                flat_tgts.arrange(DOWN, buff=0.04).move_to([4.95, 0.15, 0.0])
                tgt_brackets = make_brackets(flat_tgts, color=C_TEAL, buff=0.08, tick=0.10, stroke_width=1.8)
                tgt_lbl = MathTex(r"(128,)", font_size=23, color=C_TEAL).next_to(flat_tgts, DOWN, buff=0.24)

                self.play(
                    LaggedStart(*[FadeIn(r, shift=LEFT * 0.15) for r in flat_tgts], lag_ratio=0.10),
                    Create(tgt_brackets),
                    FadeIn(tgt_lbl),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )
                ch2_grp = VGroup(slabs_3d, lbl_3d, arr_v1, v1_lbl, flat_logits, flat_brackets, flat_lbl, flat_tgts, tgt_brackets, tgt_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 3: Cross-Entropy Across Every Token
        # -------------------------------------------------------------------
        with self.chapter(
            "Cross-Entropy Across Every Token",
            "Pluck -log p(y_i) for each of the B * T rows and take their mean.",
            slug="ch3_ce",
        ):
            with self.microbeat("c2_3a_row_nll"):
                hdr3 = MathTex(r"\mathcal{L} = -\frac{1}{BT} \sum_{i=1}^{BT} \log p_i(y_i)", font_size=34, color=C_TEAL)
                self.play(FadeOut(ch2_grp), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                # Show one row i of logits (6 representative vocab cols) paired with target y_i
                cols_tex = ["z_0", "z_1", r"\cdots", "z_{y_i}", r"\cdots", "z_{V-1}"]
                row_cells = VGroup()
                for j, ct in enumerate(cols_tex):
                    is_tgt = j == 3
                    c = _cell(
                        ct, 1.05, 0.62,
                        C_YELLOW if is_tgt else C_PURPLE,
                        fill_t=1.0 if is_tgt else 0.18,
                        text_color=BLACK if is_tgt else C_WHITE,
                        font_size=22,
                    )
                    row_cells.add(c)
                row_cells.arrange(RIGHT, buff=0.08).move_to([-1.45, 1.05, 0.0])
                row_lbl = MathTex(r"\text{row } i", font_size=23, color=C_PURPLE).next_to(row_cells, LEFT, buff=0.25)

                yi_box = _cell(r"y_i", 0.90, 0.62, C_TEAL, fill_t=0.28, text_color=C_WHITE, font_size=24)
                yi_box.move_to([3.65, 1.05, 0.0])
                yi_lbl = MathTex(r"\text{true target}", font_size=20, color=C_TEAL).next_to(yi_box, UP, buff=0.14)
                link_yi = CurvedArrow(
                    yi_box.get_top() + LEFT * 0.10,
                    row_cells[3].get_top() + UP * 0.06,
                    angle=0.38,
                    color=C_YELLOW,
                    stroke_width=2.0,
                )

                self.play(
                    FadeIn(row_cells, shift=RIGHT * 0.10),
                    FadeIn(row_lbl),
                    FadeIn(yi_box, shift=LEFT * 0.10),
                    FadeIn(yi_lbl),
                    Create(link_yi),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("c2_3b_softmax_pick"):
                sm_box = make_gate_box(r"\text{log\_softmax}", r"\text{dim}=-1", color=C_TEAL, width=2.40, height=0.80)
                sm_box.move_to([-1.45, -0.45, 0.0])
                arr_rsm = Arrow(row_cells.get_bottom(), sm_box.get_top(), buff=0.10, color=C_SILVER, stroke_width=2.0)

                nll_box = _cell(r"-\log p_i(y_i)", 2.25, 0.66, C_YELLOW, fill_t=1.0, text_color=BLACK, font_size=24)
                nll_box.move_to([1.85, -0.45, 0.0])
                arr_sn = Arrow(sm_box.get_right(), nll_box.get_left(), buff=0.14, color=C_YELLOW, stroke_width=2.2)

                self.play(
                    GrowArrow(arr_rsm),
                    FadeIn(sm_box, shift=DOWN * 0.10),
                    GrowArrow(arr_sn),
                    FadeIn(nll_box, shift=RIGHT * 0.10),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("c2_3c_mean"):
                mean_box = make_gate_box(r"\text{mean over } 128 \text{ tokens}", r"\text{scalar loss}", color=C_GREEN, width=4.35, height=0.88)
                mean_box.move_to([0.20, -2.10, 0.0])
                arr_nm = Arrow(nll_box.get_bottom(), mean_box.get_top() + RIGHT * 0.6, buff=0.10, color=C_GREEN, stroke_width=2.2)

                self.play(
                    GrowArrow(arr_nm),
                    FadeIn(mean_box, shift=UP * 0.12),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.75),
                    rate_func=smooth,
                )
                ch3_grp = VGroup(row_cells, row_lbl, yi_box, yi_lbl, link_yi, sm_box, arr_rsm, nll_box, arr_sn, mean_box, arr_nm)

        # -------------------------------------------------------------------
        # CHAPTER 4: Karpathy's Init Sanity Check (~10.82)
        # -------------------------------------------------------------------
        with self.chapter(
            "Karpathy's Init Sanity Check",
            "Uniform random logits over 50,257 tokens yield -ln(1/50257) = 10.82.",
            slug="ch4_sanity",
        ):
            with self.microbeat("c2_4a_uniform"):
                hdr4 = MathTex(r"\text{Init Sanity Check: } -\ln\!\left(\frac{1}{50257}\right) \approx 10.82", font_size=32, color=C_YELLOW)
                self.play(FadeOut(ch3_grp), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                # Left side: flat uniform spectrum
                uni_spec = make_vocab_spectrum(
                    [0.42] * 24,
                    highlight_idx=11,
                    bar_w=0.14,
                    gap=0.05,
                    max_h=1.10,
                    base_color=C_BLUE,
                    hi_color=C_YELLOW,
                )
                uni_spec.move_to([-3.35, -0.35, 0.0])
                uni_lbl = MathTex(r"p_i \approx \frac{1}{50257}", font_size=26, color=C_BLUE)
                uni_lbl.next_to(uni_spec, UP, buff=0.35)
                uni_sub = MathTex(r"\text{uniform at step } 0", font_size=21, color=C_SILVER)
                uni_sub.next_to(uni_spec, DOWN, buff=0.26)

                self.play(
                    Create(uni_spec.baseline),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in uni_spec.bars], lag_ratio=0.03),
                    FadeIn(uni_lbl, shift=DOWN * 0.08),
                    FadeIn(uni_sub),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("c2_4b_formula"):
                # Right side: -ln(p) curve on Axes (log10(p) from -5 to 0, y from 0 to 13)
                ax = Axes(
                    x_range=[-5.2, 0.2, 1],
                    y_range=[0, 13.0, 2],
                    x_length=5.1,
                    y_length=3.6,
                    axis_config={"color": C_SILVER, "stroke_width": 1.6, "include_tip": False},
                )
                ax.move_to([2.65, -0.15, 0.0])
                x_ax_lbl = MathTex(r"\log_{10}(p)", font_size=20, color=C_SILVER).next_to(ax.x_axis, DOWN, buff=0.16)
                y_ax_lbl = MathTex(r"-\ln(p)", font_size=20, color=C_TEAL).next_to(ax.y_axis, UP, buff=0.12)

                # Since y = -ln(10^x) = -x * ln(10), it is a crisp linear descent in log10(p)!
                curve = ax.plot(lambda x: -x * math.log(10.0), x_range=[-5.0, 0.0], color=C_TEAL, stroke_width=2.6)

                x_init = -math.log10(50257.0)  # -4.7012
                y_init = math.log(50257.0)     # 10.8249
                pt = Dot(ax.c2p(x_init, y_init), color=C_YELLOW, radius=0.09)
                h_dash = DashedLine(ax.c2p(0.0, y_init), ax.c2p(x_init, y_init), color=C_YELLOW, stroke_width=1.6, dash_length=0.08)
                v_dash = DashedLine(ax.c2p(x_init, 0.0), ax.c2p(x_init, y_init), color=C_YELLOW, stroke_width=1.6, dash_length=0.08)
                pt_lbl = MathTex(r"10.82", font_size=24, color=C_YELLOW).next_to(pt, RIGHT, buff=0.18).shift(UP * 0.28)

                self.play(
                    Create(ax),
                    FadeIn(x_ax_lbl),
                    FadeIn(y_ax_lbl),
                    Create(curve),
                    Create(h_dash),
                    Create(v_dash),
                    FadeIn(pt, scale=1.4),
                    Write(pt_lbl),
                    run_time=self.cue_time(0.80, lo=0.40, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("c2_4c_check"):
                self.set_shape_badge(
                    r"\mathcal{L}_0 \approx 10.82 \implies \text{init verified}",
                    color=C_GREEN,
                    run_time=self.cue_time(0.24, lo=0.20, hi=0.40),
                )
                ver_box = _cell(r"\text{Step 0 loss } \approx 10.82 \;\checkmark", 3.65, 0.56, C_YELLOW, fill_t=1.0, text_color=BLACK, font_size=23)
                ver_box.move_to([-3.35, -2.30, 0.0])
                self.play(
                    FadeIn(ver_box, shift=UP * 0.12),
                    run_time=self.cue_time(0.70, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 9:c3 — Overfit one batch with AdamW
# ===========================================================================
class Step9C3(BeatMovingCameraScene):
    step_id = "9:c3"
    step_title = "Overfit one batch with AdamW"

    NARRATION = [
        # Chapter 1: Why Overfit One Batch First
        {
            "id": "c3_1a_fixed",
            "narration": "Before scaling to millions of tokens, we pin down one single four by thirty two batch x and y.",
            "pause": 0.25,
        },
        {
            "id": "c3_1b_adamw",
            "narration": "We attach PyTorch AdamW to all model parameters with a learning rate of three times ten to the minus four.",
            "pause": 0.25,
        },
        {
            "id": "c3_1c_goal",
            "narration": "If our architecture and gradients are wired correctly, repeating updates on this one batch should drive the loss straight toward zero.",
            "pause": 0.35,
        },
        # Chapter 2: The Four-Line Training Heartbeat
        {
            "id": "c3_2a_zero",
            "narration": "Every training step begins with optimizer zero grad, clearing leftover gradients because PyTorch accumulates them by default.",
            "pause": 0.25,
        },
        {
            "id": "c3_2b_fwd",
            "narration": "Second, calling model on x and y runs the forward pass and computes the scalar cross entropy loss.",
            "pause": 0.25,
        },
        {
            "id": "c3_2c_bwd",
            "narration": "Third, loss backward propagates gradients through every transformer block and deposits them into each parameter grad tensor.",
            "pause": 0.25,
        },
        {
            "id": "c3_2d_step",
            "narration": "Fourth, optimizer step uses AdamW to nudge every weight downhill and complete one full heartbeat of the loop.",
            "pause": 0.35,
        },
        # Chapter 3: Watching the Loss Collapse
        {
            "id": "c3_3a_axes",
            "narration": "Now watch the loss curve as our four line heartbeat cycles fifty times on the exact same batch.",
            "pause": 0.25,
        },
        {
            "id": "c3_3b_descent",
            "narration": "Starting from our uniform baseline of ten point eight two, each update carves the loss steeply downward.",
            "pause": 0.30,
        },
        {
            "id": "c3_3c_memorized",
            "narration": "Within fifty steps the loss collapses near zero, meaning the model has completely memorized every target token in the batch.",
            "pause": 0.35,
        },
        # Chapter 4: Green Light to Scale Up
        {
            "id": "c3_4a_verified",
            "narration": "That single batch overfit proves our forward pass, autograd graph, and AdamW optimizer all work in harmony.",
            "pause": 0.25,
        },
        {
            "id": "c3_4b_next",
            "narration": "With the engine verified on one batch, we are ready to plug in a real data loader and train GPT two at scale.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Why Overfit One Batch First
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Overfit One Batch First",
            "Memorizing one fixed (4, 32) batch is the fastest sanity check for a neural net.",
            slug="ch1_fixed",
        ):
            with self.microbeat("c3_1a_fixed"):
                hdr = MathTex(r"\text{Overfit One Batch: } (x, y) \in \mathbb{Z}^{4 \times 32}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.26, lo=0.22, hi=0.50))
                self.set_shape_badge(
                    r"\text{lr} = 3\times 10^{-4},\; \mathcal{L}_0 \approx 10.82",
                    color=C_GREY,
                    run_time=self.cue_time(0.18, lo=0.18, hi=0.35),
                )

                batch_box = make_gate_box(r"(x, y)", r"\text{fixed } (4, 32)", color=C_BLUE, width=2.20, height=1.05).move_to([-4.25, 0.20, 0.0])
                model_box = make_gate_box(r"\text{GPT}", r"\text{parameters } \theta", color=C_TEAL, width=2.35, height=1.12).move_to([-0.35, 0.20, 0.0])
                loss_box = make_gate_box(r"\mathcal{L}_0 \approx 10.82", r"\text{step } 0", color=C_GOLD, width=2.35, height=1.05).move_to([3.75, 0.20, 0.0])
                a_bm = Arrow(batch_box.get_right(), model_box.get_left(), buff=0.14, color=C_SILVER, stroke_width=2.0)
                a_ml = Arrow(model_box.get_right(), loss_box.get_left(), buff=0.14, color=C_SILVER, stroke_width=2.0)

                self.play(
                    FadeIn(batch_box, shift=RIGHT * 0.12),
                    GrowArrow(a_bm),
                    FadeIn(model_box, shift=RIGHT * 0.12),
                    GrowArrow(a_ml),
                    FadeIn(loss_box, shift=RIGHT * 0.12),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("c3_1b_adamw"):
                opt_box = make_gate_box(r"\text{AdamW}", r"\text{lr} = 3\times 10^{-4}", color=C_GREEN, width=2.55, height=0.95)
                opt_box.move_to([-0.35, -1.85, 0.0])
                a_opt = Arrow(opt_box.get_top(), model_box.get_bottom(), buff=0.12, color=C_GREEN, stroke_width=2.2)

                self.play(
                    FadeIn(opt_box, shift=UP * 0.14),
                    GrowArrow(a_opt),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("c3_1c_goal"):
                goal_txt = MathTex(r"10.82 \;\longrightarrow\; 0.00 \quad (\text{single batch sanity test})", font_size=26, color=C_YELLOW)
                goal_txt.move_to([0.0, 2.05, 0.0])
                self.play(
                    Write(goal_txt),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.75),
                    rate_func=smooth,
                )
                ch1_grp = VGroup(batch_box, model_box, loss_box, a_bm, a_ml, opt_box, a_opt, goal_txt)

        # -------------------------------------------------------------------
        # CHAPTER 2: The Four-Line Training Heartbeat
        # -------------------------------------------------------------------
        with self.chapter(
            "The Four-Line Training Heartbeat",
            "zero_grad -> forward -> backward -> step forms the canonical PyTorch loop.",
            slug="ch2_heartbeat",
        ):
            with self.microbeat("c3_2a_zero"):
                hdr2 = MathTex(r"\text{The 4-Line PyTorch Training Loop}", font_size=33, color=C_TEAL)
                self.play(FadeOut(ch1_grp), run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                n1 = make_gate_box(r"\text{1. optimizer.zero\_grad()}", r"\theta.\text{grad} \leftarrow 0", color=C_RED, width=3.65, height=0.96)
                n2 = make_gate_box(r"\text{2. logits, loss = model}(x, y)", r"\text{forward pass}", color=C_BLUE, width=3.65, height=0.96)
                n3 = make_gate_box(r"\text{3. loss.backward()}", r"\text{compute } \nabla_\theta \mathcal{L}", color=C_PURPLE, width=3.65, height=0.96)
                n4 = make_gate_box(r"\text{4. optimizer.step()}", r"\theta \leftarrow \theta - \eta \cdot \text{adamw}(g)", color=C_GREEN, width=3.65, height=0.96)

                n1.move_to([-2.70, 1.25, 0.0])
                n2.move_to([2.70, 1.25, 0.0])
                n3.move_to([2.70, -1.25, 0.0])
                n4.move_to([-2.70, -1.25, 0.0])

                hi1 = SurroundingRectangle(n1, color=C_YELLOW, buff=0.07, stroke_width=2.0)
                self.play(
                    FadeIn(n1, shift=DOWN * 0.12),
                    Create(hi1),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("c3_2b_fwd"):
                e12 = Arrow(n1.get_right(), n2.get_left(), buff=0.14, color=C_SILVER, stroke_width=2.2)
                hi2 = SurroundingRectangle(n2, color=C_YELLOW, buff=0.07, stroke_width=2.0)
                self.play(
                    FadeOut(hi1),
                    GrowArrow(e12),
                    FadeIn(n2, shift=RIGHT * 0.12),
                    Create(hi2),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("c3_2c_bwd"):
                e23 = Arrow(n2.get_bottom(), n3.get_top(), buff=0.14, color=C_SILVER, stroke_width=2.2)
                hi3 = SurroundingRectangle(n3, color=C_YELLOW, buff=0.07, stroke_width=2.0)
                self.play(
                    FadeOut(hi2),
                    GrowArrow(e23),
                    FadeIn(n3, shift=DOWN * 0.12),
                    Create(hi3),
                    run_time=self.cue_time(0.75, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("c3_2d_step"):
                e34 = Arrow(n3.get_left(), n4.get_right(), buff=0.14, color=C_SILVER, stroke_width=2.2)
                e41 = Arrow(n4.get_top(), n1.get_bottom(), buff=0.14, color=C_GREEN, stroke_width=2.2)
                hi4 = SurroundingRectangle(n4, color=C_YELLOW, buff=0.07, stroke_width=2.0)
                self.play(
                    FadeOut(hi3),
                    GrowArrow(e34),
                    FadeIn(n4, shift=LEFT * 0.12),
                    Create(hi4),
                    GrowArrow(e41),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.85),
                    rate_func=smooth,
                )
                ring_grp = VGroup(n1, n2, n3, n4, e12, e23, e34, e41)

        # -------------------------------------------------------------------
        # CHAPTER 3: Watching the Loss Collapse
        # -------------------------------------------------------------------
        with self.chapter(
            "Watching the Loss Collapse",
            "50 AdamW steps drive single-batch loss from 10.82 straight down near 0.00.",
            slug="ch3_collapse",
        ):
            with self.microbeat("c3_3a_axes"):
                hdr3 = MathTex(r"\text{Single-Batch Loss: } 10.82 \;\longrightarrow\; 0.00", font_size=33, color=C_GREEN)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                # Shrink & dock the 4-line heartbeat onto the left side
                ax = Axes(
                    x_range=[0, 52, 10],
                    y_range=[0, 12.2, 2],
                    x_length=6.4,
                    y_length=4.4,
                    axis_config={"color": C_SILVER, "stroke_width": 1.6, "include_tip": False},
                )
                ax.move_to([2.45, -0.15, 0.0])
                x_lbl = MathTex(r"\text{step}", font_size=21, color=C_SILVER).next_to(ax.x_axis, DOWN, buff=0.16)
                y_lbl = MathTex(r"\mathcal{L}", font_size=23, color=C_GREEN).next_to(ax.y_axis, UP, buff=0.12)

                init_line = DashedLine(
                    ax.c2p(0, 10.82),
                    ax.c2p(50, 10.82),
                    color=C_GREY,
                    stroke_width=1.4,
                    dash_length=0.10,
                )
                init_tag = MathTex(r"10.82", font_size=20, color=C_GREY).next_to(init_line, RIGHT, buff=0.10)

                self.play(
                    FadeOut(hi4),
                    ring_grp.animate.scale(0.46).move_to([-3.95, 0.05, 0.0]),
                    Create(ax),
                    FadeIn(x_lbl),
                    FadeIn(y_lbl),
                    Create(init_line),
                    FadeIn(init_tag),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("c3_3b_descent"):
                # Smooth exponential-like overfitting curve from 10.82 -> ~0.004
                def loss_fn(s: float) -> float:
                    return 10.82 * math.exp(-0.135 * s) + 0.004

                curve_mid = ax.plot(loss_fn, x_range=[0, 28], color=C_GREEN, stroke_width=3.0)
                dot0 = Dot(ax.c2p(0, loss_fn(0)), color=C_YELLOW, radius=0.08)
                dot_mid = Dot(ax.c2p(28, loss_fn(28)), color=C_YELLOW, radius=0.08)
                self.play(
                    FadeIn(dot0),
                    Create(curve_mid),
                    dot0.animate.move_to(dot_mid.get_center()),
                    ShowPassingFlash(e41.copy().set_color(C_YELLOW).set_stroke(width=3.4), time_width=0.5),
                    run_time=self.cue_time(0.80, lo=0.40, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("c3_3c_memorized"):
                curve_end = ax.plot(loss_fn, x_range=[28, 50], color=C_GREEN, stroke_width=3.0)
                end_pt = ax.c2p(50, loss_fn(50))
                end_badge = _cell(r"\mathcal{L}_{50} \approx 0.004", 2.30, 0.52, C_YELLOW, fill_t=1.0, text_color=BLACK, font_size=22)
                end_badge.move_to(end_pt + UP * 0.72 + LEFT * 0.70)
                end_arr = Arrow(end_badge.get_bottom(), end_pt + UP * 0.08, buff=0.06, color=C_YELLOW, stroke_width=1.8)

                self.play(
                    Create(curve_end),
                    dot0.animate.move_to(end_pt),
                    FadeIn(end_badge, shift=DOWN * 0.10),
                    GrowArrow(end_arr),
                    run_time=self.cue_time(0.78, lo=0.35, hi=1.90),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Green Light to Scale Up
        # -------------------------------------------------------------------
        with self.chapter(
            "Green Light to Scale Up",
            "Overfitting one batch proves forward, backward, and AdamW work before scaling up.",
            slug="ch4_verified",
        ):
            with self.microbeat("c3_4a_verified"):
                checks = VGroup(
                    _cell(r"\text{Forward wiring} \;\checkmark", 3.45, 0.46, C_GREEN, fill_t=0.18, text_color=C_GREEN, font_size=20),
                    _cell(r"\text{Autograd flow} \;\checkmark", 3.45, 0.46, C_GREEN, fill_t=0.18, text_color=C_GREEN, font_size=20),
                    _cell(r"\text{AdamW updates} \;\checkmark", 3.45, 0.46, C_GREEN, fill_t=0.18, text_color=C_GREEN, font_size=20),
                ).arrange(DOWN, buff=0.14).move_to([-3.95, -2.18, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=RIGHT * 0.12) for c in checks], lag_ratio=0.18),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("c3_4b_next"):
                self.set_shape_badge(
                    r"\text{Engine verified} \;\longrightarrow\; \text{DataLoaderLite}",
                    color=C_GREEN,
                    run_time=self.cue_time(0.24, lo=0.20, hi=0.40),
                )
                final_frame = SurroundingRectangle(checks, color=C_GREEN, buff=0.14, stroke_width=1.8)
                self.play(
                    Create(final_frame),
                    run_time=self.cue_time(0.68, lo=0.35, hi=1.40),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
