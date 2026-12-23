"""Track 1 (v11) Part B — Era 2: FlexAttention, Value Embeddings, FP8 & Merging (Manim CE 0.22.1).

Six Grant Sanderson 3b1b explainer scenes matching steps/v11.py Part B (b1-b6):
  - Step11B1 (11:b1): Document-Boundary & Sliding-Window Causal Mask (FlexAttention)
  - Step11B2 (11:b2): Attention Window Warmup Schedule (128 -> 1792)
  - Step11B3 (11:b3): U-Net Value Embeddings (v = v + ve_gate * ve(idx))
  - Step11B4 (11:b4): Sparse Value Embeddings & Long-Short Alternating Windows
  - Step11B5 (11:b5): FP8 Delayed-Scale lm_head Quantization & Offset Logits
  - Step11B6 (11:b6): Merged QKV Projection & Batched Muon Orthogonalization
"""
from __future__ import annotations

import math
import numpy as np
from manim import (
    BLACK,
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UL,
    UP,
    UR,
    Arrow,
    Axes,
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
    SurroundingRectangle,
    VGroup,
    ValueTracker,
    Write,
    always_redraw,
    smooth,
)

from style_3b1b import (
    AttentionGrid,
    BeatScene,
    C_BLUE,
    C_BLUE_D,
    C_CELL_BG,
    C_DIM,
    C_GOLD,
    C_GOLD_D,
    C_GREEN,
    C_GREEN_D,
    C_GREY,
    C_PURPLE,
    C_PURPLE_D,
    C_RED,
    C_RED_D,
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
    make_vector_column,
)


def _formula_box(
    tex: str,
    color: str = C_TEAL,
    font_size: int = 24,
    pad_x: float = 0.40,
    pad_y: float = 0.24,
    fill_alpha: float = 0.12,
    text_color: str | None = None,
) -> VGroup:
    """Sharp-corner 3b1b formula callout with unified MathTex typography."""
    lbl = MathTex(tex, font_size=font_size, color=text_color or color)
    box = Rectangle(
        width=lbl.width + pad_x,
        height=lbl.height + pad_y,
        fill_color=lerp_hex("#000000", color, fill_alpha),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    lbl.move_to(box.get_center())
    g = VGroup(box, lbl)
    g.box = box
    g.label = lbl
    return g


def _bar_compare(
    left_label: str,
    left_val: float,
    left_tex: str,
    left_color: str,
    right_label: str,
    right_val: float,
    right_tex: str,
    right_color: str,
    max_val: float,
    max_h: float = 2.60,
    bar_w: float = 1.25,
    gap: float = 1.60,
    center: tuple[float, float, float] = (0.0, -0.30, 0.0),
) -> VGroup:
    """Two-bar sharp-corner wall-clock or metric comparison chart."""
    cx, cy, _ = center
    base_y = cy - max_h / 2.0
    h_l = max(0.22, (left_val / max_val) * max_h)
    h_r = max(0.22, (right_val / max_val) * max_h)

    xl = cx - (bar_w / 2.0 + gap / 2.0)
    xr = cx + (bar_w / 2.0 + gap / 2.0)

    baseline = Line([xl - bar_w * 0.85, base_y, 0.0], [xr + bar_w * 0.85, base_y, 0.0], color=C_DIM, stroke_width=1.6)
    b_l = Rectangle(
        width=bar_w,
        height=h_l,
        fill_color=lerp_hex("#000000", left_color, 0.35),
        fill_opacity=1.0,
        stroke_color=left_color,
        stroke_width=1.8,
    ).move_to([xl, base_y + h_l / 2.0, 0.0])
    b_r = Rectangle(
        width=bar_w,
        height=h_r,
        fill_color=lerp_hex("#000000", right_color, 0.42),
        fill_opacity=1.0,
        stroke_color=right_color,
        stroke_width=2.0,
    ).move_to([xr, base_y + h_r / 2.0, 0.0])

    vl = MathTex(left_tex, font_size=26, color=left_color).next_to(b_l, UP, buff=0.14)
    vr = MathTex(right_tex, font_size=26, color=right_color).next_to(b_r, UP, buff=0.14)
    ll = MathTex(left_label, font_size=21, color=C_SILVER).next_to(b_l, DOWN, buff=0.18)
    lr = MathTex(right_label, font_size=21, color=C_WHITE).next_to(b_r, DOWN, buff=0.18)

    g = VGroup(baseline, b_l, b_r, vl, vr, ll, lr)
    g.baseline = baseline
    g.bars = VGroup(b_l, b_r)
    g.values = VGroup(vl, vr)
    g.labels = VGroup(ll, lr)
    return g


# ===========================================================================
# 11:b1 — Document-Boundary & Sliding-Window Causal Mask (FlexAttention)
# ===========================================================================
class Step11B1(BeatScene):
    step_id = "13:b1"
    step_title = "Document-Boundary & Sliding-Window Causal Mask"

    NARRATION = [
        # Chapter 1: Packed Document Stream & Cumsum IDs
        {
            "id": "b1_1a_pack",
            "narration": "To train efficiently at sixty four thousand token context, we pack multiple documents back to back into one continuous token stream.",
            "pause": 0.25,
        },
        {
            "id": "b1_1b_eos",
            "narration": "Every new document begins with a special end of sequence token, here token zero at index zero and index six.",
            "pause": 0.25,
        },
        {
            "id": "b1_1c_cumsum",
            "narration": "Taking a cumulative sum over that boundary flag assigns every token its exact document identifier in one vectorized pass.",
            "pause": 0.35,
        },
        # Chapter 2: Causal Mask vs Cross-Document Leakage
        {
            "id": "b1_2a_grid",
            "narration": "Now lift that ten token stream onto a ten by ten attention matrix where rows are queries and columns are keys.",
            "pause": 0.25,
        },
        {
            "id": "b1_2b_causal",
            "narration": "Standard causal masking keeps the entire lower triangle where the query index is greater than or equal to the key index.",
            "pause": 0.25,
        },
        {
            "id": "b1_2c_leak",
            "narration": "Notice the red rectangle in the bottom left where document two tokens illegally attend across the boundary into document one.",
            "pause": 0.35,
        },
        # Chapter 3: Intersecting Document Isolation & Sliding Window
        {
            "id": "b1_3a_samedoc",
            "narration": "Intersecting with same document equality wipes out that red cross document block and isolates each document on the diagonal.",
            "pause": 0.25,
        },
        {
            "id": "b1_3b_window",
            "narration": "Next, a sliding window of size three checks that the lag between query and key stays strictly below three.",
            "pause": 0.25,
        },
        {
            "id": "b1_3c_band",
            "narration": "Older tokens inside the same document drop away, carving a thin causal ribbon that resets cleanly at every document boundary.",
            "pause": 0.25,
        },
        {
            "id": "b1_3d_intersect",
            "narration": "Combining causal, same document, and in window with logical and produces the exact boolean attention mask in three lines of code.",
            "pause": 0.35,
        },
        # Chapter 4: FlexAttention 64K Block Sparsity & Record #12
        {
            "id": "b1_4a_tiles",
            "narration": "At sixty four thousand tokens, FlexAttention partitions the huge attention matrix into coarse one hundred twenty eight token tiles.",
            "pause": 0.25,
        },
        {
            "id": "b1_4b_skip",
            "narration": "Because almost every off band and cross document tile is completely empty, the kernel skips them entirely without wasting compute.",
            "pause": 0.25,
        },
        {
            "id": "b1_4c_record",
            "narration": "This block sparse mask drove speedrun record twelve, cutting training time from seven point two minutes down to five point zero three minutes.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        toks = [0, 5, 6, 7, 8, 9, 0, 11, 12, 13]
        eos_flags = [1 if t == 0 else 0 for t in toks]
        doc_ids = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2]
        n = len(toks)

        # -------------------------------------------------------------------
        # CHAPTER 1: Packed Document Stream & Cumsum IDs
        # -------------------------------------------------------------------
        with self.chapter(
            "Packed Document Stream",
            "docs = (tokens == eos_id).cumsum(0) tags each document in O(T).",
            slug="ch1_cumsum",
        ):
            with self.microbeat("b1_1a_pack"):
                hdr = MathTex(r"\text{Packed Stream \& Document IDs}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.22, hi=0.45))
                self.set_shape_badge(r"T = 10,\ \text{eos\_id} = 0", color=C_GREY, run_time=0.20)

                cw, ch, gap = 0.88, 0.56, 0.08
                row_y_tok = 1.45
                row_y_flag = 0.20
                row_y_doc = -1.05
                x0 = -((n - 1) / 2.0) * (cw + gap) + 0.72

                tok_cells = VGroup()
                idx_labels = VGroup()
                tok_rects = []
                tok_nums = []
                for i, tv in enumerate(toks):
                    cx = x0 + i * (cw + gap)
                    r = Rectangle(
                        width=cw,
                        height=ch,
                        fill_color=C_CELL_BG,
                        fill_opacity=1.0,
                        stroke_color=C_BLUE,
                        stroke_width=1.4,
                    ).move_to([cx, row_y_tok, 0.0])
                    num = MathTex(str(tv), font_size=24, color=C_WHITE).move_to(r)
                    idx_lbl = MathTex(str(i), font_size=18, color=C_GREY).next_to(r, UP, buff=0.14)
                    tok_rects.append(r)
                    tok_nums.append(num)
                    tok_cells.add(VGroup(r, num))
                    idx_labels.add(idx_lbl)

                lbl_tok = MathTex(r"\text{tokens}", font_size=23, color=C_BLUE)
                lbl_tok.next_to(tok_cells, LEFT, buff=0.32)

                self.play(
                    FadeIn(lbl_tok),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.12) for c in tok_cells], lag_ratio=0.07),
                    LaggedStart(*[FadeIn(il) for il in idx_labels], lag_ratio=0.05),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b1_1b_eos"):
                flag_cells = VGroup()
                eos_highlights = []
                for i, fv in enumerate(eos_flags):
                    cx = x0 + i * (cw + gap)
                    is_eos = fv == 1
                    r = Rectangle(
                        width=cw,
                        height=ch,
                        fill_color=C_YELLOW if is_eos else C_CELL_BG,
                        fill_opacity=1.0,
                        stroke_color=C_YELLOW if is_eos else C_DIM,
                        stroke_width=1.8 if is_eos else 1.0,
                    ).move_to([cx, row_y_flag, 0.0])
                    txt = MathTex(str(fv), font_size=24, color=BLACK if is_eos else C_GREY).move_to(r)
                    flag_cells.add(VGroup(r, txt))
                    if is_eos:
                        eos_highlights.append(
                            tok_rects[i].animate.set_fill(C_YELLOW, opacity=1.0).set_stroke(C_YELLOW, width=2.0)
                        )
                        eos_highlights.append(tok_nums[i].animate.set_color(BLACK))

                lbl_flag = MathTex(r"\text{tok} == 0", font_size=22, color=C_YELLOW)
                lbl_flag.next_to(flag_cells, LEFT, buff=0.30)

                eos_tag0 = MathTex(r"\langle\text{eos}\rangle", font_size=19, color=C_YELLOW).next_to(idx_labels[0], UP, buff=0.06)
                eos_tag6 = MathTex(r"\langle\text{eos}\rangle", font_size=19, color=C_YELLOW).next_to(idx_labels[6], UP, buff=0.06)

                self.play(
                    *eos_highlights,
                    FadeIn(eos_tag0, eos_tag6),
                    FadeIn(lbl_flag),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.12) for c in flag_cells], lag_ratio=0.06),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b1_1c_cumsum"):
                doc_cells = VGroup()
                for i, dv in enumerate(doc_ids):
                    cx = x0 + i * (cw + gap)
                    col = C_BLUE if dv == 1 else C_TEAL
                    r = Rectangle(
                        width=cw,
                        height=ch,
                        fill_color=lerp_hex("#000000", col, 0.28),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.6,
                    ).move_to([cx, row_y_doc, 0.0])
                    txt = MathTex(str(dv), font_size=25, color=C_WHITE).move_to(r)
                    doc_cells.add(VGroup(r, txt))

                lbl_doc = MathTex(r"\text{docs}", font_size=23, color=C_TEAL)
                lbl_doc.next_to(doc_cells, LEFT, buff=0.32)

                split_x = 0.5 * (tok_rects[5].get_right()[0] + tok_rects[6].get_left()[0])
                boundary_line = DashedLine(
                    [split_x, row_y_tok + 0.50, 0.0],
                    [split_x, row_y_doc - 0.55, 0.0],
                    color=C_YELLOW,
                    stroke_width=2.0,
                )
                doc1_tag = MathTex(r"\text{Doc } 1\ (0..5)", font_size=21, color=C_BLUE)
                doc1_tag.move_to([0.5 * (tok_rects[0].get_left()[0] + tok_rects[5].get_right()[0]), row_y_doc - 0.72, 0.0])
                doc2_tag = MathTex(r"\text{Doc } 2\ (6..9)", font_size=21, color=C_TEAL)
                doc2_tag.move_to([0.5 * (tok_rects[6].get_left()[0] + tok_rects[9].get_right()[0]), row_y_doc - 0.72, 0.0])
                eq_cs = _formula_box(r"\text{docs} = (\text{tokens} == \text{eos\_id}).\text{cumsum}(0)", color=C_TEAL, font_size=23)
                eq_cs.move_to([0.0, -2.55, 0.0])

                self.play(
                    FadeIn(lbl_doc),
                    LaggedStart(*[FadeIn(c, shift=RIGHT * 0.10) for c in doc_cells], lag_ratio=0.08),
                    Create(boundary_line),
                    FadeIn(doc1_tag, doc2_tag, eq_cs),
                    run_time=self.cue_time(0.80, lo=0.50, hi=2.20),
                    rate_func=smooth,
                )

            ch1_group = VGroup(
                tok_cells, idx_labels, lbl_tok, eos_tag0, eos_tag6,
                flag_cells, lbl_flag, doc_cells, lbl_doc,
                boundary_line, doc1_tag, doc2_tag, eq_cs,
            )

        # -------------------------------------------------------------------
        # CHAPTER 2: Causal Mask vs Cross-Document Leakage
        # -------------------------------------------------------------------
        with self.chapter(
            "Causal Mask & Leakage",
            "Plain causal masking lets Doc 2 attend backward into Doc 1.",
            slug="ch2_causal",
        ):
            with self.microbeat("b1_2a_grid"):
                hdr2 = MathTex(r"\text{10} \times \text{10 Attention Mask Matrix}", font_size=34, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.20, hi=0.42))
                self.set_shape_badge(r"M \in \{\text{False}, \text{True}\}^{10 \times 10}", color=C_GREY, run_time=0.18)

                grid = AttentionGrid(n=10, cell_w=0.40, cell_h=0.40, gap=0.04, stroke_color=C_DIM)
                grid.move_to([-2.35, -0.25, 0.0])

                q_labels = VGroup()
                k_labels = VGroup()
                for i in range(n):
                    col = C_BLUE if doc_ids[i] == 1 else C_TEAL
                    ql = MathTex(str(i), font_size=17, color=col).next_to(grid.rects[i][0], LEFT, buff=0.22)
                    kl = MathTex(str(i), font_size=17, color=col).next_to(grid.rects[0][i], UP, buff=0.16)
                    q_labels.add(ql)
                    k_labels.add(kl)

                q_axis = MathTex(r"q", font_size=24, color=C_SILVER).next_to(q_labels, LEFT, buff=0.18)
                k_axis = MathTex(r"k", font_size=24, color=C_SILVER).next_to(k_labels, UP, buff=0.10)

                # Dashed doc boundary lines on the grid between index 5 and 6
                gx_mid = 0.5 * (grid.rects[0][5].get_right()[0] + grid.rects[0][6].get_left()[0])
                gy_mid = 0.5 * (grid.rects[5][0].get_bottom()[1] + grid.rects[6][0].get_top()[1])
                v_split = DashedLine(
                    [gx_mid, grid.rects[0][0].get_top()[1] + 0.08, 0.0],
                    [gx_mid, grid.rects[9][0].get_bottom()[1] - 0.08, 0.0],
                    color=C_YELLOW,
                    stroke_width=1.6,
                )
                h_split = DashedLine(
                    [grid.rects[0][0].get_left()[0] - 0.08, gy_mid, 0.0],
                    [grid.rects[0][9].get_right()[0] + 0.08, gy_mid, 0.0],
                    color=C_YELLOW,
                    stroke_width=1.6,
                )

                self.play(
                    FadeOut(ch1_group),
                    FadeIn(grid, q_labels, k_labels, q_axis, k_axis),
                    Create(v_split),
                    Create(h_split),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b1_2b_causal"):
                eq_causal = _formula_box(r"\text{causal}:\ q \ge k", color=C_BLUE, font_size=24)
                eq_causal.move_to([3.35, 1.55, 0.0])

                causal_anims = []
                for r in range(n):
                    for c in range(n):
                        if r >= c:
                            col = C_BLUE if doc_ids[r] == 1 else C_TEAL
                            causal_anims.append(
                                grid.rects[r][c].animate.set_fill(lerp_hex("#000000", col, 0.42), opacity=1.0).set_stroke(col, width=1.1)
                            )
                        else:
                            causal_anims.append(
                                grid.rects[r][c].animate.set_fill("#06090D", opacity=1.0).set_stroke("#181E27", width=0.6)
                            )

                self.play(
                    FadeIn(eq_causal, shift=LEFT * 0.15),
                    *causal_anims,
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b1_2c_leak"):
                leak_anims = []
                leak_cells = VGroup()
                for r in range(6, 10):
                    for c in range(0, 6):
                        leak_cells.add(grid.rects[r][c])
                        leak_anims.append(
                            grid.rects[r][c].animate.set_fill(lerp_hex("#000000", C_RED, 0.52), opacity=1.0).set_stroke(C_RED, width=1.3)
                        )
                leak_box = SurroundingRectangle(leak_cells, color=C_RED, buff=0.05, stroke_width=2.4)
                leak_note = _formula_box(
                    r"\text{Cross-doc leak: Doc } 2 \to \text{Doc } 1",
                    color=C_RED,
                    font_size=21,
                ).move_to([3.35, 0.55, 0.0])

                self.play(
                    *leak_anims,
                    Create(leak_box),
                    FadeIn(leak_note, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Intersecting Document Isolation & Sliding Window
        # -------------------------------------------------------------------
        with self.chapter(
            "Doc Isolation & Sliding Window",
            "mask = (q >= k) & (docs[q] == docs[k]) & ((q - k) < W).",
            slug="ch3_window",
        ):
            with self.microbeat("b1_3a_samedoc"):
                eq_same = _formula_box(r"\text{same\_doc}:\ \text{docs}[q] == \text{docs}[k]", color=C_TEAL, font_size=22)
                eq_same.move_to([3.35, 0.55, 0.0])

                clear_leak = []
                for r in range(6, 10):
                    for c in range(0, 6):
                        clear_leak.append(
                            grid.rects[r][c].animate.set_fill("#06090D", opacity=1.0).set_stroke("#181E27", width=0.6)
                        )

                self.play(
                    FadeOut(leak_box, leak_note),
                    FadeIn(eq_same, shift=LEFT * 0.12),
                    *clear_leak,
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b1_3b_window"):
                eq_win = _formula_box(r"\text{in\_window}:\ (q - k) < 3", color=C_GOLD, font_size=23)
                eq_win.move_to([3.35, -0.45, 0.0])

                # Highlight row q=4 to illustrate lag q-k < 3
                row4_box = SurroundingRectangle(
                    VGroup(*grid.rects[4][:5]),
                    color=C_GOLD,
                    buff=0.04,
                    stroke_width=2.0,
                )
                lag_marks = VGroup()
                for c in range(5):
                    lag = 4 - c
                    col = C_GREEN if lag < 3 else C_RED
                    m = MathTex(str(lag), font_size=17, color=col).move_to(grid.cell_center(4, c))
                    lag_marks.add(m)

                self.play(
                    FadeIn(eq_win, shift=LEFT * 0.12),
                    Create(row4_box),
                    FadeIn(lag_marks),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b1_3c_band"):
                band_anims = []
                for r in range(n):
                    for c in range(n):
                        same = doc_ids[r] == doc_ids[c]
                        causal = r >= c
                        in_w = (r - c) < 3
                        if causal and same and in_w:
                            col = C_BLUE if doc_ids[r] == 1 else C_TEAL
                            band_anims.append(
                                grid.rects[r][c].animate.set_fill(lerp_hex("#000000", col, 0.58), opacity=1.0).set_stroke(col, width=1.4)
                            )
                        elif causal and same and not in_w:
                            band_anims.append(
                                grid.rects[r][c].animate.set_fill("#090C11", opacity=1.0).set_stroke(C_DIM, width=0.6)
                            )

                self.play(
                    FadeOut(row4_box, lag_marks),
                    *band_anims,
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b1_3d_intersect"):
                eq_final = _formula_box(
                    r"M = \text{causal} \ \& \ \text{same\_doc} \ \& \ \text{in\_window}",
                    color=C_GREEN,
                    font_size=21,
                ).move_to([3.35, -1.65, 0.0])

                # Pinpoint check cells (4,2) active and (7,6) active
                hi_42 = SurroundingRectangle(grid.rects[4][2], color=C_YELLOW, buff=0.03, stroke_width=2.2)
                hi_76 = SurroundingRectangle(grid.rects[7][6], color=C_YELLOW, buff=0.03, stroke_width=2.2)
                chk_txt = MathTex(
                    r"M[4,2]=1,\ M[4,1]=0,\ M[7,6]=1,\ M[6,5]=0",
                    font_size=18,
                    color=C_SILVER,
                ).next_to(eq_final, DOWN, buff=0.22)

                self.play(
                    FadeIn(eq_final, shift=UP * 0.10),
                    Create(hi_42),
                    Create(hi_76),
                    FadeIn(chk_txt),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            ch23_group = VGroup(
                grid, q_labels, k_labels, q_axis, k_axis, v_split, h_split,
                eq_causal, eq_same, eq_win, eq_final, hi_42, hi_76, chk_txt,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: FlexAttention 64K Block Sparsity & Record #12
        # -------------------------------------------------------------------
        with self.chapter(
            "FlexAttention Block Sparsity",
            "128x128 tile skipping cuts training from 7.20m to 5.03m (Record #12).",
            slug="ch4_flex",
        ):
            with self.microbeat("b1_4a_tiles"):
                hdr4 = MathTex(r"\text{FlexAttention 64K Block-Sparse Tiles}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\text{tile} = 128 \times 128,\ T = 65536", color=C_GREY, run_time=0.18)

                tile_grid = AttentionGrid(n=8, cell_w=0.50, cell_h=0.50, gap=0.05, stroke_color=C_BLUE_D)
                tile_grid.move_to([-2.85, -0.25, 0.0])
                tile_caption = MathTex(r"64\text{K} \times 64\text{K} \text{ tiled by } 128 \times 128", font_size=21, color=C_SILVER)
                tile_caption.next_to(tile_grid, DOWN, buff=0.22)

                self.play(
                    FadeOut(ch23_group),
                    FadeIn(tile_grid, tile_caption),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("b1_4b_skip"):
                # Active diagonal tiles split cleanly across a doc boundary at tile 5
                active_tiles = {
                    (0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (3, 2), (3, 3), (4, 3), (4, 4),
                    (5, 5), (6, 5), (6, 6), (7, 6), (7, 7),
                }
                tile_anims = []
                for r in range(8):
                    for c in range(8):
                        if (r, c) in active_tiles:
                            col = C_TEAL if r < 5 else C_BLUE
                            tile_anims.append(
                                tile_grid.rects[r][c].animate.set_fill(lerp_hex("#000000", col, 0.62), opacity=1.0).set_stroke(col, width=1.6)
                            )
                        else:
                            tile_anims.append(
                                tile_grid.rects[r][c].animate.set_fill("#05070A", opacity=1.0).set_stroke("#181E27", width=0.6)
                            )

                skip_badge = _formula_box(
                    r"\text{Skip } 78\%\text{ empty tiles (zero FLOPs)}",
                    color=C_TEAL,
                    font_size=21,
                ).move_to([3.05, 1.75, 0.0])

                self.play(
                    *tile_anims,
                    FadeIn(skip_badge, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b1_4c_record"):
                bars = _bar_compare(
                    left_label=r"\text{Dense 1K}",
                    left_val=7.20,
                    left_tex=r"7.20\text{m}",
                    left_color=C_GREY,
                    right_label=r"\text{Flex 64K}",
                    right_val=5.03,
                    right_tex=r"5.03\text{m}",
                    right_color=C_GREEN,
                    max_val=7.8,
                    max_h=2.25,
                    bar_w=1.20,
                    gap=1.35,
                    center=(3.05, -0.55, 0.0),
                )
                rec_tag = MathTex(r"\text{Record \#12: } -30\%\text{ wall-clock}", font_size=22, color=C_GREEN)
                rec_tag.next_to(bars, DOWN, buff=0.22)

                self.play(
                    FadeIn(bars.baseline, bars.labels),
                    GrowFromEdge(bars.bars[0], DOWN),
                    GrowFromEdge(bars.bars[1], DOWN),
                    FadeIn(bars.values, rec_tag),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.10),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 11:b2 — Attention Window Warmup Schedule (128 -> 1792)
# ===========================================================================
class Step11B2(BeatScene):
    step_id = "13:b2"
    step_title = "Attention Window Warmup Schedule (128 -> 1792)"

    NARRATION = [
        # Chapter 1: Early Training Only Needs Local Context
        {
            "id": "b2_1a_early",
            "narration": "Early in language model pretraining, gradients mostly learn local word statistics and short syntactic patterns within the nearest one hundred twenty eight tokens.",
            "pause": 0.25,
        },
        {
            "id": "b2_1b_waste",
            "narration": "Paying for a full seventeen ninety two token window at step zero wastes thirteen extra attention tiles on weights that are still nearly uniform noise.",
            "pause": 0.25,
        },
        {
            "id": "b2_1c_idea",
            "narration": "Speedrun record thirteen solves this by starting with a tiny local window of one hundred twenty eight tokens and warming it up over training.",
            "pause": 0.35,
        },
        # Chapter 2: Continuous Linear Ramp
        {
            "id": "b2_2a_axes",
            "narration": "Plot training progress from zero to one on the horizontal axis against sliding window size from one hundred twenty eight to seventeen ninety two vertically.",
            "pause": 0.25,
        },
        {
            "id": "b2_2b_ramp",
            "narration": "First compute the clamped step fraction and interpolate linearly from the minimum window up to the maximum window.",
            "pause": 0.25,
        },
        {
            "id": "b2_2c_midpoint",
            "narration": "At the midpoint of training, that continuous ramp hits nine hundred sixty tokens, which lands exactly halfway between two hardware tiles.",
            "pause": 0.35,
        },
        # Chapter 3: Snapping to 128-Token FlexAttention Blocks
        {
            "id": "b2_3a_grid",
            "narration": "FlexAttention executes in fixed one hundred twenty eight token blocks, so any unaligned width forces partial masked tiles with wasted work.",
            "pause": 0.25,
        },
        {
            "id": "b2_3b_staircase",
            "narration": "Dividing the raw window by one hundred twenty eight, rounding to the nearest integer block count, and multiplying back produces a clean staircase.",
            "pause": 0.25,
        },
        {
            "id": "b2_3c_clamp",
            "narration": "Clamping the snapped result between one hundred twenty eight and seventeen ninety two guarantees a monotonic schedule aligned to every block boundary.",
            "pause": 0.35,
        },
        # Chapter 4: Widening Attention Band & Record #13
        {
            "id": "b2_4a_sweep",
            "narration": "Watch the active diagonal band widen step by step from one tile at the start through eight tiles at midpoint to all fourteen tiles at the finish.",
            "pause": 0.25,
        },
        {
            "id": "b2_4b_flops",
            "narration": "Because the average window width over the entire run is just over half the maximum, attention compute drops dramatically without hurting final loss.",
            "pause": 0.25,
        },
        {
            "id": "b2_4c_record",
            "narration": "With just four lines of scheduling math, record thirteen trimmed total training time from five point zero three minutes down to four point six six minutes.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Early Training Only Needs Local Context
        # -------------------------------------------------------------------
        with self.chapter(
            "Local Context Early",
            "Early steps learn short-range syntax; distant tiles waste FLOPs.",
            slug="ch1_local",
        ):
            with self.microbeat("b2_1a_early"):
                hdr = MathTex(r"\text{Early Training: Local Context Dominates}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"W_{\min} = 128,\ W_{\max} = 1792", color=C_GREY, run_time=0.18)

                # 14 tile bars showing attention energy concentrated in tile 0 (0..128)
                n_tiles = 14
                bw, gap = 0.62, 0.08
                total_w = n_tiles * bw + (n_tiles - 1) * gap
                x0 = -total_w / 2.0 + bw / 2.0
                base_y = -1.65

                energies = [2.40, 0.42, 0.22, 0.16, 0.13, 0.12, 0.11, 0.11, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10]
                baseline = Line([x0 - 0.5, base_y, 0.0], [x0 + total_w - bw + 0.5, base_y, 0.0], color=C_DIM, stroke_width=1.6)
                tile_bars = VGroup()
                tile_nums = VGroup()
                for i, h in enumerate(energies):
                    cx = x0 + i * (bw + gap)
                    col = C_TEAL if i == 0 else C_BLUE_D
                    bar = Rectangle(
                        width=bw,
                        height=h,
                        fill_color=lerp_hex("#000000", col, 0.65 if i == 0 else 0.30),
                        fill_opacity=1.0,
                        stroke_color=C_TEAL if i == 0 else C_DIM,
                        stroke_width=1.8 if i == 0 else 1.0,
                    ).move_to([cx, base_y + h / 2.0, 0.0])
                    tile_bars.add(bar)
                    if i in (0, 3, 7, 13):
                        lbl = MathTex(str((i + 1) * 128), font_size=18, color=C_TEAL if i == 0 else C_GREY)
                        lbl.next_to(bar, DOWN, buff=0.16)
                        tile_nums.add(lbl)

                lag_lbl = MathTex(r"\text{Token lag } (q - k) \text{ in } 128\text{-token tiles}", font_size=21, color=C_SILVER)
                lag_lbl.move_to([0.0, -2.50, 0.0])
                local_tag = MathTex(r"\text{Tile 1 } (0..128)", font_size=21, color=C_TEAL)
                local_tag.next_to(tile_bars[0], UP, buff=0.16)

                self.play(
                    Create(baseline),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in tile_bars], lag_ratio=0.05),
                    FadeIn(tile_nums, lag_lbl, local_tag),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b2_1b_waste"):
                waste_group = VGroup(*tile_bars[1:])
                waste_box = SurroundingRectangle(waste_group, color=C_RED, buff=0.10, stroke_width=1.8)
                waste_lbl = _formula_box(
                    r"13 \text{ distant tiles: wasted FLOPs at step } 0",
                    color=C_RED,
                    font_size=22,
                ).next_to(waste_box, UP, buff=0.42)

                self.play(
                    *[b.animate.set_fill(lerp_hex("#000000", C_RED, 0.28), opacity=1.0).set_stroke(C_RED, width=1.1) for b in tile_bars[1:]],
                    Create(waste_box),
                    FadeIn(waste_lbl, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b2_1c_idea"):
                idea_box = _formula_box(
                    r"\text{Warmup schedule: } W(s):\ 128 \longrightarrow 1792\ (\text{step } 128)",
                    color=C_YELLOW,
                    font_size=24,
                    fill_alpha=0.14,
                ).move_to([1.25, 1.55, 0.0])
                self.play(
                    FadeIn(idea_box, shift=UP * 0.12),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            ch1_group = VGroup(baseline, tile_bars, tile_nums, lag_lbl, local_tag, waste_box, waste_lbl, idea_box)

        # -------------------------------------------------------------------
        # CHAPTER 2: Continuous Linear Ramp
        # -------------------------------------------------------------------
        with self.chapter(
            "Linear Window Ramp",
            "raw = 128 + frac * (1792 - 128) sweeps smoothly across training.",
            slug="ch2_ramp",
        ):
            with self.microbeat("b2_2a_axes"):
                hdr2 = MathTex(r"\text{Linear Warmup \& 128-Token Tile Snapping}", font_size=34, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.20, hi=0.42))

                axes = Axes(
                    x_range=[0.0, 1.05, 0.25],
                    y_range=[0, 1980, 256],
                    x_length=6.40,
                    y_length=4.55,
                    axis_config={"color": C_SILVER, "stroke_width": 1.6, "include_tip": False},
                ).move_to([-2.15, -0.35, 0.0])

                x_lbl = MathTex(r"\text{frac} = s / S", font_size=21, color=C_SILVER).next_to(axes.x_axis, DOWN, buff=0.38)
                y_lbl = MathTex(r"W", font_size=24, color=C_TEAL).next_to(axes.y_axis, UP, buff=0.10)

                x_ticks = VGroup()
                for xv, s in [(0.0, "0"), (0.5, "0.5"), (1.0, "1.0")]:
                    t = MathTex(s, font_size=18, color=C_GREY).next_to(axes.c2p(xv, 0), DOWN, buff=0.14)
                    x_ticks.add(t)
                y_ticks = VGroup()
                for yv in (128, 512, 1024, 1536, 1792):
                    t = MathTex(str(yv), font_size=17, color=C_GREY).next_to(axes.c2p(0, yv), LEFT, buff=0.14)
                    y_ticks.add(t)

                self.play(
                    FadeOut(ch1_group),
                    Create(axes),
                    FadeIn(x_lbl, y_lbl, x_ticks, y_ticks),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("b2_2b_ramp"):
                ramp_line = Line(
                    axes.c2p(0.0, 128),
                    axes.c2p(1.0, 1792),
                    color=C_BLUE,
                    stroke_width=3.0,
                )
                dot_start = Dot(axes.c2p(0.0, 128), radius=0.07, color=C_BLUE)
                dot_end = Dot(axes.c2p(1.0, 1792), radius=0.07, color=C_BLUE)

                eq_ramp = _formula_box(
                    r"\text{raw} = 128 + \text{frac}\cdot(1792 - 128)",
                    color=C_BLUE,
                    font_size=21,
                ).move_to([3.55, 1.55, 0.0])

                self.play(
                    FadeIn(dot_start, eq_ramp),
                    Create(ramp_line),
                    FadeIn(dot_end),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b2_2c_midpoint"):
                mid_pt = axes.c2p(0.5, 960)
                mid_dot = Dot(mid_pt, radius=0.09, color=C_RED)
                mid_v = DashedLine(axes.c2p(0.5, 0), mid_pt, color=C_RED, stroke_width=1.4)
                mid_h = DashedLine(axes.c2p(0, 960), mid_pt, color=C_RED, stroke_width=1.4)
                mid_box = _formula_box(
                    r"\text{frac}=0.5 \Rightarrow \text{raw}=960\ (7.5\text{ blocks})",
                    color=C_RED,
                    font_size=19,
                ).move_to([3.55, 0.55, 0.0])

                self.play(
                    Create(mid_v),
                    Create(mid_h),
                    FadeIn(mid_dot, mid_box),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Snapping to 128-Token FlexAttention Blocks
        # -------------------------------------------------------------------
        with self.chapter(
            "128-Token Block Snapping",
            "blocks = max(1, round(raw / 128)); W = clamp(blocks * 128, 128, 1792).",
            slug="ch3_snap",
        ):
            with self.microbeat("b2_3a_grid"):
                grid_lines = VGroup()
                for b in range(1, 15):
                    yv = b * 128
                    gl = DashedLine(
                        axes.c2p(0.0, yv),
                        axes.c2p(1.0, yv),
                        color=C_DIM,
                        stroke_width=0.9,
                    )
                    grid_lines.add(gl)

                tile_note = _formula_box(
                    r"\text{FlexAttention block size} = 128",
                    color=C_GOLD,
                    font_size=21,
                ).move_to([3.55, -0.35, 0.0])

                self.play(
                    LaggedStart(*[Create(g) for g in grid_lines], lag_ratio=0.04),
                    FadeIn(tile_note),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b2_3b_staircase"):
                # Exact staircase matching attention_window_schedule(s, 1000)
                stairs = VGroup()
                prev_w = None
                seg_start = 0.0
                steps = 200
                for k in range(steps + 1):
                    frac = k / steps
                    raw = 128 + frac * (1792 - 128)
                    w = min(1792, max(128, max(1, round(raw / 128.0)) * 128))
                    if prev_w is None:
                        prev_w = w
                        seg_start = frac
                    elif w != prev_w:
                        stairs.add(Line(axes.c2p(seg_start, prev_w), axes.c2p(frac, prev_w), color=C_YELLOW, stroke_width=3.2))
                        stairs.add(Line(axes.c2p(frac, prev_w), axes.c2p(frac, w), color=C_YELLOW, stroke_width=2.0))
                        prev_w = w
                        seg_start = frac
                stairs.add(Line(axes.c2p(seg_start, prev_w), axes.c2p(1.0, prev_w), color=C_YELLOW, stroke_width=3.2))

                snap_pt = axes.c2p(0.5, 1024)
                snap_dot = Dot(snap_pt, radius=0.09, color=C_YELLOW)
                snap_arr = Arrow(mid_pt, snap_pt, buff=0.06, color=C_YELLOW, stroke_width=2.2, max_tip_length_to_length_ratio=0.35)
                eq_snap = _formula_box(
                    r"\text{blocks} = \max(1,\ \text{round}(\text{raw}/128))",
                    color=C_YELLOW,
                    font_size=19,
                ).move_to([3.55, -1.25, 0.0])

                self.play(
                    ramp_line.animate.set_stroke(opacity=0.35),
                    Create(stairs),
                    GrowArrow(snap_arr),
                    FadeIn(snap_dot, eq_snap),
                    run_time=self.cue_time(0.80, lo=0.50, hi=2.20),
                    rate_func=smooth,
                )

            with self.microbeat("b2_3c_clamp"):
                clamp_box = _formula_box(
                    r"W = \text{clamp}(\text{blocks}\cdot 128,\ 128,\ 1792)",
                    color=C_GREEN,
                    font_size=19,
                ).move_to([3.55, -2.15, 0.0])
                hi_s = SurroundingRectangle(Dot(axes.c2p(0.0, 128), radius=0.14), color=C_GREEN, buff=0.06, stroke_width=2.0)
                hi_e = SurroundingRectangle(Dot(axes.c2p(1.0, 1792), radius=0.14), color=C_GREEN, buff=0.06, stroke_width=2.0)

                self.play(
                    FadeIn(clamp_box, shift=UP * 0.10),
                    Create(hi_s),
                    Create(hi_e),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

            ch23_group = VGroup(
                axes, x_lbl, y_lbl, x_ticks, y_ticks, ramp_line, dot_start, dot_end,
                eq_ramp, mid_dot, mid_v, mid_h, mid_box, grid_lines, tile_note,
                stairs, snap_dot, snap_arr, eq_snap, clamp_box, hi_s, hi_e,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Widening Attention Band & Record #13
        # -------------------------------------------------------------------
        with self.chapter(
            "Growing Band & Record #13",
            "Warming 1 -> 14 tiles saves ~46% attention FLOPs (5.03m -> 4.66m).",
            slug="ch4_band",
        ):
            with self.microbeat("b2_4a_sweep"):
                hdr4 = MathTex(r"\text{Live Window Expansion: } 1 \to 14\text{ Tiles}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.20, hi=0.42))
                self.set_shape_badge(r"14 \times 14\text{ tiles} = 1792 \times 1792", color=C_GREY, run_time=0.18)

                n_blk = 14
                cell_sz = 0.28
                cgap = 0.03
                tile_m = AttentionGrid(n=n_blk, cell_w=cell_sz, cell_h=cell_sz, gap=cgap, stroke_color="#18202B")
                tile_m.move_to([-2.85, -0.25, 0.0])

                blk_tr = ValueTracker(1.0)

                def _update_band(mob: AttentionGrid):
                    k = int(round(blk_tr.get_value()))
                    for r in range(n_blk):
                        for c in range(n_blk):
                            if r >= c and (r - c) < k:
                                mob.rects[r][c].set_fill(lerp_hex("#000000", C_TEAL, 0.65), opacity=1.0)
                                mob.rects[r][c].set_stroke(C_TEAL, width=1.0)
                            elif r >= c:
                                mob.rects[r][c].set_fill("#0A0E14", opacity=1.0)
                                mob.rects[r][c].set_stroke("#1D2530", width=0.5)
                            else:
                                mob.rects[r][c].set_fill("#040608", opacity=1.0)
                                mob.rects[r][c].set_stroke("#121720", width=0.4)

                _update_band(tile_m)
                tile_m.add_updater(_update_band)

                w_readout = always_redraw(
                    lambda: MathTex(
                        rf"W = {int(round(blk_tr.get_value())) * 128}\ ({int(round(blk_tr.get_value()))}\text{{ tiles}})",
                        font_size=26,
                        color=C_YELLOW,
                    ).next_to(tile_m, DOWN, buff=0.24)
                )

                self.play(
                    FadeOut(ch23_group),
                    FadeIn(tile_m, w_readout),
                    run_time=self.cue_time(0.28, lo=0.25, hi=0.65, leave=0.45),
                    rate_func=smooth,
                )
                self.play(
                    blk_tr.animate.set_value(14.0),
                    run_time=self.cue_time(0.78, lo=0.60, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )
                tile_m.clear_updaters()

            with self.microbeat("b2_4b_flops"):
                flops_box = _formula_box(
                    r"\overline{W} \approx 960 = 53.6\% \text{ of } 1792",
                    color=C_TEAL,
                    font_size=23,
                ).move_to([3.00, 1.75, 0.0])

                self.play(
                    FadeIn(flops_box, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("b2_4c_record"):
                bars = _bar_compare(
                    left_label=r"\text{Fixed 1792}",
                    left_val=5.03,
                    left_tex=r"5.03\text{m}",
                    left_color=C_GREY,
                    right_label=r"\text{Warmup}",
                    right_val=4.66,
                    right_tex=r"4.66\text{m}",
                    right_color=C_GREEN,
                    max_val=5.6,
                    max_h=2.20,
                    bar_w=1.25,
                    gap=1.35,
                    center=(3.00, -0.55, 0.0),
                )
                rec_lbl = MathTex(r"\text{Record \#13: } 4\text{ lines of code}", font_size=22, color=C_GREEN)
                rec_lbl.next_to(bars, DOWN, buff=0.22)

                self.play(
                    FadeIn(bars.baseline, bars.labels),
                    GrowFromEdge(bars.bars[0], DOWN),
                    GrowFromEdge(bars.bars[1], DOWN),
                    FadeIn(bars.values, rec_lbl),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.10),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 11:b3 — U-Net Value Embeddings (v = v + ve_gate * ve(idx))
# ===========================================================================
class Step11B3(BeatScene):
    step_id = "13:b3"
    step_title = "U-Net Value Embeddings (v = v + ve_gate * ve(idx))"

    NARRATION = [
        # Chapter 1: Residual Stream Decay Across Depth
        {
            "id": "b3_1a_stack",
            "narration": "As a token vector travels through six transformer layers, every attention and feed forward block adds new features onto the same residual stream.",
            "pause": 0.25,
        },
        {
            "id": "b3_1b_drift",
            "narration": "By the late decoder layers, that residual vector is crowded with high level context, burying the clean identity of the original input token.",
            "pause": 0.25,
        },
        {
            "id": "b3_1c_need",
            "narration": "Value embeddings solve this by injecting a fresh lookup of the raw token directly into the attention value vector.",
            "pause": 0.35,
        },
        # Chapter 2: Gated Value Injection
        {
            "id": "b3_2a_lookup",
            "narration": "Given token index idx, we fetch its learned value embedding vector from a dedicated lookup table alongside the standard projection v.",
            "pause": 0.25,
        },
        {
            "id": "b3_2b_gate",
            "narration": "A learnable scalar gate scales that token vector, starting gently so a zero gate leaves standard attention completely unchanged.",
            "pause": 0.25,
        },
        {
            "id": "b3_2c_add",
            "narration": "Adding the gated embedding directly into v restores crisp lexical identity for attention heads without touching queries or keys.",
            "pause": 0.35,
        },
        # Chapter 3: U-Net Symmetric Table Sharing
        {
            "id": "b3_3a_cost",
            "narration": "Giving every layer its own fifty thousand row embedding table would consume massive parameter memory across the network.",
            "pause": 0.25,
        },
        {
            "id": "b3_3b_mirror",
            "narration": "Instead, arrange the six layers into a U-Net where encoder layers zero, one, and two mirror decoder layers five, four, and three across three shared tables.",
            "pause": 0.25,
        },
        {
            "id": "b3_3c_formula",
            "narration": "The index rule min of layer index and L minus one minus layer index pairs every symmetric layer identically while cutting table memory in half.",
            "pause": 0.35,
        },
        # Chapter 4: Token-Recall Payoff & Records #14-#15
        {
            "id": "b3_4a_ablation",
            "narration": "On a noisy token recall benchmark, adding gated value embeddings slashes cross entropy loss compared to a baseline without value embeddings.",
            "pause": 0.25,
        },
        {
            "id": "b3_4b_flow",
            "narration": "Early encoder layers learn sharp lexical signatures in the shared tables, and mirrored decoder layers read those exact tables to predict clean output tokens.",
            "pause": 0.25,
        },
        {
            "id": "b3_4c_record",
            "narration": "U-Net value embeddings powered speedrun records fourteen and fifteen, pushing training time below four minutes to three point nine five minutes.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Residual Stream Decay Across Depth
        # -------------------------------------------------------------------
        with self.chapter(
            "Residual Stream Crowding",
            "Repeated residual additions obscure raw token identity by deep layers.",
            slug="ch1_drift",
        ):
            with self.microbeat("b3_1a_stack"):
                hdr = MathTex(r"\text{Why Deep Layers Lose Raw Token Identity}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"L = 6\text{ layers}", color=C_GREY, run_time=0.18)

                xs = [-5.0, -3.0, -1.0, 1.0, 3.0, 5.0]
                layer_boxes = VGroup()
                arrows = VGroup()
                stream_bars = VGroup()

                # Signal purity decays from 1.0 down to 0.18 across 6 layers
                purities = [0.95, 0.78, 0.60, 0.44, 0.28, 0.18]
                for i, x in enumerate(xs):
                    b = make_gate_box(rf"L_{i}", color=C_BLUE if i < 3 else C_PURPLE, width=1.18, height=0.68)
                    b.move_to([x, 0.75, 0.0])
                    layer_boxes.add(b)
                    if i > 0:
                        arr = Arrow(
                            layer_boxes[i - 1].get_right() + RIGHT * 0.04,
                            b.get_left() + LEFT * 0.04,
                            buff=0.04,
                            color=C_SILVER,
                            stroke_width=1.8,
                            max_tip_length_to_length_ratio=0.22,
                        )
                        arrows.add(arr)

                    # Stacked signal (teal) vs mixed context/noise (grey/red) bar underneath
                    total_h = 1.65
                    sig_h = total_h * purities[i]
                    noi_h = total_h - sig_h
                    base_y = -1.95
                    r_sig = Rectangle(
                        width=0.68,
                        height=sig_h,
                        fill_color=lerp_hex("#000000", C_TEAL, 0.65),
                        fill_opacity=1.0,
                        stroke_color=C_TEAL,
                        stroke_width=1.2,
                    ).move_to([x, base_y + sig_h / 2.0, 0.0])
                    r_noi = Rectangle(
                        width=0.68,
                        height=noi_h,
                        fill_color=lerp_hex("#000000", C_RED, 0.35),
                        fill_opacity=1.0,
                        stroke_color=C_DIM,
                        stroke_width=1.0,
                    ).move_to([x, base_y + sig_h + noi_h / 2.0, 0.0])
                    stream_bars.add(VGroup(r_sig, r_noi))

                leg_sig = MathTex(r"\text{Teal: raw token signal}", font_size=20, color=C_TEAL).move_to([-2.4, -2.55, 0.0])
                leg_noi = MathTex(r"\text{Red: mixed residual updates}", font_size=20, color=C_RED).move_to([2.4, -2.55, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(b, shift=UP * 0.10) for b in layer_boxes], lag_ratio=0.08),
                    LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.08),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b3_1b_drift"):
                hi_l5 = SurroundingRectangle(VGroup(layer_boxes[5], stream_bars[5]), color=C_RED, buff=0.14, stroke_width=1.8)
                self.play(
                    LaggedStart(*[FadeIn(sb, shift=UP * 0.12) for sb in stream_bars], lag_ratio=0.09),
                    FadeIn(leg_sig, leg_noi),
                    Create(hi_l5),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b3_1c_need"):
                # Curved bypass arrow from raw token x0 straight to L5
                bypass = CurvedArrow(
                    [xs[0], 1.25, 0.0],
                    [xs[5], 1.25, 0.0],
                    angle=-0.42,
                    color=C_YELLOW,
                    stroke_width=2.6,
                )
                bypass_lbl = _formula_box(
                    r"\text{Direct token bypass: } \text{ve}(\text{idx}) \to v",
                    color=C_YELLOW,
                    font_size=22,
                ).move_to([0.0, 2.30, 0.0])

                self.play(
                    Create(bypass),
                    FadeIn(bypass_lbl, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            ch1_group = VGroup(layer_boxes, arrows, stream_bars, leg_sig, leg_noi, hi_l5, bypass, bypass_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 2: Gated Value Injection
        # -------------------------------------------------------------------
        with self.chapter(
            "Gated Value Injection",
            "v' = v + ve_gate * ve(idx) adds clean token identity into v.",
            slug="ch2_gate",
        ):
            with self.microbeat("b3_2a_lookup"):
                hdr2 = MathTex(r"v' = v + g \cdot \text{ve}(\text{idx})", font_size=36, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.20, hi=0.42))
                self.set_shape_badge(r"v,\ \text{ve}(\text{idx}) \in \mathbb{R}^{B \times T \times D}", color=C_GREY, run_time=0.18)

                v_proj = make_numeric_vector(
                    [0.40, -0.20, 0.15, 0.30],
                    color=C_BLUE,
                    cell_w=0.78,
                    cell_h=0.38,
                    font_size=20,
                    label_tex=r"v = W_v x",
                    label_dir=UP,
                ).move_to([-4.65, -0.10, 0.0])

                ve_tbl = make_embedding_table(
                    title_tex=r"\text{ve\_table}",
                    row_labels=[r"0:\ \text{the}", r"1:\ \text{cat}", r"2:\ \text{sat}", r"3:\ \dots"],
                    highlight_indices=[1],
                    color=C_GOLD,
                    width=1.80,
                    row_h=0.40,
                    font_size=18,
                ).move_to([-1.95, 1.10, 0.0])

                ve_vec = make_numeric_vector(
                    [0.80, 0.60, -0.50, 0.40],
                    color=C_GOLD,
                    cell_w=0.78,
                    cell_h=0.38,
                    font_size=20,
                    label_tex=r"\text{ve}(\text{idx})",
                    label_dir=DOWN,
                ).move_to([-1.95, -1.35, 0.0])
                arr_tbl = Arrow(
                    ve_tbl.get_bottom() + DOWN * 0.04,
                    ve_vec.get_top() + UP * 0.04,
                    buff=0.04,
                    color=C_GOLD,
                    stroke_width=2.0,
                    max_tip_length_to_length_ratio=0.24,
                )

                self.play(
                    FadeOut(ch1_group),
                    FadeIn(v_proj, shift=RIGHT * 0.12),
                    FadeIn(ve_tbl, shift=DOWN * 0.12),
                    GrowArrow(arr_tbl),
                    FadeIn(ve_vec, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b3_2b_gate"):
                gate_box = make_gate_box(r"g = 0.50", sub_tex=r"\text{ve\_gate}", color=C_YELLOW, width=1.65, height=0.92)
                gate_box.move_to([0.65, -1.20, 0.0])
                arr_g1 = Arrow(ve_vec.get_right() + RIGHT * 0.06, gate_box.get_left() + LEFT * 0.06, buff=0.04, color=C_YELLOW, stroke_width=2.0)

                scaled_ve = make_numeric_vector(
                    [0.40, 0.30, -0.25, 0.20],
                    color=C_YELLOW,
                    cell_w=0.78,
                    cell_h=0.38,
                    font_size=20,
                    label_tex=r"g \cdot \text{ve}",
                    label_dir=DOWN,
                ).move_to([2.65, -1.20, 0.0])
                arr_g2 = Arrow(gate_box.get_right() + RIGHT * 0.06, scaled_ve.get_left() + LEFT * 0.06, buff=0.04, color=C_YELLOW, stroke_width=2.0)

                zero_note = MathTex(r"g = 0 \implies v' = v\ (\text{safe init})", font_size=20, color=C_SILVER)
                zero_note.move_to([2.15, 1.55, 0.0])

                self.play(
                    GrowArrow(arr_g1),
                    FadeIn(gate_box, shift=UP * 0.10),
                    GrowArrow(arr_g2),
                    FadeIn(scaled_ve, shift=RIGHT * 0.10),
                    FadeIn(zero_note),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b3_2c_add"):
                plus_sym = MathTex(r"+", font_size=34, color=C_WHITE).move_to([3.85, -0.10, 0.0])
                v_out = make_numeric_vector(
                    [0.80, 0.10, -0.10, 0.50],
                    color=C_TEAL,
                    cell_w=0.80,
                    cell_h=0.38,
                    font_size=20,
                    label_tex=r"v' = v + g\,\text{ve}",
                    label_dir=UP,
                ).move_to([5.10, -0.10, 0.0])

                arr_v_top = CurvedArrow(
                    v_proj.get_top() + UP * 0.15,
                    v_out.get_top() + UP * 0.15 + LEFT * 0.35,
                    angle=-0.22,
                    color=C_BLUE,
                    stroke_width=1.8,
                )
                arr_add = Arrow(scaled_ve.get_right() + RIGHT * 0.08, v_out.get_left() + LEFT * 0.12, buff=0.04, color=C_TEAL, stroke_width=2.2)

                self.play(
                    Create(arr_v_top),
                    FadeIn(plus_sym),
                    GrowArrow(arr_add),
                    FadeIn(v_out, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            ch2_group = VGroup(
                v_proj, ve_tbl, ve_vec, arr_tbl, gate_box, arr_g1, arr_g2,
                scaled_ve, zero_note, plus_sym, v_out, arr_v_top, arr_add,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: U-Net Symmetric Table Sharing
        # -------------------------------------------------------------------
        with self.chapter(
            "U-Net Symmetric Sharing",
            "ve_idx = min(i, L - 1 - i) pairs layer i with layer L - 1 - i.",
            slug="ch3_unet",
        ):
            with self.microbeat("b3_3a_cost"):
                hdr3 = MathTex(r"\text{U-Net Symmetric Value Table Sharing}", font_size=34, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\text{ve\_idx} = \min(i,\ L - 1 - i)", color=C_GREY, run_time=0.18)

                ys = [1.45, 0.05, -1.35]
                enc_boxes = VGroup()
                dec_boxes = VGroup()
                for k, y in enumerate(ys):
                    eb = make_gate_box(rf"\text{{Enc }} L_{k}", color=C_BLUE, width=1.85, height=0.72).move_to([-4.15, y, 0.0])
                    db = make_gate_box(rf"\text{{Dec }} L_{{{5 - k}}}", color=C_PURPLE, width=1.85, height=0.72).move_to([4.15, y, 0.0])
                    enc_boxes.add(eb)
                    dec_boxes.add(db)

                # Vertical flow arrows forming the U shape
                u_arrows = VGroup(
                    Arrow(enc_boxes[0].get_bottom(), enc_boxes[1].get_top(), buff=0.06, color=C_BLUE, stroke_width=2.0),
                    Arrow(enc_boxes[1].get_bottom(), enc_boxes[2].get_top(), buff=0.06, color=C_BLUE, stroke_width=2.0),
                    Arrow(enc_boxes[2].get_right(), dec_boxes[2].get_left(), buff=0.12, color=C_SILVER, stroke_width=1.8),
                    Arrow(dec_boxes[2].get_top(), dec_boxes[1].get_bottom(), buff=0.06, color=C_PURPLE, stroke_width=2.0),
                    Arrow(dec_boxes[1].get_top(), dec_boxes[0].get_bottom(), buff=0.06, color=C_PURPLE, stroke_width=2.0),
                )
                cost_lbl = MathTex(
                    r"\text{Unshared: } 6 \times (50304 \times 768) = 232\text{M params}",
                    font_size=21,
                    color=C_RED,
                ).move_to([0.0, 2.38, 0.0])

                self.play(
                    FadeOut(ch2_group),
                    FadeIn(enc_boxes, dec_boxes),
                    LaggedStart(*[GrowArrow(a) for a in u_arrows], lag_ratio=0.10),
                    FadeIn(cost_lbl),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b3_3b_mirror"):
                table_colors = [C_TEAL, C_GOLD, C_GREEN]
                shared_tables = VGroup()
                bridges = VGroup()
                for k, (y, col) in enumerate(zip(ys, table_colors)):
                    tb = make_gate_box(rf"T_{k}", sub_tex=rf"(L_{k},\,L_{{{5 - k}}})", color=col, width=1.85, height=0.80)
                    tb.move_to([0.0, y, 0.0])
                    shared_tables.add(tb)
                    a_l = Arrow(tb.get_left() + LEFT * 0.05, enc_boxes[k].get_right() + RIGHT * 0.05, buff=0.06, color=col, stroke_width=2.2)
                    a_r = Arrow(tb.get_right() + RIGHT * 0.05, dec_boxes[k].get_left() + LEFT * 0.05, buff=0.06, color=col, stroke_width=2.2)
                    bridges.add(VGroup(a_l, a_r))

                self.play(
                    FadeOut(u_arrows[2]),
                    LaggedStart(*[FadeIn(t, shift=UP * 0.10) for t in shared_tables], lag_ratio=0.14),
                    LaggedStart(*[GrowArrow(pair[0]) for pair in bridges], lag_ratio=0.14),
                    LaggedStart(*[GrowArrow(pair[1]) for pair in bridges], lag_ratio=0.14),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("b3_3c_formula"):
                saved_lbl = MathTex(
                    r"\text{Shared U-Net: } 3\text{ tables } (2\times \text{ less memory})",
                    font_size=22,
                    color=C_GREEN,
                ).move_to([0.0, 2.38, 0.0])
                rule_box = _formula_box(
                    r"\text{ve\_idx} = \min(i,\ L - 1 - i) \ \Rightarrow\ (0,5)\!\to\!T_0,\ (1,4)\!\to\!T_1,\ (2,3)\!\to\!T_2",
                    color=C_TEAL,
                    font_size=20,
                ).move_to([0.0, -2.55, 0.0])

                self.play(
                    FadeOut(cost_lbl),
                    FadeIn(saved_lbl),
                    FadeIn(rule_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

            ch3_group = VGroup(
                enc_boxes, dec_boxes, u_arrows[0], u_arrows[1], u_arrows[3], u_arrows[4],
                shared_tables, bridges, saved_lbl, rule_box,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Token-Recall Payoff & Records #14-#15
        # -------------------------------------------------------------------
        with self.chapter(
            "Recall Payoff & Records #14-#15",
            "Gated U-Net VE improves token recall and breaks 4 minutes (4.66m -> 3.95m).",
            slug="ch4_payoff",
        ):
            with self.microbeat("b3_4a_ablation"):
                hdr4 = MathTex(r"\text{Token Recall Ablation \& Speedrun Payoff}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\text{Records \#14–\#15}", color=C_GREY, run_time=0.18)

                ab_bars = _bar_compare(
                    left_label=r"\text{No VE}",
                    left_val=2.65,
                    left_tex=r"2.65\text{ nats}",
                    left_color=C_RED,
                    right_label=r"\text{U-Net VE}",
                    right_val=0.42,
                    right_tex=r"0.42\text{ nats}",
                    right_color=C_TEAL,
                    max_val=3.0,
                    max_h=2.45,
                    bar_w=1.20,
                    gap=1.40,
                    center=(-3.15, -0.35, 0.0),
                )
                ab_title = MathTex(r"\text{Noisy Token-Recall Loss}", font_size=22, color=C_SILVER).move_to([-3.15, 1.90, 0.0])

                self.play(
                    FadeOut(ch3_group),
                    FadeIn(ab_title, ab_bars.baseline, ab_bars.labels),
                    GrowFromEdge(ab_bars.bars[0], DOWN),
                    GrowFromEdge(ab_bars.bars[1], DOWN),
                    FadeIn(ab_bars.values),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b3_4b_flow"):
                flow_box = _formula_box(
                    r"\text{Encoder writes lexical keys} \ \leftrightarrow \ \text{Decoder reads clean values}",
                    color=C_GOLD,
                    font_size=21,
                ).move_to([0.0, -2.55, 0.0])

                self.play(
                    FadeIn(flow_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("b3_4c_record"):
                rec_bars = _bar_compare(
                    left_label=r"\text{No VE}",
                    left_val=4.66,
                    left_tex=r"4.66\text{m}",
                    left_color=C_GREY,
                    right_label=r"\text{U-Net VE}",
                    right_val=3.95,
                    right_tex=r"3.95\text{m}",
                    right_color=C_GREEN,
                    max_val=5.2,
                    max_h=2.45,
                    bar_w=1.20,
                    gap=1.40,
                    center=(3.15, -0.35, 0.0),
                )
                rec_title = MathTex(r"\text{Wall-Clock Time (Under 4m)}", font_size=22, color=C_GREEN).move_to([3.15, 1.90, 0.0])

                self.play(
                    FadeIn(rec_title, rec_bars.baseline, rec_bars.labels),
                    GrowFromEdge(rec_bars.bars[0], DOWN),
                    GrowFromEdge(rec_bars.bars[1], DOWN),
                    FadeIn(rec_bars.values),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.10),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 11:b4 — Sparse Value Embeddings & Long-Short Alternating Windows
# ===========================================================================
class Step11B4(BeatScene):
    step_id = "13:b4"
    step_title = "Sparse Value Embeddings & Long-Short Alternating Windows"

    NARRATION = [
        # Chapter 1: 12-Layer Dense Baseline Costs
        {
            "id": "b4_1a_12layers",
            "narration": "Consider a full twelve layer GPT two transformer laid out from layer zero at the input to layer eleven at the output.",
            "pause": 0.25,
        },
        {
            "id": "b4_1b_dense_ve",
            "narration": "Dense U-Net value embeddings attach six shared lookup tables across all twelve layers, even through the abstract middle layers.",
            "pause": 0.25,
        },
        {
            "id": "b4_1c_dense_win",
            "narration": "Meanwhile, running a full long window of one thousand twenty four tokens at every single layer pays full attention cost twelve times over.",
            "pause": 0.35,
        },
        # Chapter 2: Sparsifying Value Embeddings to Outer 3 + 3
        {
            "id": "b4_2a_prune_ve",
            "narration": "Speedrun record seventeen found that middle layers three through eight operate on abstract semantics and gain almost nothing from raw token lookups.",
            "pause": 0.25,
        },
        {
            "id": "b4_2b_outer_map",
            "narration": "We prune all six middle value tables to None and keep only three tables shared across the outer three encoder and outer three decoder layers.",
            "pause": 0.25,
        },
        {
            "id": "b4_2c_save_ve",
            "narration": "That simple index rule cuts value embedding memory in half while preserving clean token recall right where tokens enter and exit.",
            "pause": 0.35,
        },
        # Chapter 3: Dropping Middle Attention & Alternating Windows
        {
            "id": "b4_3a_drop_mid",
            "narration": "Record seventeen also discovered that dropping the entire attention block at the middle layer six leaves quality intact while saving a full layer of attention.",
            "pause": 0.25,
        },
        {
            "id": "b4_3b_alternate",
            "narration": "Next, record twenty alternates short five hundred twelve token windows on even layers with long one thousand twenty four token windows on odd layers.",
            "pause": 0.25,
        },
        {
            "id": "b4_3c_final_long",
            "narration": "The final layer eleven is always locked to the long window so the output head synthesizes broad context before predicting the next token.",
            "pause": 0.35,
        },
        # Chapter 4: Combined Compute Savings & Speed Records
        {
            "id": "b4_4a_plan",
            "narration": "Together, the sparse value map and long short window schedule give each layer only the exact context and memory it actually uses.",
            "pause": 0.25,
        },
        {
            "id": "b4_4b_flops",
            "narration": "Summing across all twelve layers drops total window budget from twelve thousand two hundred eighty eight down to eight thousand seven hundred four tokens.",
            "pause": 0.25,
        },
        {
            "id": "b4_4c_record",
            "narration": "Sparse value embeddings drove record seventeen to three point five seven minutes, and alternating windows helped record twenty break three minutes.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        n_layers = 12
        dx = 0.94
        x0 = -((n_layers - 1) / 2.0) * dx
        xs = [x0 + i * dx for i in range(n_layers)]
        y_ve = 1.75
        y_layer = 0.55
        y_win_base = -2.10
        h_long = 1.65
        h_short = 0.82
        col_w = 0.72

        # -------------------------------------------------------------------
        # CHAPTER 1: 12-Layer Dense Baseline Costs
        # -------------------------------------------------------------------
        with self.chapter(
            "12-Layer Dense Baseline",
            "All 12 layers pay for U-Net VE tables and full 1024-token windows.",
            slug="ch1_dense",
        ):
            with self.microbeat("b4_1a_12layers"):
                hdr = MathTex(r"\text{12-Layer Architecture: Dense Baseline}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"L = 12,\ W_{\text{short}}=512,\ W_{\text{long}}=1024", color=C_GREY, run_time=0.18)

                layer_chips = VGroup()
                for i, x in enumerate(xs):
                    col = C_BLUE if i < 6 else C_PURPLE
                    box = Rectangle(
                        width=col_w,
                        height=0.56,
                        fill_color=lerp_hex("#000000", col, 0.22),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.5,
                    ).move_to([x, y_layer, 0.0])
                    lbl = MathTex(rf"L_{{{i}}}", font_size=20, color=C_WHITE).move_to(box)
                    layer_chips.add(VGroup(box, lbl))

                row_lbl_l = MathTex(r"\text{Layer}", font_size=19, color=C_SILVER).next_to(layer_chips, LEFT, buff=0.18)

                self.play(
                    FadeIn(row_lbl_l),
                    LaggedStart(*[FadeIn(c, shift=UP * 0.10) for c in layer_chips], lag_ratio=0.05),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b4_1b_dense_ve"):
                ve_badges = []
                ve_group = VGroup()
                dense_ve_ids = [min(i, n_layers - 1 - i) for i in range(n_layers)]
                for i, x in enumerate(xs):
                    tid = dense_ve_ids[i]
                    col = C_GOLD if tid < 3 else C_GREY
                    box = Rectangle(
                        width=col_w,
                        height=0.52,
                        fill_color=lerp_hex("#000000", col, 0.24),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.4,
                    ).move_to([x, y_ve, 0.0])
                    lbl = MathTex(rf"T_{tid}", font_size=19, color=col).move_to(box)
                    g = VGroup(box, lbl)
                    ve_badges.append(g)
                    ve_group.add(g)

                row_lbl_ve = MathTex(r"\text{VE}", font_size=19, color=C_GOLD).next_to(ve_group, LEFT, buff=0.22)
                ve_note = MathTex(r"\text{Dense: } 6\text{ tables across all } 12\text{ layers}", font_size=20, color=C_GOLD)
                ve_note.move_to([0.0, 2.50, 0.0])

                self.play(
                    FadeIn(row_lbl_ve, ve_note),
                    LaggedStart(*[FadeIn(b, shift=DOWN * 0.10) for b in ve_badges], lag_ratio=0.05),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b4_1c_dense_win"):
                win_baseline = Line([xs[0] - 0.55, y_win_base, 0.0], [xs[-1] + 0.55, y_win_base, 0.0], color=C_DIM, stroke_width=1.5)
                win_bars = []
                win_vals = []
                for i, x in enumerate(xs):
                    b = Rectangle(
                        width=col_w * 0.84,
                        height=h_long,
                        fill_color=lerp_hex("#000000", C_BLUE, 0.42),
                        fill_opacity=1.0,
                        stroke_color=C_BLUE,
                        stroke_width=1.4,
                    ).move_to([x, y_win_base + h_long / 2.0, 0.0])
                    v = MathTex(r"1024", font_size=15, color=C_SILVER).next_to(b, DOWN, buff=0.12)
                    win_bars.append(b)
                    win_vals.append(v)

                row_lbl_w = MathTex(r"W_i", font_size=20, color=C_BLUE).move_to([row_lbl_ve.get_center()[0], y_win_base + h_long / 2.0, 0.0])

                self.play(
                    Create(win_baseline),
                    FadeIn(row_lbl_w),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in win_bars], lag_ratio=0.04),
                    LaggedStart(*[FadeIn(v) for v in win_vals], lag_ratio=0.04),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Sparsifying Value Embeddings to Outer 3 + 3
        # -------------------------------------------------------------------
        with self.chapter(
            "Sparse Outer 3+3 VE",
            "ve_map = [0, 1, 2, None, ..., None, 0, 1, 2] halves VE memory.",
            slug="ch2_sparse_ve",
        ):
            with self.microbeat("b4_2a_prune_ve"):
                hdr2 = MathTex(r"\text{Record \#17: Sparse Value Embeddings}", font_size=34, color=C_GOLD)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.20, hi=0.42))

                mid_ve_group = VGroup(*ve_badges[3:9])
                prune_box = SurroundingRectangle(mid_ve_group, color=C_RED, buff=0.08, stroke_width=2.0)

                self.play(
                    Create(prune_box),
                    *[ve_badges[i][0].animate.set_fill(lerp_hex("#000000", C_RED, 0.25), opacity=1.0).set_stroke(C_RED, width=1.4) for i in range(3, 9)],
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("b4_2b_outer_map"):
                # Replace middle 6 with dim dashes (None) and update decoder outer 3 labels to T_0, T_1, T_2
                none_marks = VGroup()
                for i in range(3, 9):
                    m = MathTex(r"\varnothing", font_size=22, color=C_DIM).move_to([xs[i], y_ve, 0.0])
                    none_marks.add(m)

                new_dec_ve = VGroup()
                old_dec_ve = VGroup(*ve_badges[9:12])
                for k, i in enumerate(range(9, 12)):
                    box = Rectangle(
                        width=col_w,
                        height=0.52,
                        fill_color=lerp_hex("#000000", C_GOLD, 0.30),
                        fill_opacity=1.0,
                        stroke_color=C_GOLD,
                        stroke_width=1.6,
                    ).move_to([xs[i], y_ve, 0.0])
                    lbl = MathTex(rf"T_{k}", font_size=19, color=C_YELLOW).move_to(box)
                    new_dec_ve.add(VGroup(box, lbl))

                new_ve_note = MathTex(
                    r"\text{ve\_map} = [0,1,2,\ \text{None}\times 6,\ 0,1,2]",
                    font_size=21,
                    color=C_YELLOW,
                ).move_to([0.0, 2.50, 0.0])

                self.play(
                    FadeOut(prune_box, mid_ve_group, old_dec_ve, ve_note),
                    FadeIn(none_marks, new_dec_ve, new_ve_note),
                    *[ve_badges[i][0].animate.set_fill(lerp_hex("#000000", C_GOLD, 0.30), opacity=1.0).set_stroke(C_GOLD, width=1.6) for i in range(3)],
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("b4_2c_save_ve"):
                enc_frame = SurroundingRectangle(VGroup(*ve_badges[0:3]), color=C_GOLD, buff=0.07, stroke_width=1.8)
                dec_frame = SurroundingRectangle(new_dec_ve, color=C_GOLD, buff=0.07, stroke_width=1.8)
                save_tag = MathTex(r"6 \to 3\text{ tables } (-50\%\text{ VE params})", font_size=20, color=C_GREEN)
                save_tag.move_to([0.0, 1.15, 0.0])

                self.play(
                    Create(enc_frame),
                    Create(dec_frame),
                    FadeIn(save_tag, shift=UP * 0.08),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.85),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Dropping Middle Attention & Alternating Windows
        # -------------------------------------------------------------------
        with self.chapter(
            "Middle Drop & Alternating Windows",
            "Drop layer 6 attention (W=0); alternate 512/1024; final layer always 1024.",
            slug="ch3_windows",
        ):
            with self.microbeat("b4_3a_drop_mid"):
                hdr3 = MathTex(r"\text{Drop Layer } 6\text{ Attn \& Alternate } 512 / 1024", font_size=34, color=C_TEAL)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.20, hi=0.42))

                zero_bar = Rectangle(
                    width=col_w * 0.84,
                    height=0.08,
                    fill_color=C_RED,
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.4,
                ).move_to([xs[6], y_win_base + 0.04, 0.0])
                zero_val = MathTex(r"0", font_size=18, color=C_RED).next_to(zero_bar, DOWN, buff=0.14)
                mlp_only = MathTex(r"\text{MLP}", font_size=16, color=C_RED).next_to(zero_bar, UP, buff=0.12)

                self.play(
                    FadeOut(win_bars[6], win_vals[6]),
                    FadeIn(zero_bar, zero_val, mlp_only),
                    layer_chips[6][0].animate.set_stroke(C_RED, width=2.0),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b4_3b_alternate"):
                # Even layers (excluding mid=6 and last=11): 0, 2, 4, 8, 10 shrink to 512 (C_TEAL)
                short_indices = [0, 2, 4, 8, 10]
                shrink_fade_out = []
                short_bars = VGroup()
                short_vals = VGroup()
                for i in short_indices:
                    shrink_fade_out.append(win_bars[i])
                    shrink_fade_out.append(win_vals[i])
                    sb = Rectangle(
                        width=col_w * 0.84,
                        height=h_short,
                        fill_color=lerp_hex("#000000", C_TEAL, 0.50),
                        fill_opacity=1.0,
                        stroke_color=C_TEAL,
                        stroke_width=1.6,
                    ).move_to([xs[i], y_win_base + h_short / 2.0, 0.0])
                    sv = MathTex(r"512", font_size=16, color=C_TEAL).next_to(sb, DOWN, buff=0.12)
                    short_bars.add(sb)
                    short_vals.add(sv)

                self.play(
                    FadeOut(*shrink_fade_out),
                    FadeIn(short_bars, short_vals),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("b4_3c_final_long"):
                # Highlight final layer L11 locked to 1024
                last_hi = SurroundingRectangle(win_bars[11], color=C_YELLOW, buff=0.06, stroke_width=2.2)
                last_tag = MathTex(r"\text{Final: always } 1024", font_size=19, color=C_YELLOW)
                last_tag.move_to([xs[10] - 0.15, -2.85, 0.0])

                self.play(
                    win_bars[11].animate.set_fill(lerp_hex("#000000", C_YELLOW, 0.30), opacity=1.0).set_stroke(C_YELLOW, width=2.0),
                    Create(last_hi),
                    FadeIn(last_tag, shift=UP * 0.08),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

            surviving_long_bars = VGroup(*[win_bars[i] for i in (1, 3, 5, 7, 9, 11)])
            surviving_long_vals = VGroup(*[win_vals[i] for i in (1, 3, 5, 7, 9, 11)])
            ch123_group = VGroup(
                layer_chips, row_lbl_l,
                VGroup(*ve_badges[0:3]), none_marks, new_dec_ve, row_lbl_ve, new_ve_note,
                enc_frame, dec_frame, save_tag,
                win_baseline, row_lbl_w, surviving_long_bars, surviving_long_vals,
                zero_bar, zero_val, mlp_only, short_bars, short_vals, last_hi, last_tag,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Combined Compute Savings & Speed Records
        # -------------------------------------------------------------------
        with self.chapter(
            "Compute Savings & Records",
            "50% fewer VE tables + 29% fewer attention FLOPs push under 3 minutes.",
            slug="ch4_savings",
        ):
            with self.microbeat("b4_4a_plan"):
                hdr4 = MathTex(r"\text{Sparse VE + Alternating Windows Payoff}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\text{Records \#17 \& \#20}", color=C_GREY, run_time=0.18)

                plan_box = _formula_box(
                    r"5 \times 512 + 6 \times 1024 + 1 \times 0 = 8{,}704\text{ tokens (vs } 12{,}288\text{)}",
                    color=C_TEAL,
                    font_size=22,
                ).move_to([0.0, 2.15, 0.0])

                self.play(
                    FadeOut(ch123_group),
                    FadeIn(plan_box, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("b4_4b_flops"):
                flop_bars = _bar_compare(
                    left_label=r"\text{Dense } 12\times 1024",
                    left_val=12288,
                    left_tex=r"12{,}288",
                    left_color=C_GREY,
                    right_label=r"\text{Sparse Alt}",
                    right_val=8704,
                    right_tex=r"8{,}704\ (-29\%)",
                    right_color=C_TEAL,
                    max_val=13500,
                    max_h=2.35,
                    bar_w=1.25,
                    gap=1.45,
                    center=(-3.15, -0.55, 0.0),
                )
                flop_title = MathTex(r"\text{Total Attention Window Sum}", font_size=21, color=C_SILVER).move_to([-3.15, 1.25, 0.0])

                self.play(
                    FadeIn(flop_title, flop_bars.baseline, flop_bars.labels),
                    GrowFromEdge(flop_bars.bars[0], DOWN),
                    GrowFromEdge(flop_bars.bars[1], DOWN),
                    FadeIn(flop_bars.values),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b4_4c_record"):
                rec_bars = _bar_compare(
                    left_label=r"\text{Rec \#17}",
                    left_val=3.57,
                    left_tex=r"3.57\text{m}",
                    left_color=C_GOLD,
                    right_label=r"\text{Rec \#20}",
                    right_val=2.99,
                    right_tex=r"2.99\text{m}",
                    right_color=C_GREEN,
                    max_val=4.1,
                    max_h=2.35,
                    bar_w=1.25,
                    gap=1.45,
                    center=(3.15, -0.55, 0.0),
                )
                rec_title = MathTex(r"\text{Speedrun Wall-Clock Milestones}", font_size=21, color=C_GREEN).move_to([3.15, 1.25, 0.0])

                self.play(
                    FadeIn(rec_title, rec_bars.baseline, rec_bars.labels),
                    GrowFromEdge(rec_bars.bars[0], DOWN),
                    GrowFromEdge(rec_bars.bars[1], DOWN),
                    FadeIn(rec_bars.values),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.10),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 11:b5 — FP8 Delayed-Scale lm_head Quantization & Offset Logits
# ===========================================================================
class Step11B5(BeatScene):
    step_id = "13:b5"
    step_title = "FP8 Delayed-Scale lm_head Quantization & Offset Logits"

    NARRATION = [
        # Chapter 1: Why lm_head Dominates & FP8 E4M3
        {
            "id": "b5_1a_matmul",
            "narration": "At the output of GPT two, the language model head multiplies every token hidden vector against fifty thousand three hundred four vocabulary rows.",
            "pause": 0.25,
        },
        {
            "id": "b5_1b_fp8",
            "narration": "Moving that giant projection from sixteen bit bfloat sixteen into eight bit FP8 E4M3 doubles tensor core throughput on H100 GPUs.",
            "pause": 0.25,
        },
        {
            "id": "b5_1c_range",
            "narration": "FP8 E4M3 spans from minus four hundred forty eight to plus four hundred forty eight, so raw activations must be rescaled to use that full dynamic range.",
            "pause": 0.35,
        },
        # Chapter 2: Delayed amax Scaling & Quantize-Dequantize
        {
            "id": "b5_2a_scale",
            "narration": "Instead of stalling to scan the current tensor, delayed scaling uses the previous step absolute maximum to set scale equal to four hundred forty eight over amax.",
            "pause": 0.25,
        },
        {
            "id": "b5_2b_quant",
            "narration": "Multiplying by that scale stretches activations across the FP8 grid, where rounding and clamping quantize every entry into representable range.",
            "pause": 0.25,
        },
        {
            "id": "b5_2c_dequant",
            "narration": "Dividing back by scale dequantizes the result within one percent relative L2 error on normal activations.",
            "pause": 0.25,
        },
        {
            "id": "b5_2d_outlier",
            "narration": "If a sudden outlier exceeds the delayed maximum, clamping at plus or minus four hundred forty eight saturates it smoothly at amax without producing infinities.",
            "pause": 0.35,
        },
        # Chapter 3: Offset Logits & Softmax Shift Invariance
        {
            "id": "b5_3a_drift",
            "narration": "There is one more hazard: uncentered logits often drift to a large positive mean like plus fifteen, wasting half of FP8 precision.",
            "pause": 0.25,
        },
        {
            "id": "b5_3b_center",
            "narration": "Offset logits simply subtract the vocabulary mean along the last dimension, sliding the entire distribution squarely back around zero.",
            "pause": 0.25,
        },
        {
            "id": "b5_3c_softmax",
            "narration": "Because subtracting a constant pulls out an identical exponential factor from numerator and denominator, softmax probabilities stay mathematically unchanged.",
            "pause": 0.35,
        },
        # Chapter 4: Fast FP8 lm_head Pipeline & Record #19
        {
            "id": "b5_4a_pipeline",
            "narration": "Combining delayed FP8 scaling with mean centered offset logits makes the fifty thousand way output layer both fast and numerically rock solid.",
            "pause": 0.25,
        },
        {
            "id": "b5_4b_error",
            "narration": "Quantization error stays under one percent while softmax shift error is strictly zero to floating point precision.",
            "pause": 0.25,
        },
        {
            "id": "b5_4c_record",
            "narration": "This FP8 language model head powered speedrun record nineteen, cutting wall clock time from three point four zero minutes to three point one four two minutes.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Why lm_head Dominates & FP8 E4M3
        # -------------------------------------------------------------------
        with self.chapter(
            "Giant lm_head & FP8 E4M3",
            "FP8 E4M3 (range +-448) doubles H100 tensor-core throughput on lm_head.",
            slug="ch1_fp8",
        ):
            with self.microbeat("b5_1a_matmul"):
                hdr = MathTex(r"\text{FP8 E4M3 } \texttt{lm\_head} \text{ Projection}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"V = 50{,}304,\ \text{FP8}_{\max} = 448.0", color=C_GREY, run_time=0.18)

                # Giant matmul diagram: X (BT, 768) @ W_lm (768, 50304) -> Logits (BT, 50304)
                x_mat = Rectangle(width=1.40, height=1.75, fill_color=lerp_hex("#000000", C_BLUE, 0.28), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.8).move_to([-4.60, 0.95, 0.0])
                x_lbl = MathTex(r"X", font_size=28, color=C_BLUE).move_to(x_mat)
                x_shp = MathTex(r"(BT,\,768)", font_size=18, color=C_SILVER).next_to(x_mat, DOWN, buff=0.12)

                times_sym = MathTex(r"\times", font_size=30, color=C_SILVER).move_to([-3.45, 0.95, 0.0])

                w_mat = Rectangle(width=2.95, height=1.20, fill_color=lerp_hex("#000000", C_GOLD, 0.28), fill_opacity=1.0, stroke_color=C_GOLD, stroke_width=1.8).move_to([-1.45, 0.95, 0.0])
                w_lbl = MathTex(r"W_{\text{lm}}", font_size=28, color=C_GOLD).move_to(w_mat)
                w_shp = MathTex(r"(768,\,50304)", font_size=18, color=C_GOLD).next_to(w_mat, DOWN, buff=0.12)

                eq_sym = MathTex(r"=", font_size=30, color=C_SILVER).move_to([0.55, 0.95, 0.0])

                z_mat = Rectangle(width=3.65, height=1.75, fill_color=lerp_hex("#000000", C_TEAL, 0.24), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.8).move_to([2.95, 0.95, 0.0])
                z_lbl = MathTex(r"\text{Logits}", font_size=27, color=C_TEAL).move_to(z_mat)
                z_shp = MathTex(r"(BT,\,50304)", font_size=18, color=C_TEAL).next_to(z_mat, DOWN, buff=0.12)

                matmul_grp = VGroup(x_mat, x_lbl, x_shp, times_sym, w_mat, w_lbl, w_shp, eq_sym, z_mat, z_lbl, z_shp)

                self.play(
                    FadeIn(matmul_grp, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b5_1b_fp8"):
                # BF16 vs FP8 E4M3 bit-field strip comparison
                def _bit_strip(bits: list[tuple[str, str]], title: str, y: float, x_left: float = -4.2) -> VGroup:
                    bw = 0.42
                    cells = VGroup()
                    for idx, (tag, col) in enumerate(bits):
                        r = Rectangle(
                            width=bw,
                            height=0.46,
                            fill_color=lerp_hex("#000000", col, 0.45),
                            fill_opacity=1.0,
                            stroke_color=col,
                            stroke_width=1.2,
                        ).move_to([x_left + idx * (bw + 0.04), y, 0.0])
                        t = MathTex(tag, font_size=16, color=C_WHITE).move_to(r)
                        cells.add(VGroup(r, t))
                    tl = MathTex(title, font_size=20, color=C_SILVER).next_to(cells, LEFT, buff=0.22)
                    return VGroup(tl, cells)

                bf16_bits = [("S", C_RED)] + [("E", C_BLUE)] * 8 + [("M", C_GOLD)] * 7
                fp8_bits = [("S", C_RED)] + [("E", C_TEAL)] * 4 + [("M", C_YELLOW)] * 3
                s_bf16 = _bit_strip(bf16_bits, r"\text{BF16 (16b)}", y=-1.05, x_left=-3.10)
                s_fp8 = _bit_strip(fp8_bits, r"\text{FP8 E4M3 (8b)}", y=-1.80, x_left=-3.10)
                speed_tag = _formula_box(r"2\times \text{ H100 Tensor Core FLOP/s}", color=C_GREEN, font_size=21)
                speed_tag.move_to([3.35, -1.80, 0.0])

                self.play(
                    FadeIn(s_bf16, shift=RIGHT * 0.10),
                    FadeIn(s_fp8, shift=RIGHT * 0.10),
                    FadeIn(speed_tag, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b5_1c_range"):
                range_box = _formula_box(
                    r"\text{FP8 E4M3 range: } [-448.0,\ +448.0]",
                    color=C_YELLOW,
                    font_size=23,
                ).move_to([0.0, -2.72, 0.0])

                self.play(
                    FadeIn(range_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            ch1_group = VGroup(matmul_grp, s_bf16, s_fp8, speed_tag, range_box)

        # -------------------------------------------------------------------
        # CHAPTER 2: Delayed amax Scaling & Quantize-Dequantize
        # -------------------------------------------------------------------
        with self.chapter(
            "Delayed amax Scaling",
            "scale = 448 / amax; q = clamp(round(x * scale), -448, 448); x_hat = q / scale.",
            slug="ch2_quant",
        ):
            with self.microbeat("b5_2a_scale"):
                hdr2 = MathTex(r"\text{Delayed-}\texttt{amax}\text{ Quantize \& Dequantize}", font_size=34, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.20, hi=0.42))

                x_vec = make_numeric_vector(
                    [1.40, -2.85, 3.20, -0.45],
                    color=C_BLUE,
                    cell_w=0.92,
                    cell_h=0.40,
                    font_size=20,
                    label_tex=r"x\ (\text{BF16})",
                    label_dir=UP,
                ).move_to([-4.65, -0.25, 0.0])

                scale_box = _formula_box(
                    r"\text{scale} = \frac{448.0}{\max(\text{amax},\ 10^{-12})} = \frac{448.0}{3.20} = 140.0",
                    color=C_GOLD,
                    font_size=22,
                ).move_to([0.35, 1.95, 0.0])

                self.play(
                    FadeOut(ch1_group),
                    FadeIn(x_vec, shift=RIGHT * 0.12),
                    FadeIn(scale_box, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b5_2b_quant"):
                arr_q = Arrow(x_vec.get_right() + RIGHT * 0.10, [-1.45, -0.25, 0.0], buff=0.06, color=C_GOLD, stroke_width=2.2)
                lbl_q = MathTex(r"\text{clamp}(\text{round}(x \cdot s))", font_size=18, color=C_GOLD).next_to(arr_q, UP, buff=0.12)

                q_vec = make_numeric_vector(
                    [196.0, -399.0, 448.0, -63.0],
                    color=C_TEAL,
                    cell_w=0.96,
                    cell_h=0.40,
                    font_size=20,
                    label_tex=r"q \in [-448, 448]",
                    label_dir=UP,
                    fmt="+.0f",
                ).move_to([-0.55, -0.25, 0.0])

                self.play(
                    GrowArrow(arr_q),
                    FadeIn(lbl_q, q_vec),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b5_2c_dequant"):
                arr_dq = Arrow(q_vec.get_right() + RIGHT * 0.10, [2.75, -0.25, 0.0], buff=0.06, color=C_GREEN, stroke_width=2.2)
                lbl_dq = MathTex(r"\div\ s", font_size=21, color=C_GREEN).next_to(arr_dq, UP, buff=0.12)

                xh_vec = make_numeric_vector(
                    [1.40, -2.85, 3.20, -0.45],
                    color=C_GREEN,
                    cell_w=0.92,
                    cell_h=0.40,
                    font_size=20,
                    label_tex=r"\hat{x} = q / s",
                    label_dir=UP,
                ).move_to([3.70, -0.25, 0.0])

                err_note = MathTex(r"\|\hat{x} - x\|_2 / \|x\|_2 < 1\%", font_size=21, color=C_GREEN).next_to(xh_vec, DOWN, buff=0.22)

                self.play(
                    GrowArrow(arr_dq),
                    FadeIn(lbl_dq, xh_vec, err_note),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b5_2d_outlier"):
                out_box = _formula_box(
                    r"\text{Outlier } x = +6.40 \ (2\,\text{amax}) \;\longrightarrow\; q = \text{clamp}(+896) = +448 \;\longrightarrow\; \hat{x} = +3.20\ (\text{no NaN!})",
                    color=C_RED,
                    font_size=19,
                ).move_to([0.0, -2.45, 0.0])

                self.play(
                    FadeIn(out_box, shift=UP * 0.12),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            ch2_group = VGroup(x_vec, scale_box, arr_q, lbl_q, q_vec, arr_dq, lbl_dq, xh_vec, err_note, out_box)

        # -------------------------------------------------------------------
        # CHAPTER 3: Offset Logits & Softmax Shift Invariance
        # -------------------------------------------------------------------
        with self.chapter(
            "Offset Logits & Softmax Invariance",
            "logits - logits.mean(-1, keepdim=True) centers around 0 with exact softmax.",
            slug="ch3_offset",
        ):
            with self.microbeat("b5_3a_drift"):
                hdr3 = MathTex(r"\text{Offset Logits: Centering Without Changing Softmax}", font_size=33, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.20, hi=0.42))
                self.set_shape_badge(r"z' = z - \bar{z}", color=C_GREY, run_time=0.18)

                # 6 logits with mean = 15.0 exactly: [16.2, 13.8, 17.5, 14.1, 15.0, 13.4]
                raw_z = [16.2, 13.8, 17.5, 14.1, 15.0, 13.4]
                mu_tr = ValueTracker(0.0)  # amount subtracted: 0 -> 15.0

                ax_z = Axes(
                    x_range=[-0.5, 5.8, 1],
                    y_range=[-4.0, 20.0, 5.0],
                    x_length=5.60,
                    y_length=4.45,
                    axis_config={"color": C_SILVER, "stroke_width": 1.5, "include_tip": False},
                ).move_to([-2.75, -0.35, 0.0])

                y_ticks_z = VGroup()
                for yv in (0, 5, 10, 15, 20):
                    y_ticks_z.add(MathTex(str(yv), font_size=17, color=C_GREY).next_to(ax_z.c2p(-0.5, yv), LEFT, buff=0.14))
                zero_line = Line(ax_z.c2p(-0.5, 0), ax_z.c2p(5.8, 0), color=C_TEAL, stroke_width=1.4)

                def _make_logit_bars():
                    shift = mu_tr.get_value()
                    grp = VGroup()
                    bw = 0.56
                    y0 = ax_z.c2p(0, 0)[1]
                    for i, zv in enumerate(raw_z):
                        val = zv - shift
                        y1 = ax_z.c2p(i + 0.25, val)[1]
                        h = max(0.05, abs(y1 - y0))
                        xc = ax_z.c2p(i + 0.25, 0)[0]
                        yc = 0.5 * (y0 + y1)
                        col = C_GOLD if shift < 7.5 else (C_TEAL if val >= 0 else C_BLUE)
                        bar = Rectangle(
                            width=bw,
                            height=h,
                            fill_color=lerp_hex("#000000", col, 0.52),
                            fill_opacity=1.0,
                            stroke_color=col,
                            stroke_width=1.5,
                        ).move_to([xc, yc, 0.0])
                        grp.add(bar)
                    # Mean line
                    cur_mu = 15.0 - shift
                    ml = DashedLine(
                        ax_z.c2p(-0.4, cur_mu),
                        ax_z.c2p(5.7, cur_mu),
                        color=C_YELLOW,
                        stroke_width=1.8,
                    )
                    ml_txt = MathTex(rf"\mu = {cur_mu:.1f}", font_size=19, color=C_YELLOW).next_to(ml, RIGHT, buff=0.10)
                    grp.add(ml, ml_txt)
                    return grp

                logit_bars = always_redraw(_make_logit_bars)
                drift_note = _formula_box(
                    r"\text{Drifted logits: } \mu = +15.0\ (\text{off-center!})",
                    color=C_GOLD,
                    font_size=20,
                ).move_to([3.35, 1.65, 0.0])

                self.play(
                    FadeOut(ch2_group),
                    Create(ax_z),
                    Create(zero_line),
                    FadeIn(y_ticks_z, logit_bars, drift_note),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b5_3b_center"):
                center_box = _formula_box(
                    r"z' = z - \text{mean}(z) \ \Rightarrow\ \mu = 0.0",
                    color=C_TEAL,
                    font_size=21,
                ).move_to([3.35, 0.65, 0.0])

                self.play(
                    mu_tr.animate.set_value(15.0),
                    FadeIn(center_box, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.80, lo=0.60, hi=2.20),
                    rate_func=smooth,
                )

            with self.microbeat("b5_3c_softmax"):
                proof1 = MathTex(
                    r"\frac{e^{z_i - \mu}}{\sum_j e^{z_j - \mu}} = \frac{e^{-\mu} e^{z_i}}{e^{-\mu} \sum_j e^{z_j}} = \text{softmax}(z)_i",
                    font_size=22,
                    color=C_WHITE,
                ).move_to([3.35, -0.65, 0.0])
                proof_frame = Rectangle(
                    width=proof1.width + 0.42,
                    height=proof1.height + 0.34,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.6,
                ).move_to(proof1)
                inv_lbl = MathTex(r"\text{Exact softmax invariance: } \|\Delta p\|_\infty = 0", font_size=19, color=C_GREEN)
                inv_lbl.next_to(proof_frame, DOWN, buff=0.22)

                self.play(
                    FadeIn(proof_frame),
                    Write(proof1),
                    FadeIn(inv_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.10),
                    rate_func=smooth,
                )

            ch3_group = VGroup(ax_z, zero_line, y_ticks_z, logit_bars, drift_note, center_box, proof_frame, proof1, inv_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 4: Fast FP8 lm_head Pipeline & Record #19
        # -------------------------------------------------------------------
        with self.chapter(
            "FP8 lm_head Payoff",
            "Delayed FP8 + offset logits cut training from 3.40m to 3.142m (Record #19).",
            slug="ch4_record19",
        ):
            with self.microbeat("b5_4a_pipeline"):
                hdr4 = MathTex(r"\text{FP8 } \texttt{lm\_head} \text{ Pipeline \& Record \#19}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\text{Record \#19}", color=C_GREY, run_time=0.18)

                b1 = make_gate_box(r"\text{Delayed Scale}", sub_tex=r"448/\text{amax}", color=C_GOLD, width=2.85, height=0.95)
                b2 = make_gate_box(r"\text{FP8 GEMM}", sub_tex=r"2\times \text{ H100}", color=C_TEAL, width=2.60, height=0.95)
                b3 = make_gate_box(r"\text{Offset Logits}", sub_tex=r"z - \bar{z}", color=C_BLUE, width=2.75, height=0.95)
                pipe = VGroup(b1, b2, b3).arrange(RIGHT, buff=0.85).move_to([0.0, 1.85, 0.0])
                a1 = Arrow(b1.get_right(), b2.get_left(), buff=0.08, color=C_SILVER, stroke_width=2.0)
                a2 = Arrow(b2.get_right(), b3.get_left(), buff=0.08, color=C_SILVER, stroke_width=2.0)

                self.play(
                    FadeOut(ch3_group),
                    LaggedStart(*[FadeIn(b, shift=DOWN * 0.10) for b in pipe], lag_ratio=0.14),
                    GrowArrow(a1),
                    GrowArrow(a2),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.95),
                    rate_func=smooth,
                )

            with self.microbeat("b5_4b_error"):
                m1 = _formula_box(r"\text{FP8 L2 Error} < 1.0\%", color=C_TEAL, font_size=22).move_to([-3.10, -0.30, 0.0])
                m2 = _formula_box(r"\text{Softmax Drift} = 0.000000", color=C_BLUE, font_size=22).move_to([-3.10, -1.45, 0.0])

                self.play(
                    FadeIn(m1, shift=RIGHT * 0.12),
                    FadeIn(m2, shift=RIGHT * 0.12),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("b5_4c_record"):
                bars = _bar_compare(
                    left_label=r"\text{BF16 head}",
                    left_val=3.40,
                    left_tex=r"3.40\text{m}",
                    left_color=C_GREY,
                    right_label=r"\text{FP8 head}",
                    right_val=3.142,
                    right_tex=r"3.142\text{m}",
                    right_color=C_GREEN,
                    max_val=3.8,
                    max_h=2.20,
                    bar_w=1.25,
                    gap=1.40,
                    center=(2.95, -0.75, 0.0),
                )
                self.play(
                    FadeIn(bars.baseline, bars.labels),
                    GrowFromEdge(bars.bars[0], DOWN),
                    GrowFromEdge(bars.bars[1], DOWN),
                    FadeIn(bars.values),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.10),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 11:b6 — Merged QKV Projection & Batched Muon Orthogonalization
# ===========================================================================
class Step11B6(BeatScene):
    step_id = "13:b6"
    step_title = "Merged QKV Projection & Batched Muon Orthogonalization"

    NARRATION = [
        # Chapter 1: Merged QKV Projection
        {
            "id": "b6_1a_three",
            "narration": "Running queries, keys, and values as three separate linear layers launches three small kernels and reads the input activation tensor from GPU memory three times.",
            "pause": 0.25,
        },
        {
            "id": "b6_1b_cat",
            "narration": "Concatenating the three weight matrices along dimension zero fuses them into one tall contiguous matrix for a single high utilization matrix multiply.",
            "pause": 0.25,
        },
        {
            "id": "b6_1c_chunk",
            "narration": "Splitting the output with chunk three along the last dimension recovers exact queries, keys, and values while reading the input only once.",
            "pause": 0.35,
        },
        # Chapter 2: Stacking Per-Layer Muon Gradients into 3D
        {
            "id": "b6_2a_loop",
            "narration": "Next look at the Muon optimizer: looping over individual layer gradient matrices launches dozens of tiny sequential Newton Schulz kernels that starve the GPU.",
            "pause": 0.25,
        },
        {
            "id": "b6_2b_stack",
            "narration": "Stacking N same shaped layer gradients into one three dimensional tensor of shape N by M by K lets the GPU orthogonalize all layers simultaneously.",
            "pause": 0.25,
        },
        {
            "id": "b6_2c_norm",
            "narration": "To normalize each layer independently, compute the Frobenius norm over the last two axes minus two and minus one with keepdim equal to True.",
            "pause": 0.35,
        },
        # Chapter 3: Batched 3D Newton-Schulz5 Iteration
        {
            "id": "b6_3a_mt",
            "narration": "When a matrix slice is taller than it is wide, we transpose only the last two dimensions using dot mT so the Gram matrix stays compact.",
            "pause": 0.25,
        },
        {
            "id": "b6_3b_iter",
            "narration": "Each of the five quintic Newton Schulz steps runs batched matrix multiplies X times X dot mT across all N layers in parallel.",
            "pause": 0.25,
        },
        {
            "id": "b6_3c_poly",
            "narration": "Watch the scattered singular values of every layer slice snap onto the unit orthogonal plateau together over just five iterations.",
            "pause": 0.25,
        },
        {
            "id": "b6_3d_untranspose",
            "narration": "Finally, transpose tall batches back with dot mT and cast to the original dtype, matching the per matrix loop on both tall and wide shapes.",
            "pause": 0.35,
        },
        # Chapter 4: Breaking the 3-Minute Barrier (Record #20)
        {
            "id": "b6_4a_kernels",
            "narration": "Comparing the GPU timelines shows how merging QKV and batching Newton Schulz eliminates launch gaps and saturates the tensor cores.",
            "pause": 0.25,
        },
        {
            "id": "b6_4b_speedup",
            "narration": "Both optimizations are mathematically exact equivalents of the unmerged baselines, delivering pure hardware efficiency with zero loss penalty.",
            "pause": 0.25,
        },
        {
            "id": "b6_4c_record",
            "narration": "Together these fusions crowned speedrun record twenty, smashing the historic three minute barrier at two point nine nine two minutes.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Merged QKV Projection
        # -------------------------------------------------------------------
        with self.chapter(
            "Merged QKV GEMM",
            "cat([W_q, W_k, W_v], dim=0) -> 1 F.linear -> chunk(3, dim=-1).",
            slug="ch1_qkv",
        ):
            with self.microbeat("b6_1a_three"):
                hdr = MathTex(r"\text{Merged QKV Projection: 3 GEMMs } \to \text{ 1 GEMM}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"W_{\text{qkv}} \in \mathbb{R}^{3D \times D}", color=C_GREY, run_time=0.18)

                x_box = make_gate_box(r"X", sub_tex=r"(B,T,D)", color=C_WHITE, width=1.65, height=1.25).move_to([-4.85, 0.0, 0.0])

                wq = make_gate_box(r"W_q", color=C_BLUE, width=1.40, height=0.72).move_to([-1.65, 1.45, 0.0])
                wk = make_gate_box(r"W_k", color=C_TEAL, width=1.40, height=0.72).move_to([-1.65, 0.0, 0.0])
                wv = make_gate_box(r"W_v", color=C_GOLD, width=1.40, height=0.72).move_to([-1.65, -1.45, 0.0])
                a_q = Arrow(x_box.get_right(), wq.get_left(), buff=0.08, color=C_BLUE, stroke_width=1.8)
                a_k = Arrow(x_box.get_right(), wk.get_left(), buff=0.08, color=C_TEAL, stroke_width=1.8)
                a_v = Arrow(x_box.get_right(), wv.get_left(), buff=0.08, color=C_GOLD, stroke_width=1.8)

                read_warn = MathTex(r"3\times \text{ HBM reads of } X", font_size=20, color=C_RED).move_to([-3.35, -2.35, 0.0])

                self.play(
                    FadeIn(x_box, wq, wk, wv),
                    GrowArrow(a_q),
                    GrowArrow(a_k),
                    GrowArrow(a_v),
                    FadeIn(read_warn),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b6_1b_cat"):
                # Stack W_q, W_k, W_v into one contiguous W_qkv block
                wq_m = Rectangle(width=1.55, height=0.76, fill_color=lerp_hex("#000000", C_BLUE, 0.30), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.5)
                wk_m = Rectangle(width=1.55, height=0.76, fill_color=lerp_hex("#000000", C_TEAL, 0.30), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.5)
                wv_m = Rectangle(width=1.55, height=0.76, fill_color=lerp_hex("#000000", C_GOLD, 0.30), fill_opacity=1.0, stroke_color=C_GOLD, stroke_width=1.5)
                stack_w = VGroup(wq_m, wk_m, wv_m).arrange(DOWN, buff=0.0).move_to([-1.25, 0.0, 0.0])
                lbl_wq = MathTex(r"W_q", font_size=22, color=C_BLUE).move_to(wq_m)
                lbl_wk = MathTex(r"W_k", font_size=22, color=C_TEAL).move_to(wk_m)
                lbl_wv = MathTex(r"W_v", font_size=22, color=C_GOLD).move_to(wv_m)
                w_frame = SurroundingRectangle(stack_w, color=C_WHITE, buff=0.06, stroke_width=2.0)
                w_title = MathTex(r"W_{\text{qkv}}\ (3D \times D)", font_size=20, color=C_WHITE).next_to(w_frame, UP, buff=0.14)

                a_one = Arrow(x_box.get_right(), w_frame.get_left(), buff=0.10, color=C_GREEN, stroke_width=3.0)
                one_tag = MathTex(r"1\times \text{ HBM read}", font_size=20, color=C_GREEN).next_to(a_one, UP, buff=0.14)

                self.play(
                    FadeOut(wq, wk, wv, a_q, a_k, a_v, read_warn),
                    FadeIn(stack_w, lbl_wq, lbl_wk, lbl_wv, w_frame, w_title),
                    GrowArrow(a_one),
                    FadeIn(one_tag),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("b6_1c_chunk"):
                a_out = Arrow(w_frame.get_right(), [1.15, 0.0, 0.0], buff=0.10, color=C_SILVER, stroke_width=2.2)
                q_out = make_gate_box(r"Q", color=C_BLUE, width=1.15, height=0.76)
                k_out = make_gate_box(r"K", color=C_TEAL, width=1.15, height=0.76)
                v_out = make_gate_box(r"V", color=C_GOLD, width=1.15, height=0.76)
                qkv_out = VGroup(q_out, k_out, v_out).arrange(RIGHT, buff=0.22).move_to([3.30, 0.0, 0.0])
                chunk_lbl = MathTex(r"\texttt{qkv.chunk(3, dim=-1)}", font_size=21, color=C_YELLOW).next_to(qkv_out, UP, buff=0.22)
                eq_qkv = _formula_box(
                    r"\texttt{F.linear(x, cat([w\_q, w\_k, w\_v], 0)).chunk(3, -1)}",
                    color=C_TEAL,
                    font_size=20,
                ).move_to([0.0, -2.45, 0.0])

                self.play(
                    GrowArrow(a_out),
                    LaggedStart(*[FadeIn(o, shift=RIGHT * 0.14) for o in qkv_out], lag_ratio=0.14),
                    FadeIn(chunk_lbl, eq_qkv),
                    run_time=self.cue_time(0.78, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            ch1_group = VGroup(
                x_box, stack_w, lbl_wq, lbl_wk, lbl_wv, w_frame, w_title,
                a_one, one_tag, a_out, qkv_out, chunk_lbl, eq_qkv,
            )

        # -------------------------------------------------------------------
        # CHAPTER 2: Stacking Per-Layer Muon Gradients into 3D
        # -------------------------------------------------------------------
        with self.chapter(
            "3D Stacked Muon Batch",
            "Stack N layer gradients into (N, M, K) and normalize over dim=(-2, -1).",
            slug="ch2_stack",
        ):
            with self.microbeat("b6_2a_loop"):
                hdr2 = MathTex(r"\text{Batched Muon: Stacking } N \text{ Gradients into 3D}", font_size=34, color=C_TEAL)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.22, lo=0.20, hi=0.42))
                self.set_shape_badge(r"G \in \mathbb{R}^{N \times M \times K}", color=C_GREY, run_time=0.18)

                slice_colors = [C_BLUE, C_TEAL, C_GOLD, C_PURPLE]
                serial_mats = VGroup()
                for i, col in enumerate(slice_colors):
                    m = Rectangle(
                        width=1.40,
                        height=1.85,
                        fill_color=lerp_hex("#000000", col, 0.28),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.7,
                    ).move_to([-4.20 + i * 2.15, 0.35, 0.0])
                    lbl = MathTex(rf"G_{i}", font_size=26, color=col).move_to(m)
                    shp = MathTex(r"(24, 16)", font_size=17, color=C_SILVER).next_to(m, DOWN, buff=0.12)
                    serial_mats.add(VGroup(m, lbl, shp))

                loop_warn = _formula_box(
                    r"\text{Serial Python loop: } N \text{ small NS5 launches starve tensor cores}",
                    color=C_RED,
                    font_size=21,
                ).move_to([0.0, -2.05, 0.0])

                self.play(
                    FadeOut(ch1_group),
                    LaggedStart(*[FadeIn(s, shift=UP * 0.10) for s in serial_mats], lag_ratio=0.12),
                    FadeIn(loop_warn),
                    run_time=self.cue_time(0.76, lo=0.45, hi=2.00),
                    rate_func=smooth,
                )

            with self.microbeat("b6_2b_stack"):
                # Layered 3D stack representation on the left
                stack_slices = VGroup()
                for i in range(3, -1, -1):
                    col = slice_colors[i]
                    off = np.array([i * 0.28, i * 0.22, 0.0])
                    r = Rectangle(
                        width=1.75,
                        height=2.25,
                        fill_color=lerp_hex("#05080D", col, 0.32),
                        fill_opacity=0.92,
                        stroke_color=col,
                        stroke_width=1.9,
                    ).move_to([-3.35, -0.35, 0.0] + off)
                    t = MathTex(rf"G_{i}", font_size=22, color=col).move_to(r.get_corner(UL) + np.array([0.34, -0.28, 0.0]))
                    stack_slices.add(VGroup(r, t))

                stack_tag = MathTex(r"G:\ (N=4,\ M=24,\ K=16)", font_size=22, color=C_WHITE).move_to([-2.95, -2.20, 0.0])
                stack_note = _formula_box(
                    r"\text{One 3D tensor } (N, M, K) \;\Rightarrow\; \text{1 batched GEMM}",
                    color=C_TEAL,
                    font_size=21,
                ).move_to([2.65, 1.35, 0.0])

                self.play(
                    FadeOut(serial_mats, loop_warn),
                    LaggedStart(*[FadeIn(s, shift=LEFT * 0.14) for s in stack_slices], lag_ratio=0.12),
                    FadeIn(stack_tag, stack_note),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("b6_2c_norm"):
                norm_box = _formula_box(
                    r"X = \frac{X}{\|X\|_{F,\ \text{dim}=(-2,-1)} + \varepsilon}",
                    color=C_YELLOW,
                    font_size=25,
                ).move_to([2.65, -0.25, 0.0])
                norm_sub = MathTex(
                    r"\texttt{keepdim=True} \implies \text{shape } (N, 1, 1) \text{ per-slice norm}",
                    font_size=19,
                    color=C_SILVER,
                ).next_to(norm_box, DOWN, buff=0.22)

                self.play(
                    FadeIn(norm_box, shift=UP * 0.10),
                    FadeIn(norm_sub),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.95),
                    rate_func=smooth,
                )

            ch2_group = VGroup(stack_slices, stack_tag, stack_note, norm_box, norm_sub)

        # -------------------------------------------------------------------
        # CHAPTER 3: Batched 3D Newton-Schulz5 Iteration
        # -------------------------------------------------------------------
        with self.chapter(
            "Batched 3D Newton-Schulz5",
            "Use .mT for batched transpose; 5 quintic steps drive all singular values to 1.",
            slug="ch3_ns5",
        ):
            with self.microbeat("b6_3a_mt"):
                hdr3 = MathTex(r"\text{Batched Newton-Schulz5: } \texttt{.mT} \text{ \& Quintic Convergence}", font_size=32, color=C_GOLD)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.22, lo=0.20, hi=0.42))

                mt_box = _formula_box(
                    r"\text{if } M > K:\quad X \leftarrow X.\texttt{mT}\ \ (4, 24, 16) \to (4, 16, 24)",
                    color=C_GOLD,
                    font_size=21,
                ).move_to([-2.40, 1.90, 0.0])
                mt_warn = MathTex(
                    r"\text{Never } \texttt{.T}\ (\text{which reverses axis } N!)",
                    font_size=19,
                    color=C_RED,
                ).next_to(mt_box, DOWN, buff=0.16)

                self.play(
                    FadeOut(ch2_group),
                    FadeIn(mt_box, shift=DOWN * 0.10),
                    FadeIn(mt_warn),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("b6_3b_iter"):
                step_eq = MathTex(
                    r"A &= X X^{\top} \quad (N, 16, 16) \\"
                    r"B &= b A + c A^2 \\"
                    r"X &\leftarrow a X + B X",
                    font_size=24,
                    color=C_WHITE,
                ).move_to([-3.25, -0.55, 0.0])
                step_frame = Rectangle(
                    width=step_eq.width + 0.45,
                    height=step_eq.height + 0.42,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.6,
                ).move_to(step_eq)
                coeff_lbl = MathTex(r"(a,b,c) = (3.4445,\,-4.7750,\,2.0315)", font_size=18, color=C_TEAL)
                coeff_lbl.next_to(step_frame, DOWN, buff=0.18)

                self.play(
                    FadeIn(step_frame),
                    Write(step_eq),
                    FadeIn(coeff_lbl),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("b6_3c_poly"):
                # Live animated singular value convergence across 5 Newton-Schulz iterations
                ax_sv = Axes(
                    x_range=[0, 5.2, 1],
                    y_range=[0.0, 1.35, 0.5],
                    x_length=5.10,
                    y_length=3.65,
                    axis_config={"color": C_SILVER, "stroke_width": 1.5, "include_tip": False},
                ).move_to([3.05, -0.25, 0.0])

                sv_x_lbl = MathTex(r"\text{NS5 step } t", font_size=19, color=C_SILVER).next_to(ax_sv.x_axis, DOWN, buff=0.30)
                sv_y_lbl = MathTex(r"\sigma_i", font_size=22, color=C_YELLOW).next_to(ax_sv.y_axis, UP, buff=0.08)
                unit_line = DashedLine(ax_sv.c2p(0, 1.0), ax_sv.c2p(5.0, 1.0), color=C_YELLOW, stroke_width=1.6)
                unit_lbl = MathTex(r"1.0", font_size=18, color=C_YELLOW).next_to(ax_sv.c2p(0, 1.0), LEFT, buff=0.12)

                # Compute exact quintic polynomial trajectories for 4 initial singular values
                a_c, b_c, c_c = 3.4445, -4.7750, 2.0315
                init_svs = [0.18, 0.42, 0.72, 0.96]
                sv_cols = [C_BLUE, C_TEAL, C_GOLD, C_PURPLE]
                trajs = []
                for s0 in init_svs:
                    pts = [s0]
                    s = s0
                    for _ in range(5):
                        s = a_c * s + b_c * (s ** 3) + c_c * (s ** 5)
                        pts.append(s)
                    trajs.append(pts)

                t_tr = ValueTracker(0.0)

                def _sv_curves():
                    t_cur = t_tr.get_value()
                    grp = VGroup()
                    for pts, col in zip(trajs, sv_cols):
                        segs = VGroup()
                        for k in range(5):
                            if t_cur <= k:
                                break
                            frac = min(1.0, t_cur - k)
                            p0 = ax_sv.c2p(k, pts[k])
                            p1 = ax_sv.c2p(k + frac, pts[k] + frac * (pts[k + 1] - pts[k]))
                            segs.add(Line(p0, p1, color=col, stroke_width=2.6))
                        # Current head dot
                        idx = min(4, int(t_cur))
                        fr = t_cur - idx
                        val = pts[idx] + fr * (pts[idx + 1] - pts[idx])
                        dot = Dot(ax_sv.c2p(t_cur, val), radius=0.065, color=col)
                        grp.add(segs, dot)
                    return grp

                sv_plot = always_redraw(_sv_curves)

                self.play(
                    Create(ax_sv),
                    Create(unit_line),
                    FadeIn(sv_x_lbl, sv_y_lbl, unit_lbl, sv_plot),
                    run_time=self.cue_time(0.28, lo=0.25, hi=0.60, leave=0.45),
                    rate_func=smooth,
                )
                self.play(
                    t_tr.animate.set_value(5.0),
                    run_time=self.cue_time(0.78, lo=0.60, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b6_3d_untranspose"):
                un_box = _formula_box(
                    r"\text{if transposed: } X \leftarrow X.\texttt{mT};\ \ \text{return } X.\texttt{to(G.dtype)}",
                    color=C_GREEN,
                    font_size=19,
                ).move_to([0.0, -2.75, 0.0])

                self.play(
                    FadeIn(un_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

            ch3_group = VGroup(
                mt_box, mt_warn, step_frame, step_eq, coeff_lbl,
                ax_sv, unit_line, sv_x_lbl, sv_y_lbl, unit_lbl, sv_plot, un_box,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Breaking the 3-Minute Barrier (Record #20)
        # -------------------------------------------------------------------
        with self.chapter(
            "Breaking 3 Minutes",
            "Fused QKV + batched 3D Muon smash 3 minutes: 3.142m -> 2.992m (Record #20).",
            slug="ch4_sub3m",
        ):
            with self.microbeat("b6_4a_kernels"):
                hdr4 = MathTex(r"\text{Record \#20: Breaking the 3-Minute Barrier}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.22, lo=0.20, hi=0.42))
                self.set_shape_badge(r"\text{Record \#20: } 2.992\text{m}", color=C_GREEN, run_time=0.18)

                # GPU kernel timeline comparison on the left
                y_ser = 1.40
                y_fus = 0.05
                ser_lbl = MathTex(r"\text{Serial}", font_size=21, color=C_RED).move_to([-5.35, y_ser, 0.0])
                fus_lbl = MathTex(r"\text{Fused}", font_size=21, color=C_TEAL).move_to([-5.35, y_fus, 0.0])

                ser_blocks = VGroup()
                ser_specs = [
                    (-4.20, 0.58, C_BLUE, "Q"),
                    (-3.35, 0.58, C_TEAL, "K"),
                    (-2.50, 0.58, C_GOLD, "V"),
                    (-1.45, 0.42, C_PURPLE, "0"),
                    (-0.80, 0.42, C_PURPLE, "1"),
                    (-0.15, 0.42, C_PURPLE, "2"),
                    (0.50, 0.42, C_PURPLE, "3"),
                ]
                for cx, w, col, tag in ser_specs:
                    r = Rectangle(
                        width=w,
                        height=0.56,
                        fill_color=lerp_hex("#000000", col, 0.40),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.4,
                    ).move_to([cx, y_ser, 0.0])
                    t = MathTex(tag, font_size=18, color=C_WHITE).move_to(r)
                    ser_blocks.add(VGroup(r, t))

                fus_qkv = Rectangle(
                    width=1.55,
                    height=0.56,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.55),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.8,
                ).move_to([-3.72, y_fus, 0.0])
                fus_qkv_t = MathTex(r"\text{QKV}", font_size=20, color=C_WHITE).move_to(fus_qkv)

                fus_ns = Rectangle(
                    width=1.45,
                    height=0.56,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.55),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.8,
                ).move_to([-2.05, y_fus, 0.0])
                fus_ns_t = MathTex(r"\text{3D NS5}", font_size=19, color=C_WHITE).move_to(fus_ns)
                fus_blocks = VGroup(fus_qkv, fus_qkv_t, fus_ns, fus_ns_t)

                saved_arr = Arrow([-1.25, y_fus, 0.0], [0.70, y_fus, 0.0], buff=0.04, color=C_YELLOW, stroke_width=2.0)
                saved_txt = MathTex(r"\text{Idle gaps gone}", font_size=19, color=C_YELLOW).next_to(saved_arr, DOWN, buff=0.14)

                self.play(
                    FadeOut(ch3_group),
                    FadeIn(ser_lbl, fus_lbl),
                    LaggedStart(*[FadeIn(b, shift=RIGHT * 0.08) for b in ser_blocks], lag_ratio=0.07),
                    FadeIn(fus_blocks),
                    GrowArrow(saved_arr),
                    FadeIn(saved_txt),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.10),
                    rate_func=smooth,
                )

            with self.microbeat("b6_4b_speedup"):
                exact_box = _formula_box(
                    r"\text{Exact math equivalence: } \Delta_{\text{QKV}} < 10^{-5},\ \Delta_{\text{NS5}} < 10^{-4}",
                    color=C_BLUE,
                    font_size=20,
                ).move_to([-2.35, -1.85, 0.0])

                self.play(
                    FadeIn(exact_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("b6_4c_record"):
                bars = _bar_compare(
                    left_label=r"\text{Rec \#19}",
                    left_val=3.142,
                    left_tex=r"3.142\text{m}",
                    left_color=C_GREY,
                    right_label=r"\text{Rec \#20}",
                    right_val=2.992,
                    right_tex=r"2.992\text{m}",
                    right_color=C_GREEN,
                    max_val=3.55,
                    max_h=2.70,
                    bar_w=1.20,
                    gap=1.35,
                    center=(3.65, -0.35, 0.0),
                )
                # 3.00m historic threshold dashed line
                base_y = -0.35 - 2.70 / 2.0
                y_3m = base_y + (3.00 / 3.55) * 2.70
                line_3m = DashedLine(
                    [1.65, y_3m, 0.0],
                    [5.65, y_3m, 0.0],
                    color=C_YELLOW,
                    stroke_width=2.0,
                )
                lbl_3m = MathTex(r"3.00\text{m}", font_size=19, color=C_YELLOW).next_to(line_3m, LEFT, buff=0.10)

                self.play(
                    FadeIn(bars.baseline, bars.labels),
                    GrowFromEdge(bars.bars[0], DOWN),
                    GrowFromEdge(bars.bars[1], DOWN),
                    FadeIn(bars.values),
                    Create(line_3m),
                    FadeIn(lbl_3m),
                    run_time=self.cue_time(0.78, lo=0.50, hi=2.10),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
