"""Video 9 Parts H and I: Final Hour (Grant Sanderson 3b1b Manim CE 0.22.1).

Six scenes matching Andrej Karpathy's GPT-2 final-hour steps in steps/v09.py:
  - Step9H1 (9:h1): GPT.from_pretrained: transpose Conv1D weights and copy HF state_dict
  - Step9H2 (9:h2): Sharded FineWeb-Edu DataLoaderLite with multi-rank stride
  - Step9H3 (9:h3): Validation loss evaluation loop with DDP all_reduce
  - Step9H4 (9:h4): HellaSwag zero-shot completion evaluation
  - Step9H5 (9:h5): torchrun DDP environment setup
  - Step9I1 (9:i1): Checkpoint save and resume for long cloud runs
"""
from __future__ import annotations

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
    Indicate,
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
    BeatMovingCameraScene,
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
    make_gate_box,
    make_numeric_vector,
)


def _code_box(
    tex: str,
    color: str = C_TEAL,
    font_size: int = 23,
    pad_x: float = 0.38,
    pad_y: float = 0.22,
    solid_fill: bool = False,
) -> VGroup:
    """Sharp-corner 3b1b formula/code frame with unified MathTex typography."""
    text_color = BLACK if (solid_fill and color == C_YELLOW) else color
    fill_color = color if solid_fill else lerp_hex("#000000", color, 0.13)
    label = MathTex(tex, font_size=font_size, color=text_color)
    box = Rectangle(
        width=label.width + pad_x,
        height=label.height + pad_y,
        fill_color=fill_color,
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    label.move_to(box.get_center())
    g = VGroup(box, label)
    g.box = box
    g.label = label
    return g


def _yellow_pill(tex: str, font_size: int = 20, pad_x: float = 0.28, pad_y: float = 0.16) -> VGroup:
    """Sharp-corner bright yellow highlight badge with crisp black (#000000) text."""
    return _code_box(tex, color=C_YELLOW, font_size=font_size, pad_x=pad_x, pad_y=pad_y, solid_fill=True)


def _make_matrix_box(
    rows: list[list[str]],
    color: str = C_BLUE,
    cell_w: float = 0.86,
    cell_h: float = 0.50,
    gap: float = 0.05,
    font_size: int = 21,
) -> VGroup:
    """Sharp-corner matrix with individually addressable cells and thin brackets."""
    n_r = len(rows)
    n_c = len(rows[0])
    grid = VGroup()
    cells: list[list[VGroup]] = []
    for r in range(n_r):
        row_cells = []
        for c in range(n_c):
            rect = Rectangle(
                width=cell_w,
                height=cell_h,
                fill_color=lerp_hex("#05090F", color, 0.14 + 0.08 * ((r + c) % 2)),
                fill_opacity=1.0,
                stroke_color=lerp_hex(C_DIM, color, 0.45),
                stroke_width=1.0,
            )
            rect.move_to(
                [
                    (c - (n_c - 1) / 2.0) * (cell_w + gap),
                    ((n_r - 1) / 2.0 - r) * (cell_h + gap),
                    0.0,
                ]
            )
            txt = MathTex(rows[r][c], font_size=font_size, color=C_WHITE).move_to(rect.get_center())
            cell = VGroup(rect, txt)
            cell.rect = rect
            cell.txt = txt
            grid.add(cell)
            row_cells.append(cell)
        cells.append(row_cells)
    brackets = make_brackets(grid, color=lerp_hex(C_SILVER, color, 0.5), buff=0.09, tick=0.10, stroke_width=1.9)
    grp = VGroup(grid, brackets)
    grp.grid = grid
    grp.cells = cells
    grp.brackets = brackets
    return grp


# ===========================================================================
# 9:h1 — GPT.from_pretrained: transpose Conv1D weights and copy HF state_dict
# ===========================================================================
class Step9H1(BeatScene):
    step_id = "9:h1"
    step_title = "GPT.from_pretrained: transpose Conv1D weights and copy HF state_dict"

    NARRATION = [
        # Chapter 1: Two Weight Layouts
        {
            "id": "h1_1a_match",
            "narration": "To verify our GPT two architecture, we load OpenAI's official HuggingFace checkpoint straight into our PyTorch state dict.",
            "pause": 0.25,
        },
        {
            "id": "h1_1b_conv1d",
            "narration": "Most tensors match one to one, but HuggingFace stores four linear layers as legacy Conv1D weights transposed relative to nn Linear.",
            "pause": 0.25,
        },
        {
            "id": "h1_1c_four_keys",
            "narration": "Those four transposed suffixes are attn c attn, attn c proj, mlp c fc, and mlp c proj inside every transformer block.",
            "pause": 0.35,
        },
        # Chapter 2: The Transpose Flip
        {
            "id": "h1_2a_grid",
            "narration": "A Conv1D weight stores input channels along rows and output channels along columns, giving shape in by out.",
            "pause": 0.25,
        },
        {
            "id": "h1_2b_flip",
            "narration": "Calling dot t flips every row into a column so the matrix matches PyTorch nn Linear's out by in layout.",
            "pause": 0.25,
        },
        {
            "id": "h1_2c_equiv",
            "narration": "Because nn Linear multiplies by the transpose of its weight, transposing once at load time makes the forward pass mathematically identical.",
            "pause": 0.35,
        },
        # Chapter 3: Shape Assertions and In-Place Copy
        {
            "id": "h1_3a_branch",
            "narration": "Inside from pretrained, we loop over every HuggingFace key and test whether it ends with one of the four transposed suffixes.",
            "pause": 0.25,
        },
        {
            "id": "h1_3b_assert",
            "narration": "Transposed keys assert that the reversed shape matches our parameter, while all other keys assert exact shape equality.",
            "pause": 0.25,
        },
        {
            "id": "h1_3c_nograd",
            "narration": "Each tensor is then copied in place with copy underscore inside torch no grad so autograd stays clean.",
            "pause": 0.35,
        },
        # Chapter 4: Bit-Exact Logit Verification
        {
            "id": "h1_4a_forward",
            "narration": "Now we run the exact same token batch through both the HuggingFace Conv1D reference and our loaded GPT model.",
            "pause": 0.25,
        },
        {
            "id": "h1_4b_spectrum",
            "narration": "Every output logit lines up across the entire vocabulary within one part in one hundred thousand.",
            "pause": 0.25,
        },
        {
            "id": "h1_4c_summary",
            "narration": "Matching OpenAI's pretrained logits proves every layer, residual path, and projection in our model is wired accurately.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Two Weight Layouts
        # -------------------------------------------------------------------
        with self.chapter(
            "Two Weight Layouts",
            "HuggingFace GPT-2 stores 4 Conv1D weight matrices transposed compared to PyTorch nn.Linear.",
            slug="ch1_layouts",
        ):
            with self.microbeat("h1_1a_match"):
                hdr = MathTex(r"\text{GPT.from\_pretrained: } \text{sd\_hf} \rightarrow \text{sd}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\text{state\_dict alignment}", color=C_GREY, run_time=0.22)

                keys_spec = [
                    (r"\text{wte.weight}", r"(V, C)", r"(V, C)", False),
                    (r"\text{wpe.weight}", r"(T, C)", r"(T, C)", False),
                    (r"\text{ln\_1.weight}", r"(C,)", r"(C,)", False),
                    (r"\text{attn.c\_attn.weight}", r"(C, 3C)", r"(3C, C)", True),
                    (r"\text{attn.c\_proj.weight}", r"(C, C)", r"(C, C)", True),
                    (r"\text{mlp.c\_fc.weight}", r"(C, 4C)", r"(4C, C)", True),
                    (r"\text{mlp.c\_proj.weight}", r"(4C, C)", r"(C, 4C)", True),
                ]

                left_title = MathTex(r"\text{sd\_hf (HuggingFace Conv1D)}", font_size=22, color=C_GOLD).move_to([-3.25, 2.38, 0.0])
                right_title = MathTex(r"\text{sd (PyTorch nn.Linear)}", font_size=22, color=C_BLUE).move_to([3.25, 2.38, 0.0])

                left_rows = VGroup()
                right_rows = VGroup()
                connectors = VGroup()
                for idx, (k_tex, s_hf, s_pt, is_t) in enumerate(keys_spec):
                    y = 1.72 - idx * 0.64
                    row_c = C_GOLD if is_t else C_SILVER
                    l_box = Rectangle(
                        width=4.35,
                        height=0.50,
                        fill_color=lerp_hex("#000000", C_GOLD if is_t else C_DIM, 0.14 if is_t else 0.35),
                        fill_opacity=1.0,
                        stroke_color=C_GOLD if is_t else C_DIM,
                        stroke_width=1.4 if is_t else 0.9,
                    ).move_to([-3.25, y, 0.0])
                    l_k = MathTex(k_tex, font_size=19, color=row_c).move_to(l_box.get_center()).align_to(l_box, LEFT).shift(RIGHT * 0.16)
                    l_s = MathTex(s_hf, font_size=18, color=C_WHITE).move_to(l_box.get_center()).align_to(l_box, RIGHT).shift(LEFT * 0.16)
                    left_rows.add(VGroup(l_box, l_k, l_s))

                    r_box = Rectangle(
                        width=4.35,
                        height=0.50,
                        fill_color=lerp_hex("#000000", C_BLUE if is_t else C_DIM, 0.14 if is_t else 0.35),
                        fill_opacity=1.0,
                        stroke_color=C_BLUE if is_t else C_DIM,
                        stroke_width=1.4 if is_t else 0.9,
                    ).move_to([3.25, y, 0.0])
                    r_k = MathTex(k_tex, font_size=19, color=C_BLUE if is_t else C_SILVER).move_to(r_box.get_center()).align_to(r_box, LEFT).shift(RIGHT * 0.16)
                    r_s = MathTex(s_pt, font_size=18, color=C_WHITE).move_to(r_box.get_center()).align_to(r_box, RIGHT).shift(LEFT * 0.16)
                    right_rows.add(VGroup(r_box, r_k, r_s))

                    arr = Arrow(
                        l_box.get_right() + RIGHT * 0.06,
                        r_box.get_left() + LEFT * 0.06,
                        buff=0.04,
                        color=C_GOLD if is_t else C_DIM,
                        stroke_width=2.0 if is_t else 1.2,
                        max_tip_length_to_length_ratio=0.14,
                    )
                    connectors.add(arr)

                self.play(
                    FadeIn(left_title, right_title),
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.12) for r in left_rows], lag_ratio=0.08),
                    LaggedStart(*[FadeIn(r, shift=LEFT * 0.12) for r in right_rows], lag_ratio=0.08),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.90),
                    rate_func=smooth,
                )

            with self.microbeat("h1_1b_conv1d"):
                # Connect direct vs transposed arrows + buffer skip note
                t_badges = VGroup()
                for idx in range(3, 7):
                    b = _yellow_pill(r".t()", font_size=16, pad_x=0.18, pad_y=0.08)
                    b.move_to(connectors[idx].get_center() + UP * 0.0)
                    t_badges.add(b)
                skip_note = MathTex(
                    r"\text{Skipped buffers: } \texttt{attn.bias},\; \texttt{attn.masked\_bias}",
                    font_size=19,
                    color=C_GREY,
                ).move_to([0.0, -2.75, 0.0])

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in connectors], lag_ratio=0.07),
                    FadeIn(skip_note),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("h1_1c_four_keys"):
                hi_frame = SurroundingRectangle(
                    VGroup(left_rows[3:], right_rows[3:]),
                    color=C_YELLOW,
                    buff=0.14,
                    stroke_width=1.8,
                )
                four_tag = _yellow_pill(r"\text{4 Conv1D weights require } .t()", font_size=20, pad_x=0.26, pad_y=0.12)
                four_tag.next_to(hi_frame, DOWN, buff=0.14)

                self.play(
                    Create(hi_frame),
                    LaggedStart(*[FadeIn(b, scale=0.85) for b in t_badges], lag_ratio=0.12),
                    FadeOut(skip_note),
                    FadeIn(four_tag),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            ch1_group = VGroup(left_title, right_title, left_rows, right_rows, connectors, t_badges, hi_frame, four_tag)

        # -------------------------------------------------------------------
        # CHAPTER 2: The Transpose Flip
        # -------------------------------------------------------------------
        with self.chapter(
            "The Transpose Flip",
            "Transposing (in, out) to (out, in) makes Conv1D and nn.Linear produce identical projections.",
            slug="ch2_transpose",
        ):
            with self.microbeat("h1_2a_grid"):
                hdr2 = MathTex(r"\text{Conv1D } (C_{\text{in}}, C_{\text{out}}) \xrightarrow{\;.t()\;} \text{nn.Linear } (C_{\text{out}}, C_{\text{in}})", font_size=31, color=C_GOLD)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"(2, 3) \rightarrow (3, 2)", color=C_GOLD, run_time=0.22)

                vals_hf = [
                    ["0.42", "-0.18", "0.71"],
                    ["0.33", "0.95", "-0.50"],
                ]
                mat_hf = _make_matrix_box(vals_hf, color=C_GOLD, cell_w=0.92, cell_h=0.58, gap=0.06, font_size=21)
                mat_hf.move_to([-3.10, 0.55, 0.0])

                hf_lbl = MathTex(r"W_{\text{HF}} \;\; (2 \times 3)", font_size=25, color=C_GOLD).next_to(mat_hf, UP, buff=0.26)
                hf_rows_lbl = MathTex(r"\text{in}=2", font_size=20, color=C_SILVER).next_to(mat_hf, LEFT, buff=0.22)
                hf_cols_lbl = MathTex(r"\text{out}=3", font_size=20, color=C_TEAL).next_to(mat_hf, DOWN, buff=0.20)

                self.play(
                    FadeOut(ch1_group),
                    FadeIn(mat_hf, hf_lbl, hf_rows_lbl, hf_cols_lbl),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("h1_2b_flip"):
                vals_pt = [
                    ["0.42", "0.33"],
                    ["-0.18", "0.95"],
                    ["0.71", "-0.50"],
                ]
                mat_pt = _make_matrix_box(vals_pt, color=C_BLUE, cell_w=0.92, cell_h=0.58, gap=0.06, font_size=21)
                mat_pt.move_to([3.10, 0.55, 0.0])

                pt_lbl = MathTex(r"W_{\text{PT}} = W_{\text{HF}}^{\top} \;\; (3 \times 2)", font_size=25, color=C_BLUE).next_to(mat_pt, UP, buff=0.26)
                pt_rows_lbl = MathTex(r"\text{out}=3", font_size=20, color=C_TEAL).next_to(mat_pt, RIGHT, buff=0.22)
                pt_cols_lbl = MathTex(r"\text{in}=2", font_size=20, color=C_SILVER).next_to(mat_pt, DOWN, buff=0.20)

                mid_arr = Arrow([-1.15, 0.55, 0.0], [1.45, 0.55, 0.0], color=C_YELLOW, stroke_width=3.0)
                mid_tag = _yellow_pill(r".t()", font_size=22, pad_x=0.28, pad_y=0.14).next_to(mid_arr, UP, buff=0.16)

                # Animate copies of each cell flying from (r, c) in mat_hf to (c, r) in mat_pt
                movers = VGroup()
                fly_anims = []
                for r in range(2):
                    for c in range(3):
                        ghost = mat_hf.cells[r][c].copy()
                        ghost.rect.set_stroke(C_YELLOW, width=1.6)
                        movers.add(ghost)
                        fly_anims.append(ghost.animate.move_to(mat_pt.cells[c][r].get_center()))

                self.play(
                    GrowArrow(mid_arr),
                    FadeIn(mid_tag),
                    FadeIn(mat_pt.brackets, pt_lbl, pt_rows_lbl, pt_cols_lbl),
                    run_time=self.cue_time(0.32, lo=0.25, hi=0.65),
                    rate_func=smooth,
                )
                self.add(movers)
                self.play(
                    LaggedStart(*fly_anims, lag_ratio=0.08),
                    run_time=self.cue_time(0.68, lo=0.45, hi=1.50),
                    rate_func=smooth,
                )
                self.remove(*movers, movers)
                self.add(mat_pt)

            with self.microbeat("h1_2c_equiv"):
                eq_left = _code_box(r"\text{HF Conv1D: } y = x \, W_{\text{HF}} + b", color=C_GOLD, font_size=23).move_to([-3.10, -2.05, 0.0])
                eq_right = _code_box(r"\text{PyTorch Linear: } y = x \, W_{\text{PT}}^{\top} + b", color=C_BLUE, font_size=23).move_to([3.10, -2.05, 0.0])
                eq_mid = MathTex(r"\equiv", font_size=38, color=C_GREEN).move_to([0.0, -2.05, 0.0])

                self.play(
                    FadeIn(eq_left, shift=UP * 0.14),
                    FadeIn(eq_right, shift=UP * 0.14),
                    FadeIn(eq_mid, scale=1.2),
                    run_time=self.cue_time(0.76, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            ch2_group = VGroup(
                mat_hf, hf_lbl, hf_rows_lbl, hf_cols_lbl,
                mat_pt, pt_lbl, pt_rows_lbl, pt_cols_lbl,
                mid_arr, mid_tag, eq_left, eq_right, eq_mid,
            )

        # -------------------------------------------------------------------
        # CHAPTER 3: Shape Assertions and In-Place Copy
        # -------------------------------------------------------------------
        with self.chapter(
            "Shape Assertions and In-Place Copy",
            "Check reversed or exact shapes, then call sd[k].copy_(...) inside torch.no_grad().",
            slug="ch3_loop",
        ):
            with self.microbeat("h1_3a_branch"):
                hdr3 = MathTex(r"\text{Safe Copy Loop: Assert Shapes, Then } \texttt{no\_grad()}", font_size=31, color=C_TEAL)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{for k in sd\_keys\_hf}", color=C_TEAL, run_time=0.22)

                gate = make_gate_box(r"\texttt{any(k.endswith(w))}", r"\text{in transposed?}", color=C_TEAL, width=3.55, height=1.08)
                gate.move_to([-4.20, 0.25, 0.0])

                arr_yes = Arrow(gate.get_right() + UP * 0.22, [-1.05, 1.35, 0.0], buff=0.06, color=C_GOLD, stroke_width=2.4)
                lbl_yes = MathTex(r"\text{Yes}", font_size=21, color=C_GOLD).next_to(arr_yes, UP, buff=0.04)

                arr_no = Arrow(gate.get_right() + DOWN * 0.22, [-1.05, -0.95, 0.0], buff=0.06, color=C_BLUE, stroke_width=2.4)
                lbl_no = MathTex(r"\text{No}", font_size=21, color=C_BLUE).next_to(arr_no, DOWN, buff=0.04)

                self.play(
                    FadeOut(ch2_group),
                    FadeIn(gate, shift=RIGHT * 0.14),
                    GrowArrow(arr_yes),
                    FadeIn(lbl_yes),
                    GrowArrow(arr_no),
                    FadeIn(lbl_no),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("h1_3b_assert"):
                top_assert = _code_box(
                    r"\texttt{assert sd\_hf[k].shape[::-1] == sd[k].shape}",
                    color=C_GOLD,
                    font_size=21,
                ).move_to([2.45, 1.55, 0.0])
                top_ex = MathTex(r"(768, 2304)[::-1] == (2304, 768) \;\checkmark", font_size=19, color=C_GREEN).next_to(top_assert, UP, buff=0.14)

                bot_assert = _code_box(
                    r"\texttt{assert sd\_hf[k].shape == sd[k].shape}",
                    color=C_BLUE,
                    font_size=21,
                ).move_to([2.45, -0.75, 0.0])
                bot_ex = MathTex(r"\text{Mismatch} \Rightarrow \texttt{AssertionError}", font_size=19, color=C_RED).next_to(bot_assert, DOWN, buff=0.16)

                self.play(
                    FadeIn(top_assert, top_ex, shift=LEFT * 0.12),
                    FadeIn(bot_assert, bot_ex, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("h1_3c_nograd"):
                top_copy = _code_box(r"\texttt{sd[k].copy\_(sd\_hf[k].t())}", color=C_GREEN, font_size=20).next_to(top_assert, DOWN, buff=0.16)
                bot_copy = _code_box(r"\texttt{sd[k].copy\_(sd\_hf[k])}", color=C_GREEN, font_size=20).next_to(bot_assert, UP, buff=0.16)

                nograd_banner = _yellow_pill(r"\texttt{with torch.no\_grad():} \;\; \text{in-place leaf copy, zero graph}", font_size=21, pad_x=0.34, pad_y=0.14)
                nograd_banner.move_to([0.0, -2.52, 0.0])

                self.play(
                    FadeIn(top_copy, shift=UP * 0.08),
                    FadeIn(bot_copy, shift=DOWN * 0.08),
                    FadeIn(nograd_banner, shift=UP * 0.12),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            ch3_group = VGroup(
                gate, arr_yes, lbl_yes, arr_no, lbl_no,
                top_assert, top_ex, bot_assert, bot_ex,
                top_copy, bot_copy, nograd_banner,
            )

        # -------------------------------------------------------------------
        # CHAPTER 4: Bit-Exact Logit Verification
        # -------------------------------------------------------------------
        with self.chapter(
            "Bit-Exact Logit Verification",
            "Loaded PyTorch GPT logits match the HuggingFace Conv1D reference within 1e-5.",
            slug="ch4_verify",
        ):
            with self.microbeat("h1_4a_forward"):
                hdr4 = MathTex(r"\text{Verification: } \|\text{logits}_{\text{GPT}} - \text{logits}_{\text{HF}}\|_\infty < 10^{-5}", font_size=30, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{atol = 1e-5}", color=C_GREEN, run_time=0.22)

                inp_box = make_gate_box(r"\texttt{idx}", r"(B, T)", color=C_SILVER, width=1.65, height=0.86).move_to([-5.05, 0.85, 0.0])
                hf_mod = make_gate_box(r"\text{HF Conv1D}", r"\text{reference}", color=C_GOLD, width=2.45, height=0.88).move_to([-1.55, 1.65, 0.0])
                pt_mod = make_gate_box(r"\text{GPT PyTorch}", r"\texttt{from\_pretrained}", color=C_BLUE, width=2.45, height=0.88).move_to([-1.55, 0.05, 0.0])

                a1 = Arrow(inp_box.get_right(), hf_mod.get_left(), buff=0.08, color=C_GOLD, stroke_width=2.2)
                a2 = Arrow(inp_box.get_right(), pt_mod.get_left(), buff=0.08, color=C_BLUE, stroke_width=2.2)

                self.play(
                    FadeOut(ch3_group),
                    FadeIn(inp_box),
                    GrowArrow(a1),
                    GrowArrow(a2),
                    FadeIn(hf_mod, pt_mod),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("h1_4b_spectrum"):
                # Side-by-side paired logit bars showing exact match
                base_x = 1.20
                base_y = -0.55
                heights = [0.65, 1.95, 1.15, 2.35, 0.85, 1.60, 0.45, 1.35]
                bars_hf = VGroup()
                bars_pt = VGroup()
                for i, h in enumerate(heights):
                    x_pair = base_x + i * 0.62
                    bh = Rectangle(width=0.22, height=h, fill_color=C_GOLD, fill_opacity=0.85, stroke_color=C_GOLD, stroke_width=0.8)
                    bh.move_to([x_pair - 0.12, base_y + h / 2.0, 0.0])
                    bp = Rectangle(width=0.22, height=h, fill_color=C_BLUE, fill_opacity=0.85, stroke_color=C_BLUE, stroke_width=0.8)
                    bp.move_to([x_pair + 0.12, base_y + h / 2.0, 0.0])
                    bars_hf.add(bh)
                    bars_pt.add(bp)
                axis_line = Line([base_x - 0.35, base_y, 0.0], [base_x + 7 * 0.62 + 0.45, base_y, 0.0], color=C_DIM, stroke_width=1.4)
                leg = MathTex(r"\text{HF (gold)} \;=\; \text{GPT (blue)}", font_size=20, color=C_SILVER).move_to([3.35, 2.25, 0.0])

                a3 = Arrow(hf_mod.get_right(), [base_x - 0.35, 1.25, 0.0], buff=0.08, color=C_GOLD, stroke_width=2.0)
                a4 = Arrow(pt_mod.get_right(), [base_x - 0.35, 0.35, 0.0], buff=0.08, color=C_BLUE, stroke_width=2.0)

                self.play(
                    GrowArrow(a3),
                    GrowArrow(a4),
                    Create(axis_line),
                    FadeIn(leg),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars_hf], lag_ratio=0.06),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars_pt], lag_ratio=0.06),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("h1_4c_summary"):
                recap = _code_box(
                    r"\text{4 Conv1D transposes} \;+\; \text{shape checks} \;+\; \texttt{no\_grad().copy\_} \;\Rightarrow\; \text{exact GPT-2 weights}",
                    color=C_GREEN,
                    font_size=21,
                    pad_x=0.38,
                    pad_y=0.20,
                ).move_to([0.0, -2.25, 0.0])
                self.play(
                    FadeIn(recap, shift=UP * 0.14),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.70),
                    rate_func=smooth,
                )

        self.finish(0.45)


# ===========================================================================
# 9:h2 — Sharded FineWeb-Edu DataLoaderLite with multi-rank stride
# ===========================================================================
class Step9H2(BeatScene):
    step_id = "9:h2"
    step_title = "Sharded FineWeb-Edu DataLoaderLite with multi-rank stride"

    NARRATION = [
        # Chapter 1: Unsigned 16-Bit Token Shards
        {
            "id": "h2_1a_shards",
            "narration": "FineWeb Edu stores ten billion tokens across one hundred sorted NumPy shard files packed as compact uint16 arrays.",
            "pause": 0.25,
        },
        {
            "id": "h2_1b_overflow",
            "narration": "Because GPT two token IDs reach fifty thousand two hundred fifty six, casting straight to signed int16 would wrap high tokens negative.",
            "pause": 0.25,
        },
        {
            "id": "h2_1c_cast",
            "narration": "So load tokens casts uint16 through int32 first, then wraps the array in torch long for safe embedding lookups.",
            "pause": 0.35,
        },
        # Chapter 2: Disjoint Multi-Rank Windows
        {
            "id": "h2_2a_tape",
            "narration": "Inside a loaded shard, tokens sit in one flat contiguous tape divided into chunks of B times T tokens.",
            "pause": 0.25,
        },
        {
            "id": "h2_2b_offset",
            "narration": "Rank zero starts at offset zero while rank one starts at B times T, so every GPU reads completely disjoint data.",
            "pause": 0.25,
        },
        {
            "id": "h2_2c_xy",
            "narration": "Each call slices B times T plus one tokens, giving input x from the prefix and target y shifted right by one.",
            "pause": 0.35,
        },
        # Chapter 3: Striding Across the Shard
        {
            "id": "h2_3a_jump",
            "narration": "After returning a batch, every rank advances its cursor by the full world stride B times T times num processes.",
            "pause": 0.25,
        },
        {
            "id": "h2_3b_disjoint",
            "narration": "Rank zero lands on chunk two and rank one lands on chunk three, sweeping the shard with zero overlap.",
            "pause": 0.25,
        },
        {
            "id": "h2_3c_bound",
            "narration": "Before the next step, we check whether the world stride plus one extra target token would overshoot the shard length.",
            "pause": 0.35,
        },
        # Chapter 4: Shard Rollover and Wrap-Around
        {
            "id": "h2_4a_advance",
            "narration": "When the lookahead exceeds the shard end, current shard increments modulo the shard count and loads the next file.",
            "pause": 0.25,
        },
        {
            "id": "h2_4b_reset",
            "narration": "Both ranks immediately reset their cursors to B times T times process rank on the freshly loaded shard.",
            "pause": 0.25,
        },
        {
            "id": "h2_4c_wrap",
            "narration": "Modulo arithmetic wraps smoothly back to shard zero at epoch end, while the val split isolates validation shards cleanly.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Unsigned 16-Bit Token Shards
        # -------------------------------------------------------------------
        with self.chapter(
            "Unsigned 16-Bit Token Shards",
            "Cast uint16 .npy shards via np.int32 to torch.long so token IDs above 32,767 stay unsigned.",
            slug="ch1_uint16",
        ):
            with self.microbeat("h2_1a_shards"):
                hdr = MathTex(r"\text{FineWeb-Edu: } \texttt{uint16} \text{ Shards } \rightarrow \texttt{torch.long}", font_size=32, color=C_BLUE)
                self.set_header(hdr, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\text{2 bytes/tok (4x smaller)}", color=C_GREY, run_time=0.22)

                shard_specs = [
                    (r"\texttt{train\_000001.npy}", C_BLUE),
                    (r"\texttt{train\_000002.npy}", C_BLUE),
                    (r"\cdots", C_GREY),
                    (r"\texttt{train\_000099.npy}", C_BLUE),
                    (r"\texttt{val\_000000.npy}", C_TEAL),
                ]
                shard_boxes = VGroup()
                for lbl_tex, col in shard_specs:
                    if lbl_tex == r"\cdots":
                        shard_boxes.add(MathTex(r"\cdots", font_size=28, color=C_GREY))
                    else:
                        b = _code_box(lbl_tex, color=col, font_size=18, pad_x=0.22, pad_y=0.18)
                        shard_boxes.add(b)
                shard_boxes.arrange(RIGHT, buff=0.22).move_to([0.0, 1.85, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(s, shift=DOWN * 0.12) for s in shard_boxes], lag_ratio=0.10),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("h2_1b_overflow"):
                # Show token 50000 safe in uint16 vs overflowing int16
                tok_u16 = _code_box(r"\texttt{uint16}: \; 50{,}000 \in [0, 65{,}535]", color=C_GOLD, font_size=22).move_to([-3.10, 0.15, 0.0])
                tok_i16 = _code_box(r"\texttt{int16}: \; 50{,}000 \rightarrow -15{,}536 \;\; (\text{wrap!})", color=C_RED, font_size=22).move_to([3.10, 0.15, 0.0])
                bad_arr = Arrow(tok_u16.get_right(), tok_i16.get_left(), buff=0.12, color=C_RED, stroke_width=2.4)
                bad_x = MathTex(r"\times", font_size=32, color=C_RED).next_to(bad_arr, UP, buff=0.06)

                self.play(
                    FadeIn(tok_u16),
                    GrowArrow(bad_arr),
                    FadeIn(bad_x),
                    FadeIn(tok_i16, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("h2_1c_cast"):
                s1 = make_gate_box(r"\texttt{np.load}", r"\texttt{uint16}", color=C_GOLD, width=2.40, height=0.92)
                s2 = make_gate_box(r"\texttt{.astype(int32)}", r"50{,}000 \;\checkmark", color=C_TEAL, width=3.10, height=0.92)
                s3 = make_gate_box(r"\texttt{torch.tensor}", r"\texttt{dtype=torch.long}", color=C_GREEN, width=3.05, height=0.92)
                pipe = VGroup(s1, s2, s3).arrange(RIGHT, buff=0.90).move_to([0.0, -1.75, 0.0])
                pa1 = Arrow(s1.get_right(), s2.get_left(), buff=0.08, color=C_SILVER, stroke_width=2.2)
                pa2 = Arrow(s2.get_right(), s3.get_left(), buff=0.08, color=C_GREEN, stroke_width=2.2)

                self.play(
                    FadeIn(s1),
                    GrowArrow(pa1),
                    FadeIn(s2),
                    GrowArrow(pa2),
                    FadeIn(s3),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            ch1_group = VGroup(shard_boxes, tok_u16, tok_i16, bad_arr, bad_x, pipe, pa1, pa2)

        # -------------------------------------------------------------------
        # CHAPTER 2: Disjoint Multi-Rank Windows
        # -------------------------------------------------------------------
        with self.chapter(
            "Disjoint Multi-Rank Windows",
            "Rank r starts at B * T * r so GPUs never process duplicate tokens.",
            slug="ch2_ranks",
        ):
            with self.microbeat("h2_2a_tape"):
                hdr2 = MathTex(r"\text{Shard 0 Tape } (B=2,\; T=8 \Rightarrow B \cdot T = 16)", font_size=31, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\text{len(tokens)} = 85,\; N_{\text{proc}} = 2", color=C_TEAL, run_time=0.22)

                # 5 chunks of 16 tokens + 5 tail tokens = 85 tokens
                chunk_w = 2.05
                chunk_h = 0.78
                chunks = VGroup()
                chunk_labels = [
                    (r"0..15", r"\text{chunk } 0"),
                    (r"16..31", r"\text{chunk } 1"),
                    (r"32..47", r"\text{chunk } 2"),
                    (r"48..63", r"\text{chunk } 3"),
                    (r"64..79", r"\text{chunk } 4"),
                ]
                for i, (rng, sub) in enumerate(chunk_labels):
                    box = Rectangle(
                        width=chunk_w,
                        height=chunk_h,
                        fill_color=C_CELL_BG,
                        fill_opacity=1.0,
                        stroke_color=C_DIM,
                        stroke_width=1.4,
                    )
                    lbl = MathTex(rng, font_size=22, color=C_WHITE).move_to(box.get_center())
                    sub_m = MathTex(sub, font_size=16, color=C_GREY).next_to(box, DOWN, buff=0.10)
                    g = VGroup(box, lbl, sub_m)
                    g.box = box
                    chunks.add(g)
                tail_box = Rectangle(
                    width=0.82,
                    height=chunk_h,
                    fill_color=lerp_hex("#000000", C_RED, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_RED_D,
                    stroke_width=1.2,
                )
                tail_lbl = MathTex(r"80..84", font_size=16, color=C_RED).move_to(tail_box.get_center())
                tail_sub = MathTex(r"\text{tail}", font_size=15, color=C_RED).next_to(tail_box, DOWN, buff=0.10)
                tail_g = VGroup(tail_box, tail_lbl, tail_sub)
                tail_g.box = tail_box

                tape = VGroup(*chunks, tail_g).arrange(RIGHT, buff=0.06, aligned_edge=UP).move_to([0.0, 0.95, 0.0])

                self.play(
                    FadeOut(ch1_group),
                    LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in tape], lag_ratio=0.08),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("h2_2b_offset"):
                r0_win = Rectangle(
                    width=chunk_w + 0.06,
                    height=chunk_h + 0.08,
                    fill_color=C_BLUE,
                    fill_opacity=0.22,
                    stroke_color=C_BLUE,
                    stroke_width=2.6,
                ).move_to(chunks[0].box.get_center())
                r0_tag = _code_box(r"\text{Rank 0: pos} = 0", color=C_BLUE, font_size=18, pad_x=0.22, pad_y=0.10)
                r0_tag.next_to(r0_win, UP, buff=0.20)

                r1_win = Rectangle(
                    width=chunk_w + 0.06,
                    height=chunk_h + 0.08,
                    fill_color=C_TEAL,
                    fill_opacity=0.22,
                    stroke_color=C_TEAL,
                    stroke_width=2.6,
                ).move_to(chunks[1].box.get_center())
                r1_tag = _code_box(r"\text{Rank 1: pos} = 16", color=C_TEAL, font_size=18, pad_x=0.22, pad_y=0.10)
                r1_tag.next_to(r1_win, UP, buff=0.20)

                self.play(
                    FadeIn(r0_win, r0_tag, shift=DOWN * 0.12),
                    FadeIn(r1_win, r1_tag, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("h2_2c_xy"):
                # Show x = buf[:-1], y = buf[1:] detail below
                buf_box = _code_box(
                    r"\texttt{buf} = \text{tokens}[0 : 17] \quad (B \cdot T + 1 \text{ tokens})",
                    color=C_SILVER,
                    font_size=20,
                ).move_to([0.0, -0.82, 0.0])
                x_box = _code_box(r"x = \texttt{buf[:-1].view(2, 8)} \;\; [0..15]", color=C_BLUE, font_size=20).move_to([-3.05, -1.92, 0.0])
                y_box = _code_box(r"y = \texttt{buf[1:].view(2, 8)} \;\; [1..16]", color=C_GOLD, font_size=20).move_to([3.05, -1.92, 0.0])
                ax_b = Arrow(buf_box.get_bottom() + LEFT * 0.8, x_box.get_top(), buff=0.08, color=C_BLUE, stroke_width=2.0)
                ay_b = Arrow(buf_box.get_bottom() + RIGHT * 0.8, y_box.get_top(), buff=0.08, color=C_GOLD, stroke_width=2.0)

                self.play(
                    FadeIn(buf_box),
                    GrowArrow(ax_b),
                    GrowArrow(ay_b),
                    FadeIn(x_box, y_box),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            xy_group = VGroup(buf_box, x_box, y_box, ax_b, ay_b)

        # -------------------------------------------------------------------
        # CHAPTER 3: Striding Across the Shard
        # -------------------------------------------------------------------
        with self.chapter(
            "Striding Across the Shard",
            "Every rank advances by B * T * num_processes and checks bounds before the next step.",
            slug="ch3_stride",
        ):
            with self.microbeat("h2_3a_jump"):
                hdr3 = MathTex(r"\text{Multi-Rank Stride: } \Delta = B \cdot T \cdot N_{\text{proc}} = 32", font_size=31, color=C_GOLD)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))

                # Leave faint ghosts on chunks 0 and 1, slide windows to chunks 2 and 3
                g0 = r0_win.copy().set_fill(opacity=0.08).set_stroke(opacity=0.35)
                g1 = r1_win.copy().set_fill(opacity=0.08).set_stroke(opacity=0.35)
                self.add(g0, g1)

                r0_tag2 = _code_box(r"\text{Rank 0: pos} = 32", color=C_BLUE, font_size=18, pad_x=0.22, pad_y=0.10)
                r0_tag2.next_to(chunks[2].box, UP, buff=0.24)
                r1_tag2 = _code_box(r"\text{Rank 1: pos} = 48", color=C_TEAL, font_size=18, pad_x=0.22, pad_y=0.10)
                r1_tag2.next_to(chunks[3].box, UP, buff=0.24)

                arc0 = CurvedArrow(chunks[0].box.get_bottom() + DOWN * 0.45, chunks[2].box.get_bottom() + DOWN * 0.45, angle=0.45, color=C_BLUE, stroke_width=2.2)
                arc1 = CurvedArrow(chunks[1].box.get_bottom() + DOWN * 0.45, chunks[3].box.get_bottom() + DOWN * 0.45, angle=0.45, color=C_TEAL, stroke_width=2.2)
                stride_lbl = MathTex(r"+32", font_size=22, color=C_YELLOW).move_to([0.0, -0.78, 0.0])

                self.play(
                    FadeOut(xy_group),
                    r0_win.animate.move_to(chunks[2].box.get_center()),
                    r1_win.animate.move_to(chunks[3].box.get_center()),
                    FadeOut(r0_tag, r1_tag),
                    FadeIn(r0_tag2, r1_tag2),
                    Create(arc0),
                    Create(arc1),
                    FadeIn(stride_lbl),
                    run_time=self.cue_time(0.75, lo=0.50, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("h2_3b_disjoint"):
                cov_note = _code_box(
                    r"\text{Step 1: } [0..15] \;|\; [16..31] \qquad \text{Step 2: } [32..47] \;|\; [48..63]",
                    color=C_GREEN,
                    font_size=21,
                ).move_to([0.0, -1.78, 0.0])
                self.play(
                    FadeIn(cov_note, shift=UP * 0.12),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("h2_3c_bound"):
                # Show next-step check: pos (64) + 33 = 97 > 85!
                overshoot_box = Rectangle(
                    width=chunk_w + 0.90,
                    height=chunk_h + 0.08,
                    fill_color=C_RED,
                    fill_opacity=0.22,
                    stroke_color=C_RED,
                    stroke_width=2.4,
                ).align_to(chunks[4].box, LEFT).set_y(chunks[4].box.get_y())
                bound_eq = _code_box(
                    r"\texttt{pos} + (B \cdot T \cdot N_{\text{proc}} + 1) = 64 + 33 = 97 > 85 \;\Rightarrow\; \text{Rollover!}",
                    color=C_RED,
                    font_size=20,
                ).move_to([0.0, -2.62, 0.0])

                self.play(
                    FadeIn(overshoot_box),
                    FadeIn(bound_eq, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            ch3_old = VGroup(tape, r0_win, r1_win, g0, g1, r0_tag2, r1_tag2, arc0, arc1, stride_lbl, cov_note, overshoot_box, bound_eq)

        # -------------------------------------------------------------------
        # CHAPTER 4: Shard Rollover and Wrap-Around
        # -------------------------------------------------------------------
        with self.chapter(
            "Shard Rollover and Wrap-Around",
            "Modulo rollover loads the next shard and resets every rank to B * T * process_rank.",
            slug="ch4_rollover",
        ):
            with self.microbeat("h2_4a_advance"):
                hdr4 = MathTex(r"\text{Rollover: } \texttt{shard} = (\texttt{shard} + 1) \bmod N_{\text{shards}}", font_size=31, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{shard 0} \rightarrow \texttt{shard 1}", color=C_GREEN, run_time=0.22)

                # New tape for Shard 1 (tokens 50000..50084)
                s1_chunks = VGroup()
                s1_ranges = [r"50000..", r"50016..", r"50032..", r"50048..", r"50064.."]
                for i, rng in enumerate(s1_ranges):
                    box = Rectangle(
                        width=2.10,
                        height=0.78,
                        fill_color=lerp_hex("#000000", C_GREEN, 0.12),
                        fill_opacity=1.0,
                        stroke_color=C_GREEN_D,
                        stroke_width=1.4,
                    )
                    lbl = MathTex(rng, font_size=21, color=C_WHITE).move_to(box.get_center())
                    g = VGroup(box, lbl)
                    g.box = box
                    s1_chunks.add(g)
                s1_tape = VGroup(*s1_chunks).arrange(RIGHT, buff=0.08).move_to([0.0, 1.05, 0.0])
                s1_title = MathTex(r"\text{Shard 1: } \texttt{edufineweb\_train\_000002.npy}", font_size=22, color=C_GREEN).next_to(s1_tape, UP, buff=0.24)

                self.play(
                    FadeOut(ch3_old),
                    FadeIn(s1_title),
                    LaggedStart(*[FadeIn(c, shift=LEFT * 0.25) for c in s1_chunks], lag_ratio=0.08),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("h2_4b_reset"):
                nr0 = Rectangle(width=2.16, height=0.86, fill_color=C_BLUE, fill_opacity=0.22, stroke_color=C_BLUE, stroke_width=2.6).move_to(s1_chunks[0].box.get_center())
                nr1 = Rectangle(width=2.16, height=0.86, fill_color=C_TEAL, fill_opacity=0.22, stroke_color=C_TEAL, stroke_width=2.6).move_to(s1_chunks[1].box.get_center())
                nr0_lbl = _code_box(r"\text{R0: pos}=0 \;(50000)", color=C_BLUE, font_size=18, pad_x=0.18, pad_y=0.10).next_to(nr0, DOWN, buff=0.22)
                nr1_lbl = _code_box(r"\text{R1: pos}=16 \;(50016)", color=C_TEAL, font_size=18, pad_x=0.18, pad_y=0.10).next_to(nr1, DOWN, buff=0.22)

                self.play(
                    FadeIn(nr0, nr0_lbl, shift=UP * 0.10),
                    FadeIn(nr1, nr1_lbl, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("h2_4c_wrap"):
                # Cyclic shard ring + isolated val split pill
                b_s0 = _code_box(r"\text{Train Shard 0}", color=C_BLUE, font_size=19).move_to([-3.65, -1.75, 0.0])
                b_s1 = _code_box(r"\text{Train Shard 1}", color=C_GREEN, font_size=19).move_to([-0.55, -1.75, 0.0])
                a_f = CurvedArrow(b_s0.get_top() + UP * 0.04, b_s1.get_top() + UP * 0.04, angle=-0.38, color=C_SILVER, stroke_width=2.0)
                a_b = CurvedArrow(b_s1.get_bottom() + DOWN * 0.04, b_s0.get_bottom() + DOWN * 0.04, angle=-0.38, color=C_GOLD, stroke_width=2.0)
                wrap_lbl = MathTex(r"\bmod\,N", font_size=19, color=C_GOLD).next_to(a_b, DOWN, buff=0.08)

                b_val = _code_box(r"\texttt{split='val'}: \; \texttt{val\_000000.npy} \text{ (isolated)}", color=C_TEAL, font_size=19).move_to([3.55, -1.75, 0.0])

                self.play(
                    FadeIn(b_s0, b_s1),
                    Create(a_f),
                    Create(a_b),
                    FadeIn(wrap_lbl),
                    FadeIn(b_val, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.75, lo=0.45, hi=1.80),
                    rate_func=smooth,
                )

        self.finish(0.45)


# ===========================================================================
# 9:h3 — Validation loss evaluation loop with DDP all_reduce
# ===========================================================================
class Step9H3(BeatScene):
    step_id = "9:h3"
    step_title = "Validation loss evaluation loop with DDP all_reduce"

    NARRATION = [
        # Chapter 1: Entering Clean Evaluation Mode
        {
            "id": "h3_1a_why",
            "narration": "Every few hundred training steps, we pause optimization to measure an unbiased loss on held out validation tokens.",
            "pause": 0.25,
        },
        {
            "id": "h3_1b_eval",
            "narration": "First we call model dot eval and val loader dot reset so every evaluation starts from the exact same validation position.",
            "pause": 0.25,
        },
        {
            "id": "h3_1c_nograd",
            "narration": "Next we enter torch no grad so PyTorch skips building autograd graphs and never allocates backward activation buffers.",
            "pause": 0.35,
        },
        # Chapter 2: Fixed-Step Loss Accumulation
        {
            "id": "h3_2a_loop",
            "narration": "Inside the loop we run a fixed number of validation batches, starting from val loss accum equal to zero.",
            "pause": 0.25,
        },
        {
            "id": "h3_2b_divide",
            "narration": "Each forward pass produces a batch loss that we divide by val loss steps so the running sum equals the exact mean.",
            "pause": 0.25,
        },
        {
            "id": "h3_2c_detach",
            "narration": "Calling loss dot detach drops any tensor graph reference before adding into val loss accum.",
            "pause": 0.35,
        },
        # Chapter 3: Averaging Across DDP Ranks
        {
            "id": "h3_3a_ranks",
            "narration": "Under distributed data parallel, each GPU evaluates a different slice of the validation split and gets its own local average.",
            "pause": 0.25,
        },
        {
            "id": "h3_3b_allreduce",
            "narration": "One dist all reduce call with ReduceOp AVG averages those local scalars across every rank into one global validation loss.",
            "pause": 0.25,
        },
        {
            "id": "h3_3c_single",
            "narration": "Guarding that call with if ddp keeps the exact same loop working cleanly on a single GPU or CPU.",
            "pause": 0.35,
        },
        # Chapter 4: Returning to Training Safely
        {
            "id": "h3_4a_log",
            "narration": "Rank zero logs the smooth global validation curve right beside training loss so generalization progress is unmistakable.",
            "pause": 0.25,
        },
        {
            "id": "h3_4b_checklist",
            "narration": "Our four invariants hold on every batch: eval mode active, gradients disabled, loader rewound, and one global AVG reduction.",
            "pause": 0.25,
        },
        {
            "id": "h3_4c_resume",
            "narration": "After logging, switching back to model dot train resumes optimization seamlessly without leaking validation state.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Entering Clean Evaluation Mode
        # -------------------------------------------------------------------
        with self.chapter(
            "Entering Clean Evaluation Mode",
            "Switch to model.eval(), rewind val_loader.reset(), and disable autograd with torch.no_grad().",
            slug="ch1_setup",
        ):
            with self.microbeat("h3_1a_why"):
                hdr = MathTex(r"\text{Held-Out Validation Loop: Clean \& Repeatable}", font_size=32, color=C_BLUE)
                self.set_header(hdr, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\text{every 250 steps}", color=C_GREY, run_time=0.22)

                axes = Axes(
                    x_range=[0, 10, 2],
                    y_range=[2.5, 6.0, 1.0],
                    x_length=5.6,
                    y_length=3.0,
                    axis_config={"color": C_DIM, "stroke_width": 1.6, "include_ticks": False},
                ).move_to([-2.70, 0.25, 0.0])
                x_lbl = MathTex(r"\text{step}", font_size=19, color=C_GREY).next_to(axes.x_axis, RIGHT, buff=0.10)
                y_lbl = MathTex(r"\text{loss}", font_size=19, color=C_GREY).next_to(axes.y_axis, UP, buff=0.10)

                xs = np.linspace(0.2, 9.6, 40)
                rng = np.random.default_rng(7)
                ys_tr = 3.1 + 2.4 * np.exp(-xs / 3.0) + rng.normal(0.0, 0.18, size=len(xs))
                tr_pts = [axes.c2p(x, float(np.clip(y, 2.7, 5.8))) for x, y in zip(xs, ys_tr)]
                tr_curve = VGroup(*[Line(tr_pts[i], tr_pts[i + 1], color=C_BLUE_D, stroke_width=2.2) for i in range(len(tr_pts) - 1)])

                val_xs = [0.5, 3.0, 5.5, 8.0]
                val_ys = [5.35, 4.10, 3.55, 3.30]
                val_dots = VGroup(*[Dot(axes.c2p(x, y), radius=0.08, color=C_TEAL) for x, y in zip(val_xs, val_ys)])
                val_lines = VGroup(*[Line(axes.c2p(val_xs[i], val_ys[i]), axes.c2p(val_xs[i + 1], val_ys[i + 1]), color=C_TEAL, stroke_width=2.6) for i in range(3)])
                leg = MathTex(r"\text{train (noisy)} \quad vs \quad \text{val (clean)}", font_size=19, color=C_TEAL).next_to(axes, DOWN, buff=0.22)

                self.play(
                    Create(axes),
                    FadeIn(x_lbl, y_lbl),
                    Create(tr_curve),
                    Create(val_lines),
                    LaggedStart(*[FadeIn(d, scale=1.3) for d in val_dots], lag_ratio=0.15),
                    FadeIn(leg),
                    run_time=self.cue_time(0.75, lo=0.50, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("h3_1b_eval"):
                sw1 = _code_box(r"\texttt{model.eval()} \;\Rightarrow\; \texttt{training = False}", color=C_TEAL, font_size=20).move_to([3.45, 1.35, 0.0])
                sw2 = _code_box(r"\texttt{val\_loader.reset()} \;\Rightarrow\; \texttt{pos = 0}", color=C_GOLD, font_size=20).move_to([3.45, 0.25, 0.0])

                self.play(
                    FadeIn(sw1, shift=LEFT * 0.16),
                    FadeIn(sw2, shift=LEFT * 0.16),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("h3_1c_nograd"):
                sw3 = _yellow_pill(r"\texttt{with torch.no\_grad():} \;\; \text{0 grad graph}", font_size=20, pad_x=0.28, pad_y=0.14).move_to([3.45, -0.88, 0.0])
                mem_note = MathTex(r"\text{Zero backward activations allocated}", font_size=19, color=C_GREEN).next_to(sw3, DOWN, buff=0.22)

                self.play(
                    FadeIn(sw3, shift=LEFT * 0.16),
                    FadeIn(mem_note),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            ch1_group = VGroup(axes, x_lbl, y_lbl, tr_curve, val_lines, val_dots, leg, sw1, sw2, sw3, mem_note)

        # -------------------------------------------------------------------
        # CHAPTER 2: Fixed-Step Loss Accumulation
        # -------------------------------------------------------------------
        with self.chapter(
            "Fixed-Step Loss Accumulation",
            "Divide each batch loss by val_loss_steps and accumulate loss.detach() into val_loss_accum.",
            slug="ch2_accum",
        ):
            with self.microbeat("h3_2a_loop"):
                hdr2 = MathTex(r"\text{Accumulate Mean Loss Over } K = \texttt{val\_loss\_steps} = 4", font_size=30, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{val\_loss\_accum = 0.0}", color=C_TEAL, run_time=0.22)

                batch_vals = [3.52, 3.36, 3.44, 3.28]
                batch_boxes = VGroup()
                for i, lv in enumerate(batch_vals):
                    b = _code_box(rf"\text{{Batch {i + 1}: }} L_{{{i + 1}}} = {lv:.2f}", color=C_BLUE, font_size=20, pad_x=0.30, pad_y=0.14)
                    batch_boxes.add(b)
                batch_boxes.arrange(DOWN, buff=0.24).move_to([-3.85, 0.25, 0.0])

                div_gate = make_gate_box(r"\div\, 4", r"\texttt{.detach()}", color=C_GOLD, width=1.95, height=1.05).move_to([-0.25, 0.25, 0.0])

                # Stacked bar container on right
                bar_x = 3.55
                bar_bot = -1.65
                bar_max_h = 3.60  # corresponds to 4.00 loss
                bar_bg = Rectangle(width=1.45, height=bar_max_h, fill_color=C_CELL_BG, fill_opacity=1.0, stroke_color=C_DIM, stroke_width=1.5)
                bar_bg.move_to([bar_x, bar_bot + bar_max_h / 2.0, 0.0])
                bar_title = MathTex(r"\texttt{val\_loss\_accum}", font_size=21, color=C_TEAL).next_to(bar_bg, UP, buff=0.18)

                self.play(
                    FadeOut(ch1_group),
                    LaggedStart(*[FadeIn(b, shift=RIGHT * 0.12) for b in batch_boxes], lag_ratio=0.10),
                    FadeIn(div_gate),
                    FadeIn(bar_bg, bar_title),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("h3_2b_divide"):
                seg_colors = [C_BLUE, C_TEAL, C_GREEN, C_GOLD]
                segs = VGroup()
                cur_y = bar_bot
                for i, (lv, col) in enumerate(zip(batch_vals, seg_colors)):
                    contrib = lv / 4.0
                    seg_h = (contrib / 4.0) * bar_max_h
                    seg = Rectangle(
                        width=1.41,
                        height=seg_h,
                        fill_color=lerp_hex("#000000", col, 0.65),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.2,
                    ).move_to([bar_x, cur_y + seg_h / 2.0, 0.0])
                    seg_txt = MathTex(rf"+{contrib:.2f}", font_size=18, color=C_WHITE).move_to(seg.get_center())
                    segs.add(VGroup(seg, seg_txt))
                    cur_y += seg_h

                a_l = Arrow(batch_boxes.get_right(), div_gate.get_left(), buff=0.14, color=C_SILVER, stroke_width=2.2)
                a_r = Arrow(div_gate.get_right(), [bar_x - 0.80, 0.25, 0.0], buff=0.10, color=C_TEAL, stroke_width=2.2)
                total_lbl = MathTex(r"= 3.40", font_size=25, color=C_GREEN).next_to(bar_bg, RIGHT, buff=0.22)

                self.play(
                    GrowArrow(a_l),
                    GrowArrow(a_r),
                    LaggedStart(*[GrowFromEdge(s, DOWN) for s in segs], lag_ratio=0.22),
                    FadeIn(total_lbl),
                    run_time=self.cue_time(0.76, lo=0.50, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("h3_2c_detach"):
                detach_eq = _code_box(
                    r"\texttt{val\_loss\_accum += (loss / val\_loss\_steps).detach()}",
                    color=C_GOLD,
                    font_size=21,
                ).move_to([0.0, -2.52, 0.0])
                self.play(
                    Indicate(div_gate, color=C_YELLOW, scale_factor=1.06),
                    FadeIn(detach_eq, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.70),
                    rate_func=smooth,
                )

            ch2_group = VGroup(batch_boxes, div_gate, bar_bg, bar_title, segs, a_l, a_r, total_lbl, detach_eq)

        # -------------------------------------------------------------------
        # CHAPTER 3: Averaging Across DDP Ranks
        # -------------------------------------------------------------------
        with self.chapter(
            "Averaging Across DDP Ranks",
            "dist.all_reduce(..., op=ReduceOp.AVG) synchronizes one global validation loss across GPUs.",
            slug="ch3_ddp",
        ):
            with self.microbeat("h3_3a_ranks"):
                hdr3 = MathTex(r"\text{DDP Reduction: } \texttt{dist.all\_reduce(val\_loss\_accum, AVG)}", font_size=29, color=C_GOLD)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{ReduceOp.AVG}", color=C_GOLD, run_time=0.22)

                rank_vals = [3.42, 3.36, 3.48, 3.34]
                rank_cols = [C_BLUE, C_TEAL, C_PURPLE, C_GOLD]
                rank_boxes = VGroup()
                for i, (v, col) in enumerate(zip(rank_vals, rank_cols)):
                    g = make_gate_box(rf"\text{{GPU {i}}}", rf"\text{{local}} = {v:.2f}", color=col, width=2.35, height=1.02)
                    rank_boxes.add(g)
                rank_boxes.arrange(RIGHT, buff=0.55).move_to([0.0, 1.55, 0.0])

                self.play(
                    FadeOut(ch2_group),
                    LaggedStart(*[FadeIn(r, shift=DOWN * 0.14) for r in rank_boxes], lag_ratio=0.10),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("h3_3b_allreduce"):
                avg_node = _yellow_pill(r"\texttt{all\_reduce (AVG)} \;\Rightarrow\; 3.40", font_size=24, pad_x=0.38, pad_y=0.18).move_to([0.0, -0.35, 0.0])
                in_arrows = VGroup(*[
                    Arrow(r.get_bottom(), avg_node.get_top() + RIGHT * ((i - 1.5) * 0.55), buff=0.08, color=rank_cols[i], stroke_width=2.2)
                    for i, r in enumerate(rank_boxes)
                ])
                synced_boxes = VGroup()
                for i, col in enumerate(rank_cols):
                    sb = _code_box(r"\text{global} = 3.40", color=C_GREEN, font_size=18, pad_x=0.20, pad_y=0.10)
                    sb.move_to([rank_boxes[i].get_x(), -1.85, 0.0])
                    synced_boxes.add(sb)
                out_arrows = VGroup(*[
                    Arrow(avg_node.get_bottom() + RIGHT * ((i - 1.5) * 0.55), synced_boxes[i].get_top(), buff=0.08, color=C_GREEN, stroke_width=2.0)
                    for i in range(4)
                ])

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in in_arrows], lag_ratio=0.08),
                    FadeIn(avg_node, scale=0.90),
                    run_time=self.cue_time(0.42, lo=0.30, hi=0.90),
                    rate_func=smooth,
                )
                self.play(
                    LaggedStart(*[GrowArrow(a) for a in out_arrows], lag_ratio=0.08),
                    LaggedStart(*[FadeIn(s, shift=DOWN * 0.08) for s in synced_boxes], lag_ratio=0.08),
                    run_time=self.cue_time(0.55, lo=0.35, hi=1.10),
                    rate_func=smooth,
                )

            with self.microbeat("h3_3c_single"):
                guard = _code_box(
                    r"\texttt{if ddp: dist.all\_reduce(val\_loss\_accum, op=dist.ReduceOp.AVG)}",
                    color=C_SILVER,
                    font_size=20,
                ).move_to([0.0, -2.75, 0.0])
                self.play(
                    FadeIn(guard, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.70),
                    rate_func=smooth,
                )

            ch3_group = VGroup(rank_boxes, avg_node, in_arrows, out_arrows, synced_boxes, guard)

        # -------------------------------------------------------------------
        # CHAPTER 4: Returning to Training Safely
        # -------------------------------------------------------------------
        with self.chapter(
            "Returning to Training Safely",
            "Log the global val_loss on rank 0, verify all four eval invariants, and resume model.train().",
            slug="ch4_summary",
        ):
            with self.microbeat("h3_4a_log"):
                hdr4 = MathTex(r"\text{Eval Sandwich: } \texttt{eval()} \rightarrow \texttt{no\_grad()} \rightarrow \texttt{all\_reduce} \rightarrow \texttt{train()}", font_size=26, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\text{4/4 eval checks}", color=C_GREEN, run_time=0.22)

                log_box = _code_box(
                    r"\text{Rank 0 log: } \texttt{step 250 | val loss: 3.4012}",
                    color=C_TEAL,
                    font_size=23,
                ).move_to([0.0, 1.85, 0.0])

                self.play(
                    FadeOut(ch3_group),
                    FadeIn(log_box, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.70, lo=0.45, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("h3_4b_checklist"):
                checks = [
                    (r"\checkmark \;\; \texttt{model.training == False}", C_TEAL),
                    (r"\checkmark \;\; \texttt{torch.is\_grad\_enabled() == False}", C_BLUE),
                    (r"\checkmark \;\; \texttt{val\_loader.reset()} \text{ called once}", C_GOLD),
                    (r"\checkmark \;\; \texttt{all\_reduce(ReduceOp.AVG)} \text{ called once}", C_GREEN),
                ]
                check_rows = VGroup(*[_code_box(t, color=c, font_size=20, pad_x=0.32, pad_y=0.14) for t, c in checks])
                check_rows.arrange_in_grid(rows=2, cols=2, buff=(0.45, 0.28)).move_to([0.0, 0.05, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(r, shift=UP * 0.10) for r in check_rows], lag_ratio=0.15),
                    run_time=self.cue_time(0.75, lo=0.50, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("h3_4c_resume"):
                resume_pill = _yellow_pill(r"\texttt{model.train()} \;\Rightarrow\; \text{resume next optimizer step}", font_size=22, pad_x=0.36, pad_y=0.16)
                resume_pill.move_to([0.0, -1.95, 0.0])
                self.play(
                    FadeIn(resume_pill, shift=UP * 0.14),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.70),
                    rate_func=smooth,
                )

        self.finish(0.45)


# ===========================================================================
# 9:h4 — HellaSwag zero-shot completion evaluation
# ===========================================================================
class Step9H4(BeatScene):
    step_id = "9:h4"
    step_title = "HellaSwag zero-shot completion evaluation"

    NARRATION = [
        # Chapter 1: Four Candidate Completions
        {
            "id": "h4_1a_batch",
            "narration": "Each HellaSwag example packs four candidate completions into a single batch sharing the exact same prompt prefix.",
            "pause": 0.25,
        },
        {
            "id": "h4_1b_mask",
            "narration": "A binary mask marks prompt and padding tokens with zero and puts ones strictly over each row's candidate ending.",
            "pause": 0.25,
        },
        {
            "id": "h4_1c_goal",
            "narration": "In zero shot evaluation, we run one forward pass through GPT two and pick the completion with the lowest language modeling surprise.",
            "pause": 0.35,
        },
        # Chapter 2: Autoregressive Shift by One
        {
            "id": "h4_2a_align",
            "narration": "Because GPT two predicts the next token, logits at position t must score the target token at position t plus one.",
            "pause": 0.25,
        },
        {
            "id": "h4_2b_slice",
            "narration": "We slice logits up to minus one against tokens from one onward, then compute per token cross entropy with reduction none.",
            "pause": 0.25,
        },
        {
            "id": "h4_2c_shiftmask",
            "narration": "Crucially we also shift the mask by one so the final prompt position scores the very first completion token.",
            "pause": 0.35,
        },
        # Chapter 3: The Length-Bias Trap
        {
            "id": "h4_3a_per_token",
            "narration": "Multiplying shift losses by shift mask zeros out all prompt noise, leaving positive negative log likelihoods only on completion tokens.",
            "pause": 0.25,
        },
        {
            "id": "h4_3b_raw_trap",
            "narration": "If we only sum those losses, a short wrong ending with two tokens beats a fluent eight token answer simply by having fewer terms.",
            "pause": 0.25,
        },
        {
            "id": "h4_3c_norm_fix",
            "narration": "Dividing sum loss by shift mask sum along dimension one computes the mean loss per completion token and picks the true answer.",
            "pause": 0.35,
        },
        # Chapter 4: Dramatic Accuracy Gain
        {
            "id": "h4_4a_bars",
            "narration": "On our length varied benchmark suite, length normalization lifts four choice accuracy from thirty percent all the way to one hundred percent.",
            "pause": 0.25,
        },
        {
            "id": "h4_4b_benchmark",
            "narration": "On real HellaSwag, OpenAI's GPT two small scores twenty nine point five percent, and Karpathy's FineWeb Edu run surpasses thirty percent.",
            "pause": 0.25,
        },
        {
            "id": "h4_4c_summary",
            "narration": "Shift by one, compute reduction none losses, mask the prompt, and average over completion length for unbiased zero shot evaluation.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Four Candidate Completions
        # -------------------------------------------------------------------
        with self.chapter(
            "Four Candidate Completions",
            "Pack 4 completions sharing one prompt prefix into shape (4, T) alongside a binary completion mask.",
            slug="ch1_candidates",
        ):
            with self.microbeat("h4_1a_batch"):
                hdr = MathTex(r"\text{HellaSwag Batch: } 4 \text{ Candidate Completions } (4, T)", font_size=31, color=C_BLUE)
                self.set_header(hdr, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{tokens, mask}: (4, T)", color=C_GREY, run_time=0.22)

                # 4 rows: 3 shared prompt tokens + varying completion lengths (2, 3, 6, 2) + padding to 9
                comp_lens = [2, 3, 6, 2]
                row_colors = [C_GOLD, C_PURPLE, C_GREEN, C_RED]
                row_names = [r"\text{Row 0}", r"\text{Row 1}", r"\text{Row 2 }\star", r"\text{Row 3}"]
                T_cols = 9
                ctx_len = 3
                cell_w, cell_h, gap = 0.88, 0.54, 0.06

                rows_grp = VGroup()
                mask_txts = VGroup()
                for r in range(4):
                    y = 1.48 - r * 0.88
                    r_lbl = MathTex(row_names[r], font_size=20, color=row_colors[r] if r == 2 else C_SILVER)
                    r_lbl.move_to([-5.35, y, 0.0])
                    row_cells = VGroup(r_lbl)
                    for c in range(T_cols):
                        x = -3.85 + c * (cell_w + gap)
                        if c < ctx_len:
                            fill = lerp_hex("#000000", C_BLUE, 0.16)
                            stroke = C_BLUE_D
                            t_tex = rf"p_{{{c}}}"
                            m_val = "0"
                            m_col = C_GREY
                        elif c < ctx_len + comp_lens[r]:
                            fill = lerp_hex("#000000", row_colors[r], 0.28)
                            stroke = row_colors[r]
                            t_tex = rf"c_{{{c - ctx_len}}}"
                            m_val = "1"
                            m_col = C_YELLOW
                        else:
                            fill = "#070A0F"
                            stroke = C_DIM
                            t_tex = r"\cdot"
                            m_val = "0"
                            m_col = C_DIM
                        rect = Rectangle(width=cell_w, height=cell_h, fill_color=fill, fill_opacity=1.0, stroke_color=stroke, stroke_width=1.3)
                        rect.move_to([x, y, 0.0])
                        tok = MathTex(t_tex, font_size=20, color=C_WHITE if c < ctx_len + comp_lens[r] else C_DIM).move_to(rect.get_center())
                        row_cells.add(VGroup(rect, tok))
                        m_badge = MathTex(m_val, font_size=15, color=m_col).move_to(rect.get_corner(UR) + LEFT * 0.13 + DOWN * 0.12)
                        mask_txts.add(m_badge)
                    rows_grp.add(row_cells)

                prompt_lbl = MathTex(r"\text{Shared Prompt } (\text{mask}=0)", font_size=19, color=C_BLUE).move_to([-2.91, 2.28, 0.0])
                comp_lbl = MathTex(r"\text{Candidate Completions } (\text{mask}=1)", font_size=19, color=C_GREEN).move_to([1.35, 2.28, 0.0])

                self.play(
                    FadeIn(prompt_lbl, comp_lbl),
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.14) for r in rows_grp], lag_ratio=0.12),
                    run_time=self.cue_time(0.75, lo=0.50, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("h4_1b_mask"):
                mask_note = _code_box(r"\texttt{mask == 1} \text{ marks completion tokens only (Row 2 is longest)}", color=C_GOLD, font_size=20)
                mask_note.move_to([0.0, -2.35, 0.0])
                self.play(
                    FadeIn(mask_txts),
                    FadeIn(mask_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("h4_1c_goal"):
                goal_pill = _yellow_pill(r"\text{1 forward pass} \;\rightarrow\; \texttt{logits}: (4, T, V) \;\rightarrow\; \text{pick lowest surprise}", font_size=20, pad_x=0.30, pad_y=0.14)
                goal_pill.move_to([0.0, -2.35, 0.0])
                self.play(
                    FadeOut(mask_note),
                    FadeIn(goal_pill, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.70),
                    rate_func=smooth,
                )

            ch1_group = VGroup(rows_grp, mask_txts, prompt_lbl, comp_lbl, goal_pill)

        # -------------------------------------------------------------------
        # CHAPTER 2: Autoregressive Shift by One
        # -------------------------------------------------------------------
        with self.chapter(
            "Autoregressive Shift by One",
            "Align logits[..., :-1, :] with tokens[..., 1:] and mask[..., 1:] for per-token cross-entropy.",
            slug="ch2_shift",
        ):
            with self.microbeat("h4_2a_align"):
                hdr2 = MathTex(r"\text{Autoregressive Shift: } \texttt{logits[:-1]} \rightarrow \texttt{tokens[1:]}", font_size=31, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{reduction='none'}", color=C_TEAL, run_time=0.22)

                # 6 token positions: p0, p1, p2, c0, c1, c2
                tok_names = [r"p_0", r"p_1", r"p_2", r"c_0", r"c_1", r"c_2"]
                log_names = [r"z_0", r"z_1", r"z_2", r"z_3", r"z_4", r"z_5"]
                msk_vals = ["0", "0", "0", "1", "1", "1"]
                cw = 1.25
                ch = 0.62

                top_row = VGroup()
                bot_row = VGroup()
                for i in range(6):
                    x = -3.40 + i * (cw + 0.14)
                    # Logits row
                    is_used_l = i < 5
                    lb = Rectangle(
                        width=cw, height=ch,
                        fill_color=lerp_hex("#000000", C_BLUE, 0.20 if is_used_l else 0.04),
                        fill_opacity=1.0,
                        stroke_color=C_BLUE if is_used_l else C_DIM,
                        stroke_width=1.5 if is_used_l else 0.9,
                    ).move_to([x, 1.45, 0.0])
                    lt = MathTex(log_names[i], font_size=22, color=C_WHITE if is_used_l else C_DIM).move_to(lb.get_center())
                    top_row.add(VGroup(lb, lt))

                    # Tokens row
                    is_used_t = i >= 1
                    tcol = C_GREEN if i >= 3 else C_TEAL
                    tb = Rectangle(
                        width=cw, height=ch,
                        fill_color=lerp_hex("#000000", tcol, 0.22 if is_used_t else 0.04),
                        fill_opacity=1.0,
                        stroke_color=tcol if is_used_t else C_DIM,
                        stroke_width=1.5 if is_used_t else 0.9,
                    ).move_to([x, -0.25, 0.0])
                    tt = MathTex(tok_names[i], font_size=22, color=C_WHITE if is_used_t else C_DIM).move_to(tb.get_center())
                    bot_row.add(VGroup(tb, tt))

                lbl_l = MathTex(r"\texttt{logits}", font_size=22, color=C_BLUE).next_to(top_row, LEFT, buff=0.24)
                lbl_t = MathTex(r"\texttt{tokens}", font_size=22, color=C_TEAL).next_to(bot_row, LEFT, buff=0.24)

                diag_arrows = VGroup(*[
                    Arrow(
                        top_row[i].get_bottom(),
                        bot_row[i + 1].get_top(),
                        buff=0.06,
                        color=C_YELLOW if i == 2 else C_SILVER,
                        stroke_width=2.8 if i == 2 else 1.8,
                        max_tip_length_to_length_ratio=0.14,
                    )
                    for i in range(5)
                ])

                self.play(
                    FadeOut(ch1_group),
                    FadeIn(top_row, bot_row, lbl_l, lbl_t),
                    LaggedStart(*[GrowArrow(a) for a in diag_arrows], lag_ratio=0.10),
                    run_time=self.cue_time(0.75, lo=0.50, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("h4_2b_slice"):
                s_l_rect = SurroundingRectangle(top_row[:5], color=C_BLUE, buff=0.08, stroke_width=2.0)
                s_t_rect = SurroundingRectangle(bot_row[1:], color=C_TEAL, buff=0.08, stroke_width=2.0)
                slice_eq = _code_box(
                    r"\texttt{shift\_losses} = \text{CE}\big(\texttt{logits[:-1]},\; \texttt{tokens[1:]},\; \texttt{reduction='none'}\big)",
                    color=C_BLUE,
                    font_size=20,
                ).move_to([0.0, -2.55, 0.0])

                self.play(
                    Create(s_l_rect),
                    Create(s_t_rect),
                    FadeIn(slice_eq, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("h4_2c_shiftmask"):
                # Add shift_mask row aligned under tokens[1:]
                sm_row = VGroup()
                for i in range(1, 6):
                    x = bot_row[i].get_x()
                    is_one = msk_vals[i] == "1"
                    mb = Rectangle(
                        width=cw, height=0.50,
                        fill_color=C_YELLOW if is_one else "#0C1016",
                        fill_opacity=1.0,
                        stroke_color=C_YELLOW if is_one else C_DIM,
                        stroke_width=1.6 if is_one else 1.0,
                    ).move_to([x, -1.35, 0.0])
                    mt = MathTex(msk_vals[i], font_size=22, color=BLACK if is_one else C_GREY).move_to(mb.get_center())
                    sm_row.add(VGroup(mb, mt))
                lbl_m = MathTex(r"\texttt{mask[1:]}", font_size=21, color=C_YELLOW).next_to(sm_row, LEFT, buff=0.22)
                boundary_tag = MathTex(r"z_2 \text{ predicts } c_0 \;(m=1)!", font_size=19, color=C_YELLOW).move_to([-0.25, 2.38, 0.0])

                self.play(
                    FadeIn(sm_row, lbl_m, shift=UP * 0.12),
                    FadeIn(boundary_tag),
                    Indicate(diag_arrows[2], color=C_YELLOW, scale_factor=1.12),
                    run_time=self.cue_time(0.75, lo=0.50, hi=1.80),
                    rate_func=smooth,
                )

            ch2_group = VGroup(top_row, bot_row, lbl_l, lbl_t, diag_arrows, s_l_rect, s_t_rect, slice_eq, sm_row, lbl_m, boundary_tag)

        # -------------------------------------------------------------------
        # CHAPTER 3: The Length-Bias Trap
        # -------------------------------------------------------------------
        with self.chapter(
            "The Length-Bias Trap",
            "Raw sum_loss favors short wrong answers; dividing by shift_mask.sum(dim=1) fixes length bias.",
            slug="ch3_bias",
        ):
            with self.microbeat("h4_3a_per_token"):
                hdr3 = MathTex(r"\text{Why } \texttt{sum\_loss} \text{ Fails vs } \texttt{avg\_loss} = \frac{\text{sum}}{\text{len}}", font_size=30, color=C_GOLD)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{avg\_loss.argmin()}", color=C_GOLD, run_time=0.22)

                # Compare Row 0 (short wrong: 2 tokens x 2.60 = 5.20) vs Row 2 (long right: 8 tokens x 0.95 = 7.60)
                r0_title = MathTex(r"\text{Row 0 (Wrong, 2 tok): } 2 \times 2.60", font_size=21, color=C_RED).move_to([-3.25, 1.95, 0.0])
                r2_title = MathTex(r"\text{Row 2 (Right, 8 tok): } 8 \times 0.95", font_size=21, color=C_GREEN).move_to([-3.25, -0.35, 0.0])

                # Per-token NLL mini-tiles
                r0_tiles = VGroup()
                for t in ["0.0", "0.0", "2.60", "2.60"]:
                    is_z = t == "0.0"
                    b = Rectangle(width=0.92, height=0.52, fill_color=lerp_hex("#000000", C_RED, 0.25 if not is_z else 0.0), fill_opacity=1.0, stroke_color=C_RED if not is_z else C_DIM, stroke_width=1.3)
                    tx = MathTex(t, font_size=19, color=C_WHITE if not is_z else C_DIM).move_to(b.get_center())
                    r0_tiles.add(VGroup(b, tx))
                r0_tiles.arrange(RIGHT, buff=0.06).move_to([-3.25, 1.15, 0.0])

                r2_tiles = VGroup()
                for t in ["0.0", "0.0", "0.95", "0.95", r"\cdots", "0.95"]:
                    is_z = t == "0.0"
                    b = Rectangle(width=0.80, height=0.52, fill_color=lerp_hex("#000000", C_GREEN, 0.24 if not is_z else 0.0), fill_opacity=1.0, stroke_color=C_GREEN if not is_z else C_DIM, stroke_width=1.3)
                    tx = MathTex(t, font_size=18, color=C_WHITE if not is_z else C_DIM).move_to(b.get_center())
                    r2_tiles.add(VGroup(b, tx))
                r2_tiles.arrange(RIGHT, buff=0.05).move_to([-3.25, -1.15, 0.0])

                self.play(
                    FadeOut(ch2_group),
                    FadeIn(r0_title, r0_tiles, r2_title, r2_tiles),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("h4_3b_raw_trap"):
                # Right side: raw sum_loss bars (scale: 1.0 unit loss = 0.45 width)
                x_bar0 = 1.05
                sum_hdr = MathTex(r"\text{Raw } \texttt{sum\_loss}", font_size=23, color=C_RED).move_to([3.35, 2.10, 0.0])
                b0_sum = Rectangle(width=5.20 * 0.48, height=0.56, fill_color=C_RED, fill_opacity=0.82, stroke_color=C_RED, stroke_width=1.4)
                b0_sum.align_to([x_bar0, 0, 0], LEFT).set_y(1.15)
                b0_sum_t = MathTex(r"5.20 \;\leftarrow \text{wins! (wrong)}", font_size=19, color=C_RED).next_to(b0_sum, RIGHT, buff=0.14)

                b2_sum = Rectangle(width=7.60 * 0.48, height=0.56, fill_color=C_GREEN_D, fill_opacity=0.75, stroke_color=C_GREEN, stroke_width=1.4)
                b2_sum.align_to([x_bar0, 0, 0], LEFT).set_y(-1.15)
                b2_sum_t = MathTex(r"7.60", font_size=19, color=C_SILVER).next_to(b2_sum, RIGHT, buff=0.14)

                self.play(
                    FadeIn(sum_hdr),
                    GrowFromEdge(b0_sum, LEFT),
                    FadeIn(b0_sum_t),
                    GrowFromEdge(b2_sum, LEFT),
                    FadeIn(b2_sum_t),
                    run_time=self.cue_time(0.76, lo=0.50, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("h4_3c_norm_fix"):
                # Replace right bars with normalized avg_loss (scale: 1.0 NLL = 1.10 width)
                avg_hdr = MathTex(r"\text{Normalized } \texttt{avg\_loss} = \frac{\text{sum}}{\text{len}}", font_size=22, color=C_GREEN).move_to([3.35, 2.10, 0.0])
                b0_avg = Rectangle(width=2.60 * 1.05, height=0.56, fill_color=C_RED_D, fill_opacity=0.75, stroke_color=C_RED, stroke_width=1.4)
                b0_avg.align_to([x_bar0, 0, 0], LEFT).set_y(1.15)
                b0_avg_t = MathTex(r"5.20 / 2 = 2.60", font_size=19, color=C_RED).next_to(b0_avg, RIGHT, buff=0.14)

                b2_avg = Rectangle(width=0.95 * 1.05, height=0.56, fill_color=C_GREEN, fill_opacity=0.90, stroke_color=C_YELLOW, stroke_width=2.2)
                b2_avg.align_to([x_bar0, 0, 0], LEFT).set_y(-1.15)
                b2_avg_t = _yellow_pill(r"7.60 / 8 = 0.95 \;\checkmark", font_size=19, pad_x=0.20, pad_y=0.10).next_to(b2_avg, RIGHT, buff=0.16)

                self.play(
                    FadeOut(sum_hdr, b0_sum, b0_sum_t, b2_sum, b2_sum_t),
                    FadeIn(avg_hdr),
                    GrowFromEdge(b0_avg, LEFT),
                    FadeIn(b0_avg_t),
                    GrowFromEdge(b2_avg, LEFT),
                    FadeIn(b2_avg_t),
                    run_time=self.cue_time(0.76, lo=0.50, hi=1.85),
                    rate_func=smooth,
                )

            ch3_group = VGroup(r0_title, r2_title, r0_tiles, r2_tiles, avg_hdr, b0_avg, b0_avg_t, b2_avg, b2_avg_t)

        # -------------------------------------------------------------------
        # CHAPTER 4: Dramatic Accuracy Gain
        # -------------------------------------------------------------------
        with self.chapter(
            "Dramatic Accuracy Gain",
            "Length normalization jumps suite accuracy from 30% to 100% and tracks real GPT-2 HellaSwag.",
            slug="ch4_ablation",
        ):
            with self.microbeat("h4_4a_bars"):
                hdr4 = MathTex(r"\text{Ablation: Raw } \texttt{sum\_loss} \text{ vs Normalized } \texttt{avg\_loss}", font_size=30, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"+70\text{ pp accuracy}", color=C_GREEN, run_time=0.22)

                # Vertical paired bar chart on the left
                base_y = -1.60
                max_h = 3.10
                bar_specs = [
                    (-4.60, 0.30, C_RED, r"30\%", r"\text{Raw Acc}"),
                    (-3.15, 1.00, C_GREEN, r"100\%", r"\text{Norm Acc}"),
                    (-1.45, 0.04, C_RED, r"0\%", r"\text{Raw Long}"),
                    (0.00, 1.00, C_TEAL, r"100\%", r"\text{Norm Long}"),
                ]
                abl_bars = VGroup()
                abl_lbls = VGroup()
                for bx, frac, col, val_t, sub_t in bar_specs:
                    h = max(0.10, frac * max_h)
                    rect = Rectangle(width=1.02, height=h, fill_color=col, fill_opacity=0.85, stroke_color=col, stroke_width=1.4)
                    rect.move_to([bx, base_y + h / 2.0, 0.0])
                    vt = MathTex(val_t, font_size=21, color=col).next_to(rect, UP, buff=0.12)
                    st = MathTex(sub_t, font_size=17, color=C_SILVER).move_to([bx, base_y - 0.32, 0.0])
                    abl_bars.add(rect)
                    abl_lbls.add(VGroup(vt, st))
                abl_base = Line([-5.40, base_y, 0.0], [0.85, base_y, 0.0], color=C_DIM, stroke_width=1.6)

                self.play(
                    FadeOut(ch3_group),
                    Create(abl_base),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in abl_bars], lag_ratio=0.12),
                    LaggedStart(*[FadeIn(l) for l in abl_lbls], lag_ratio=0.12),
                    run_time=self.cue_time(0.75, lo=0.50, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("h4_4b_benchmark"):
                # Real GPT-2 124M HellaSwag milestone ladder on right
                ref_title = MathTex(r"\text{Real HellaSwag (124M)}", font_size=22, color=C_GOLD).move_to([3.95, 1.85, 0.0])
                m1 = _code_box(r"\text{Random 4-choice: } 25.0\%", color=C_GREY, font_size=19).move_to([3.95, 0.95, 0.0])
                m2 = _code_box(r"\text{OpenAI GPT-2 124M: } 29.5\%", color=C_BLUE, font_size=19).move_to([3.95, 0.05, 0.0])
                m3 = _code_box(r"\text{FineWeb-Edu 10B: } 30.5\%", color=C_GREEN, font_size=19).move_to([3.95, -0.85, 0.0])

                self.play(
                    FadeIn(ref_title),
                    LaggedStart(FadeIn(m1, shift=LEFT * 0.12), FadeIn(m2, shift=LEFT * 0.12), FadeIn(m3, shift=LEFT * 0.12), lag_ratio=0.18),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("h4_4c_summary"):
                recap = _yellow_pill(
                    r"\texttt{avg\_loss} = \texttt{(shift\_losses * shift\_mask).sum(1) / shift\_mask.sum(1)}",
                    font_size=19,
                    pad_x=0.30,
                    pad_y=0.14,
                ).move_to([0.0, -2.65, 0.0])
                self.play(
                    FadeIn(recap, shift=UP * 0.12),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.70),
                    rate_func=smooth,
                )

        self.finish(0.45)


# ===========================================================================
# 9:h5 — torchrun DDP environment setup
# ===========================================================================
class Step9H5(BeatScene):
    step_id = "9:h5"
    step_title = "torchrun DDP environment setup"

    NARRATION = [
        # Chapter 1: Launching 8 Independent Processes
        {
            "id": "h5_1a_cmd",
            "narration": "Launching our training script with torchrun spawns eight independent Python worker processes, one for each GPU on the node.",
            "pause": 0.25,
        },
        {
            "id": "h5_1b_env",
            "narration": "PyTorch injects three environment variables into every process: RANK for global ID, LOCAL RANK for its GPU index, and WORLD SIZE.",
            "pause": 0.25,
        },
        {
            "id": "h5_1c_detect",
            "narration": "Checking whether RANK is present in os environ sets one boolean flag ddp that adapts the entire training script.",
            "pause": 0.35,
        },
        # Chapter 2: Device Pinning and Master Process
        {
            "id": "h5_2a_device",
            "narration": "Under DDP, each worker pins itself to cuda colon local rank so eight processes never collide on GPU zero.",
            "pause": 0.25,
        },
        {
            "id": "h5_2b_master",
            "narration": "Only rank zero sets master process true, giving it sole ownership of console logging, validation prints, and checkpoint writes.",
            "pause": 0.25,
        },
        {
            "id": "h5_2c_fallback",
            "narration": "When RANK is absent, the script falls back cleanly to single process mode with world size one and master process true.",
            "pause": 0.35,
        },
        # Chapter 3: Splitting the 0.5M Token Batch
        {
            "id": "h5_3a_target",
            "narration": "GPT three small uses a total batch size of five hundred twenty four thousand two hundred eighty eight tokens per optimizer step.",
            "pause": 0.25,
        },
        {
            "id": "h5_3b_single_vs_ddp",
            "narration": "One GPU must accumulate thirty two micro batches sequentially, whereas eight GPUs run eight tiles in parallel and need only four steps.",
            "pause": 0.25,
        },
        {
            "id": "h5_3c_divisible",
            "narration": "Asserting exact divisibility catches mismatched batch sizes immediately instead of silently drifting from the GPT three schedule.",
            "pause": 0.35,
        },
        # Chapter 4: Effective Batch Invariance
        {
            "id": "h5_4a_formula",
            "narration": "Across any hardware layout, B times T times world size times grad accum steps stays locked to half a million tokens.",
            "pause": 0.25,
        },
        {
            "id": "h5_4b_table",
            "narration": "Single CPU uses thirty two accumulation steps, while an eight GPU node runs four steps per rank with only rank zero as master.",
            "pause": 0.25,
        },
        {
            "id": "h5_4c_summary",
            "narration": "With one clean setup helper, the exact same optimization math scales smoothly from your laptop straight to an eight GPU cluster.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Launching 8 Independent Processes
        # -------------------------------------------------------------------
        with self.chapter(
            "Launching 8 Independent Processes",
            "torchrun spawns one Python process per GPU and injects RANK, LOCAL_RANK, and WORLD_SIZE.",
            slug="ch1_torchrun",
        ):
            with self.microbeat("h5_1a_cmd"):
                hdr = MathTex(r"\text{DDP Launch: } \texttt{torchrun --nproc\_per\_node=8}", font_size=31, color=C_BLUE)
                self.set_header(hdr, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{WORLD\_SIZE = 8}", color=C_GREY, run_time=0.22)

                launcher = _code_box(r"\texttt{torchrun --standalone --nproc\_per\_node=8 train\_gpt2.py}", color=C_GOLD, font_size=20)
                launcher.move_to([0.0, 2.25, 0.0])

                procs = VGroup()
                for i in range(8):
                    col = C_YELLOW if i == 0 else C_BLUE
                    b = Rectangle(
                        width=1.36, height=0.88,
                        fill_color=lerp_hex("#000000", col, 0.16),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.6,
                    )
                    t1 = MathTex(rf"\text{{Rank {i}}}", font_size=19, color=col).move_to(b.get_center() + UP * 0.16)
                    t2 = MathTex(rf"\texttt{{cuda:{i}}}", font_size=16, color=C_SILVER).move_to(b.get_center() + DOWN * 0.18)
                    procs.add(VGroup(b, t1, t2))
                procs.arrange(RIGHT, buff=0.16).move_to([0.0, 0.35, 0.0])

                fan_arrows = VGroup(*[
                    Arrow(launcher.get_bottom() + RIGHT * ((i - 3.5) * 0.35), procs[i].get_top(), buff=0.08, color=C_DIM, stroke_width=1.5, max_tip_length_to_length_ratio=0.14)
                    for i in range(8)
                ])

                self.play(
                    FadeIn(launcher, shift=DOWN * 0.12),
                    LaggedStart(*[GrowArrow(a) for a in fan_arrows], lag_ratio=0.05),
                    LaggedStart(*[FadeIn(p, shift=DOWN * 0.12) for p in procs], lag_ratio=0.05),
                    run_time=self.cue_time(0.75, lo=0.50, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("h5_1b_env"):
                e1 = _code_box(r"\texttt{RANK}: \; 0 \dots 7", color=C_BLUE, font_size=20)
                e2 = _code_box(r"\texttt{LOCAL\_RANK}: \; 0 \dots 7", color=C_TEAL, font_size=20)
                e3 = _code_box(r"\texttt{WORLD\_SIZE}: \; 8", color=C_GOLD, font_size=20)
                env_row = VGroup(e1, e2, e3).arrange(RIGHT, buff=0.45).move_to([0.0, -1.15, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(e, shift=UP * 0.12) for e in env_row], lag_ratio=0.15),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("h5_1c_detect"):
                detect_box = _yellow_pill(r"\texttt{ddp = int(env.get('RANK', -1)) != -1}", font_size=22, pad_x=0.34, pad_y=0.14)
                detect_box.move_to([0.0, -2.35, 0.0])
                self.play(
                    FadeIn(detect_box, shift=UP * 0.12),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.70),
                    rate_func=smooth,
                )

            ch1_group = VGroup(launcher, procs, fan_arrows, env_row, detect_box)

        # -------------------------------------------------------------------
        # CHAPTER 2: Device Pinning and Master Process
        # -------------------------------------------------------------------
        with self.chapter(
            "Device Pinning and Master Process",
            "Pin each rank to cuda:{LOCAL_RANK}, crown Rank 0 as master, and fall back cleanly when RANK is absent.",
            slug="ch2_roles",
        ):
            with self.microbeat("h5_2a_device"):
                hdr2 = MathTex(r"\text{Role Assignment: Device Pinning \& Master Ownership}", font_size=30, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{device = f'cuda:\{local\_rank\}'}", color=C_TEAL, run_time=0.22)

                # Show 4 representative ranks mapped to GPUs on left
                ddp_title = MathTex(r"\texttt{if ddp:} \;\; (\text{8-GPU node})", font_size=22, color=C_TEAL).move_to([-3.25, 2.15, 0.0])
                rank_lines = VGroup()
                for i in [0, 1, 2, 3]:
                    is_m = i == 0
                    p_box = _code_box(rf"\text{{Rank {i}}}", color=C_YELLOW if is_m else C_BLUE, font_size=19, pad_x=0.24, pad_y=0.12, solid_fill=is_m)
                    g_box = _code_box(rf"\texttt{{cuda:{i}}}", color=C_TEAL, font_size=19, pad_x=0.24, pad_y=0.12)
                    p_box.move_to([-4.65, 1.25 - i * 0.85, 0.0])
                    g_box.move_to([-2.15, 1.25 - i * 0.85, 0.0])
                    arr = Arrow(p_box.get_right(), g_box.get_left(), buff=0.08, color=C_SILVER, stroke_width=2.0)
                    rank_lines.add(VGroup(p_box, arr, g_box))

                self.play(
                    FadeOut(ch1_group),
                    FadeIn(ddp_title),
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.12) for r in rank_lines], lag_ratio=0.12),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("h5_2b_master"):
                master_pill = _yellow_pill(r"\texttt{master\_process = (ddp\_rank == 0)}", font_size=19, pad_x=0.24, pad_y=0.12)
                master_pill.move_to([3.05, 1.25, 0.0])
                master_duties = MathTex(r"\text{Only Rank 0: print logs, save } \texttt{.pt}", font_size=19, color=C_GOLD).next_to(master_pill, DOWN, buff=0.18)
                arr_m = Arrow(rank_lines[0][2].get_right(), master_pill.get_left(), buff=0.12, color=C_YELLOW, stroke_width=2.4)

                self.play(
                    GrowArrow(arr_m),
                    FadeIn(master_pill, master_duties, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("h5_2c_fallback"):
                fb_title = MathTex(r"\texttt{else:} \;\; (\text{no RANK in env})", font_size=21, color=C_SILVER).move_to([3.05, -0.35, 0.0])
                fb_box = _code_box(
                    r"\texttt{ddp=False,\; world=1,\; master=True,\; device='cpu'}",
                    color=C_PURPLE,
                    font_size=17,
                    pad_x=0.24,
                    pad_y=0.16,
                ).move_to([3.05, -1.15, 0.0])

                self.play(
                    FadeIn(fb_title, fb_box, shift=UP * 0.12),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            ch2_group = VGroup(ddp_title, rank_lines, master_pill, master_duties, arr_m, fb_title, fb_box)

        # -------------------------------------------------------------------
        # CHAPTER 3: Splitting the 0.5M Token Batch
        # -------------------------------------------------------------------
        with self.chapter(
            "Splitting the 0.5M Token Batch",
            "8 GPUs cut grad_accum_steps from 32 down to 4 while keeping total_batch_size = 524,288.",
            slug="ch3_batch",
        ):
            with self.microbeat("h5_3a_target"):
                hdr3 = MathTex(r"\text{Target Batch: } 524{,}288 = 32 \times (16 \times 1024) \text{ tokens}", font_size=30, color=C_GOLD)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"B \cdot T = 16{,}384", color=C_GOLD, run_time=0.22)

                # 4 x 8 grid of micro-batch tiles (32 tiles total)
                grid_tiles = VGroup()
                tile_w, tile_h = 0.72, 0.44
                for r in range(4):
                    for c in range(8):
                        rect = Rectangle(
                            width=tile_w, height=tile_h,
                            fill_color=lerp_hex("#000000", C_BLUE, 0.25),
                            fill_opacity=1.0,
                            stroke_color=C_BLUE,
                            stroke_width=1.2,
                        )
                        rect.move_to([(c - 3.5) * (tile_w + 0.08), (1.5 - r) * (tile_h + 0.10) + 0.45, 0.0])
                        grid_tiles.add(rect)
                grid_lbl = MathTex(r"32 \text{ micro-batches } (16{,}384 \text{ tokens each})", font_size=21, color=C_SILVER).next_to(grid_tiles, UP, buff=0.24)

                self.play(
                    FadeOut(ch2_group),
                    FadeIn(grid_lbl),
                    LaggedStart(*[FadeIn(t, scale=0.85) for t in grid_tiles], lag_ratio=0.02),
                    run_time=self.cue_time(0.75, lo=0.50, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("h5_3b_single_vs_ddp"):
                # Color each column by GPU rank 0..7 and highlight 4 rows = 4 accum steps
                col_palette = [C_BLUE, C_TEAL, C_GREEN, C_GOLD, C_PURPLE, C_RED, C_BLUE, C_TEAL]
                recolor_anims = []
                for r in range(4):
                    for c in range(8):
                        idx = r * 8 + c
                        col = col_palette[c]
                        recolor_anims.append(
                            grid_tiles[idx].animate.set_fill(lerp_hex("#000000", col, 0.42)).set_stroke(col, width=1.4)
                        )
                row_lbls = VGroup(*[
                    MathTex(rf"\text{{step {r + 1}}}", font_size=18, color=C_YELLOW).next_to(grid_tiles[r * 8], LEFT, buff=0.24)
                    for r in range(4)
                ])
                col_lbls = VGroup(*[
                    MathTex(rf"G_{c}", font_size=17, color=col_palette[c]).next_to(grid_tiles[24 + c], DOWN, buff=0.14)
                    for c in range(8)
                ])
                cmp_left = _code_box(r"1 \text{ GPU: } \texttt{accum} = 32", color=C_SILVER, font_size=19).move_to([-3.35, -1.78, 0.0])
                cmp_right = _yellow_pill(r"8 \text{ GPUs: } \texttt{accum} = 4 \;\; (8\times \text{ faster!})", font_size=19, pad_x=0.24, pad_y=0.12).move_to([2.45, -1.78, 0.0])

                self.play(
                    *recolor_anims,
                    FadeIn(row_lbls, col_lbls),
                    FadeIn(cmp_left, cmp_right),
                    run_time=self.cue_time(0.76, lo=0.50, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("h5_3c_divisible"):
                guard_eq = _code_box(
                    r"\texttt{assert total\_batch\_size \% (B * T * world\_size) == 0} \quad (500{,}000 \Rightarrow \text{Error!})",
                    color=C_RED,
                    font_size=19,
                ).move_to([0.0, -2.68, 0.0])
                self.play(
                    FadeIn(guard_eq, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.70),
                    rate_func=smooth,
                )

            ch3_group = VGroup(grid_tiles, grid_lbl, row_lbls, col_lbls, cmp_left, cmp_right, guard_eq)

        # -------------------------------------------------------------------
        # CHAPTER 4: Effective Batch Invariance
        # -------------------------------------------------------------------
        with self.chapter(
            "Effective Batch Invariance",
            "B * T * world_size * grad_accum_steps stays locked at 524,288 across 1 CPU or 8 GPUs.",
            slug="ch4_invariance",
        ):
            with self.microbeat("h5_4a_formula"):
                hdr4 = MathTex(r"\text{Batch Invariance: } B \cdot T \cdot N_{\text{world}} \cdot N_{\text{accum}} = 524{,}288", font_size=30, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"2^{19} \text{ tokens / step}", color=C_GREEN, run_time=0.22)

                inv_box = _code_box(
                    r"\texttt{grad\_accum\_steps} = \frac{\texttt{total\_batch\_size}}{B \cdot T \cdot \texttt{ddp\_world\_size}}",
                    color=C_TEAL,
                    font_size=26,
                    pad_x=0.42,
                    pad_y=0.24,
                ).move_to([0.0, 1.75, 0.0])

                self.play(
                    FadeOut(ch3_group),
                    FadeIn(inv_box, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("h5_4b_table"):
                # Clean 3-row summary table matching h5 checks
                rows_data = [
                    (r"\text{Single CPU}", r"\texttt{ddp=False}", r"\texttt{world=1}", r"\texttt{master=True}", r"\texttt{accum=32}", C_SILVER),
                    (r"\text{8-GPU Rank 0}", r"\texttt{cuda:0}", r"\texttt{world=8}", r"\texttt{master=True}", r"\texttt{accum=4}", C_YELLOW),
                    (r"\text{8-GPU Rank 3}", r"\texttt{cuda:3}", r"\texttt{world=8}", r"\texttt{master=False}", r"\texttt{accum=4}", C_BLUE),
                ]
                tbl = VGroup()
                col_xs = [-4.45, -1.95, 0.15, 2.35, 4.55]
                for idx, (c0, c1, c2, c3, c4, col) in enumerate(rows_data):
                    y = 0.25 - idx * 0.80
                    bg = Rectangle(
                        width=11.4, height=0.64,
                        fill_color=lerp_hex("#000000", col, 0.14),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.4,
                    ).move_to([0.0, y, 0.0])
                    cells = VGroup(
                        MathTex(c0, font_size=19, color=col).move_to([col_xs[0], y, 0.0]),
                        MathTex(c1, font_size=19, color=C_WHITE).move_to([col_xs[1], y, 0.0]),
                        MathTex(c2, font_size=19, color=C_WHITE).move_to([col_xs[2], y, 0.0]),
                        MathTex(c3, font_size=19, color=C_GREEN if "True" in c3 else C_GREY).move_to([col_xs[3], y, 0.0]),
                        MathTex(c4, font_size=19, color=C_GOLD).move_to([col_xs[4], y, 0.0]),
                    )
                    tbl.add(VGroup(bg, cells))

                self.play(
                    LaggedStart(*[FadeIn(r, shift=UP * 0.10) for r in tbl], lag_ratio=0.16),
                    run_time=self.cue_time(0.75, lo=0.50, hi=1.80),
                    rate_func=smooth,
                )

            with self.microbeat("h5_4c_summary"):
                closing = _code_box(
                    r"\text{Identical optimization trajectory on 1 laptop or 8 GPUs}",
                    color=C_GREEN,
                    font_size=22,
                ).move_to([0.0, -2.42, 0.0])
                self.play(
                    FadeIn(closing, shift=UP * 0.12),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.70),
                    rate_func=smooth,
                )

        self.finish(0.45)


# ===========================================================================
# 9:i1 — Checkpoint save and resume for long cloud runs
# ===========================================================================
class Step9I1(BeatScene):
    step_id = "9:i1"
    step_title = "Checkpoint save and resume for long cloud runs"

    NARRATION = [
        # Chapter 1: Why Weights Alone Are Not Enough
        {
            "id": "i1_1a_disconnect",
            "narration": "Multi hour cloud training runs face Colab disconnects and GPU preemptions, so we must snapshot training state cleanly.",
            "pause": 0.25,
        },
        {
            "id": "i1_1b_naive",
            "narration": "Saving only model weights loses AdamW's first and second gradient moments, causing the resumed loss trajectory to jolt off course.",
            "pause": 0.25,
        },
        {
            "id": "i1_1c_five_keys",
            "narration": "A lossless checkpoint packs five essentials together: model weights, optimizer state, model config, step number, and validation loss.",
            "pause": 0.35,
        },
        # Chapter 2: Packing and Saving the Snapshot
        {
            "id": "i1_2a_pack",
            "narration": "Inside save checkpoint, we collect model state dict and optimizer state dict alongside the config and current metrics.",
            "pause": 0.25,
        },
        {
            "id": "i1_2b_save",
            "narration": "Calling torch save serializes that entire dictionary into one compact dot pt file on persistent cloud storage.",
            "pause": 0.25,
        },
        {
            "id": "i1_2c_guard",
            "narration": "Under DDP, only the master process writes the checkpoint file so eight workers never corrupt the same path.",
            "pause": 0.35,
        },
        # Chapter 3: Clean Resume and Bit-Identical Continuation
        {
            "id": "i1_3a_load",
            "narration": "To resume, torch load reads the file onto CPU with weights only false so the saved GPTConfig object restores cleanly.",
            "pause": 0.25,
        },
        {
            "id": "i1_3b_restore",
            "narration": "We load both model and optimizer state dicts and return step, val loss, and config to continue the schedule seamlessly.",
            "pause": 0.25,
        },
        {
            "id": "i1_3c_bitexact",
            "narration": "Continuing from a full checkpoint matches the uninterrupted run bit identically on every step, unlike a fresh AdamW restart.",
            "pause": 0.35,
        },
        # Chapter 4: Launching Stage 2 GPT-2 124M on Cloud GPU
        {
            "id": "i1_4a_pipeline",
            "narration": "Every piece from the final hour now clicks together: sharded FineWeb Edu, DDP ranks, validation, HellaSwag, and lossless checkpoints.",
            "pause": 0.25,
        },
        {
            "id": "i1_4b_colab",
            "narration": "To launch the real one hundred twenty four million parameter GPT two model, run verify stage two gpt2 colab on an L4 or A100 GPU.",
            "pause": 0.25,
        },
        {
            "id": "i1_4c_finale",
            "narration": "You have built a complete, resumable, multi GPU GPT two pretraining engine from scratch.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Why Weights Alone Are Not Enough
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Weights Alone Are Not Enough",
            "Restoring weights without AdamW momentum and variance causes training to diverge on resume.",
            slug="ch1_why_opt",
        ):
            with self.microbeat("i1_1a_disconnect"):
                hdr = MathTex(r"\text{Cloud Training Checkpoints: Surviving Disconnects}", font_size=31, color=C_BLUE)
                self.set_header(hdr, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{model\_00003.pt}", color=C_GREY, run_time=0.22)

                axes = Axes(
                    x_range=[0, 6, 1],
                    y_range=[3.0, 5.2, 0.5],
                    x_length=6.4,
                    y_length=3.1,
                    axis_config={"color": C_DIM, "stroke_width": 1.6, "include_ticks": False},
                ).move_to([-2.40, 0.15, 0.0])
                xl = MathTex(r"\text{step}", font_size=19, color=C_GREY).next_to(axes.x_axis, RIGHT, buff=0.10)
                yl = MathTex(r"\text{loss}", font_size=19, color=C_GREY).next_to(axes.y_axis, UP, buff=0.10)

                xs_pre = [0.4, 1.2, 2.0, 3.0]
                ys_pre = [4.95, 4.55, 4.28, 4.10]
                pre_lines = VGroup(*[Line(axes.c2p(xs_pre[i], ys_pre[i]), axes.c2p(xs_pre[i + 1], ys_pre[i + 1]), color=C_BLUE, stroke_width=3.0) for i in range(3)])
                pre_dots = VGroup(*[Dot(axes.c2p(x, y), radius=0.07, color=C_BLUE) for x, y in zip(xs_pre, ys_pre)])

                cut_line = DashedLine(axes.c2p(3.0, 3.05), axes.c2p(3.0, 5.10), color=C_RED, stroke_width=2.2)
                cut_lbl = MathTex(r"\text{Disconnect at step 3!}", font_size=19, color=C_RED).next_to(cut_line, UP, buff=0.10)

                self.play(
                    Create(axes),
                    FadeIn(xl, yl),
                    Create(pre_lines),
                    FadeIn(pre_dots),
                    Create(cut_line),
                    FadeIn(cut_lbl),
                    run_time=self.cue_time(0.75, lo=0.50, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("i1_1b_naive"):
                # Smooth true path vs naive weights-only jump (m=0, v=0)
                true_pts = [axes.c2p(3.0, 4.10), axes.c2p(4.0, 3.82), axes.c2p(5.0, 3.58)]
                true_path = VGroup(
                    Line(true_pts[0], true_pts[1], color=C_GREEN, stroke_width=3.0),
                    Line(true_pts[1], true_pts[2], color=C_GREEN, stroke_width=3.0),
                )
                bad_pts = [axes.c2p(3.0, 4.10), axes.c2p(4.0, 4.42), axes.c2p(5.0, 4.22)]
                bad_path = VGroup(
                    Line(bad_pts[0], bad_pts[1], color=C_RED, stroke_width=2.8),
                    Line(bad_pts[1], bad_pts[2], color=C_RED, stroke_width=2.8),
                )
                bad_lbl = MathTex(r"\text{Weights only: } m{=}0, v{=}0", font_size=18, color=C_RED).next_to(bad_pts[2], RIGHT, buff=0.10)
                good_lbl = MathTex(r"\text{Full state}", font_size=18, color=C_GREEN).next_to(true_pts[2], RIGHT, buff=0.10)

                self.play(
                    Create(true_path),
                    Create(bad_path),
                    FadeIn(bad_lbl, good_lbl),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("i1_1c_five_keys"):
                keys_box = VGroup(
                    _code_box(r"\texttt{'model'}: \; \text{weights}", color=C_BLUE, font_size=18, pad_x=0.22, pad_y=0.10),
                    _code_box(r"\texttt{'optimizer'}: \; m, v, t", color=C_YELLOW, font_size=18, pad_x=0.22, pad_y=0.10, solid_fill=True),
                    _code_box(r"\texttt{'config'}: \; \text{GPTConfig}", color=C_TEAL, font_size=18, pad_x=0.22, pad_y=0.10),
                    _code_box(r"\texttt{'step'}: \; 3", color=C_GOLD, font_size=18, pad_x=0.22, pad_y=0.10),
                    _code_box(r"\texttt{'val\_loss'}: \; 4.125", color=C_GREEN, font_size=18, pad_x=0.22, pad_y=0.10),
                ).arrange(DOWN, buff=0.14, aligned_edge=LEFT).move_to([4.10, 0.25, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(k, shift=LEFT * 0.14) for k in keys_box], lag_ratio=0.10),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            ch1_group = VGroup(axes, xl, yl, pre_lines, pre_dots, cut_line, cut_lbl, true_path, bad_path, bad_lbl, good_lbl, keys_box)

        # -------------------------------------------------------------------
        # CHAPTER 2: Packing and Saving the Snapshot
        # -------------------------------------------------------------------
        with self.chapter(
            "Packing and Saving the Snapshot",
            "Bundle model, optimizer, config, step, and val_loss into one dict and torch.save on rank 0.",
            slug="ch2_save",
        ):
            with self.microbeat("i1_2a_pack"):
                hdr2 = MathTex(r"\texttt{save\_checkpoint}: \text{Pack Runtime State} \rightarrow \texttt{.pt}", font_size=30, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{torch.save(ckpt, path)}", color=C_TEAL, run_time=0.22)

                src_items = VGroup(
                    _code_box(r"\texttt{model.state\_dict()}", color=C_BLUE, font_size=19, pad_x=0.24, pad_y=0.12),
                    _code_box(r"\texttt{optimizer.state\_dict()}", color=C_GOLD, font_size=19, pad_x=0.24, pad_y=0.12),
                    _code_box(r"\texttt{model.config}", color=C_TEAL, font_size=19, pad_x=0.24, pad_y=0.12),
                    _code_box(r"\texttt{step},\; \texttt{val\_loss}", color=C_GREEN, font_size=19, pad_x=0.24, pad_y=0.12),
                ).arrange(DOWN, buff=0.28).move_to([-4.10, 0.35, 0.0])

                bundle = Rectangle(
                    width=3.60, height=3.35,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=2.0,
                ).move_to([0.35, 0.35, 0.0])
                bundle_title = MathTex(r"\texttt{checkpoint = \{...\}}", font_size=22, color=C_TEAL).next_to(bundle, UP, buff=0.16)
                bundle_body = VGroup(
                    MathTex(r"\texttt{'model'}", font_size=20, color=C_BLUE),
                    MathTex(r"\texttt{'optimizer'}", font_size=20, color=C_GOLD),
                    MathTex(r"\texttt{'config'}", font_size=20, color=C_TEAL),
                    MathTex(r"\texttt{'step', 'val\_loss'}", font_size=20, color=C_GREEN),
                ).arrange(DOWN, buff=0.32).move_to(bundle.get_center())

                pack_arrows = VGroup(*[
                    Arrow(src_items[i].get_right(), [bundle.get_left()[0] - 0.06, src_items[i].get_y(), 0.0], buff=0.06, color=C_SILVER, stroke_width=2.0)
                    for i in range(4)
                ])

                self.play(
                    FadeOut(ch1_group),
                    LaggedStart(*[FadeIn(s, shift=RIGHT * 0.12) for s in src_items], lag_ratio=0.10),
                    FadeIn(bundle, bundle_title),
                    LaggedStart(*[GrowArrow(a) for a in pack_arrows], lag_ratio=0.08),
                    LaggedStart(*[FadeIn(b) for b in bundle_body], lag_ratio=0.10),
                    run_time=self.cue_time(0.75, lo=0.50, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("i1_2b_save"):
                disk_box = make_gate_box(r"\texttt{model\_00003.pt}", r"\text{Drive / Disk}", color=C_GREEN, width=2.85, height=1.25).move_to([4.65, 0.35, 0.0])
                save_arr = Arrow(bundle.get_right(), disk_box.get_left(), buff=0.10, color=C_GREEN, stroke_width=2.6)
                save_lbl = MathTex(r"\texttt{torch.save}", font_size=19, color=C_GREEN).next_to(save_arr, UP, buff=0.10)

                self.play(
                    GrowArrow(save_arr),
                    FadeIn(save_lbl),
                    FadeIn(disk_box, shift=LEFT * 0.14),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("i1_2c_guard"):
                ddp_guard = _yellow_pill(r"\texttt{if master\_process:} \;\; \text{only Rank 0 writes to disk}", font_size=21, pad_x=0.34, pad_y=0.14)
                ddp_guard.move_to([0.0, -2.35, 0.0])
                self.play(
                    FadeIn(ddp_guard, shift=UP * 0.12),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.70),
                    rate_func=smooth,
                )

            ch2_group = VGroup(src_items, bundle, bundle_title, bundle_body, pack_arrows, disk_box, save_arr, save_lbl, ddp_guard)

        # -------------------------------------------------------------------
        # CHAPTER 3: Clean Resume and Bit-Identical Continuation
        # -------------------------------------------------------------------
        with self.chapter(
            "Clean Resume and Bit-Identical Continuation",
            "torch.load(..., map_location='cpu', weights_only=False) restores both model and AdamW identically.",
            slug="ch3_resume",
        ):
            with self.microbeat("i1_3a_load"):
                hdr3 = MathTex(r"\texttt{load\_checkpoint}: \text{Bit-Identical Continuation}", font_size=30, color=C_GOLD)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"\texttt{weights\_only=False}", color=C_GOLD, run_time=0.22)

                load_box = _code_box(
                    r"\texttt{torch.load(path, map\_location='cpu', weights\_only=False)}",
                    color=C_GOLD,
                    font_size=21,
                ).move_to([0.0, 2.15, 0.0])

                self.play(
                    FadeOut(ch2_group),
                    FadeIn(load_box, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.72, lo=0.45, hi=1.70),
                    rate_func=smooth,
                )

            with self.microbeat("i1_3b_restore"):
                r_mod = _code_box(r"\texttt{model.load\_state\_dict(ckpt['model'])}", color=C_BLUE, font_size=19).move_to([-3.35, 0.65, 0.0])
                r_opt = _code_box(r"\texttt{optimizer.load\_state\_dict(ckpt['optimizer'])}", color=C_TEAL, font_size=19).move_to([3.15, 0.65, 0.0])
                r_ret = _code_box(r"\texttt{return (step, val\_loss, config)}", color=C_GREEN, font_size=19).move_to([0.0, -0.45, 0.0])

                al1 = Arrow(load_box.get_bottom() + LEFT * 1.4, r_mod.get_top(), buff=0.08, color=C_BLUE, stroke_width=2.0)
                al2 = Arrow(load_box.get_bottom() + RIGHT * 1.4, r_opt.get_top(), buff=0.08, color=C_TEAL, stroke_width=2.0)
                al3 = Arrow(load_box.get_bottom(), r_ret.get_top(), buff=0.08, color=C_GREEN, stroke_width=2.0)

                self.play(
                    GrowArrow(al1),
                    GrowArrow(al2),
                    GrowArrow(al3),
                    FadeIn(r_mod, r_opt, r_ret),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("i1_3c_bitexact"):
                # Bit-exact verification strip across step 3 and step 4
                row_ref = _code_box(r"\text{Continuous run: } L_3 = 4.125000 \;\rightarrow\; L_4 = 3.981422", color=C_BLUE, font_size=19).move_to([-3.05, -1.75, 0.0])
                row_res = _code_box(r"\text{Full resume: } L_3 = 4.125000 \;\rightarrow\; L_4 = 3.981422 \;\checkmark", color=C_GREEN, font_size=19).move_to([3.15, -1.75, 0.0])
                row_bad = _code_box(r"\text{Weights only (fresh AdamW): } L_4 = 4.093118 \neq L_4^{\text{ref}} \;\times", color=C_RED, font_size=19).move_to([0.0, -2.65, 0.0])

                self.play(
                    FadeIn(row_ref, row_res, shift=UP * 0.10),
                    FadeIn(row_bad, shift=UP * 0.10),
                    run_time=self.cue_time(0.75, lo=0.50, hi=1.80),
                    rate_func=smooth,
                )

            ch3_group = VGroup(load_box, r_mod, r_opt, r_ret, al1, al2, al3, row_ref, row_res, row_bad)

        # -------------------------------------------------------------------
        # CHAPTER 4: Launching Stage 2 GPT-2 124M on Cloud GPU
        # -------------------------------------------------------------------
        with self.chapter(
            "Launching Stage 2 GPT-2 124M on Cloud GPU",
            "Connect shards, DDP, evals, and checkpoints to launch 124M GPT-2 on a Colab L4 or A100.",
            slug="ch4_stage2",
        ):
            with self.microbeat("i1_4a_pipeline"):
                hdr4 = MathTex(r"\text{Stage 2 Capstone: Full GPT-2 (124M) Pretraining Engine}", font_size=30, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.24, lo=0.20, hi=0.45))
                self.set_shape_badge(r"124\text{M params} \cdot \text{FineWeb-Edu}", color=C_GREEN, run_time=0.22)

                p1 = make_gate_box(r"\text{FineWeb}", r"\texttt{uint16} \text{ shards}", color=C_BLUE, width=2.15, height=0.95)
                p2 = make_gate_box(r"\text{DDP}", r"\texttt{torchrun}", color=C_TEAL, width=2.00, height=0.95)
                p3 = make_gate_box(r"\text{GPT-2}", r"124\text{M + AdamW}", color=C_GOLD, width=2.25, height=0.95)
                p4 = make_gate_box(r"\text{Eval}", r"\text{Val + HellaSwag}", color=C_PURPLE, width=2.25, height=0.95)
                p5 = make_gate_box(r"\text{Save}", r"\texttt{.pt} \text{ resume}", color=C_GREEN, width=2.05, height=0.95)
                chain = VGroup(p1, p2, p3, p4, p5).arrange(RIGHT, buff=0.42).move_to([0.0, 1.15, 0.0])
                c_arrows = VGroup(*[
                    Arrow(chain[i].get_right(), chain[i + 1].get_left(), buff=0.06, color=C_SILVER, stroke_width=2.0, max_tip_length_to_length_ratio=0.18)
                    for i in range(4)
                ])

                self.play(
                    FadeOut(ch3_group),
                    LaggedStart(*[FadeIn(p, shift=UP * 0.14) for p in chain], lag_ratio=0.10),
                    LaggedStart(*[GrowArrow(a) for a in c_arrows], lag_ratio=0.10),
                    run_time=self.cue_time(0.75, lo=0.50, hi=1.85),
                    rate_func=smooth,
                )

            with self.microbeat("i1_4b_colab"):
                launch_box = _code_box(
                    r"\texttt{scripts/verify\_stage2\_gpt2\_colab.py} \quad (\text{Colab L4 / A100 GPU})",
                    color=C_TEAL,
                    font_size=22,
                    pad_x=0.38,
                    pad_y=0.22,
                ).move_to([0.0, -0.65, 0.0])
                self.play(
                    FadeIn(launch_box, shift=UP * 0.12),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

            with self.microbeat("i1_4c_finale"):
                finale = _yellow_pill(
                    r"\text{Complete, Resumable, Multi-GPU GPT-2 (124M) From Scratch}",
                    font_size=22,
                    pad_x=0.38,
                    pad_y=0.16,
                ).move_to([0.0, -2.05, 0.0])
                self.play(
                    FadeIn(finale, shift=UP * 0.14),
                    run_time=self.cue_time(0.74, lo=0.45, hi=1.75),
                    rate_func=smooth,
                )

        self.finish(0.45)
