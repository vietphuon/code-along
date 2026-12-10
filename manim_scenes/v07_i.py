"""Video 7 Part I (Full GPT, Generation & Dropout) 3b1b Manim CE 0.22.1 scenes.

Four 3Blue1Brown-style explainer scenes with 4 player chapters and 1-sentence
TTS-synced microbeats each:
  - Step7I1 (7:i1): BeatMovingCameraScene — n_layer Blocks and a final LayerNorm
  - Step7I2 (7:i2): BeatMovingCameraScene — The full model's forward pass
  - Step7I3 (7:i3): BeatMovingCameraScene — generate: crop context to block_size
  - Step7I4 (7:i4): BeatMovingCameraScene — Dropout in Head, MultiHeadAttention, and FeedFoward
"""
from __future__ import annotations

import math
import numpy as np
from manim import (
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UL,
    UP,
    UR,
    Arrow,
    Axes,
    Circle,
    Create,
    CurvedArrow,
    DashedLine,
    DashedVMobject,
    Dot,
    FadeIn,
    FadeOut,
    GrowArrow,
    GrowFromEdge,
    Indicate,
    LaggedStart,
    Line,
    MathTex,
    Polygon,
    Rectangle,
    Restore,
    ShowPassingFlash,
    SurroundingRectangle,
    Text,
    TransformFromCopy,
    VGroup,
    VMobject,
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
    FONT_MONO,
    FONT_SANS,
    heatmap_color,
    largest_remainder_round,
    lerp_hex,
    make_brackets,
    make_embedding_table,
    make_gate_box,
    make_numeric_vector,
    make_token_chip,
    make_vector_column,
    make_vocab_spectrum,
)


def _make_plus_node(color: str = C_GOLD, radius: float = 0.20) -> VGroup:
    circ = Circle(
        radius=radius,
        fill_color=lerp_hex("#000000", color, 0.16),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.8,
    )
    plus = MathTex("+", font_size=24, color=color).move_to(circ.get_center())
    g = VGroup(circ, plus)
    g.circ = circ
    return g


def _make_mini_block(idx: int, color: str = C_BLUE, width: float = 1.65, height: float = 1.95) -> VGroup:
    """Sharp-corner Pre-Norm Transformer Block schematic with visible residual bypass."""
    outer = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, 0.08),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    title = MathTex(rf"\text{{Block}}_{idx}", font_size=21, color=color)
    title.next_to(outer, UP, buff=0.10)

    # Residual highway along top inside the block
    y_rail = outer.get_top()[1] - 0.30
    x_l = outer.get_left()[0] + 0.08
    x_r = outer.get_right()[0] - 0.08
    rail = Line([x_l, y_rail, 0], [x_r, y_rail, 0], color=C_GOLD, stroke_width=2.2)

    # Sub-layer 1: LN1 + MHA
    ln1 = Rectangle(
        width=0.52,
        height=0.34,
        fill_color=lerp_hex("#000000", C_TEAL, 0.18),
        fill_opacity=1.0,
        stroke_color=C_TEAL,
        stroke_width=1.2,
    )
    ln1_t = MathTex(r"\text{LN}_1", font_size=15, color=C_TEAL).move_to(ln1)
    mha = Rectangle(
        width=0.72,
        height=0.34,
        fill_color=lerp_hex("#000000", C_BLUE, 0.18),
        fill_opacity=1.0,
        stroke_color=C_BLUE,
        stroke_width=1.2,
    )
    mha_t = MathTex(r"\text{MHA}", font_size=15, color=C_BLUE).move_to(mha)
    row1 = VGroup(VGroup(ln1, ln1_t), VGroup(mha, mha_t)).arrange(RIGHT, buff=0.10)
    row1.move_to([outer.get_center()[0], outer.get_center()[1] + 0.08, 0])

    # Sub-layer 2: LN2 + FFN
    ln2 = Rectangle(
        width=0.52,
        height=0.34,
        fill_color=lerp_hex("#000000", C_TEAL, 0.18),
        fill_opacity=1.0,
        stroke_color=C_TEAL,
        stroke_width=1.2,
    )
    ln2_t = MathTex(r"\text{LN}_2", font_size=15, color=C_TEAL).move_to(ln2)
    ffn = Rectangle(
        width=0.72,
        height=0.34,
        fill_color=lerp_hex("#000000", C_PURPLE, 0.18),
        fill_opacity=1.0,
        stroke_color=C_PURPLE,
        stroke_width=1.2,
    )
    ffn_t = MathTex(r"\text{FFN}", font_size=15, color=C_PURPLE).move_to(ffn)
    row2 = VGroup(VGroup(ln2, ln2_t), VGroup(ffn, ffn_t)).arrange(RIGHT, buff=0.10)
    row2.move_to([outer.get_center()[0], outer.get_center()[1] - 0.50, 0])

    # Small plus marks on the residual rail
    p1 = Dot([row1.get_right()[0] - 0.04, y_rail, 0], radius=0.06, color=C_GOLD)
    p2 = Dot([row2.get_right()[0] - 0.04, y_rail, 0], radius=0.06, color=C_GOLD)

    g = VGroup(outer, title, rail, row1, row2, p1, p2)
    g.outer = outer
    g.title = title
    g.rail = rail
    g.ln_boxes = VGroup(row1[0], row2[0])
    g.sub_boxes = VGroup(row1[1], row2[1])
    return g


# ===========================================================================
# 7:i1 — n_layer Blocks and a final LayerNorm
# ===========================================================================
class Step7I1(BeatMovingCameraScene):
    step_id = "7:i1"
    step_title = "n_layer Blocks and a final LayerNorm"

    NARRATION = [
        # Chapter 1: Stacking Blocks
        {
            "id": "b1a_one_block",
            "narration": "One Transformer block lets tokens communicate and think once, but rich language needs deeper layers of reasoning.",
            "pause": 0.25,
        },
        {
            "id": "b1b_sequential",
            "narration": "So we unpack a list of n layer blocks into an nn Sequential pipeline.",
            "pause": 0.25,
        },
        {
            "id": "b1c_same_shape",
            "narration": "Because every block preserves the exact shape B by T by C, stacking them deeper plugs together seamlessly.",
            "pause": 0.35,
        },
        # Chapter 2: Residual Drift
        {
            "id": "b2a_prenorm_inside",
            "narration": "Remember that each block uses Pre-Norm, which normalizes the side branches rather than the main residual highway.",
            "pause": 0.25,
        },
        {
            "id": "b2b_deltas_add",
            "narration": "Every block adds two unnormalized updates straight onto that shared residual stream.",
            "pause": 0.25,
        },
        {
            "id": "b2c_amplitude_grows",
            "narration": "As depth increases, the raw numbers in the residual stream drift wider and louder.",
            "pause": 0.25,
        },
        {
            "id": "b2d_variance_plot",
            "narration": "By the top of the tower, activations can be several times larger than when they first entered.",
            "pause": 0.35,
        },
        # Chapter 3: Final LayerNorm
        {
            "id": "b3a_before_head",
            "narration": "If we handed that unnormalized stream straight to the language model head, the output logits could become unstable.",
            "pause": 0.25,
        },
        {
            "id": "b3b_insert_lnf",
            "narration": "So right after the last block, we add one final LayerNorm called l n underscore f.",
            "pause": 0.25,
        },
        {
            "id": "b3c_recenter",
            "narration": "It recenters every token vector back to mean zero and standard deviation one.",
            "pause": 0.35,
        },
        # Chapter 4: Ready for Logits
        {
            "id": "b4a_clean_input",
            "narration": "Now the language model head always receives well-behaved features regardless of how deep we go.",
            "pause": 0.25,
        },
        {
            "id": "b4b_scale_depth",
            "narration": "Whether we stack two blocks on a laptop or six blocks on a GPU, the output scale stays pinned.",
            "pause": 0.25,
        },
        {
            "id": "b4c_summary",
            "narration": "With n layer blocks and one final LayerNorm, the core Transformer trunk is complete.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        self.camera.frame.save_state()

        # -------------------------------------------------------------------
        # CHAPTER 1: Stacking Blocks
        # -------------------------------------------------------------------
        with self.chapter(
            "Stacking Blocks",
            "Unpack n_layer Pre-Norm Blocks into nn.Sequential while keeping shape (B, T, C) invariant.",
            slug="ch1_stack",
        ):
            with self.microbeat("b1a_one_block"):
                hdr1 = MathTex(
                    r"\text{self.blocks}",
                    r"=",
                    r"\text{nn.Sequential}(*[\text{Block}(C, n_{\text{head}})\text{ for }\_\text{ in range}(n_{\text{layer}})])",
                    font_size=26,
                )
                hdr1[0].set_color(C_BLUE)
                hdr1[1].set_color(C_GREY)
                hdr1[2].set_color(C_WHITE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.24, lo=0.32, hi=0.55))
                self.set_shape_badge(
                    r"(B, T, C) \to (B, T, C)",
                    color=C_GOLD,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.40),
                )

                b0 = _make_mini_block(0, color=C_BLUE, width=2.20, height=2.25)
                b0.move_to([0.0, 0.25, 0.0])

                in_arrow0 = Arrow([-3.1, 0.25, 0], [b0.outer.get_left()[0] - 0.08, 0.25, 0], color=C_GOLD, buff=0.05, stroke_width=2.6)
                out_arrow0 = Arrow([b0.outer.get_right()[0] + 0.08, 0.25, 0], [3.1, 0.25, 0], color=C_GOLD, buff=0.05, stroke_width=2.6)
                in_lbl0 = MathTex(r"x\;(B, T, C)", font_size=24, color=C_GOLD).next_to(in_arrow0, LEFT, buff=0.14)
                out_lbl0 = MathTex(r"x'\;(B, T, C)", font_size=24, color=C_GOLD).next_to(out_arrow0, RIGHT, buff=0.14)

                self.play(
                    FadeIn(b0, scale=0.92),
                    GrowArrow(in_arrow0),
                    GrowArrow(out_arrow0),
                    FadeIn(in_lbl0, shift=RIGHT * 0.10),
                    FadeIn(out_lbl0, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.92, lo=1.40, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_sequential"):
                # Expand into 4-block horizontal tower
                blocks = VGroup(*[_make_mini_block(i, color=C_BLUE, width=1.65, height=1.95) for i in range(4)])
                blocks.arrange(RIGHT, buff=0.58)
                blocks.move_to([0.0, 0.45, 0.0])

                links = VGroup()
                for i in range(3):
                    a = Arrow(
                        blocks[i].outer.get_right() + RIGHT * 0.04,
                        blocks[i + 1].outer.get_left() + LEFT * 0.04,
                        color=C_GOLD,
                        buff=0.02,
                        stroke_width=2.4,
                        max_tip_length_to_length_ratio=0.28,
                    )
                    links.add(a)

                in_arr = Arrow(
                    blocks[0].outer.get_left() + LEFT * 1.15,
                    blocks[0].outer.get_left() + LEFT * 0.06,
                    color=C_GOLD,
                    buff=0.02,
                    stroke_width=2.4,
                )
                in_x = MathTex(r"x_0", font_size=25, color=C_GOLD).next_to(in_arr, LEFT, buff=0.12)
                out_arr = Arrow(
                    blocks[3].outer.get_right() + RIGHT * 0.06,
                    blocks[3].outer.get_right() + RIGHT * 1.15,
                    color=C_GOLD,
                    buff=0.02,
                    stroke_width=2.4,
                )
                out_x = MathTex(r"x_4", font_size=25, color=C_GOLD).next_to(out_arr, RIGHT, buff=0.12)

                seq_bracket = Rectangle(
                    width=blocks.width + 0.42,
                    height=blocks.height + 0.48,
                    fill_opacity=0.0,
                    stroke_color=C_DIM,
                    stroke_width=1.4,
                ).move_to(blocks.get_center() + UP * 0.04)
                seq_tag = MathTex(r"\text{nn.Sequential}\;(n_{\text{layer}} = 4)", font_size=22, color=C_SILVER)
                seq_tag.next_to(seq_bracket, DOWN, buff=0.14)

                self.play(
                    FadeOut(VGroup(b0, in_arrow0, out_arrow0, in_lbl0, out_lbl0)),
                    run_time=self.cue_time(0.24, lo=0.28, hi=0.45),
                )
                self.play(
                    LaggedStart(*[FadeIn(b, shift=RIGHT * 0.18) for b in blocks], lag_ratio=0.14),
                    LaggedStart(*[GrowArrow(a) for a in links], lag_ratio=0.14),
                    GrowArrow(in_arr),
                    FadeIn(in_x),
                    GrowArrow(out_arr),
                    FadeIn(out_x),
                    Create(seq_bracket),
                    FadeIn(seq_tag),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_same_shape"):
                # Pulse a (B, T, C) shape packet across every junction
                shape_tags = VGroup()
                junction_xs = [
                    in_arr.get_center()[0],
                    links[0].get_center()[0],
                    links[1].get_center()[0],
                    links[2].get_center()[0],
                    out_arr.get_center()[0],
                ]
                for xj in junction_xs:
                    st = MathTex(r"(B,T,C)", font_size=17, color=C_YELLOW)
                    st.move_to([xj, blocks[0].outer.get_bottom()[1] - 0.25, 0])
                    shape_tags.add(st)

                pulse = Dot(in_arr.get_start(), radius=0.10, color=C_YELLOW)
                self.play(FadeIn(pulse, scale=1.3), FadeIn(shape_tags[0]), run_time=self.cue_time(0.16, lo=0.22, hi=0.35))
                for i in range(4):
                    dest = links[i].get_center() if i < 3 else out_arr.get_end()
                    self.play(
                        pulse.animate.move_to(dest),
                        Indicate(blocks[i].outer, color=C_YELLOW, scale_factor=1.03),
                        FadeIn(shape_tags[i + 1], shift=UP * 0.06),
                        run_time=self.cue_time(0.22, lo=0.32, hi=0.65, leave=0.20),
                    )
                self.play(FadeOut(pulse), run_time=self.cue_time(0.15, lo=0.18, hi=0.30))

        # -------------------------------------------------------------------
        # CHAPTER 2: Residual Drift
        # -------------------------------------------------------------------
        with self.chapter(
            "Residual Drift",
            "Pre-Norm normalizes side branches, so adding unnormalized deltas causes residual amplitude to grow with depth.",
            slug="ch2_drift",
        ):
            with self.microbeat("b2a_prenorm_inside"):
                hdr2 = MathTex(
                    r"x_{\ell+1}",
                    r"=",
                    r"x_{\ell}",
                    r"+",
                    r"\text{MHA}(\text{LN}_1(x_{\ell}))",
                    r"+",
                    r"\text{FFN}(\text{LN}_2(\cdot))",
                    font_size=28,
                )
                hdr2[0].set_color(C_GOLD)
                hdr2[2].set_color(C_GOLD)
                hdr2[4].set_color(C_BLUE)
                hdr2[6].set_color(C_PURPLE)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.50))

                # Zoom into Block 1 to show LN on side branch and clean residual rail on top
                self.play(
                    self.camera.frame.animate.set(width=6.4).move_to(blocks[1].get_center() + UP * 0.05),
                    run_time=self.cue_time(0.45, lo=0.70, hi=1.30),
                    rate_func=smooth,
                )
                self.play(
                    Indicate(blocks[1].ln_boxes, color=C_TEAL, scale_factor=1.10),
                    ShowPassingFlash(
                        blocks[1].rail.copy().set_color(C_YELLOW).set_stroke(width=5.0),
                        time_width=0.6,
                    ),
                    run_time=self.cue_time(0.85, lo=0.90, hi=2.00, leave=0.25),
                )

            with self.microbeat("b2b_deltas_add"):
                # Restore camera and shift tower up to open bottom stage for amplitude meter
                tower_grp = VGroup(blocks, links, in_arr, in_x, out_arr, out_x, seq_bracket, seq_tag, shape_tags)
                self.play(
                    Restore(self.camera.frame),
                    run_time=self.cue_time(0.42, lo=0.65, hi=1.10),
                    rate_func=smooth,
                )
                self.play(
                    FadeOut(VGroup(seq_bracket, seq_tag, shape_tags)),
                    VGroup(blocks, links, in_arr, in_x, out_arr, out_x).animate.scale(0.82).move_to([0.0, 1.55, 0.0]),
                    run_time=self.cue_time(0.85, lo=0.75, hi=1.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_amplitude_grows"):
                self.set_shape_badge(
                    r"\text{Var}(x_L) \approx 1 + 2L",
                    color=C_RED,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )
                # Show 5 numeric vectors below the tower showing amplitude growing across layers 0..4
                layer_vecs_data = [
                    [0.85, -1.04, 0.42, -0.68],
                    [1.24, -1.52, 0.88, -1.12],
                    [1.68, -2.05, 1.35, -1.48],
                    [2.15, -2.58, 1.82, -1.96],
                    [2.64, -3.12, 2.28, -2.41],
                ]
                stds = ["1.00", "1.42", "1.81", "2.24", "2.68"]
                vec_colors = [C_BLUE, C_BLUE, C_GOLD, C_GOLD, C_RED]
                xs_vec = [-4.60, -2.30, 0.0, 2.30, 4.60]

                vec_mobs = VGroup()
                std_mobs = VGroup()
                for idx_l in range(5):
                    vm = make_numeric_vector(
                        layer_vecs_data[idx_l],
                        color=vec_colors[idx_l],
                        cell_w=0.92,
                        cell_h=0.34,
                        gap=0.05,
                        font_size=20,
                        label_tex=rf"x_{idx_l}",
                        label_dir=UP,
                        label_color=vec_colors[idx_l],
                    )
                    vm.move_to([xs_vec[idx_l], -0.92, 0.0])
                    vec_mobs.add(vm)

                    sm = MathTex(rf"\sigma = {stds[idx_l]}", font_size=21, color=vec_colors[idx_l])
                    sm.next_to(vm, DOWN, buff=0.14)
                    std_mobs.add(sm)

                self.play(
                    LaggedStart(
                        *[FadeIn(VGroup(vec_mobs[i], std_mobs[i]), shift=UP * 0.12) for i in range(5)],
                        lag_ratio=0.18,
                    ),
                    run_time=self.cue_time(0.92, lo=1.30, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2d_variance_plot"):
                # Highlight the growing spread visually with an escalating bracket / warning box on x_4
                warn_box = SurroundingRectangle(VGroup(vec_mobs[4], std_mobs[4]), color=C_RED, buff=0.10, stroke_width=2.2)
                growth_arr = CurvedArrow(
                    std_mobs[0].get_bottom() + DOWN * 0.08,
                    std_mobs[4].get_bottom() + DOWN * 0.08,
                    angle=0.16,
                    color=C_RED,
                    stroke_width=2.4,
                    tip_length=0.16,
                )
                growth_lbl = Text("unnormalized residual drift", font=FONT_SANS, font_size=17, color=C_RED)
                growth_lbl.next_to(growth_arr, DOWN, buff=0.08)

                self.play(
                    Create(warn_box),
                    Create(growth_arr),
                    FadeIn(growth_lbl, shift=UP * 0.06),
                    Indicate(std_mobs[4], color=C_RED, scale_factor=1.14),
                    run_time=self.cue_time(0.90, lo=1.20, hi=2.80, leave=0.25),
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Final LayerNorm
        # -------------------------------------------------------------------
        with self.chapter(
            "Final LayerNorm",
            "Insert self.ln_f = nn.LayerNorm(n_embd) right before lm_head to recenter every token vector.",
            slug="ch3_ln_f",
        ):
            with self.microbeat("b3a_before_head"):
                hdr3 = MathTex(
                    r"\text{self.ln\_f}",
                    r"=",
                    r"\text{nn.LayerNorm}(n_{\text{embd}})",
                    font_size=33,
                )
                hdr3[0].set_color(C_TEAL)
                hdr3[1].set_color(C_GREY)
                hdr3[2].set_color(C_WHITE)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.50))

                # Clear lower drift vectors and move to clean right-side pipeline: [Blocks] -> [ ? ] -> [lm_head]
                self.play(
                    FadeOut(VGroup(vec_mobs[:4], std_mobs[:4], growth_arr, growth_lbl)),
                    FadeOut(VGroup(blocks, links, in_arr, in_x, out_arr, out_x)),
                    FadeOut(warn_box),
                    VGroup(vec_mobs[4], std_mobs[4]).animate.move_to([-4.20, 0.15, 0.0]),
                    run_time=self.cue_time(0.45, lo=0.65, hi=1.20),
                    rate_func=smooth,
                )

                lm_head_box = make_gate_box(r"\text{lm\_head}", r"C \to V", color=C_GOLD, width=2.05, height=1.15)
                lm_head_box.move_to([3.55, 0.15, 0.0])
                raw_pipe = Arrow([-3.10, 0.15, 0.0], [lm_head_box.box.get_left()[0] - 0.10, 0.15, 0.0], color=C_RED, stroke_width=2.6)
                unstable_lbl = Text("large variance -> unstable logits", font=FONT_SANS, font_size=17, color=C_RED)
                unstable_lbl.next_to(raw_pipe, UP, buff=0.18)

                self.play(
                    FadeIn(lm_head_box, shift=LEFT * 0.14),
                    GrowArrow(raw_pipe),
                    FadeIn(unstable_lbl, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.85, lo=0.90, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_insert_lnf"):
                ln_f_box = make_gate_box(r"\text{ln\_f}", r"\text{LayerNorm}(C)", color=C_TEAL, width=2.25, height=1.20)
                ln_f_box.move_to([-0.80, 0.15, 0.0])

                arr_in_ln = Arrow([-3.15, 0.15, 0.0], [ln_f_box.box.get_left()[0] - 0.08, 0.15, 0.0], color=C_RED, stroke_width=2.4)
                arr_out_ln = Arrow([ln_f_box.box.get_right()[0] + 0.08, 0.15, 0.0], [2.42, 0.15, 0.0], color=C_TEAL, stroke_width=2.6)

                self.play(
                    FadeOut(VGroup(raw_pipe, unstable_lbl)),
                    FadeIn(ln_f_box, shift=DOWN * 0.25),
                    GrowArrow(arr_in_ln),
                    GrowArrow(arr_out_ln),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3c_recenter"):
                self.set_shape_badge(
                    r"\mu = 0.00,\;\sigma = 1.00",
                    color=C_TEAL,
                    run_time=self.cue_time(0.18, lo=0.22, hi=0.35),
                )
                # Normalized output vector emerging cleanly between ln_f and lm_head
                # Exact LayerNorm of [2.64, -3.12, 2.28, -2.41]: mean=-0.1525, std=2.6056 -> [+1.07, -1.14, +0.93, -0.87]
                norm_vec = make_numeric_vector(
                    [1.07, -1.14, 0.93, -0.87],
                    color=C_TEAL,
                    cell_w=0.92,
                    cell_h=0.34,
                    gap=0.05,
                    font_size=20,
                    label_tex=r"\hat{x}",
                    label_dir=UP,
                    label_color=C_TEAL,
                )
                norm_vec.move_to([1.35, 0.15, 0.0])
                norm_std = MathTex(r"\mu=0,\;\sigma=1", font_size=21, color=C_TEAL)
                norm_std.next_to(norm_vec, DOWN, buff=0.14)

                arr_ln_to_vec = Arrow([ln_f_box.box.get_right()[0] + 0.06, 0.15, 0], [norm_vec.get_left()[0] - 0.08, 0.15, 0], color=C_TEAL, stroke_width=2.4)
                arr_vec_to_lm = Arrow([norm_vec.get_right()[0] + 0.08, 0.15, 0], [lm_head_box.box.get_left()[0] - 0.08, 0.15, 0], color=C_TEAL, stroke_width=2.4)

                self.play(
                    FadeOut(arr_out_ln),
                    lm_head_box.animate.move_to([4.20, 0.15, 0.0]),
                    run_time=self.cue_time(0.28, lo=0.35, hi=0.60),
                    rate_func=smooth,
                )
                arr_vec_to_lm = Arrow([norm_vec.get_right()[0] + 0.08, 0.15, 0], [lm_head_box.box.get_left()[0] - 0.08, 0.15, 0], color=C_TEAL, stroke_width=2.4)
                self.play(
                    Indicate(ln_f_box.box, color=C_TEAL, scale_factor=1.06),
                    GrowArrow(arr_ln_to_vec),
                    TransformFromCopy(vec_mobs[4], norm_vec),
                    FadeIn(norm_std, shift=UP * 0.08),
                    GrowArrow(arr_vec_to_lm),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.25),
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Ready for Logits
        # -------------------------------------------------------------------
        with self.chapter(
            "Ready for Logits",
            "Normalized features feed lm_head cleanly at any depth, completing the Transformer trunk.",
            slug="ch4_ready",
        ):
            with self.microbeat("b4a_clean_input"):
                hdr4 = MathTex(
                    r"\text{logits}",
                    r"=",
                    r"\text{lm\_head}\big(",
                    r"\text{ln\_f}(",
                    r"\text{blocks}(x)",
                    r")\big)",
                    font_size=33,
                )
                hdr4[0].set_color(C_YELLOW)
                hdr4[2].set_color(C_GOLD)
                hdr4[3].set_color(C_TEAL)
                hdr4[4].set_color(C_BLUE)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.50))

                # Show clean logit bars emerging on the far right
                mini_bars = make_vocab_spectrum(
                    [0.35, 0.22, 0.88, 0.45, 0.62, 0.18, 0.96, 0.40, 0.28, 0.54, 0.30, 0.72],
                    highlight_idx=6,
                    bar_w=0.11,
                    gap=0.04,
                    max_h=0.98,
                    base_color=C_BLUE_D,
                    hi_color=C_YELLOW,
                )
                mini_bars.move_to([4.20, -1.92, 0.0])
                bars_lbl = MathTex(r"\text{logits}\;(B, T, V)", font_size=21, color=C_YELLOW)
                bars_lbl.next_to(mini_bars, DOWN, buff=0.12)

                pulse_clean = Dot(norm_vec.get_right(), radius=0.09, color=C_TEAL)
                self.play(
                    FadeIn(pulse_clean),
                    pulse_clean.animate.move_to(lm_head_box.get_center()),
                    Indicate(lm_head_box.box, color=C_GOLD, scale_factor=1.06),
                    run_time=self.cue_time(0.42, lo=0.55, hi=1.10),
                )
                self.play(
                    FadeOut(pulse_clean),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in mini_bars.bars], lag_ratio=0.05),
                    Create(mini_bars.baseline),
                    FadeIn(bars_lbl),
                    run_time=self.cue_time(0.88, lo=0.90, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_scale_depth"):
                # Show depth chips (n_layer = 2, 4, 6) staying pinned to mu=0, sigma=1
                depth_note = VGroup(
                    MathTex(r"n_{\text{layer}} = 2 \text{ (laptop)}", font_size=21, color=C_BLUE),
                    MathTex(r"n_{\text{layer}} = 6 \text{ (GPU)}", font_size=21, color=C_PURPLE),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
                depth_note.move_to([-3.60, -1.70, 0.0])
                pinned_arr = Arrow(
                    depth_note.get_right() + RIGHT * 0.14,
                    norm_std.get_bottom() + DOWN * 0.26 + LEFT * 0.10,
                    color=C_TEAL,
                    stroke_width=2.0,
                    tip_length=0.18,
                    buff=0.06,
                )
                self.play(
                    LaggedStart(*[FadeIn(d, shift=RIGHT * 0.14) for d in depth_note], lag_ratio=0.25),
                    GrowArrow(pinned_arr),
                    Indicate(norm_std, color=C_TEAL, scale_factor=1.12),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.50, leave=0.25),
                )

            with self.microbeat("b4c_summary"):
                # Clean summary highlight around the complete ln_f + lm_head stage
                done_frame = SurroundingRectangle(
                    VGroup(ln_f_box, norm_vec, norm_std, lm_head_box),
                    color=C_TEAL,
                    buff=0.16,
                    stroke_width=1.8,
                )
                self.play(
                    Create(done_frame),
                    Indicate(hdr4, color=C_YELLOW, scale_factor=1.03),
                    run_time=self.cue_time(0.88, lo=1.00, hi=2.20, leave=0.25),
                )

        self.finish(tail=0.5)


# ===========================================================================
# 7:i2 — The full model's forward pass
# ===========================================================================
class Step7I2(BeatMovingCameraScene):
    step_id = "7:i2"
    step_title = "The full model's forward pass"

    NARRATION = [
        # Chapter 1: Inputs & Embeddings
        {
            "id": "b1a_start_idx",
            "narration": "Now let us trace a single forward pass through the entire GPT model from start to finish.",
            "pause": 0.25,
        },
        {
            "id": "b1b_tok_pos",
            "narration": "First, we look up each token embedding and add the position embedding for slots zero through T minus one.",
            "pause": 0.25,
        },
        {
            "id": "b1c_stream_x",
            "narration": "Their sum creates the initial residual stream x, with shape B by T by C.",
            "pause": 0.35,
        },
        # Chapter 2: Through the Trunk
        {
            "id": "b2a_blocks_pass",
            "narration": "Next, x flows through all n layer Transformer blocks in sequence.",
            "pause": 0.25,
        },
        {
            "id": "b2b_lnf_pass",
            "narration": "The final LayerNorm stabilizes every token vector at the top of the stack.",
            "pause": 0.25,
        },
        {
            "id": "b2c_lm_head",
            "narration": "Then the linear language model head projects from C channels up to the full vocabulary size.",
            "pause": 0.35,
        },
        # Chapter 3: Vocabulary Logits
        {
            "id": "b3a_logit_shape",
            "narration": "Out comes the logits tensor of shape B by T by vocab size.",
            "pause": 0.25,
        },
        {
            "id": "b3b_every_slot",
            "narration": "Every single batch item and every time position now holds a full spectrum of raw next-token scores.",
            "pause": 0.35,
        },
        # Chapter 4: Train vs Inference
        {
            "id": "b4a_two_paths",
            "narration": "From here, forward takes one of two paths depending on whether targets were provided.",
            "pause": 0.25,
        },
        {
            "id": "b4b_flatten",
            "narration": "During training, PyTorch cross entropy expects two dimensions, so we flatten B and T into B times T rows.",
            "pause": 0.25,
        },
        {
            "id": "b4c_cross_entropy",
            "narration": "Cross entropy compares each predicted spectrum against the true next character to return a single scalar loss.",
            "pause": 0.25,
        },
        {
            "id": "b4d_inference",
            "narration": "During generation, targets is None, so we skip the loss and return logits alongside None.",
            "pause": 0.25,
        },
        {
            "id": "b4e_complete",
            "narration": "Six clean lines of code connect raw integer tokens all the way to next-character predictions.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        self.camera.frame.save_state()

        # -------------------------------------------------------------------
        # CHAPTER 1: Inputs & Embeddings
        # -------------------------------------------------------------------
        with self.chapter(
            "Inputs & Embeddings",
            "Convert integer tokens idx (B, T) into the initial (B, T, C) stream via tok_emb + pos_emb.",
            slug="ch1_embed",
        ):
            with self.microbeat("b1a_start_idx"):
                hdr1 = MathTex(
                    r"\text{forward}(\text{idx},\;\text{targets})",
                    r":\quad",
                    r"(B, T) \to (B, T, V)",
                    font_size=32,
                )
                hdr1[0].set_color(C_WHITE)
                hdr1[1].set_color(C_GREY)
                hdr1[2].set_color(C_YELLOW)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.50))
                self.set_shape_badge(
                    r"\text{idx}: (B, T)",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.22, hi=0.38),
                )

                toks = ["'T'", "'h'", "'e'", "'n'"]
                ids = ["32", "46", "43", "52"]
                idx_chips = VGroup()
                for i in range(4):
                    ch = make_token_chip(toks[i], ids[i], color=C_BLUE, width=0.86, height=0.48)
                    idx_chips.add(ch)
                idx_chips.arrange(RIGHT, buff=0.16)
                idx_chips.move_to([-4.05, 0.85, 0.0])
                idx_lbl = MathTex(r"\text{idx}\;(B, T)", font_size=24, color=C_BLUE)
                idx_lbl.next_to(idx_chips, UP, buff=0.18)

                self.play(
                    FadeIn(idx_lbl, shift=DOWN * 0.08),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.14) for c in idx_chips], lag_ratio=0.12),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_tok_pos"):
                tok_box = make_gate_box(r"\text{tok\_emb}", r"(B, T, C)", color=C_BLUE, width=2.10, height=0.92)
                tok_box.move_to([0.30, 1.05, 0.0])

                pos_box = make_gate_box(r"\text{pos\_emb}", r"(T, C)", color=C_TEAL, width=2.10, height=0.92)
                pos_box.move_to([0.30, -0.65, 0.0])

                pos_idx = MathTex(r"\text{arange}(T) = [0, 1, 2, 3]", font_size=22, color=C_TEAL)
                pos_idx.move_to([-4.05, -0.65, 0.0])

                a_tok = Arrow(idx_chips.get_right() + RIGHT * 0.12, tok_box.box.get_left() + LEFT * 0.08, color=C_BLUE, stroke_width=2.3)
                a_pos = Arrow(pos_idx.get_right() + RIGHT * 0.12, pos_box.box.get_left() + LEFT * 0.08, color=C_TEAL, stroke_width=2.3)

                plus_node = _make_plus_node(C_GOLD, radius=0.24)
                plus_node.move_to([2.45, 0.20, 0.0])
                a_t_plus = Arrow(tok_box.box.get_right() + RIGHT * 0.06, plus_node.circ.get_top() + LEFT * 0.12, color=C_BLUE, stroke_width=2.2)
                a_p_plus = Arrow(pos_box.box.get_right() + RIGHT * 0.06, plus_node.circ.get_bottom() + LEFT * 0.12, color=C_TEAL, stroke_width=2.2)

                self.play(
                    FadeIn(pos_idx, shift=RIGHT * 0.12),
                    GrowArrow(a_tok),
                    GrowArrow(a_pos),
                    FadeIn(tok_box, shift=LEFT * 0.10),
                    FadeIn(pos_box, shift=LEFT * 0.10),
                    GrowArrow(a_t_plus),
                    GrowArrow(a_p_plus),
                    FadeIn(plus_node, scale=0.8),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_stream_x"):
                self.set_shape_badge(
                    r"x: (B, T, C)",
                    color=C_GOLD,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )
                x_vec = make_vector_column(
                    [0.65, -0.42, 0.88, -0.30, 0.54, -0.76],
                    color=C_GOLD,
                    cell_w=0.42,
                    cell_h=0.24,
                    gap=0.05,
                    label_tex=r"x\;(B,T,C)",
                    label_dir=DOWN,
                    label_color=C_GOLD,
                )
                x_vec.move_to([4.45, 0.20, 0.0])
                a_plus_x = Arrow(plus_node.circ.get_right() + RIGHT * 0.08, x_vec.get_left() + LEFT * 0.10, color=C_GOLD, stroke_width=2.5)

                self.play(
                    Indicate(plus_node, color=C_YELLOW, scale_factor=1.18),
                    GrowArrow(a_plus_x),
                    FadeIn(x_vec, shift=RIGHT * 0.16),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.40, leave=0.25),
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Through the Trunk
        # -------------------------------------------------------------------
        with self.chapter(
            "Through the Trunk",
            "Stream x passes through self.blocks, self.ln_f, and self.lm_head to produce vocabulary logits.",
            slug="ch2_trunk",
        ):
            with self.microbeat("b2a_blocks_pass"):
                hdr2 = MathTex(
                    r"x \xrightarrow{\text{blocks}} x \xrightarrow{\text{ln\_f}} x \xrightarrow{\text{lm\_head}} \text{logits}",
                    font_size=32,
                    color=C_WHITE,
                )
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.50))

                # Clear chapter 1 detail and build clean macro horizontal GPT pipeline
                ch1_all = VGroup(idx_lbl, idx_chips, pos_idx, tok_box, pos_box, a_tok, a_pos, plus_node, a_t_plus, a_p_plus, a_plus_x, x_vec)
                self.play(FadeOut(ch1_all), run_time=self.cue_time(0.24, lo=0.28, hi=0.45))

                stage_emb = make_gate_box(r"\text{Embed}", r"\text{tok}+\text{pos}", color=C_BLUE, width=1.95, height=1.25)
                stage_blk = make_gate_box(r"\text{blocks}", r"n_{\text{layer}} \times \text{Block}", color=C_PURPLE, width=2.25, height=1.25)
                stage_lnf = make_gate_box(r"\text{ln\_f}", r"\text{LayerNorm}", color=C_TEAL, width=1.95, height=1.25)
                stage_lmh = make_gate_box(r"\text{lm\_head}", r"C \to V", color=C_GOLD, width=2.05, height=1.25)

                stages = VGroup(stage_emb, stage_blk, stage_lnf, stage_lmh).arrange(RIGHT, buff=0.92)
                stages.move_to([0.0, 0.35, 0.0])

                pipe_arrows = VGroup()
                pipe_shapes = VGroup()
                shape_strs = [r"(B,T,C)", r"(B,T,C)", r"(B,T,C)"]
                for i in range(3):
                    pa = Arrow(
                        stages[i].box.get_right() + RIGHT * 0.05,
                        stages[i + 1].box.get_left() + LEFT * 0.05,
                        color=C_SILVER,
                        stroke_width=2.4,
                    )
                    pipe_arrows.add(pa)
                    ps = MathTex(shape_strs[i], font_size=18, color=C_SILVER).next_to(pa, UP, buff=0.12)
                    pipe_shapes.add(ps)

                self.play(
                    LaggedStart(*[FadeIn(s, shift=UP * 0.12) for s in stages], lag_ratio=0.12),
                    LaggedStart(*[GrowArrow(a) for a in pipe_arrows], lag_ratio=0.12),
                    LaggedStart(*[FadeIn(ps) for ps in pipe_shapes], lag_ratio=0.12),
                    run_time=self.cue_time(0.55, lo=0.75, hi=1.40),
                    rate_func=smooth,
                )

                # Pulse through self.blocks
                packet = Dot(stage_emb.box.get_right(), radius=0.11, color=C_YELLOW)
                self.play(
                    FadeIn(packet),
                    packet.animate.move_to(stage_blk.box.get_center()),
                    Indicate(stage_blk.box, color=C_PURPLE, scale_factor=1.08),
                    run_time=self.cue_time(0.88, lo=0.80, hi=1.80, leave=0.25),
                )

            with self.microbeat("b2b_lnf_pass"):
                self.play(
                    packet.animate.move_to(stage_lnf.box.get_center()),
                    Indicate(stage_lnf.box, color=C_TEAL, scale_factor=1.08),
                    pipe_arrows[1].animate.set_color(C_TEAL),
                    run_time=self.cue_time(0.90, lo=0.90, hi=2.10, leave=0.25),
                )

            with self.microbeat("b2c_lm_head"):
                out_arr = Arrow(
                    stage_lmh.box.get_right() + RIGHT * 0.06,
                    stage_lmh.box.get_right() + RIGHT * 1.10,
                    color=C_YELLOW,
                    stroke_width=2.6,
                )
                out_shape = MathTex(r"(B,T,V)", font_size=19, color=C_YELLOW).next_to(out_arr, UP, buff=0.12)

                self.play(
                    packet.animate.move_to(stage_lmh.box.get_center()),
                    Indicate(stage_lmh.box, color=C_GOLD, scale_factor=1.08),
                    pipe_arrows[2].animate.set_color(C_GOLD),
                    GrowArrow(out_arr),
                    FadeIn(out_shape),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.40, leave=0.25),
                )
                self.play(FadeOut(packet), run_time=self.cue_time(0.15, lo=0.18, hi=0.28))

        # -------------------------------------------------------------------
        # CHAPTER 3: Vocabulary Logits
        # -------------------------------------------------------------------
        with self.chapter(
            "Vocabulary Logits",
            "lm_head outputs a (B, T, 65) tensor holding a 65-token score spectrum at every position.",
            slug="ch3_logits",
        ):
            with self.microbeat("b3a_logit_shape"):
                hdr3 = MathTex(
                    r"\text{logits}",
                    r"=",
                    r"\text{self.lm\_head}(x)",
                    r"\in \mathbb{R}^{B \times T \times 65}",
                    font_size=32,
                )
                hdr3[0].set_color(C_YELLOW)
                hdr3[2].set_color(C_GOLD)
                hdr3[3].set_color(C_SILVER)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.50))
                self.set_shape_badge(
                    r"\text{logits}: (B, T, 65)",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )

                # Shift pipeline smoothly up to make room for the 65-token spectrum below
                macro_pipe = VGroup(stages, pipe_arrows, pipe_shapes, out_arr, out_shape)
                self.play(
                    macro_pipe.animate.scale(0.68).move_to([0.0, 2.02, 0.0]),
                    run_time=self.cue_time(0.35, lo=0.45, hi=0.85),
                    rate_func=smooth,
                )

                # Deterministic 65-char Tiny Shakespeare logit spectrum
                rng = np.random.default_rng(1337)
                raw_h = rng.uniform(0.18, 0.72, size=65)
                raw_h[43] = 1.00  # 'e' peak
                raw_h[1] = 0.84   # ' '
                raw_h[52] = 0.78  # 'n'
                spectrum = make_vocab_spectrum(
                    raw_h.tolist(),
                    highlight_idx=43,
                    bar_w=0.095,
                    gap=0.032,
                    max_h=2.05,
                    base_color=C_BLUE_D,
                    hi_color=C_YELLOW,
                )
                spectrum.move_to([0.0, -0.78, 0.0])
                spec_title = MathTex(r"\text{vocab\_size} = 65 \text{ character scores at } (b, t)", font_size=22, color=C_SILVER)
                spec_title.next_to(spectrum, DOWN, buff=0.18)

                self.play(
                    Create(spectrum.baseline),
                    LaggedStart(*[GrowFromEdge(bar, DOWN) for bar in spectrum.bars], lag_ratio=0.012),
                    FadeIn(spec_title, shift=UP * 0.08),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_every_slot"):
                # Highlight the top peak bar and show (b, t) selector stepping across slots
                peak_lbl = MathTex(r"\text{'e'}", font_size=24, color=C_YELLOW)
                peak_lbl.next_to(spectrum.bars[43], UP, buff=0.10)

                slot_tag_0 = MathTex(r"\text{slot }(b=0,\;t=2)", font_size=22, color=C_TEAL).move_to([-4.35, 0.55, 0.0])
                slot_tag_1 = MathTex(r"\text{slot }(b=0,\;t=3)", font_size=22, color=C_YELLOW).move_to([-4.35, 0.55, 0.0])

                self.play(
                    FadeIn(peak_lbl, shift=DOWN * 0.08),
                    FadeIn(slot_tag_0),
                    Indicate(spectrum.bars[43], color=C_YELLOW, scale_factor=1.12),
                    run_time=self.cue_time(0.45, lo=0.65, hi=1.30),
                )
                self.play(
                    FadeOut(slot_tag_0),
                    FadeIn(slot_tag_1),
                    Indicate(spectrum.bars[1], color=C_TEAL, scale_factor=1.12),
                    run_time=self.cue_time(0.85, lo=0.80, hi=1.80, leave=0.25),
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Train vs Inference
        # -------------------------------------------------------------------
        with self.chapter(
            "Train vs Inference",
            "Training flattens logits to (B*T, V) for F.cross_entropy; inference skips loss and returns None.",
            slug="ch4_branch",
        ):
            with self.microbeat("b4a_two_paths"):
                hdr4 = MathTex(
                    r"\text{if targets is None: } \text{loss}=\text{None} \qquad\text{else: } F.\text{cross\_entropy}",
                    font_size=27,
                    color=C_WHITE,
                )
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.50))

                self.play(
                    FadeOut(VGroup(macro_pipe, spectrum, spec_title, peak_lbl, slot_tag_1)),
                    run_time=self.cue_time(0.25, lo=0.30, hi=0.45),
                )

                src_box = make_gate_box(r"\text{logits}", r"(B, T, V)", color=C_YELLOW, width=2.00, height=1.10)
                src_box.move_to([-4.70, 0.05, 0.0])

                # Branch divider line
                train_title = Text("Training (targets provided)", font=FONT_SANS, font_size=18, color=C_GREEN)
                train_title.move_to([1.20, 2.28, 0.0])
                infer_title = Text("Inference (targets is None)", font=FONT_SANS, font_size=18, color=C_TEAL)
                infer_title.move_to([1.20, -1.00, 0.0])

                arr_up = Arrow(src_box.box.get_right() + RIGHT * 0.08, [-2.20, 1.25, 0.0], color=C_GREEN, stroke_width=2.4)
                arr_dn = Arrow(src_box.box.get_right() + RIGHT * 0.08, [-2.20, -1.75, 0.0], color=C_TEAL, stroke_width=2.4)

                self.play(
                    FadeIn(src_box, shift=RIGHT * 0.12),
                    GrowArrow(arr_up),
                    GrowArrow(arr_dn),
                    FadeIn(train_title),
                    FadeIn(infer_title),
                    run_time=self.cue_time(0.90, lo=1.10, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_flatten"):
                self.set_shape_badge(
                    r"(B, T, V) \to (B \cdot T, V)",
                    color=C_GREEN,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )
                flat_logits = make_gate_box(r"\text{logits.view}", r"(B \cdot T,\; V)", color=C_GREEN, width=2.35, height=0.95)
                flat_logits.move_to([-0.85, 1.25, 0.0])
                flat_targets = make_gate_box(r"\text{targets.view}", r"(B \cdot T,)", color=C_GOLD, width=2.35, height=0.82)
                flat_targets.move_to([-0.85, 0.12, 0.0])

                self.play(
                    FadeIn(flat_logits, shift=RIGHT * 0.14),
                    FadeIn(flat_targets, shift=RIGHT * 0.14),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_cross_entropy"):
                ce_box = make_gate_box(r"F.\text{cross\_entropy}", r"\text{2D inputs}", color=C_GREEN, width=2.45, height=1.05)
                ce_box.move_to([2.20, 0.80, 0.0])
                a_fl_ce = Arrow(flat_logits.box.get_right() + RIGHT * 0.06, ce_box.box.get_left() + LEFT * 0.06 + UP * 0.20, color=C_GREEN, stroke_width=2.2)
                a_ft_ce = Arrow(flat_targets.box.get_right() + RIGHT * 0.06, ce_box.box.get_left() + LEFT * 0.06 + DOWN * 0.20, color=C_GOLD, stroke_width=2.2)

                loss_out = MathTex(r"\text{loss} = 1.48", font_size=26, color=C_YELLOW)
                loss_out.move_to([5.25, 0.80, 0.0])
                a_ce_loss = Arrow(ce_box.box.get_right() + RIGHT * 0.06, loss_out.get_left() + LEFT * 0.12, color=C_YELLOW, stroke_width=2.4)

                self.play(
                    GrowArrow(a_fl_ce),
                    GrowArrow(a_ft_ce),
                    FadeIn(ce_box, shift=LEFT * 0.10),
                    GrowArrow(a_ce_loss),
                    FadeIn(loss_out, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4d_inference"):
                self.set_shape_badge(
                    r"\text{return } (\text{logits},\;\text{None})",
                    color=C_TEAL,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )
                infer_box = make_gate_box(r"\text{skip loss}", r"\text{loss} = \text{None}", color=C_TEAL, width=2.45, height=0.95)
                infer_box.move_to([-0.85, -1.98, 0.0])

                infer_ret = MathTex(r"(\text{logits},\;\text{None})", font_size=26, color=C_TEAL)
                infer_ret.move_to([3.30, -1.98, 0.0])
                a_inf_ret = Arrow(infer_box.box.get_right() + RIGHT * 0.08, infer_ret.get_left() + LEFT * 0.14, color=C_TEAL, stroke_width=2.4)

                self.play(
                    FadeIn(infer_box, shift=RIGHT * 0.14),
                    GrowArrow(a_inf_ret),
                    FadeIn(infer_ret, shift=RIGHT * 0.14),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4e_complete"):
                frame_train = SurroundingRectangle(VGroup(flat_logits, flat_targets, ce_box, loss_out), color=C_GREEN, buff=0.16, stroke_width=1.5)
                frame_infer = SurroundingRectangle(VGroup(infer_box, infer_ret), color=C_TEAL, buff=0.16, stroke_width=1.5)
                self.play(
                    Create(frame_train),
                    Create(frame_infer),
                    Indicate(src_box.box, color=C_YELLOW, scale_factor=1.06),
                    run_time=self.cue_time(0.88, lo=1.00, hi=2.20, leave=0.25),
                )

        self.finish(tail=0.5)


# ===========================================================================
# 7:i3 — generate: crop context to block_size
# ===========================================================================
class Step7I3(BeatMovingCameraScene):
    step_id = "7:i3"
    step_title = "generate: crop context to block_size"

    NARRATION = [
        # Chapter 1: The Overflow Bug
        {
            "id": "b1a_grow_seq",
            "narration": "When generating text, we keep appending each newly predicted token onto the end of idx.",
            "pause": 0.25,
        },
        {
            "id": "b1b_pos_limit",
            "narration": "Our position embedding table, however, only has block size rows, indexed zero through seven.",
            "pause": 0.25,
        },
        {
            "id": "b1c_crash",
            "narration": "The moment idx grows to a ninth token, index eight falls off the end of the table and crashes.",
            "pause": 0.35,
        },
        # Chapter 2: The Sliding Crop
        {
            "id": "b2a_slice_code",
            "narration": "The fix is a single slice: idx cond equals idx of colon, minus block size colon.",
            "pause": 0.25,
        },
        {
            "id": "b2b_keep_full",
            "narration": "Notice that we never throw away the earlier tokens from idx; we only crop the view handed to the model.",
            "pause": 0.25,
        },
        {
            "id": "b2c_safe_lookup",
            "narration": "Now idx cond always has at most block size tokens, so the position table never overflows.",
            "pause": 0.35,
        },
        # Chapter 3: Last Step & Sampling
        {
            "id": "b3a_run_model",
            "narration": "We pass that cropped window into the model to get logits for every position in the window.",
            "pause": 0.25,
        },
        {
            "id": "b3b_slice_last",
            "narration": "For generation, only the very last time step predicts what comes next, so we slice logits colon, minus one, colon.",
            "pause": 0.25,
        },
        {
            "id": "b3c_softmax",
            "narration": "Softmax converts those raw scores into a clean probability distribution over the vocabulary.",
            "pause": 0.25,
        },
        {
            "id": "b3d_multinomial",
            "narration": "Then torch multinomial samples one token index according to those probabilities.",
            "pause": 0.35,
        },
        # Chapter 4: Autoregressive Loop
        {
            "id": "b4a_concat",
            "narration": "We concatenate idx next onto the full sequence idx, growing its length by one.",
            "pause": 0.25,
        },
        {
            "id": "b4b_window_slides",
            "narration": "On the next iteration, the yellow context window slides one step to the right.",
            "pause": 0.25,
        },
        {
            "id": "b4c_unbounded",
            "narration": "Repeating this loop lets GPT generate arbitrarily long passages, one character at a time.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        self.camera.frame.save_state()
        seq_chars = ["'S'", "'h'", "'a'", "'k'", "'e'", "'s'", "'p'", "'e'", "'a'", "'r'", "'e'"]

        # -------------------------------------------------------------------
        # CHAPTER 1: The Overflow Bug
        # -------------------------------------------------------------------
        with self.chapter(
            "The Overflow Bug",
            "position_embedding_table only has block_size rows, so feeding T > block_size crashes with an index error.",
            slug="ch1_overflow",
        ):
            with self.microbeat("b1a_grow_seq"):
                hdr1 = MathTex(
                    r"\text{block\_size} = 8",
                    r",\qquad",
                    r"\text{len(idx)} \text{ keeps growing}",
                    font_size=32,
                )
                hdr1[0].set_color(C_TEAL)
                hdr1[2].set_color(C_WHITE)
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.50))
                self.set_shape_badge(
                    r"T = 8 = \text{block\_size}",
                    color=C_BLUE,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )

                # Strip of 8 tokens on the left-center
                chips_8 = VGroup()
                for i in range(8):
                    ch = make_token_chip(seq_chars[i], rf"{i}", color=C_BLUE, width=0.68, height=0.48)
                    chips_8.add(ch)
                chips_8.arrange(RIGHT, buff=0.10)
                chips_8.move_to([-2.05, 0.70, 0.0])
                idx_tag = MathTex(r"\text{idx}", font_size=25, color=C_BLUE).next_to(chips_8, LEFT, buff=0.20)

                self.play(
                    FadeIn(idx_tag),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.12) for c in chips_8], lag_ratio=0.08),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_pos_limit"):
                pos_tbl = make_embedding_table(
                    r"\text{pos\_emb}\;(8 \times C)",
                    [rf"\text{{row }}{i}" for i in range(8)],
                    highlight_indices=[0, 7],
                    color=C_TEAL,
                    width=1.85,
                    row_h=0.34,
                    gap=0.04,
                    font_size=17,
                )
                pos_tbl.move_to([4.15, -0.05, 0.0])

                map_arr_top = CurvedArrow(
                    chips_8[0].idx.get_top() + UP * 0.08,
                    pos_tbl.rows[0].get_left() + LEFT * 0.14,
                    angle=-0.18,
                    color=C_TEAL,
                    stroke_width=1.8,
                    tip_length=0.16,
                )
                map_arr_bot = Arrow(chips_8[7].box.get_bottom() + DOWN * 0.06, pos_tbl.rows[7].get_left() + LEFT * 0.14, color=C_TEAL, stroke_width=1.8)

                self.play(
                    FadeIn(pos_tbl, shift=LEFT * 0.18),
                    Create(map_arr_top),
                    GrowArrow(map_arr_bot),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_crash"):
                self.set_shape_badge(
                    r"T = 9 > \text{block\_size} \;\text{!}",
                    color=C_RED,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )
                chip_8 = make_token_chip(seq_chars[8], r"8", color=C_RED, width=0.68, height=0.48)
                chip_8.next_to(chips_8[7], RIGHT, buff=0.10)

                oob_pt = pos_tbl.rows[7].get_left() + DOWN * 0.44 + LEFT * 0.14
                oob_arr = Arrow(chip_8.box.get_bottom() + DOWN * 0.06, oob_pt, color=C_RED, stroke_width=2.6)
                oob_box = Rectangle(
                    width=1.85,
                    height=0.34,
                    fill_color=lerp_hex("#000000", C_RED, 0.25),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.6,
                ).next_to(pos_tbl.rows[7], DOWN, buff=0.10)
                oob_lbl = MathTex(r"\text{row }8\text{ ???}", font_size=17, color=C_RED).move_to(oob_box)
                err_txt = Text("IndexError: index 8 out of bounds for size 8", font=FONT_MONO, font_size=15, color=C_RED)
                err_txt.move_to([-1.60, -2.05, 0.0])

                self.play(
                    FadeIn(chip_8, shift=RIGHT * 0.18),
                    GrowArrow(oob_arr),
                    FadeIn(VGroup(oob_box, oob_lbl)),
                    FadeIn(err_txt, shift=UP * 0.08),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: The Sliding Crop
        # -------------------------------------------------------------------
        with self.chapter(
            "The Sliding Crop",
            "Slice idx_cond = idx[:, -block_size:] so the model sees only the last block_size tokens while idx stays intact.",
            slug="ch2_crop",
        ):
            with self.microbeat("b2a_slice_code"):
                hdr2 = MathTex(
                    r"\text{idx\_cond}",
                    r"=",
                    r"\text{idx}[:, -\text{block\_size}:]",
                    font_size=34,
                )
                hdr2[0].set_color(C_YELLOW)
                hdr2[1].set_color(C_GREY)
                hdr2[2].set_color(C_WHITE)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.50))
                self.set_shape_badge(
                    r"\text{idx\_cond}: (B, 8)",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )

                all_9 = VGroup(*chips_8, chip_8)
                crop_win = SurroundingRectangle(VGroup(*all_9[1:9]), color=C_YELLOW, buff=0.10, stroke_width=2.6)
                crop_lbl = MathTex(r"\text{last } 8 \text{ tokens}", font_size=21, color=C_YELLOW)
                crop_lbl.next_to(crop_win, UP, buff=0.12)

                self.play(
                    FadeOut(VGroup(map_arr_top, map_arr_bot, oob_arr, oob_box, oob_lbl, err_txt)),
                    chip_8.box.animate.set_stroke(C_BLUE).set_fill(lerp_hex("#000000", C_BLUE, 0.14)),
                    Create(crop_win),
                    FadeIn(crop_lbl, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_keep_full"):
                # Dim token 0 outside the window while keeping it in idx; copy cropped 8 tokens below
                idx_cond_chips = VGroup()
                for j in range(8):
                    c_copy = make_token_chip(seq_chars[j + 1], rf"{j}", color=C_YELLOW, width=0.68, height=0.48)
                    idx_cond_chips.add(c_copy)
                idx_cond_chips.arrange(RIGHT, buff=0.10)
                idx_cond_chips.move_to([-1.65, -1.25, 0.0])
                cond_tag = MathTex(r"\text{idx\_cond}", font_size=23, color=C_YELLOW).next_to(idx_cond_chips, LEFT, buff=0.18)

                keep_note = Text("kept in full idx", font=FONT_SANS, font_size=15, color=C_SILVER)
                keep_note.next_to(all_9[0], DOWN, buff=0.18)
                down_copy_arr = Arrow(
                    crop_win.get_bottom() + DOWN * 0.06,
                    idx_cond_chips.get_top() + UP * 0.12,
                    color=C_YELLOW,
                    stroke_width=2.4,
                )

                self.play(
                    all_9[0].animate.set_opacity(0.42),
                    FadeIn(keep_note),
                    GrowArrow(down_copy_arr),
                    FadeIn(cond_tag),
                    TransformFromCopy(VGroup(*all_9[1:9]), idx_cond_chips),
                    run_time=self.cue_time(0.92, lo=1.20, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_safe_lookup"):
                safe_arr_0 = Arrow(idx_cond_chips.get_right() + RIGHT * 0.12, pos_tbl.rows[0].get_left() + LEFT * 0.14, color=C_GREEN, stroke_width=1.8, stroke_opacity=0.75)
                safe_arr_7 = Arrow(idx_cond_chips.get_right() + RIGHT * 0.12, pos_tbl.rows[7].get_left() + LEFT * 0.14, color=C_GREEN, stroke_width=2.4)
                safe_lbl = MathTex(r"0 \dots 7 \;\checkmark", font_size=23, color=C_GREEN)
                safe_lbl.next_to(pos_tbl, DOWN, buff=0.18)

                self.play(
                    GrowArrow(safe_arr_0),
                    GrowArrow(safe_arr_7),
                    FadeIn(safe_lbl, shift=UP * 0.08),
                    Indicate(pos_tbl.frame, color=C_GREEN, scale_factor=1.03),
                    run_time=self.cue_time(0.90, lo=1.00, hi=2.20, leave=0.25),
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Last Step & Sampling
        # -------------------------------------------------------------------
        with self.chapter(
            "Last Step & Sampling",
            "Slice the final timestep logits[:, -1, :], apply softmax, and sample idx_next via torch.multinomial.",
            slug="ch3_sample",
        ):
            with self.microbeat("b3a_run_model"):
                hdr3 = MathTex(
                    r"\text{logits} = \text{self}(\text{idx\_cond})[:, -1, :]",
                    r"\;\to\;",
                    r"\text{softmax} \to \text{multinomial}",
                    font_size=28,
                )
                hdr3[0].set_color(C_YELLOW)
                hdr3[1].set_color(C_GREY)
                hdr3[2].set_color(C_TEAL)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.50))

                # Clear lower helpers and shift full idx + crop window neatly to the top
                self.play(
                    FadeOut(VGroup(pos_tbl, safe_arr_0, safe_arr_7, safe_lbl, keep_note, down_copy_arr, cond_tag, idx_cond_chips)),
                    VGroup(idx_tag, all_9, crop_win, crop_lbl).animate.scale(0.84).move_to([0.0, 2.05, 0.0]),
                    run_time=self.cue_time(0.40, lo=0.50, hi=0.90),
                    rate_func=smooth,
                )

                gpt_box = make_gate_box(r"\text{GPT}", r"\text{forward}", color=C_BLUE, width=1.80, height=1.10)
                gpt_box.move_to([-4.95, -0.55, 0.0])
                feed_arr = Arrow(crop_win.get_bottom() + DOWN * 0.04, gpt_box.box.get_top() + UP * 0.06, color=C_YELLOW, stroke_width=2.4)

                # Compact 4-row logit table representing timesteps t=4..7
                logit_grid = AttentionGrid(4, cell_w=0.62, cell_h=0.36, gap=0.04, n_cols=5)
                logit_grid.move_to([-0.60, -0.55, 0.0])
                row_lbls = VGroup()
                for r, rtxt in enumerate([r"t=4", r"t=5", r"t=6", r"t=7"]):
                    rl = MathTex(rtxt, font_size=17, color=C_YELLOW if r == 3 else C_GREY)
                    rl.next_to(logit_grid.rects[r][0], LEFT, buff=0.22)
                    row_lbls.add(rl)
                grid_title = MathTex(r"\text{logits}\;(B, T, V)", font_size=20, color=C_SILVER).next_to(logit_grid, UP, buff=0.14)

                gpt_to_grid = Arrow(gpt_box.box.get_right() + RIGHT * 0.06, logit_grid.get_left() + LEFT * 0.62, color=C_BLUE, stroke_width=2.3)

                self.play(
                    GrowArrow(feed_arr),
                    FadeIn(gpt_box),
                    GrowArrow(gpt_to_grid),
                    FadeIn(logit_grid),
                    FadeIn(row_lbls),
                    FadeIn(grid_title),
                    run_time=self.cue_time(0.90, lo=1.10, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_slice_last"):
                self.set_shape_badge(
                    r"\text{logits}[:, -1, :]: (B, V)",
                    color=C_YELLOW,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )
                last_row_rect = SurroundingRectangle(VGroup(*logit_grid.rects[3]), color=C_YELLOW, buff=0.05, stroke_width=2.4)
                dim_anims = [logit_grid.rects[r][c].animate.set_opacity(0.28) for r in range(3) for c in range(5)]
                hi_anims = [logit_grid.rects[3][c].animate.set_fill(lerp_hex(C_CELL_BG, C_GOLD, 0.35)) for c in range(5)]
                self.play(
                    *dim_anims,
                    *hi_anims,
                    Create(last_row_rect),
                    Indicate(row_lbls[3], color=C_YELLOW, scale_factor=1.16),
                    run_time=self.cue_time(0.90, lo=1.00, hi=2.30, leave=0.25),
                )

            with self.microbeat("b3c_softmax"):
                # Exact largest-remainder probabilities summing to 1.00
                cand_chars = ["'r'", "'n'", "'t'", "'l'", "'s'"]
                raw_p = [0.462, 0.184, 0.163, 0.118, 0.073]
                disp_p = largest_remainder_round(raw_p, decimals=2, target_sum=1.0)

                prob_bars = VGroup()
                prob_vals = VGroup()
                prob_chrs = VGroup()
                base_y = -1.55
                xs_bar = [2.10, 2.85, 3.60, 4.35, 5.10]
                for i, pv in enumerate(disp_p):
                    bh = max(0.14, pv * 3.10)
                    col = C_TEAL if i > 0 else C_GOLD
                    bar = Rectangle(
                        width=0.52,
                        height=bh,
                        fill_color=lerp_hex("#000000", col, 0.45),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.6,
                    )
                    bar.move_to([xs_bar[i], base_y + bh / 2.0, 0.0])
                    prob_bars.add(bar)

                    vt = MathTex(f"{pv:.2f}", font_size=18, color=C_WHITE).next_to(bar, UP, buff=0.08)
                    prob_vals.add(vt)
                    ct = MathTex(rf"\text{{{cand_chars[i]}}}", font_size=20, color=C_SILVER).next_to(bar, DOWN, buff=0.10)
                    prob_chrs.add(ct)

                prob_base = Line([1.65, base_y, 0.0], [5.55, base_y, 0.0], color=C_DIM, stroke_width=1.4)
                sm_arr = Arrow(last_row_rect.get_right() + RIGHT * 0.08, [1.62, -0.95, 0.0], color=C_TEAL, stroke_width=2.4)
                sm_lbl = MathTex(r"\text{softmax}", font_size=19, color=C_TEAL).next_to(sm_arr, UP, buff=0.10)

                self.play(
                    GrowArrow(sm_arr),
                    FadeIn(sm_lbl),
                    Create(prob_base),
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in prob_bars], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(v, shift=UP * 0.06) for v in prob_vals], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(c) for c in prob_chrs], lag_ratio=0.10),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3d_multinomial"):
                # Sample 'n' (index 0)
                pick_rect = SurroundingRectangle(prob_bars[0], color=C_YELLOW, buff=0.06, stroke_width=2.4)
                idx_next_chip = make_token_chip(seq_chars[9], r"9", color=C_YELLOW, width=0.68, height=0.48)
                idx_next_chip.scale(0.84)
                idx_next_chip.move_to([3.60, 0.55, 0.0])
                next_lbl = MathTex(r"\text{idx\_next}", font_size=21, color=C_YELLOW).next_to(idx_next_chip, RIGHT, buff=0.16)

                self.play(
                    Create(pick_rect),
                    Indicate(prob_bars[0], color=C_YELLOW, scale_factor=1.08),
                    TransformFromCopy(prob_chrs[0], idx_next_chip),
                    FadeIn(next_lbl, shift=LEFT * 0.08),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.40, leave=0.25),
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Autoregressive Loop
        # -------------------------------------------------------------------
        with self.chapter(
            "Autoregressive Loop",
            "Concatenate idx_next onto idx and slide the block_size window right on each generation step.",
            slug="ch4_loop",
        ):
            with self.microbeat("b4a_concat"):
                hdr4 = MathTex(
                    r"\text{idx} = \text{torch.cat}((\text{idx},\;\text{idx\_next}),\;\text{dim}=1)",
                    font_size=31,
                    color=C_WHITE,
                )
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.50))
                self.set_shape_badge(
                    r"T \to T + 1",
                    color=C_GREEN,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )

                # Clear lower sampling widgets and focus cleanly on the growing sequence
                self.play(
                    FadeOut(VGroup(feed_arr, gpt_box, gpt_to_grid, logit_grid, row_lbls, grid_title, last_row_rect, sm_arr, sm_lbl, prob_base, prob_bars, prob_vals, prob_chrs, pick_rect, next_lbl)),
                    VGroup(idx_tag, all_9, crop_win, crop_lbl).animate.move_to([-0.55, 0.45, 0.0]),
                    run_time=self.cue_time(0.38, lo=0.45, hi=0.85),
                    rate_func=smooth,
                )
                target_slot_9 = all_9[8].get_right() + RIGHT * (0.084 + idx_next_chip.width / 2.0)
                self.play(
                    idx_next_chip.animate.move_to(target_slot_9),
                    run_time=self.cue_time(0.88, lo=0.90, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_window_slides"):
                # Slide the yellow context window right by one token (now covering indices 2..9)
                all_10 = VGroup(*all_9, idx_next_chip)
                new_win_1 = SurroundingRectangle(VGroup(*all_10[2:10]), color=C_YELLOW, buff=0.084, stroke_width=2.4)
                shift_dx = new_win_1.get_center()[0] - crop_win.get_center()[0]

                self.play(
                    all_10[1].animate.set_opacity(0.42),
                    crop_win.animate.shift(RIGHT * shift_dx),
                    crop_lbl.animate.shift(RIGHT * shift_dx),
                    idx_next_chip.box.animate.set_stroke(C_BLUE).set_fill(lerp_hex("#000000", C_BLUE, 0.14)),
                    run_time=self.cue_time(0.92, lo=1.00, hi=2.30, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4c_unbounded"):
                # Emit one more token 'o' (index 10) and slide window again
                chip_10 = make_token_chip(seq_chars[10], r"10", color=C_YELLOW, width=0.68, height=0.48).scale(0.84)
                chip_10.next_to(idx_next_chip, RIGHT, buff=0.084)
                loop_note = Text("window width stays fixed at block_size while idx grows forever", font=FONT_SANS, font_size=19, color=C_TEAL)
                loop_note.move_to([0.0, -1.25, 0.0])

                self.play(
                    FadeIn(chip_10, shift=UP * 0.25),
                    FadeIn(loop_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.45, lo=0.55, hi=1.10),
                    rate_func=smooth,
                )
                self.play(
                    all_10[2].animate.set_opacity(0.42),
                    crop_win.animate.shift(RIGHT * shift_dx),
                    crop_lbl.animate.shift(RIGHT * shift_dx),
                    run_time=self.cue_time(0.88, lo=0.90, hi=2.00, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# 7:i4 — Dropout in Head, MultiHeadAttention, and FeedFoward
# ===========================================================================
class Step7I4(BeatMovingCameraScene):
    step_id = "7:i4"
    step_title = "Dropout in Head, MultiHeadAttention, and FeedFoward"

    NARRATION = [
        # Chapter 1: Scaling & Overfitting
        {
            "id": "b1a_scale_up",
            "narration": "When we scale GPT up to hundreds of channels and six layers, the model suddenly has millions of parameters.",
            "pause": 0.25,
        },
        {
            "id": "b1b_gap_opens",
            "narration": "With that much capacity on Tiny Shakespeare, training loss keeps diving while validation loss starts climbing back up.",
            "pause": 0.25,
        },
        {
            "id": "b1c_memorize",
            "narration": "The network is memorizing training quirks instead of learning general language patterns.",
            "pause": 0.35,
        },
        # Chapter 2: Three Dropout Sites
        {
            "id": "b2a_where_dropout",
            "narration": "To regularize a scaled Transformer, Karpathy adds dropout in three exact places inside every block.",
            "pause": 0.25,
        },
        {
            "id": "b2b_site_head",
            "narration": "First, inside each Head, right after softmax turns affinities into attention weights.",
            "pause": 0.25,
        },
        {
            "id": "b2c_site_mha",
            "narration": "Second, inside MultiHeadAttention, right after the output projection blends all heads together.",
            "pause": 0.25,
        },
        {
            "id": "b2d_site_ffn",
            "narration": "Third, at the very end of FeedFoward, right before its residual addition.",
            "pause": 0.35,
        },
        # Chapter 3: Masking & Rescaling
        {
            "id": "b3a_zero_p",
            "narration": "During training, dropout randomly zeroes out each unit or attention link with probability p.",
            "pause": 0.25,
        },
        {
            "id": "b3b_random_mask",
            "narration": "On every forward pass, a fresh random mask silences a different subset of connections.",
            "pause": 0.25,
        },
        {
            "id": "b3c_rescale",
            "narration": "To keep the expected activation scale unchanged, PyTorch rescales every surviving value by one over one minus p.",
            "pause": 0.25,
        },
        {
            "id": "b3d_no_coadapt",
            "narration": "Because no single neuron or attention edge can be relied on, the network cannot over-specialize.",
            "pause": 0.35,
        },
        # Chapter 4: Implicit Ensemble
        {
            "id": "b4a_subnetworks",
            "narration": "Each training step effectively trains a different thinned sub-network sampled from the full GPT.",
            "pause": 0.25,
        },
        {
            "id": "b4b_eval_off",
            "narration": "Then at test time, calling model dot eval turns dropout completely off, restoring every connection at full strength.",
            "pause": 0.25,
        },
        {
            "id": "b4c_gap_closed",
            "narration": "The result behaves like an ensemble of all those sub-networks, closing the overfitting gap and pushing validation loss down.",
            "pause": 0.45,
        },
    ]

    def _make_mini_net(self, dropped_nodes: set[tuple[int, int]], color: str = C_BLUE, scale: float = 1.0) -> VGroup:
        """Small 3-layer MLP icon showing active vs dropped nodes & edges."""
        layer_sizes = [3, 4, 3]
        xs = [-0.95, 0.0, 0.95]
        nodes: list[list[Dot]] = []
        node_grp = VGroup()
        for li, n in enumerate(layer_sizes):
            col_nodes = []
            for ni in range(n):
                y = ((n - 1) / 2.0 - ni) * 0.48
                is_drop = (li, ni) in dropped_nodes
                d = Dot(
                    [xs[li], y, 0.0],
                    radius=0.10,
                    color=C_RED if is_drop else color,
                    fill_opacity=0.22 if is_drop else 1.0,
                )
                if is_drop:
                    d.set_stroke(C_RED, width=1.4)
                col_nodes.append(d)
                node_grp.add(d)
            nodes.append(col_nodes)

        edge_grp = VGroup()
        for li in range(2):
            for i, u in enumerate(nodes[li]):
                for j, v in enumerate(nodes[li + 1]):
                    dead = ((li, i) in dropped_nodes) or ((li + 1, j) in dropped_nodes)
                    line = Line(
                        u.get_center(),
                        v.get_center(),
                        color=C_DIM if dead else color,
                        stroke_width=0.7 if dead else 1.5,
                        stroke_opacity=0.18 if dead else 0.72,
                    )
                    edge_grp.add(line)

        g = VGroup(edge_grp, node_grp)
        g.scale(scale)
        return g

    def construct(self) -> None:
        self.camera.frame.save_state()

        # -------------------------------------------------------------------
        # CHAPTER 1: Scaling & Overfitting
        # -------------------------------------------------------------------
        with self.chapter(
            "Scaling & Overfitting",
            "Scaling GPT to millions of parameters on Tiny Shakespeare causes train loss to dive while val loss climbs.",
            slug="ch1_overfit",
        ):
            with self.microbeat("b1a_scale_up"):
                hdr1 = MathTex(
                    r"\text{Scaling GPT: } n_{\text{embd}}=384,\; n_{\text{layer}}=6 \;\approx 10.7\text{M params}",
                    font_size=28,
                    color=C_WHITE,
                )
                self.set_header(hdr1, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.50))
                self.set_shape_badge(
                    r"\text{dropout} = 0.0",
                    color=C_RED,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )

                axes = Axes(
                    x_range=[0, 5000, 1000],
                    y_range=[0.8, 3.0, 0.5],
                    x_length=8.2,
                    y_length=4.1,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                )
                axes.move_to([-0.20, -0.35, 0.0])
                x_lbl = MathTex(r"\text{training steps}", font_size=22, color=C_SILVER).next_to(axes.x_axis, DOWN, buff=0.18)
                y_lbl = MathTex(r"\text{loss}", font_size=22, color=C_SILVER).next_to(axes.y_axis, UP, buff=0.12)

                self.play(
                    Create(axes),
                    FadeIn(x_lbl),
                    FadeIn(y_lbl),
                    run_time=self.cue_time(0.90, lo=1.10, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1b_gap_opens"):
                train_curve = axes.plot(
                    lambda x: 0.95 + 1.85 * math.exp(-x / 1200.0),
                    x_range=[0, 5000],
                    color=C_BLUE,
                    stroke_width=3.0,
                )
                val_overfit_curve = axes.plot(
                    lambda x: 1.50 + 1.32 * math.exp(-x / 900.0) + 0.000000028 * max(0.0, x - 1800.0) ** 2,
                    x_range=[0, 5000],
                    color=C_RED,
                    stroke_width=3.0,
                )

                tr_lbl = MathTex(r"\text{train loss}", font_size=22, color=C_BLUE)
                tr_lbl.next_to(axes.c2p(5000, 0.98), RIGHT, buff=0.16)
                va_lbl = MathTex(r"\text{val loss (no dropout)}", font_size=21, color=C_RED)
                va_lbl.next_to(axes.c2p(5000, 1.80), RIGHT, buff=0.16)

                self.play(
                    Create(train_curve),
                    Create(val_overfit_curve),
                    FadeIn(tr_lbl, shift=LEFT * 0.10),
                    FadeIn(va_lbl, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.92, lo=1.30, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b1c_memorize"):
                # Shade overfitting gap between x=2000 and x=5000
                xs_fill = np.linspace(2000, 5000, 28)
                top_pts = [axes.c2p(x, 1.50 + 1.32 * math.exp(-x / 900.0) + 0.000000028 * max(0.0, x - 1800.0) ** 2) for x in xs_fill]
                bot_pts = [axes.c2p(x, 0.95 + 1.85 * math.exp(-x / 1200.0)) for x in reversed(xs_fill)]
                gap_poly = Polygon(*top_pts, *bot_pts, fill_color=C_RED, fill_opacity=0.20, stroke_width=0)

                gap_txt = Text("overfitting gap", font=FONT_SANS, font_size=19, color=C_RED)
                gap_txt.move_to(axes.c2p(3650, 1.36))

                self.play(
                    FadeIn(gap_poly),
                    FadeIn(gap_txt, shift=UP * 0.08),
                    run_time=self.cue_time(0.90, lo=1.10, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Three Dropout Sites
        # -------------------------------------------------------------------
        with self.chapter(
            "Three Dropout Sites",
            "Add nn.Dropout(dropout) after softmax in Head, after self.proj in MultiHeadAttention, and at the end of FeedFoward.",
            slug="ch2_sites",
        ):
            with self.microbeat("b2a_where_dropout"):
                hdr2 = MathTex(
                    r"\text{3 Dropout Sites: }\;\text{Head},\;\text{MultiHeadAttention},\;\text{FeedFoward}",
                    font_size=28,
                    color=C_WHITE,
                )
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.50))
                self.set_shape_badge(
                    r"\text{nn.Dropout}(p=0.2)",
                    color=C_GOLD,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )

                # Clear overfitting plot and show the 3 modules side-by-side
                chart_grp = VGroup(axes, x_lbl, y_lbl, train_curve, val_overfit_curve, tr_lbl, va_lbl, gap_poly, gap_txt)
                self.play(FadeOut(chart_grp), run_time=self.cue_time(0.24, lo=0.28, hi=0.45))

                # Column 1: Head
                c1_box = Rectangle(width=3.75, height=4.15, fill_color=lerp_hex("#000000", C_BLUE, 0.06), fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=1.5)
                c1_title = MathTex(r"\text{1. Head}", font_size=25, color=C_BLUE).next_to(c1_box, UP, buff=0.14)
                c1_steps = VGroup(
                    make_gate_box(r"q k^\top / \sqrt{d}", "", color=C_BLUE, width=2.95, height=0.62),
                    make_gate_box(r"\text{softmax}(\text{wei})", "", color=C_TEAL, width=2.95, height=0.62),
                    make_gate_box(r"\text{self.dropout(wei)}", "", color=C_RED, width=2.95, height=0.66),
                    make_gate_box(r"\text{wei} @ v", "", color=C_SILVER, width=2.95, height=0.62),
                ).arrange(DOWN, buff=0.26).move_to(c1_box.get_center())
                col1 = VGroup(c1_box, c1_title, c1_steps)

                # Column 2: MultiHeadAttention
                c2_box = Rectangle(width=3.75, height=4.15, fill_color=lerp_hex("#000000", C_TEAL, 0.06), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.5)
                c2_title = MathTex(r"\text{2. MultiHeadAttention}", font_size=23, color=C_TEAL).next_to(c2_box, UP, buff=0.14)
                c2_steps = VGroup(
                    make_gate_box(r"\text{concat heads}", "", color=C_TEAL, width=2.95, height=0.68),
                    make_gate_box(r"\text{self.proj(out)}", "", color=C_GOLD, width=2.95, height=0.68),
                    make_gate_box(r"\text{self.dropout(out)}", "", color=C_RED, width=2.95, height=0.68),
                ).arrange(DOWN, buff=0.40).move_to(c2_box.get_center())
                col2 = VGroup(c2_box, c2_title, c2_steps)

                # Column 3: FeedFoward (exact Karpathy spelling)
                c3_box = Rectangle(width=3.75, height=4.15, fill_color=lerp_hex("#000000", C_PURPLE, 0.06), fill_opacity=1.0, stroke_color=C_PURPLE, stroke_width=1.5)
                c3_title = MathTex(r"\text{3. FeedFoward}", font_size=25, color=C_PURPLE).next_to(c3_box, UP, buff=0.14)
                c3_steps = VGroup(
                    make_gate_box(r"\text{Linear}(C, 4C)", "", color=C_PURPLE, width=2.95, height=0.62),
                    make_gate_box(r"\text{ReLU}()", "", color=C_GOLD, width=2.95, height=0.62),
                    make_gate_box(r"\text{Linear}(4C, C)", "", color=C_PURPLE, width=2.95, height=0.62),
                    make_gate_box(r"\text{nn.Dropout}(p)", "", color=C_RED, width=2.95, height=0.66),
                ).arrange(DOWN, buff=0.26).move_to(c3_box.get_center())
                col3 = VGroup(c3_box, c3_title, c3_steps)

                cols = VGroup(col1, col2, col3).arrange(RIGHT, buff=0.48)
                cols.move_to([0.0, -0.25, 0.0])

                # Dim the 3 dropout boxes initially so each microbeat spotlights its exact site
                for dbox in [c1_steps[2], c2_steps[2], c3_steps[3]]:
                    dbox.set_opacity(0.28)

                self.play(
                    LaggedStart(*[FadeIn(c, shift=UP * 0.14) for c in cols], lag_ratio=0.16),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2b_site_head"):
                hi1 = SurroundingRectangle(c1_steps[2], color=C_YELLOW, buff=0.06, stroke_width=2.4)
                self.play(
                    c1_steps[2].animate.set_opacity(1.0),
                    Create(hi1),
                    run_time=self.cue_time(0.90, lo=1.00, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2c_site_mha"):
                hi2 = SurroundingRectangle(c2_steps[2], color=C_YELLOW, buff=0.06, stroke_width=2.4)
                self.play(
                    c2_steps[2].animate.set_opacity(1.0),
                    Create(hi2),
                    run_time=self.cue_time(0.90, lo=1.00, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b2d_site_ffn"):
                hi3 = SurroundingRectangle(c3_steps[3], color=C_YELLOW, buff=0.06, stroke_width=2.4)
                self.play(
                    c3_steps[3].animate.set_opacity(1.0),
                    Create(hi3),
                    run_time=self.cue_time(0.90, lo=1.00, hi=2.20, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Masking & Rescaling
        # -------------------------------------------------------------------
        with self.chapter(
            "Masking & Rescaling",
            "In train() mode, dropout randomly zeroes entries with probability p and rescales survivors by 1/(1-p).",
            slug="ch3_mask",
        ):
            with self.microbeat("b3a_zero_p"):
                hdr3 = MathTex(
                    r"\text{train() mode: drop with } p = 0.2,\quad \text{scale survivors by } \frac{1}{1-p} = 1.25",
                    font_size=28,
                    color=C_WHITE,
                )
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.50))

                self.play(
                    FadeOut(VGroup(cols, hi1, hi2, hi3)),
                    run_time=self.cue_time(0.24, lo=0.28, hi=0.45),
                )

                # Left: 4x4 causal attention weights grid; Right: 4-unit activation vector
                wei_grid = AttentionGrid(4, cell_w=0.92, cell_h=0.56, gap=0.05)
                wei_grid.move_to([-2.70, 0.15, 0.0])
                wei_title = MathTex(r"\text{Head: }\text{wei}", font_size=24, color=C_BLUE).next_to(wei_grid, UP, buff=0.16)

                base_wei = [
                    [1.00, 0.00, 0.00, 0.00],
                    [0.40, 0.60, 0.00, 0.00],
                    [0.20, 0.30, 0.50, 0.00],
                    [0.10, 0.20, 0.30, 0.40],
                ]
                wei_lbls = VGroup()
                cell_lbl_map: dict[tuple[int, int], MathTex] = {}
                for r in range(4):
                    for c in range(4):
                        val = base_wei[r][c]
                        if c <= r:
                            wei_grid.rects[r][c].set_fill(lerp_hex(C_CELL_BG, C_BLUE, 0.18 + 0.55 * val))
                            lbl = wei_grid.make_cell_label(r, c, f"{val:.2f}", color=C_WHITE, font_size=20)
                        else:
                            wei_grid.rects[r][c].set_fill("#070A0F")
                            lbl = wei_grid.make_cell_label(r, c, "0", color=C_DIM, font_size=18)
                        wei_lbls.add(lbl)
                        cell_lbl_map[(r, c)] = lbl

                act_vec = make_numeric_vector(
                    [0.80, -0.40, 1.20, -0.60, 0.40],
                    color=C_TEAL,
                    cell_w=1.08,
                    cell_h=0.44,
                    gap=0.07,
                    font_size=22,
                    label_tex=r"\text{proj / FFN units}",
                    label_dir=UP,
                    label_color=C_TEAL,
                )
                act_vec.move_to([3.05, 0.15, 0.0])

                self.play(
                    FadeIn(wei_grid),
                    FadeIn(wei_title),
                    FadeIn(wei_lbls),
                    FadeIn(act_vec, shift=LEFT * 0.14),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3b_random_mask"):
                # Mask Pass 1: drop (2,1) & (3,2) in wei_grid, and index 1 in act_vec
                pass_lbl = MathTex(r"\text{Forward pass \#1}", font_size=22, color=C_YELLOW).move_to([0.35, -2.15, 0.0])
                drop1_cells = [(2, 1), (3, 2)]
                drop1_unit = 1

                anims1 = []
                new_z1 = VGroup()
                for rc in drop1_cells:
                    r, c = rc
                    anims1.append(wei_grid.rects[r][c].animate.set_fill(C_RED_D).set_stroke(C_RED, width=1.8))
                    anims1.append(FadeOut(cell_lbl_map[rc]))
                    zt = wei_grid.make_cell_label(r, c, "0.00", color=C_RED, font_size=20)
                    new_z1.add(zt)
                    anims1.append(FadeIn(zt))

                anims1.append(act_vec.cells[drop1_unit][0].animate.set_fill(C_RED_D))
                anims1.append(FadeOut(act_vec.nums[drop1_unit]))
                z_unit1 = MathTex("0.00", font_size=22, color=C_RED).move_to(act_vec.cells[drop1_unit][0].get_center())
                anims1.append(FadeIn(z_unit1))

                self.play(
                    FadeIn(pass_lbl),
                    *anims1,
                    run_time=self.cue_time(0.90, lo=1.10, hi=2.40, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3c_rescale"):
                # Rescale surviving units in act_vec by 1/(1-0.2) = 1.25x
                rescale_note = MathTex(
                    r"\times \frac{1}{1 - 0.2} = \times 1.25 \;\Rightarrow\; \mathbb{E}[y] = x",
                    font_size=24,
                    color=C_GOLD,
                ).move_to([2.95, -2.15, 0.0])

                scaled_vals = [1.00, 0.00, 1.50, -0.75, 0.50]
                scale_anims = [FadeOut(pass_lbl), FadeIn(rescale_note, shift=UP * 0.08)]
                scaled_txts = VGroup()
                for i in range(5):
                    if i == drop1_unit:
                        continue
                    scale_anims.append(FadeOut(act_vec.nums[i]))
                    nt = MathTex(f"{scaled_vals[i]:+.2f}", font_size=22, color=C_YELLOW).move_to(act_vec.cells[i][0].get_center())
                    scaled_txts.add(nt)
                    scale_anims.append(FadeIn(nt))

                self.play(
                    *scale_anims,
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b3d_no_coadapt"):
                # Flash a second random mask on wei_grid to illustrate fresh masks every step
                pass2_lbl = MathTex(r"\text{Pass \#2: fresh random mask}", font_size=22, color=C_TEAL).move_to([-2.70, -2.15, 0.0])
                r_old, c_old = 2, 1
                r_new, c_new = 3, 0
                zt_new = wei_grid.make_cell_label(r_new, c_new, "0.00", color=C_RED, font_size=20)
                restored_lbl = wei_grid.make_cell_label(r_old, c_old, "0.30", color=C_WHITE, font_size=20)

                self.play(
                    FadeIn(pass2_lbl),
                    wei_grid.rects[r_old][c_old].animate.set_fill(lerp_hex(C_CELL_BG, C_BLUE, 0.35)).set_stroke(C_DIM, width=1.0),
                    FadeOut(new_z1[0]),
                    FadeIn(restored_lbl),
                    wei_grid.rects[r_new][c_new].animate.set_fill(C_RED_D).set_stroke(C_RED, width=1.8),
                    FadeOut(cell_lbl_map[(r_new, c_new)]),
                    FadeIn(zt_new),
                    run_time=self.cue_time(0.90, lo=1.00, hi=2.30, leave=0.25),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Implicit Ensemble
        # -------------------------------------------------------------------
        with self.chapter(
            "Implicit Ensemble",
            "Training samples thinned sub-networks; model.eval() restores all weights as an implicit ensemble.",
            slug="ch4_eval",
        ):
            with self.microbeat("b4a_subnetworks"):
                hdr4 = MathTex(
                    r"\text{train(): thinned sub-networks}",
                    r"\;\longrightarrow\;",
                    r"\text{eval(): full implicit ensemble}",
                    font_size=28,
                )
                hdr4[0].set_color(C_GOLD)
                hdr4[1].set_color(C_GREY)
                hdr4[2].set_color(C_GREEN)
                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.30, hi=0.50))

                # Clear chapter 3 widgets
                ch3_all = VGroup(
                    wei_grid, wei_title, wei_lbls, new_z1, restored_lbl, zt_new,
                    act_vec, z_unit1, scaled_txts, rescale_note, pass2_lbl,
                )
                self.play(FadeOut(ch3_all), run_time=self.cue_time(0.24, lo=0.28, hi=0.45))

                sub1 = self._make_mini_net({(0, 1), (1, 2)}, color=C_BLUE, scale=0.88)
                sub2 = self._make_mini_net({(1, 0), (1, 3)}, color=C_TEAL, scale=0.88)
                sub3 = self._make_mini_net({(0, 2), (1, 1)}, color=C_GOLD, scale=0.88)
                subs = VGroup(sub1, sub2, sub3).arrange(RIGHT, buff=1.15)
                subs.move_to([0.0, 0.35, 0.0])

                sub_lbls = VGroup(
                    MathTex(r"\text{step }1", font_size=20, color=C_BLUE).next_to(sub1, DOWN, buff=0.18),
                    MathTex(r"\text{step }2", font_size=20, color=C_TEAL).next_to(sub2, DOWN, buff=0.18),
                    MathTex(r"\text{step }3", font_size=20, color=C_GOLD).next_to(sub3, DOWN, buff=0.18),
                )

                self.play(
                    LaggedStart(*[FadeIn(VGroup(subs[i], sub_lbls[i]), shift=UP * 0.14) for i in range(3)], lag_ratio=0.18),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("b4b_eval_off"):
                self.set_shape_badge(
                    r"\text{model.eval()}: p = 0",
                    color=C_GREEN,
                    run_time=self.cue_time(0.16, lo=0.20, hi=0.35),
                )
                full_net = self._make_mini_net(set(), color=C_GREEN, scale=1.15)
                full_net.move_to([-3.35, 0.15, 0.0])
                eval_lbl = MathTex(r"\text{model.eval(): all units active}", font_size=22, color=C_GREEN)
                eval_lbl.next_to(full_net, DOWN, buff=0.20)

                self.play(
                    FadeOut(sub_lbls),
                    subs.animate.move_to(full_net.get_center()).set_opacity(0.0),
                    FadeIn(full_net, scale=0.90),
                    FadeIn(eval_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.92, lo=1.10, hi=2.50, leave=0.25),
                    rate_func=smooth,
                )
                self.remove(subs)

            with self.microbeat("b4c_gap_closed"):
                # Right side: compact loss comparison showing val loss with dropout=0.2 beating unregularized red curve
                axes2 = Axes(
                    x_range=[0, 5000, 1000],
                    y_range=[0.8, 3.0, 0.5],
                    x_length=5.4,
                    y_length=3.3,
                    axis_config={"color": C_GREY, "stroke_width": 1.4, "include_tip": False},
                )
                axes2.move_to([2.65, 0.05, 0.0])
                c_tr = axes2.plot(lambda x: 0.95 + 1.85 * math.exp(-x / 1200.0), x_range=[0, 5000], color=C_BLUE, stroke_width=2.2)
                c_va_bad = axes2.plot(
                    lambda x: 1.50 + 1.32 * math.exp(-x / 900.0) + 0.000000028 * max(0.0, x - 1800.0) ** 2,
                    x_range=[0, 5000],
                    color=C_RED,
                    stroke_width=2.2,
                )
                c_va_good = axes2.plot(
                    lambda x: 1.44 + 1.38 * math.exp(-x / 1250.0),
                    x_range=[0, 5000],
                    color=C_GREEN,
                    stroke_width=3.0,
                )
                lbl_bad = MathTex(r"\text{no dropout}", font_size=18, color=C_RED).next_to(axes2.c2p(5000, 1.84), UP, buff=0.08)
                lbl_good = MathTex(r"\text{dropout }0.2 \approx 1.48", font_size=19, color=C_GREEN).next_to(axes2.c2p(4200, 1.46), DOWN, buff=0.14)

                self.play(
                    Create(axes2),
                    Create(c_tr),
                    Create(c_va_bad),
                    FadeIn(lbl_bad),
                    run_time=self.cue_time(0.42, lo=0.55, hi=1.10),
                    rate_func=smooth,
                )
                self.play(
                    Create(c_va_good),
                    FadeIn(lbl_good, shift=UP * 0.08),
                    Indicate(full_net, color=C_GREEN, scale_factor=1.05),
                    run_time=self.cue_time(0.88, lo=0.95, hi=2.20, leave=0.25),
                )

        self.finish(tail=0.5)
