"""Track 1 (v11) Part C: Era 3 Sharded Comms, YaRN, Polar Express & NorMuon (Manim CE 0.22.1).

Eight Grant Sanderson 3b1b explainer scenes matching steps/v11.py Part C (c1-c8):
  - Step11C1 (11:c1): reduce_scatter vs all_reduce Sharded Gradient Sync
  - Step11C2 (11:c2): EoS-Aligned Document Packing
  - Step11C3 (11:c3): Sparse Attention Gate
  - Step11C4 (11:c4): Dynamic YaRN Frequency Scaling for Window Extension
  - Step11C5 (11:c5): 1-Token Smear Embedding
  - Step11C6 (11:c6): Polar Express Optimal Polynomial Orthogonalization
  - Step11C7 (11:c7): Backout Skip (2/3-Depth Residual Subtraction)
  - Step11C8 (11:c8): NorMuon, Cautious Weight Decay & Batch-Size Schedule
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
    lerp_hex,
    make_gate_box,
    make_numeric_vector,
    make_vector_column,
)


def _formula_box(
    tex: str,
    color: str = C_TEAL,
    font_size: int = 23,
    pad_x: float = 0.38,
    pad_y: float = 0.22,
    fill_mix: float = 0.12,
    text_color: str | None = None,
) -> VGroup:
    """Sharp-corner 3b1b formula/code callout frame with unified MathTex typography."""
    label = MathTex(tex, font_size=font_size, color=text_color or color)
    box = Rectangle(
        width=label.width + pad_x,
        height=label.height + pad_y,
        fill_color=lerp_hex("#000000", color, fill_mix),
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
    """High-contrast black MathTex on sharp-corner yellow fill."""
    label = MathTex(tex, font_size=font_size, color=BLACK)
    box = Rectangle(
        width=label.width + pad_x,
        height=label.height + pad_y,
        fill_color=C_YELLOW,
        fill_opacity=1.0,
        stroke_color=C_YELLOW,
        stroke_width=1.2,
    )
    label.move_to(box.get_center())
    g = VGroup(box, label)
    g.box = box
    g.label = label
    return g


def _code_panel(lines: list[tuple[str, str]], border_color: str = C_TEAL, font_size: int = 20) -> VGroup:
    """Sharp-corner framed multi-line MathTex code block."""
    items = VGroup(*[MathTex(tex, font_size=font_size, color=col) for tex, col in lines])
    items.arrange(DOWN, aligned_edge=LEFT, buff=0.14)
    frame = Rectangle(
        width=items.width + 0.56,
        height=items.height + 0.38,
        fill_color=lerp_hex("#000000", border_color, 0.09),
        fill_opacity=1.0,
        stroke_color=border_color,
        stroke_width=1.5,
    ).move_to(items)
    g = VGroup(frame, items)
    g.frame = frame
    g.lines = items
    return g


def _speed_bar(
    title_tex: str,
    old_label: str,
    new_label: str,
    old_val: float,
    new_val: float,
    old_color: str = C_RED,
    new_color: str = C_TEAL,
    max_w: float = 4.8,
) -> VGroup:
    """Compact sharp-corner before/after wallclock comparison bars."""
    hdr = MathTex(title_tex, font_size=22, color=C_WHITE)
    w_old = max_w
    w_new = max(0.55, max_w * (new_val / max(old_val, 1e-6)))

    r_old = Rectangle(
        width=w_old,
        height=0.38,
        fill_color=lerp_hex("#000000", old_color, 0.34),
        fill_opacity=1.0,
        stroke_color=old_color,
        stroke_width=1.5,
    )
    r_new = Rectangle(
        width=w_new,
        height=0.38,
        fill_color=lerp_hex("#000000", new_color, 0.42),
        fill_opacity=1.0,
        stroke_color=new_color,
        stroke_width=1.7,
    )
    r_new.next_to(r_old, DOWN, buff=0.16).align_to(r_old, LEFT)

    t_old = MathTex(old_label, font_size=19, color=C_WHITE).next_to(r_old, RIGHT, buff=0.20)
    t_new = MathTex(new_label, font_size=19, color=new_color).next_to(r_new, RIGHT, buff=0.20)

    bars = VGroup(r_old, t_old, r_new, t_new)
    hdr.next_to(bars, UP, buff=0.18).align_to(r_old, LEFT)
    grp = VGroup(hdr, bars)
    grp.r_old = r_old
    grp.r_new = r_new
    return grp


def _tile(
    tex: str,
    color: str = C_BLUE,
    w: float = 0.72,
    h: float = 0.46,
    font_size: int = 20,
    fill_mix: float = 0.24,
    text_color: str = C_WHITE,
    stroke_w: float = 1.4,
) -> VGroup:
    """Sharp-corner single labeled tile."""
    rect = Rectangle(
        width=w,
        height=h,
        fill_color=lerp_hex("#000000", color, fill_mix),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=stroke_w,
    )
    lbl = MathTex(tex, font_size=font_size, color=text_color)
    if lbl.width > w - 0.08:
        lbl.scale_to_fit_width(w - 0.08)
    lbl.move_to(rect.get_center())
    g = VGroup(rect, lbl)
    g.rect = rect
    g.lbl = lbl
    return g


# ===========================================================================
# 11:c1 - reduce_scatter vs all_reduce Sharded Gradient Sync
# ===========================================================================
class Step11C1(BeatScene):
    step_id = "13:c1"
    step_title = "reduce_scatter vs all_reduce Sharded Gradient Sync"

    NARRATION = [
        # Chapter 1: The Redundant All-Reduce Tax
        {
            "id": "c1_1a_hook",
            "narration": "Record twenty four trimmed training time by replacing full gradient all reduce with ZeRO style reduce scatter across all eight GPUs.",
            "pause": 0.25,
        },
        {
            "id": "c1_1b_ring",
            "narration": "In standard distributed data parallel, all reduce sums every gradient shard and broadcasts the complete result back to every single rank.",
            "pause": 0.25,
        },
        {
            "id": "c1_1c_waste",
            "narration": "That forces every GPU to run the exact same optimizer update on the exact same full parameter set, wasting both bandwidth and compute.",
            "pause": 0.35,
        },
        # Chapter 2: ZeRO-Style Reduce-Scatter
        {
            "id": "c1_2a_assign",
            "narration": "Instead, partition the parameters into W equal shards so rank r owns only shard r during the optimizer step.",
            "pause": 0.25,
        },
        {
            "id": "c1_2b_scatter",
            "narration": "With reduce scatter, every GPU sends each gradient slice straight to its owning rank, which averages only its assigned slice across ranks.",
            "pause": 0.25,
        },
        {
            "id": "c1_2c_half",
            "narration": "Skipping the second half of gradient all reduce cuts gradient synchronization traffic cleanly in half.",
            "pause": 0.35,
        },
        # Chapter 3: Parallel Shard Update and All-Gather
        {
            "id": "c1_3a_step",
            "narration": "Now all W GPUs step their disjoint parameter shards in parallel, shrinking per rank optimizer work by a factor of W.",
            "pause": 0.25,
        },
        {
            "id": "c1_3b_gather",
            "narration": "A single weight all gather then shares each updated shard back across the cluster before the next forward pass begins.",
            "pause": 0.25,
        },
        {
            "id": "c1_3c_equiv",
            "narration": "Mathematically, the resulting weight tensor matches naive all reduce bit for bit, so convergence stays completely unchanged.",
            "pause": 0.35,
        },
        # Chapter 4: Code Implementation and Record 24
        {
            "id": "c1_4a_code",
            "narration": "In PyTorch, each rank averages column r of the per rank gradients, updates weights r, and stacks the shards back together.",
            "pause": 0.25,
        },
        {
            "id": "c1_4b_bandwidth",
            "narration": "Notice how gradient sync drops to half volume while the optimizer step and Muon orthogonalization run eight times faster across eight GPUs.",
            "pause": 0.25,
        },
        {
            "id": "c1_4c_impact",
            "narration": "That clean communication refactor pushed Record twenty four from two point nine seven nine minutes down to two point nine six six.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        shard_cols = [C_BLUE, C_TEAL, C_GOLD, C_PURPLE]

        def _make_gpu_col(rank: int, prefix: str = "g", owned_only: bool = False) -> VGroup:
            hdr = MathTex(rf"\text{{GPU }}{rank}", font_size=20, color=C_SILVER)
            tiles = VGroup()
            for s in range(4):
                if owned_only and s != rank:
                    t = _tile(r"\cdot", color=C_DIM, w=1.08, h=0.38, font_size=18, fill_mix=0.06, text_color=C_DIM, stroke_w=0.9)
                else:
                    t = _tile(
                        rf"{prefix}_{{{rank},{s}}}" if not owned_only else rf"\bar{{{prefix}}}_{s}",
                        color=shard_cols[s],
                        w=1.08,
                        h=0.38,
                        font_size=18,
                        fill_mix=0.28 if not owned_only else 0.44,
                    )
                tiles.add(t)
            tiles.arrange(DOWN, buff=0.08)
            frame = Rectangle(
                width=tiles.width + 0.24,
                height=tiles.height + 0.24,
                fill_color=C_CELL_BG,
                fill_opacity=0.65,
                stroke_color=shard_cols[rank] if owned_only else C_DIM,
                stroke_width=1.6 if owned_only else 1.2,
            ).move_to(tiles)
            hdr.next_to(frame, UP, buff=0.12)
            g = VGroup(frame, tiles, hdr)
            g.frame = frame
            g.tiles = tiles
            g.hdr = hdr
            return g

        # -------------------------------------------------------------------
        # CHAPTER 1: The Redundant All-Reduce Tax
        # -------------------------------------------------------------------
        with self.chapter(
            "The Redundant All-Reduce Tax",
            "Standard all_reduce sends full gradients everywhere and duplicates every optimizer step.",
            slug="ch1_allreduce_bottleneck",
        ):
            with self.microbeat("c1_1a_hook"):
                hdr = MathTex(r"\texttt{reduce\_scatter}\;\text{vs}\;\texttt{all\_reduce}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_shape_badge(r"W = 8\text{ GPUs},\; w \in \mathbb{R}^{W \times C \times D}", color=C_GREY, run_time=0.18)

                gpus_ch1 = VGroup(*[_make_gpu_col(r, prefix="g", owned_only=False) for r in range(4)])
                gpus_ch1.arrange(RIGHT, buff=0.75).move_to([0.0, 0.72, 0.0])

                sub_lbl = MathTex(r"\text{Each rank holds all } W \text{ local gradient shards}", font_size=21, color=C_SILVER)
                sub_lbl.next_to(gpus_ch1, DOWN, buff=0.28)

                self.play(
                    LaggedStart(*[FadeIn(g, shift=UP * 0.12) for g in gpus_ch1], lag_ratio=0.14),
                    FadeIn(sub_lbl),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c1_1b_ring"):
                ring_top = VGroup()
                for r in range(3):
                    a1 = Arrow(
                        gpus_ch1[r].frame.get_right() + UP * 0.25,
                        gpus_ch1[r + 1].frame.get_left() + UP * 0.25,
                        buff=0.06,
                        color=C_RED,
                        stroke_width=2.0,
                    )
                    a2 = Arrow(
                        gpus_ch1[r + 1].frame.get_left() + DOWN * 0.25,
                        gpus_ch1[r].frame.get_right() + DOWN * 0.25,
                        buff=0.06,
                        color=C_RED,
                        stroke_width=2.0,
                    )
                    ring_top.add(a1, a2)

                ar_box = _formula_box(
                    r"\texttt{all\_reduce} = \texttt{reduce\_scatter} + \texttt{all\_gather}\quad\left(2\cdot\frac{W-1}{W}\text{ vol}\right)",
                    color=C_RED,
                    font_size=21,
                ).move_to([0.0, -1.65, 0.0])

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in ring_top], lag_ratio=0.08),
                    FadeIn(ar_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("c1_1c_waste"):
                dup_badges = VGroup()
                for r in range(4):
                    b = _formula_box(r"\text{Step all } W", color=C_RED, font_size=16, pad_x=0.16, pad_y=0.10, fill_mix=0.22)
                    b.next_to(gpus_ch1[r].frame, DOWN, buff=0.52)
                    dup_badges.add(b)
                waste_note = MathTex(r"W\times \text{ redundant optimizer work on identical copies}", font_size=21, color=C_RED)
                waste_note.move_to([0.0, -2.55, 0.0])

                self.play(
                    FadeOut(sub_lbl),
                    LaggedStart(*[FadeIn(b, shift=UP * 0.08) for b in dup_badges], lag_ratio=0.10),
                    FadeIn(waste_note),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: ZeRO-Style Reduce-Scatter
        # -------------------------------------------------------------------
        with self.chapter(
            "ZeRO-Style Reduce-Scatter",
            "Each GPU r receives and averages only its assigned 1/W gradient shard.",
            slug="ch2_reduce_scatter",
        ):
            with self.microbeat("c1_2a_assign"):
                ch1_all = VGroup(gpus_ch1, ring_top, ar_box, dup_badges, waste_note)
                hdr2 = MathTex(r"\text{Step 1: }\texttt{reduce\_scatter}\;\text{by Shard Owner}", font_size=32, color=C_TEAL)

                owner_row = VGroup()
                for r in range(4):
                    box = make_gate_box(rf"\text{{GPU }}{r}", rf"\text{{owns shard }}{r}", color=shard_cols[r], width=2.25, height=0.88)
                    owner_row.add(box)
                owner_row.arrange(RIGHT, buff=0.38).move_to([0.0, 1.55, 0.0])

                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch1_all),
                    LaggedStart(*[FadeIn(b, shift=UP * 0.12) for b in owner_row], lag_ratio=0.12),
                    run_time=self.cue_time(0.70, lo=0.32, hi=1.40),
                    rate_func=smooth,
                )

            with self.microbeat("c1_2b_scatter"):
                src_grid = VGroup()
                for r in range(4):
                    row = VGroup(*[
                        _tile(rf"g_{{{r},{s}}}", color=shard_cols[s], w=0.82, h=0.34, font_size=17, fill_mix=0.22)
                        for s in range(4)
                    ]).arrange(RIGHT, buff=0.10)
                    r_lbl = MathTex(rf"r={r}", font_size=18, color=C_SILVER).next_to(row, LEFT, buff=0.16)
                    src_grid.add(VGroup(r_lbl, row))
                src_grid.arrange(DOWN, buff=0.10).move_to([-2.95, -0.50, 0.0])

                mean_arr = Arrow([-0.65, -0.50, 0.0], [0.65, -0.50, 0.0], buff=0.05, color=C_TEAL, stroke_width=2.6)
                arr_lbl = MathTex(r"\texttt{mean(dim=0)}", font_size=18, color=C_TEAL).next_to(mean_arr, UP, buff=0.10)

                dst_gpus = VGroup()
                for s in range(4):
                    t = _tile(rf"\bar{{g}}_{s}", color=shard_cols[s], w=1.05, h=0.40, font_size=19, fill_mix=0.45)
                    lbl = MathTex(rf"\text{{GPU }}{s}", font_size=18, color=shard_cols[s]).next_to(t, RIGHT, buff=0.16)
                    dst_gpus.add(VGroup(t, lbl))
                dst_gpus.arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([2.55, -0.50, 0.0])

                self.play(
                    FadeIn(src_grid, shift=RIGHT * 0.10),
                    GrowArrow(mean_arr),
                    FadeIn(arr_lbl),
                    LaggedStart(*[FadeIn(d, shift=LEFT * 0.10) for d in dst_gpus], lag_ratio=0.12),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.60),
                    rate_func=smooth,
                )

            with self.microbeat("c1_2c_half"):
                pill_half = _yellow_pill(r"\text{Gradient sync cut by } 2\times\;(\text{ratio} = 0.5)", font_size=21)
                pill_half.move_to([0.0, -2.35, 0.0])
                col_hl = SurroundingRectangle(
                    VGroup(*[src_grid[r][1][1] for r in range(4)]),
                    color=C_TEAL,
                    buff=0.05,
                    stroke_width=2.0,
                )

                self.play(
                    Create(col_hl),
                    FadeIn(pill_half, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Parallel Shard Update and All-Gather
        # -------------------------------------------------------------------
        with self.chapter(
            "Parallel Shard Update and All-Gather",
            "Each GPU updates 1/W of the weights in parallel, then all_gathers updated shards.",
            slug="ch3_sharded_update",
        ):
            with self.microbeat("c1_3a_step"):
                ch2_all = VGroup(owner_row, src_grid, mean_arr, arr_lbl, dst_gpus, pill_half, col_hl)
                hdr3 = MathTex(r"\text{Step 2: Local Update } + \texttt{all\_gather}", font_size=32, color=C_GOLD)

                sharded_cols = VGroup(*[_make_gpu_col(r, prefix="g", owned_only=True) for r in range(4)])
                sharded_cols.arrange(RIGHT, buff=0.75).move_to([0.0, 0.85, 0.0])

                upd_eq = _formula_box(
                    r"w_r^{\text{new}} = w_r - \eta\,\bar{g}_r\quad\text{(parallel across } r = 0,\dots,W-1\text{)}",
                    color=C_GOLD,
                    font_size=22,
                ).move_to([0.0, -1.15, 0.0])

                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch2_all),
                    LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in sharded_cols], lag_ratio=0.12),
                    FadeIn(upd_eq, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c1_3b_gather"):
                gather_arrows = VGroup()
                for r in range(3):
                    a = Arrow(
                        sharded_cols[r].frame.get_right(),
                        sharded_cols[r + 1].frame.get_left(),
                        buff=0.06,
                        color=C_GREEN,
                        stroke_width=2.2,
                    )
                    gather_arrows.add(a)

                rebuilt = VGroup(*[
                    _tile(rf"w_{s}^{{\text{{new}}}}", color=shard_cols[s], w=1.25, h=0.46, font_size=20, fill_mix=0.42)
                    for s in range(4)
                ]).arrange(RIGHT, buff=0.14).move_to([0.0, -2.18, 0.0])
                reb_lbl = MathTex(r"\texttt{all\_gather}\to", font_size=22, color=C_GREEN).next_to(rebuilt, LEFT, buff=0.22)

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in gather_arrows], lag_ratio=0.12),
                    FadeIn(reb_lbl),
                    LaggedStart(*[FadeIn(t, shift=UP * 0.08) for t in rebuilt], lag_ratio=0.12),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c1_3c_equiv"):
                equiv = _formula_box(
                    r"\max |w_{\text{RS+AG}} - w_{\text{AR}}| < 10^{-6}\quad\text{(exact match)}",
                    color=C_GREEN,
                    font_size=21,
                ).move_to([0.0, -2.90, 0.0])
                self.play(
                    FadeIn(equiv, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.35),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Code Implementation and Record 24
        # -------------------------------------------------------------------
        with self.chapter(
            "Code Implementation and Record 24",
            "Clean sharded step matches all_reduce exactly while cutting sync traffic in half.",
            slug="ch4_code_impact",
        ):
            with self.microbeat("c1_4a_code"):
                ch3_all = VGroup(sharded_cols, upd_eq, gather_arrows, rebuilt, reb_lbl, equiv)
                hdr4 = MathTex(r"\texttt{reduce\_scatter\_step}\;\text{and Record \#24}", font_size=32, color=C_TEAL)

                code_blk = _code_panel(
                    [
                        (r"\texttt{for r in range(W):}", C_SILVER),
                        (r"\quad\texttt{shard\_g = grads\_per\_rank[:, r].mean(dim=0)}", C_TEAL),
                        (r"\quad\texttt{shards.append(weights[r] - lr * shard\_g)}", C_GOLD),
                        (r"\texttt{updated = torch.stack(shards, dim=0)}", C_GREEN),
                        (r"\texttt{return updated, 0.5}", C_BLUE),
                    ],
                    border_color=C_TEAL,
                    font_size=20,
                ).move_to([0.0, 1.35, 0.0])

                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch3_all),
                    FadeIn(code_blk.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.08) for ln in code_blk.lines], lag_ratio=0.14),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c1_4b_bandwidth"):
                bw_bar = _speed_bar(
                    r"\text{Gradient Sync Traffic per Step}",
                    r"2.0\times\;\texttt{all\_reduce}",
                    r"1.0\times\;\texttt{reduce\_scatter}\;(-50\%)",
                    2.0,
                    1.0,
                    old_color=C_RED,
                    new_color=C_GOLD,
                    max_w=4.4,
                ).move_to([-0.55, -0.58, 0.0])

                self.play(
                    FadeIn(bw_bar, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

            with self.microbeat("c1_4c_impact"):
                speed = _speed_bar(
                    r"\text{Record \#24 Wallclock (8}\times\text{H100)}",
                    r"2.979\text{m (full all\_reduce)}",
                    r"2.966\text{m (reduce\_scatter)}",
                    2.979,
                    2.966,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=4.4,
                ).move_to([-0.55, -2.25, 0.0])

                self.play(
                    FadeIn(speed, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:c2 - EoS-Aligned Document Packing
# ===========================================================================
class Step11C2(BeatScene):
    step_id = "13:c2"
    step_title = "EoS-Aligned Document Packing"

    NARRATION = [
        # Chapter 1: The Orphan Prefix Problem
        {
            "id": "c2_1a_stream",
            "narration": "Record twenty six shaved another thirty three milliseconds per step by starting every training sequence cleanly on a document boundary.",
            "pause": 0.25,
        },
        {
            "id": "c2_1b_naive",
            "narration": "When a loader slices a flat token stream at fixed intervals, most rows land blindly in the middle of an unrelated document.",
            "pause": 0.25,
        },
        {
            "id": "c2_1c_waste",
            "narration": "Those leading orphan tokens have no preceding context, so the model wastes gradient signal predicting fragments it cannot possibly infer.",
            "pause": 0.35,
        },
        # Chapter 2: Scanning EoS Start Offsets
        {
            "id": "c2_2a_mask",
            "narration": "Instead, we scan the token stream for every end of sequence marker, shown here as zero.",
            "pause": 0.25,
        },
        {
            "id": "c2_2b_nonzero",
            "narration": "Calling nonzero extracts the exact boundary indices three, eight, twelve, and seventeen where fresh documents begin.",
            "pause": 0.25,
        },
        {
            "id": "c2_2c_guard",
            "narration": "We also verify that each candidate offset plus sequence length T stays inside the stream before accepting it.",
            "pause": 0.35,
        },
        # Chapter 3: Packing Clean Length-T Slices
        {
            "id": "c2_3a_row0",
            "narration": "Starting at offset three extracts the first length five slice beginning cleanly on zero followed by tokens one through four.",
            "pause": 0.25,
        },
        {
            "id": "c2_3b_row12",
            "narration": "Advancing to offsets eight and twelve extracts the next two aligned slices without a single truncated prefix.",
            "pause": 0.25,
        },
        {
            "id": "c2_3c_stack",
            "narration": "Stacking these slices forms a batch of shape B by T where every single row begins on an end of sequence token.",
            "pause": 0.35,
        },
        # Chapter 4: Implementation and Record 26
        {
            "id": "c2_4a_code",
            "narration": "The entire packer takes eight lines of PyTorch, finding boundaries, checking stream length, slicing T tokens, and stacking.",
            "pause": 0.25,
        },
        {
            "id": "c2_4b_flex",
            "narration": "Paired with FlexAttention document masks, every sequence now delivers clean full context tokens right from position zero.",
            "pause": 0.25,
        },
        {
            "id": "c2_4c_impact",
            "narration": "Eliminating orphan prefix waste dropped Record twenty six from two point eight nine six minutes down to two point eight six three.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        stream_vals = [9, 8, 7, 0, 1, 2, 3, 4, 0, 5, 6, 7, 0, 8, 9, 10, 11, 0]
        doc_colors = [
            C_RED, C_RED, C_RED,
            C_YELLOW, C_BLUE, C_BLUE, C_BLUE, C_BLUE,
            C_YELLOW, C_TEAL, C_TEAL, C_TEAL,
            C_YELLOW, C_PURPLE, C_PURPLE, C_PURPLE, C_PURPLE,
            C_YELLOW,
        ]

        def _make_tape(y_pos: float) -> tuple[VGroup, VGroup]:
            tiles = VGroup()
            idxs = VGroup()
            for i, val in enumerate(stream_vals):
                is_eos = val == 0
                col = doc_colors[i]
                t = _tile(
                    str(val),
                    color=col,
                    w=0.58,
                    h=0.46,
                    font_size=19,
                    fill_mix=0.92 if is_eos else 0.24,
                    text_color=BLACK if is_eos else C_WHITE,
                    stroke_w=1.6 if is_eos else 1.2,
                )
                tiles.add(t)
            tiles.arrange(RIGHT, buff=0.06).move_to([0.0, y_pos, 0.0])
            for i, t in enumerate(tiles):
                idx = MathTex(str(i), font_size=14, color=C_YELLOW if stream_vals[i] == 0 else C_GREY)
                idx.next_to(t, UP, buff=0.08)
                idxs.add(idx)
            return tiles, idxs

        # -------------------------------------------------------------------
        # CHAPTER 1: The Orphan Prefix Problem
        # -------------------------------------------------------------------
        with self.chapter(
            "The Orphan Prefix Problem",
            "Fixed-stride slicing starts sequences mid-document, wasting early tokens.",
            slug="ch1_naive_slice",
        ):
            with self.microbeat("c2_1a_stream"):
                hdr = MathTex(r"\text{EoS-Aligned Document Packing}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_shape_badge(r"\texttt{eos\_id}=0,\; B=3,\; T=5", color=C_GREY, run_time=0.18)

                tape, tape_idxs = _make_tape(1.30)
                eos_leg = _yellow_pill(r"0 = \texttt{EoS/BoS}", font_size=18).move_to([-4.2, 2.22, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(t, shift=UP * 0.08) for t in tape], lag_ratio=0.03),
                    FadeIn(tape_idxs),
                    FadeIn(eos_leg),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c2_1b_naive"):
                cut0 = SurroundingRectangle(VGroup(*tape[0:5]), color=C_RED, buff=0.05, stroke_width=2.0)
                cut1 = SurroundingRectangle(VGroup(*tape[5:10]), color=C_RED, buff=0.05, stroke_width=2.0)
                cut2 = SurroundingRectangle(VGroup(*tape[10:15]), color=C_RED, buff=0.05, stroke_width=2.0)
                cuts = VGroup(cut0, cut1, cut2)

                c_lbls = VGroup(
                    MathTex(r"\text{slice }[0:5]", font_size=17, color=C_RED).next_to(cut0, DOWN, buff=0.12),
                    MathTex(r"\text{slice }[5:10]", font_size=17, color=C_RED).next_to(cut1, DOWN, buff=0.12),
                    MathTex(r"\text{slice }[10:15]", font_size=17, color=C_RED).next_to(cut2, DOWN, buff=0.12),
                )

                self.play(
                    LaggedStart(*[Create(c) for c in cuts], lag_ratio=0.18),
                    FadeIn(c_lbls),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("c2_1c_waste"):
                orphan_box = _formula_box(
                    r"\text{Orphan prefixes: } [9,8,7],\; [2,3,4],\; [6,7] \implies \text{missing prior context!}",
                    color=C_RED,
                    font_size=21,
                ).move_to([0.0, -1.20, 0.0])

                waste_note = MathTex(
                    r"\text{Model spends early steps guessing truncated mid-document fragments}",
                    font_size=20,
                    color=C_SILVER,
                ).move_to([0.0, -2.15, 0.0])

                self.play(
                    FadeIn(orphan_box, shift=UP * 0.10),
                    FadeIn(waste_note),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Scanning EoS Start Offsets
        # -------------------------------------------------------------------
        with self.chapter(
            "Scanning EoS Start Offsets",
            "Locate every eos_id index and verify start + T <= len(stream).",
            slug="ch2_eos_scan",
        ):
            with self.microbeat("c2_2a_mask"):
                hdr2 = MathTex(r"\text{Find Boundaries: }\texttt{stream == eos\_id}", font_size=32, color=C_YELLOW)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))

                mask_tiles = VGroup()
                for i, val in enumerate(stream_vals):
                    hit = val == 0
                    m = _tile(
                        r"1" if hit else r"0",
                        color=C_YELLOW if hit else C_DIM,
                        w=0.58,
                        h=0.36,
                        font_size=17,
                        fill_mix=0.90 if hit else 0.08,
                        text_color=BLACK if hit else C_DIM,
                        stroke_w=1.4 if hit else 0.8,
                    )
                    m.next_to(tape[i], DOWN, buff=0.38)
                    mask_tiles.add(m)
                mask_lbl = MathTex(r"\texttt{mask}", font_size=17, color=C_YELLOW).next_to(mask_tiles, LEFT, buff=0.14)

                self.play(
                    FadeOut(VGroup(cuts, c_lbls, orphan_box, waste_note)),
                    FadeIn(mask_lbl),
                    LaggedStart(*[FadeIn(m, shift=DOWN * 0.06) for m in mask_tiles], lag_ratio=0.025),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c2_2b_nonzero"):
                eos_indices = [3, 8, 12, 17]
                arrows = VGroup()
                idx_boxes = VGroup()
                for k, pos in enumerate(eos_indices):
                    b = _yellow_pill(rf"\text{{idx }} {pos}", font_size=19, pad_x=0.26, pad_y=0.14)
                    idx_boxes.add(b)
                idx_boxes.arrange(RIGHT, buff=0.45).move_to([0.0, -1.05, 0.0])
                for k, pos in enumerate(eos_indices):
                    a = Arrow(mask_tiles[pos].get_bottom(), idx_boxes[k].get_top(), buff=0.06, color=C_YELLOW, stroke_width=1.8)
                    arrows.add(a)

                pos_lbl = MathTex(r"\texttt{eos\_pos} =", font_size=22, color=C_YELLOW).next_to(idx_boxes, LEFT, buff=0.22)

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.14),
                    FadeIn(pos_lbl),
                    LaggedStart(*[FadeIn(b, shift=UP * 0.08) for b in idx_boxes], lag_ratio=0.14),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c2_2c_guard"):
                guard_box = _formula_box(
                    r"\text{Valid start iff }\texttt{start} + T \le \texttt{len(stream)}\quad(17 + 5 = 22 > 18 \Rightarrow \text{skip})",
                    color=C_TEAL,
                    font_size=20,
                ).move_to([0.0, -2.20, 0.0])

                skip_x = Line(
                    idx_boxes[3].get_corner(UL),
                    idx_boxes[3].get_corner(DOWN + RIGHT),
                    color=C_RED,
                    stroke_width=3.0,
                )

                self.play(
                    Create(skip_x),
                    FadeIn(guard_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Packing Clean Length-T Slices
        # -------------------------------------------------------------------
        with self.chapter(
            "Packing Clean Length-T Slices",
            "Slice B contiguous length-T windows starting strictly at eos_pos entries.",
            slug="ch3_aligned_pack",
        ):
            def _make_batch_row(start: int, row_idx: int, col: str) -> VGroup:
                vals = stream_vals[start : start + 5]
                cells = VGroup()
                for j, v in enumerate(vals):
                    is_e = v == 0
                    cells.add(
                        _tile(
                            str(v),
                            color=C_YELLOW if is_e else col,
                            w=0.68,
                            h=0.44,
                            font_size=20,
                            fill_mix=0.92 if is_e else 0.28,
                            text_color=BLACK if is_e else C_WHITE,
                        )
                    )
                cells.arrange(RIGHT, buff=0.06)
                lbl = MathTex(rf"\text{{seq }}_{row_idx}\;[{start}:{start+5}]", font_size=18, color=col).next_to(cells, LEFT, buff=0.22)
                return VGroup(lbl, cells)

            with self.microbeat("c2_3a_row0"):
                hdr3 = MathTex(r"\text{Pack Aligned Slices: } (B, T) = (3, 5)", font_size=32, color=C_GREEN)
                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))

                win0 = SurroundingRectangle(VGroup(*tape[3:8]), color=C_BLUE, buff=0.05, stroke_width=2.2)
                row0 = _make_batch_row(3, 0, C_BLUE).move_to([0.0, -0.35, 0.0])

                self.play(
                    FadeOut(VGroup(mask_tiles, mask_lbl, arrows, idx_boxes, pos_lbl, guard_box, skip_x)),
                    Create(win0),
                    FadeIn(row0, shift=DOWN * 0.14),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c2_3b_row12"):
                win1 = SurroundingRectangle(VGroup(*tape[8:13]), color=C_TEAL, buff=0.05, stroke_width=2.2)
                win2 = SurroundingRectangle(VGroup(*tape[12:17]), color=C_PURPLE, buff=0.05, stroke_width=2.2)
                row1 = _make_batch_row(8, 1, C_TEAL).next_to(row0, DOWN, buff=0.14).align_to(row0, RIGHT)
                row2 = _make_batch_row(12, 2, C_PURPLE).next_to(row1, DOWN, buff=0.14).align_to(row0, RIGHT)

                self.play(
                    Create(win1),
                    Create(win2),
                    FadeIn(row1, shift=DOWN * 0.12),
                    FadeIn(row2, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("c2_3c_stack"):
                col0_hl = SurroundingRectangle(
                    VGroup(row0[1][0], row1[1][0], row2[1][0]),
                    color=C_GREEN,
                    buff=0.07,
                    stroke_width=2.6,
                )
                clean_note = _formula_box(
                    r"\texttt{(batch[:, 0] == eos\_id).all()} = \texttt{True}\quad\text{(zero orphan prefixes)}",
                    color=C_GREEN,
                    font_size=20,
                ).move_to([0.0, -2.52, 0.0])

                self.play(
                    Create(col0_hl),
                    FadeIn(clean_note, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Implementation and Record 26
        # -------------------------------------------------------------------
        with self.chapter(
            "Implementation and Record 26",
            "Eight lines of PyTorch remove prefix waste and accelerate convergence.",
            slug="ch4_code_impact",
        ):
            with self.microbeat("c2_4a_code"):
                ch3_all = VGroup(tape, tape_idxs, eos_leg, win0, win1, win2, row0, row1, row2, col0_hl, clean_note)
                hdr4 = MathTex(r"\texttt{pack\_eos\_aligned}\;\text{and Record \#26}", font_size=32, color=C_TEAL)

                code_blk = _code_panel(
                    [
                        (r"\texttt{eos\_pos = (stream == eos\_id).nonzero().flatten().tolist()}", C_YELLOW),
                        (r"\texttt{for \_ in range(B):}", C_SILVER),
                        (r"\quad\texttt{while eos\_pos[cur] + T > stream.size(0): cur += 1}", C_GOLD),
                        (r"\quad\texttt{seqs.append(stream[start : start + T]); cur += 1}", C_TEAL),
                        (r"\texttt{return torch.stack(seqs, dim=0)}", C_GREEN),
                    ],
                    border_color=C_TEAL,
                    font_size=19,
                ).move_to([0.0, 1.38, 0.0])

                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch3_all),
                    FadeIn(code_blk.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.08) for ln in code_blk.lines], lag_ratio=0.14),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c2_4b_flex"):
                syn = _formula_box(
                    r"\text{EoS-Aligned Packing} + \text{FlexAttention Doc Mask} \implies 100\%\text{ clean tokens}",
                    color=C_BLUE,
                    font_size=21,
                ).move_to([0.0, -0.55, 0.0])
                self.play(
                    FadeIn(syn, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

            with self.microbeat("c2_4c_impact"):
                speed = _speed_bar(
                    r"\text{Record \#26 Wallclock (8}\times\text{H100)}",
                    r"2.896\text{m (fixed-stride stream)}",
                    r"2.863\text{m (EoS-aligned pack)}",
                    2.896,
                    2.863,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=4.4,
                ).move_to([-0.55, -2.10, 0.0])

                self.play(
                    FadeIn(speed, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:c3 - Sparse Attention Gate
# ===========================================================================
class Step11C3(BeatScene):
    step_id = "13:c3"
    step_title = "Sparse Attention Gate"

    NARRATION = [
        # Chapter 1: Why Softmax Forces Attention Sinks
        {
            "id": "c3_1a_softmax",
            "narration": "Record twenty eight introduced a tiny per head sparse attention gate that lets heads turn off cleanly.",
            "pause": 0.25,
        },
        {
            "id": "c3_1b_sink",
            "narration": "Because softmax weights must always sum to one, an idle head is forced to dump mass onto token zero as an attention sink.",
            "pause": 0.25,
        },
        {
            "id": "c3_1c_idea",
            "narration": "Adding a learned sigmoid valve after attention lets each head output zero directly without hijacking the first token.",
            "pause": 0.35,
        },
        # Chapter 2: Reading Just the First k Channels
        {
            "id": "c3_2a_slice",
            "narration": "To keep the gate nearly free, we slice only the first k channels of the residual vector x instead of the full hidden width.",
            "pause": 0.25,
        },
        {
            "id": "c3_2b_linear",
            "narration": "A miniature linear layer maps those k channels into one scalar logit per attention head.",
            "pause": 0.25,
        },
        {
            "id": "c3_2c_sigmoid",
            "narration": "Passing the logits through sigmoid squashes each head gate into the interval zero to one, switching unneeded heads smoothly off.",
            "pause": 0.35,
        },
        # Chapter 3: Broadcasting Across Head Dimension
        {
            "id": "c3_3a_unsqueeze",
            "narration": "Unsqueezing a trailing dimension turns the gate tensor into shape B by T by H by one so it broadcasts across head channels.",
            "pause": 0.25,
        },
        {
            "id": "c3_3b_scale",
            "narration": "Multiplying y by the gate leaves active heads at full strength while silencing inactive heads cleanly to zero.",
            "pause": 0.25,
        },
        {
            "id": "c3_3c_extremes",
            "narration": "A strongly negative bias suppresses head output below one part in a million, while a positive bias passes the head through untouched.",
            "pause": 0.35,
        },
        # Chapter 4: Two-Line Code and Record 28
        {
            "id": "c3_4a_code",
            "narration": "The entire sparse attention gate fits in just two lines of PyTorch right after scaled dot product attention.",
            "pause": 0.25,
        },
        {
            "id": "c3_4b_cost",
            "narration": "With k equal to twelve and H heads, each layer adds only a few dozen weights and zero attention matrix overhead.",
            "pause": 0.25,
        },
        {
            "id": "c3_4c_impact",
            "narration": "Freeing heads from sink duty improved representation quality and moved Record twenty eight down to two point eight one two minutes.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Why Softmax Forces Attention Sinks
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Softmax Forces Attention Sinks",
            "Softmax rows sum to 1, forcing idle heads to dump weight onto token 0.",
            slug="ch1_sink_problem",
        ):
            with self.microbeat("c3_1a_softmax"):
                hdr = MathTex(r"\text{Sparse Attention Gate}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_shape_badge(r"y \in \mathbb{R}^{B \times T \times H \times d_h}", color=C_GREY, run_time=0.18)

                ax_s = Axes(
                    x_range=[-0.5, 5.5, 1],
                    y_range=[0.0, 1.15, 0.5],
                    x_length=5.6,
                    y_length=2.4,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                ).move_to([-2.1, -0.15, 0.0])
                y_lbl = MathTex(r"\text{softmax } \alpha_j", font_size=19, color=C_SILVER).next_to(ax_s.y_axis, UP, buff=0.10)
                sum_eq = MathTex(r"\sum_{j=0}^{5} \alpha_j = 1.00", font_size=22, color=C_YELLOW).move_to([3.1, 1.35, 0.0])

                self.play(
                    Create(ax_s),
                    FadeIn(y_lbl),
                    FadeIn(sum_eq),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.40),
                    rate_func=smooth,
                )

            with self.microbeat("c3_1b_sink"):
                weights = [0.91, 0.02, 0.02, 0.01, 0.02, 0.02]
                bars = VGroup()
                t_lbls = VGroup()
                for j, w in enumerate(weights):
                    col = C_RED if j == 0 else C_BLUE
                    p0 = ax_s.c2p(j, 0)
                    p1 = ax_s.c2p(j, w)
                    h_bar = max(0.06, p1[1] - p0[1])
                    r = Rectangle(
                        width=0.56,
                        height=h_bar,
                        fill_color=lerp_hex("#000000", col, 0.55 if j == 0 else 0.35),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.6,
                    )
                    r.move_to([p0[0], p0[1] + h_bar / 2.0, 0.0])
                    bars.add(r)
                    tl = MathTex(rf"t_{j}", font_size=17, color=C_RED if j == 0 else C_SILVER).next_to(r, DOWN, buff=0.10)
                    t_lbls.add(tl)

                sink_tag = _formula_box(r"\text{Attention Sink } (0.91)", color=C_RED, font_size=19).next_to(bars[0], UP, buff=0.16)
                self.play(
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.08),
                    FadeIn(t_lbls),
                    FadeIn(sink_tag, shift=DOWN * 0.08),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("c3_1c_idea"):
                valve = _formula_box(
                    r"y_{\text{out}} = y \odot \sigma(W_g x_{[:k]}) \in \text{can mute to } 0!",
                    color=C_TEAL,
                    font_size=21,
                ).move_to([2.95, -0.35, 0.0])
                note = MathTex(r"\text{Per-head valve breaks the } \sum=1 \text{ trap}", font_size=19, color=C_TEAL)
                note.next_to(valve, DOWN, buff=0.22)

                self.play(
                    FadeIn(valve, shift=LEFT * 0.12),
                    FadeIn(note),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Reading Just the First k Channels
        # -------------------------------------------------------------------
        with self.chapter(
            "Reading Just the First k Channels",
            "Project only x[..., :k] through Linear(k, H) and sigmoid.",
            slug="ch2_cheap_proj",
        ):
            with self.microbeat("c3_2a_slice"):
                ch1_all = VGroup(ax_s, y_lbl, sum_eq, bars, t_lbls, sink_tag, valve, note)
                hdr2 = MathTex(r"\text{Cheap Gate: } g = \sigma\!\left(\texttt{gate\_proj}(x_{[\dots,:k]})\right)", font_size=31, color=C_TEAL)

                k_block = Rectangle(
                    width=2.10,
                    height=0.58,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.36),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.8,
                )
                rest_block = Rectangle(
                    width=3.50,
                    height=0.58,
                    fill_color=lerp_hex("#000000", C_DIM, 0.18),
                    fill_opacity=1.0,
                    stroke_color=C_DIM,
                    stroke_width=1.2,
                )
                x_bar = VGroup(k_block, rest_block).arrange(RIGHT, buff=0.04).move_to([-2.15, 1.55, 0.0])
                k_txt = MathTex(r"x_{[:k]}\;(k=12)", font_size=19, color=C_WHITE).move_to(k_block)
                r_txt = MathTex(r"x_{[k:D]}\;\text{(untouched)}", font_size=18, color=C_GREY).move_to(rest_block)
                x_lbl = MathTex(r"x_t \in \mathbb{R}^{D}", font_size=21, color=C_SILVER).next_to(x_bar, LEFT, buff=0.18)

                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch1_all),
                    FadeIn(x_bar, k_txt, r_txt, x_lbl, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.40),
                    rate_func=smooth,
                )

            with self.microbeat("c3_2b_linear"):
                arr_down = Arrow(k_block.get_bottom(), k_block.get_bottom() + DOWN * 0.72, buff=0.05, color=C_TEAL, stroke_width=2.2)
                lin_box = make_gate_box(r"\texttt{Linear}(k, H)", r"12 \times 4 = 48\text{ wts}", color=C_GOLD, width=2.75, height=0.88)
                lin_box.next_to(arr_down, DOWN, buff=0.06)

                logits_vec = make_numeric_vector(
                    [4.20, -5.10, 0.80, -6.00],
                    color=C_GOLD,
                    cell_w=0.86,
                    cell_h=0.38,
                    font_size=19,
                    label_tex=r"\text{logits } (H=4)",
                    label_dir=DOWN,
                ).move_to([-0.20, -0.55, 0.0])
                arr_to_log = Arrow(lin_box.get_right(), logits_vec.get_left(), buff=0.12, color=C_GOLD, stroke_width=2.2)

                self.play(
                    GrowArrow(arr_down),
                    FadeIn(lin_box, shift=DOWN * 0.08),
                    GrowArrow(arr_to_log),
                    FadeIn(logits_vec, shift=RIGHT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c3_2c_sigmoid"):
                ax_sig = Axes(
                    x_range=[-7, 7, 3.5],
                    y_range=[0.0, 1.15, 0.5],
                    x_length=3.6,
                    y_length=2.1,
                    axis_config={"color": C_GREY, "stroke_width": 1.4, "include_tip": False},
                ).move_to([3.55, -0.45, 0.0])
                sig_curve = ax_sig.plot(lambda z: 1.0 / (1.0 + math.exp(-z)), x_range=[-6.8, 6.8], color=C_TEAL, stroke_width=2.6)
                sig_lbl = MathTex(r"\sigma(z)", font_size=21, color=C_TEAL).next_to(ax_sig, UP, buff=0.10)

                z_vals = [4.20, -5.10, 0.80, -6.00]
                g_vals = [1.0 / (1.0 + math.exp(-z)) for z in z_vals]
                dots = VGroup(*[
                    Dot(ax_sig.c2p(z, g), color=C_GREEN if g > 0.5 else C_RED, radius=0.07)
                    for z, g in zip(z_vals, g_vals)
                ])
                arr_sig = Arrow(logits_vec.get_right(), ax_sig.get_left(), buff=0.12, color=C_TEAL, stroke_width=2.2)

                self.play(
                    GrowArrow(arr_sig),
                    Create(ax_sig),
                    Create(sig_curve),
                    FadeIn(sig_lbl),
                    LaggedStart(*[FadeIn(d, scale=1.4) for d in dots], lag_ratio=0.12),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.55),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Broadcasting Across Head Dimension
        # -------------------------------------------------------------------
        with self.chapter(
            "Broadcasting Across Head Dimension",
            "gate.unsqueeze(-1) scales each head vector cleanly from 0 to 1.",
            slug="ch3_broadcast_mul",
        ):
            with self.microbeat("c3_3a_unsqueeze"):
                ch2_all = VGroup(x_bar, k_txt, r_txt, x_lbl, arr_down, lin_box, arr_to_log, logits_vec, arr_sig, ax_sig, sig_curve, sig_lbl, dots)
                hdr3 = MathTex(r"\text{Broadcast Multiply: } y \odot \texttt{gate.unsqueeze(-1)}", font_size=31, color=C_GOLD)

                g_vec = make_numeric_vector(
                    [0.99, 0.01, 0.69, 0.00],
                    color=C_TEAL,
                    cell_w=0.80,
                    cell_h=0.44,
                    font_size=19,
                    label_tex=r"(B,T,H,1)",
                    label_dir=DOWN,
                    fmt=".2f",
                ).move_to([-4.25, 0.35, 0.0])

                times_sym = MathTex(r"\odot", font_size=34, color=C_YELLOW).move_to([-2.95, 0.55, 0.0])

                y_rows = VGroup()
                head_vals = [
                    [0.82, -0.45, 0.61, 0.34],
                    [0.55, 0.72, -0.60, 0.41],
                    [-0.40, 0.88, 0.25, -0.52],
                    [0.64, -0.33, 0.78, -0.19],
                ]
                for h_i, vals in enumerate(head_vals):
                    row = make_vector_column(vals, color=C_BLUE, cell_w=0.42, cell_h=0.34, gap=0.05, horizontal=True, show_brackets=True)
                    hl = MathTex(rf"h_{h_i}", font_size=18, color=C_SILVER).next_to(row, LEFT, buff=0.14)
                    y_rows.add(VGroup(hl, row))
                y_rows.arrange(DOWN, buff=0.14).move_to([-0.85, 0.55, 0.0])
                y_sub = MathTex(r"y \in (B,T,H,d_h)", font_size=20, color=C_BLUE).next_to(y_rows, DOWN, buff=0.22)

                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch2_all),
                    FadeIn(g_vec, times_sym, y_rows, y_sub, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c3_3b_scale"):
                eq_arr = Arrow([0.85, 0.55, 0.0], [1.85, 0.55, 0.0], buff=0.05, color=C_GREEN, stroke_width=2.4)
                gates = [0.99, 0.01, 0.69, 0.00]
                out_rows = VGroup()
                for h_i, (vals, gv) in enumerate(zip(head_vals, gates)):
                    scaled = [v * gv for v in vals]
                    col = C_GREEN if gv > 0.5 else C_DIM
                    row = make_vector_column(
                        [v if gv > 0.05 else 0.01 for v in scaled],
                        color=col,
                        cell_w=0.42,
                        cell_h=0.34,
                        gap=0.05,
                        horizontal=True,
                        show_brackets=True,
                    )
                    tag = MathTex(
                        r"\text{active}" if gv > 0.5 else r"\text{muted }\approx 0",
                        font_size=17,
                        color=C_GREEN if gv > 0.5 else C_RED,
                    ).next_to(row, RIGHT, buff=0.16)
                    out_rows.add(VGroup(row, tag))
                out_rows.arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([3.85, 0.55, 0.0])

                self.play(
                    GrowArrow(eq_arr),
                    LaggedStart(*[FadeIn(r, shift=LEFT * 0.10) for r in out_rows], lag_ratio=0.12),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c3_3c_extremes"):
                ext_l = _formula_box(r"b = -20 \implies \sigma(-20) < 10^{-6}\;(\text{clean off})", color=C_RED, font_size=19)
                ext_r = _formula_box(r"b = +20 \implies \sigma(+20) = 1.0\;(\text{exact } y)", color=C_GREEN, font_size=19)
                exts = VGroup(ext_l, ext_r).arrange(RIGHT, buff=0.45).move_to([0.0, -2.05, 0.0])

                self.play(
                    FadeIn(exts, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Two-Line Code and Record 28
        # -------------------------------------------------------------------
        with self.chapter(
            "Two-Line Code and Record 28",
            "Minimal parameters, zero extra attention FLOPs, cleaner representations.",
            slug="ch4_code_impact",
        ):
            with self.microbeat("c3_4a_code"):
                ch3_all = VGroup(g_vec, times_sym, y_rows, y_sub, eq_arr, out_rows, exts)
                hdr4 = MathTex(r"\texttt{apply\_sparse\_attn\_gate}\;\text{and Record \#28}", font_size=32, color=C_TEAL)

                code_blk = _code_panel(
                    [
                        (r"\texttt{def apply\_sparse\_attn\_gate(y, x, gate\_proj):}", C_SILVER),
                        (r"\quad\texttt{gate = torch.sigmoid(gate\_proj(x[..., :gate\_proj.in\_features]))}", C_TEAL),
                        (r"\quad\texttt{return y * gate.unsqueeze(-1)}", C_GREEN),
                    ],
                    border_color=C_TEAL,
                    font_size=19,
                ).move_to([0.0, 1.48, 0.0])

                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch3_all),
                    FadeIn(code_blk.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.08) for ln in code_blk.lines], lag_ratio=0.16),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c3_4b_cost"):
                pill = _yellow_pill(r"k \cdot H \text{ weights per layer}\;(\approx 0.001\% \text{ of params})", font_size=20)
                pill.move_to([0.0, -0.35, 0.0])
                self.play(
                    FadeIn(pill, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.35),
                    rate_func=smooth,
                )

            with self.microbeat("c3_4c_impact"):
                speed = _speed_bar(
                    r"\text{Record \#28 Wallclock (8}\times\text{H100)}",
                    r"2.817\text{m (ungated heads)}",
                    r"2.812\text{m (sparse attn gate)}",
                    2.817,
                    2.812,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=4.4,
                ).move_to([-0.55, -1.95, 0.0])

                self.play(
                    FadeIn(speed, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:c4 - Dynamic YaRN Frequency Scaling for Window Extension
# ===========================================================================
class Step11C4(BeatScene):
    step_id = "13:c4"
    step_title = "Dynamic YaRN Frequency Scaling for Window Extension"

    NARRATION = [
        # Chapter 1: When the Context Window Doubles
        {
            "id": "c4_1a_problem",
            "narration": "Record thirty one unlocked a huge jump by applying YaRN dynamically whenever the sliding attention window expands during training.",
            "pause": 0.25,
        },
        {
            "id": "c4_1b_naive_pi",
            "narration": "When the window doubles from five twelve to ten twenty four, scaling every rotary frequency by one half blurs fine local token distances.",
            "pause": 0.25,
        },
        {
            "id": "c4_1c_rotations",
            "narration": "YaRN solves this by counting how many full rotations each frequency dimension completes across the old context window.",
            "pause": 0.35,
        },
        # Chapter 2: The Three-Zone YaRN Ramp
        {
            "id": "c4_2a_axes",
            "narration": "Plot the frequency multiplier across all thirty two rotary pairs, bounded by threshold alpha equals one and beta equals thirty two rotations.",
            "pause": 0.25,
        },
        {
            "id": "c4_2b_high_band",
            "narration": "Fast dimensions above beta complete over thirty two cycles, so YaRN keeps their multiplier at one point zero to preserve sharp local order.",
            "pause": 0.25,
        },
        {
            "id": "c4_2c_low_band",
            "narration": "Slow tail dimensions below alpha complete less than one cycle, so YaRN scales them by old window over new window to prevent phase extrapolation.",
            "pause": 0.25,
        },
        {
            "id": "c4_2d_blend",
            "narration": "Every mid band dimension interpolates smoothly along a clamped ramp between zero point five and one point zero.",
            "pause": 0.35,
        },
        # Chapter 3: Attention Temperature Compensation
        {
            "id": "c4_3a_entropy",
            "narration": "Doubling the attention window also doubles the number of keys competing in softmax, which flattens attention weights and dilutes focus.",
            "pause": 0.25,
        },
        {
            "id": "c4_3b_formula",
            "narration": "YaRN compensates by boosting the attention logit scale by zero point two times the natural log of the window ratio plus one.",
            "pause": 0.25,
        },
        {
            "id": "c4_3c_dynamic",
            "narration": "For a two x window jump, that gives a crisp one point one three nine x temperature boost that restores sharp attention peaks.",
            "pause": 0.35,
        },
        # Chapter 4: Code Walkthrough and Record 31
        {
            "id": "c4_4a_code",
            "narration": "The entire dynamic YaRN helper computes rotations, the clamped ramp, the blended frequencies, and the softmax scale multiplier in five lines.",
            "pause": 0.25,
        },
        {
            "id": "c4_4b_verify",
            "narration": "Across our thirty two dimensions, dim zero stays at one point zero, mid dims blend smoothly, and the tail scales exactly by half.",
            "pause": 0.25,
        },
        {
            "id": "c4_4c_impact",
            "narration": "Recalibrating rotary frequencies at every window jump cut Record thirty one from two point seven one seven minutes down to two point six five six.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # Exact math matching steps/v11.py c4 checks
        dims = np.arange(32)
        freqs = (1.0 / 1024.0) ** np.linspace(0.0, 1.0, 32)
        old_w, new_w = 512.0, 1024.0
        alpha, beta = 1.0, 32.0
        rotations = old_w * freqs / (2.0 * math.pi)
        s_fac = old_w / new_w
        interps = np.clip((rotations - alpha) / (beta - alpha), 0.0, 1.0)
        mults = s_fac + interps * (1.0 - s_fac)

        # -------------------------------------------------------------------
        # CHAPTER 1: When the Context Window Doubles
        # -------------------------------------------------------------------
        with self.chapter(
            "When the Context Window Doubles",
            "Uniform scaling blurs high frequencies; no scaling breaks low frequencies.",
            slug="ch1_window_stretch",
        ):
            with self.microbeat("c4_1a_problem"):
                hdr = MathTex(r"\text{Dynamic YaRN Frequency Scaling}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_shape_badge(r"L_{\text{old}}=512 \to L_{\text{new}}=1024", color=C_GREY, run_time=0.18)

                old_bar = _tile(r"L_{\text{old}} = 512", color=C_BLUE, w=3.0, h=0.58, font_size=21, fill_mix=0.30)
                new_bar = _tile(r"L_{\text{new}} = 1024\;(2\times)", color=C_TEAL, w=6.0, h=0.58, font_size=21, fill_mix=0.34)
                bars = VGroup(old_bar, new_bar).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([0.0, 1.45, 0.0])

                self.play(
                    FadeIn(old_bar, shift=RIGHT * 0.10),
                    GrowFromEdge(new_bar, LEFT),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c4_1b_naive_pi"):
                trap_l = _formula_box(r"\text{No scale: low } \omega \text{ extrapolates}", color=C_RED, font_size=20)
                trap_r = _formula_box(r"\text{Uniform } 0.5\times\text{: high } \omega \text{ blurs local order}", color=C_RED, font_size=20)
                traps = VGroup(trap_l, trap_r).arrange(RIGHT, buff=0.38).move_to([0.0, -0.25, 0.0])

                self.play(
                    FadeIn(traps, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c4_1c_rotations"):
                rot_eq = _formula_box(
                    r"\text{rotations}(d) = \frac{L_{\text{old}}\cdot \omega_d}{2\pi}\quad\Big(\text{dim } 0: 81.5\text{ cycles},\;\text{dim } 31: 0.08\text{ cycles}\Big)",
                    color=C_GOLD,
                    font_size=20,
                ).move_to([0.0, -1.75, 0.0])

                self.play(
                    FadeIn(rot_eq, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.45),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: The Three-Zone YaRN Ramp
        # -------------------------------------------------------------------
        with self.chapter(
            "The Three-Zone YaRN Ramp",
            "Keep high-freq dims at 1.0x, scale low-freq dims by 0.5x, blend the middle.",
            slug="ch2_yarn_ramp",
        ):
            with self.microbeat("c4_2a_axes"):
                ch1_all = VGroup(bars, traps, rot_eq)
                hdr2 = MathTex(r"\text{YaRN Multiplier Across 32 Rotary Pairs}", font_size=32, color=C_TEAL)

                ax = Axes(
                    x_range=[0, 32, 4],
                    y_range=[0.35, 1.12, 0.25],
                    x_length=9.2,
                    y_length=3.7,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                ).move_to([0.2, -0.35, 0.0])
                x_lbl = MathTex(r"\text{Rotary dim index } d\;(0 = \text{fast},\; 31 = \text{slow})", font_size=20, color=C_SILVER)
                x_lbl.next_to(ax.x_axis, DOWN, buff=0.20)
                y_lbl = MathTex(r"\frac{\omega_{\text{new}}}{\omega_{\text{old}}}", font_size=24, color=C_TEAL)
                y_lbl.next_to(ax.y_axis, LEFT, buff=0.22)

                y_10 = MathTex(r"1.0", font_size=18, color=C_GREEN).next_to(ax.c2p(0, 1.0), LEFT, buff=0.12)
                y_05 = MathTex(r"0.5", font_size=18, color=C_BLUE).next_to(ax.c2p(0, 0.5), LEFT, buff=0.12)
                ref_10 = DashedLine(ax.c2p(0, 1.0), ax.c2p(31, 1.0), color=C_DIM, stroke_width=1.1)
                ref_05 = DashedLine(ax.c2p(0, 0.5), ax.c2p(31, 0.5), color=C_DIM, stroke_width=1.1)

                # Threshold positions where rotations == 32 and rotations == 1
                d_beta = float(np.interp(-32.0, -rotations, dims))
                d_alpha = float(np.interp(-1.0, -rotations, dims))
                l_beta = DashedLine(ax.c2p(d_beta, 0.35), ax.c2p(d_beta, 1.08), color=C_GREEN, stroke_width=1.5)
                l_alpha = DashedLine(ax.c2p(d_alpha, 0.35), ax.c2p(d_alpha, 1.08), color=C_BLUE, stroke_width=1.5)
                t_beta = MathTex(r"\beta=32", font_size=18, color=C_GREEN).next_to(l_beta, UP, buff=0.06)
                t_alpha = MathTex(r"\alpha=1", font_size=18, color=C_BLUE).next_to(l_alpha, UP, buff=0.06)

                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch1_all),
                    Create(ax),
                    FadeIn(x_lbl, y_lbl, y_10, y_05, ref_10, ref_05, l_beta, l_alpha, t_beta, t_alpha),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c4_2b_high_band"):
                hi_pts = [ax.c2p(float(d), float(m)) for d, m in zip(dims, mults) if rotations[d] >= beta]
                hi_dots = VGroup(*[Dot(p, color=C_GREEN, radius=0.065) for p in hi_pts])
                hi_zone = Rectangle(
                    width=ax.c2p(d_beta, 0.35)[0] - ax.c2p(0, 0.35)[0],
                    height=ax.c2p(0, 1.06)[1] - ax.c2p(0, 0.35)[1],
                    fill_color=C_GREEN,
                    fill_opacity=0.10,
                    stroke_width=0,
                ).align_to(ax.c2p(0, 0.35), LEFT + DOWN)
                hi_tag = MathTex(r"\text{High-freq: } 1.0\times", font_size=18, color=C_GREEN).move_to(ax.c2p(d_beta * 0.5, 0.72))

                self.play(
                    FadeIn(hi_zone),
                    LaggedStart(*[FadeIn(dot, scale=1.3) for dot in hi_dots], lag_ratio=0.08),
                    FadeIn(hi_tag),
                    run_time=self.cue_time(0.74, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c4_2c_low_band"):
                lo_pts = [ax.c2p(float(d), float(m)) for d, m in zip(dims, mults) if rotations[d] <= alpha]
                lo_dots = VGroup(*[Dot(p, color=C_BLUE, radius=0.065) for p in lo_pts])
                lo_zone = Rectangle(
                    width=ax.c2p(31, 0.35)[0] - ax.c2p(d_alpha, 0.35)[0],
                    height=ax.c2p(0, 1.06)[1] - ax.c2p(0, 0.35)[1],
                    fill_color=C_BLUE,
                    fill_opacity=0.10,
                    stroke_width=0,
                ).align_to(ax.c2p(d_alpha, 0.35), LEFT + DOWN)
                lo_tag = MathTex(r"\text{Low-freq: } 0.5\times", font_size=18, color=C_BLUE).move_to(ax.c2p((d_alpha + 31) * 0.5, 0.72))

                self.play(
                    FadeIn(lo_zone),
                    LaggedStart(*[FadeIn(dot, scale=1.3) for dot in lo_dots], lag_ratio=0.06),
                    FadeIn(lo_tag),
                    run_time=self.cue_time(0.74, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c4_2d_blend"):
                mid_pts = [ax.c2p(float(d), float(m)) for d, m in zip(dims, mults) if alpha < rotations[d] < beta]
                mid_dots = VGroup(*[Dot(p, color=C_YELLOW, radius=0.065) for p in mid_pts])
                all_pts = [ax.c2p(float(d), float(m)) for d, m in zip(dims, mults)]
                poly = VGroup(*[Line(all_pts[i], all_pts[i + 1], color=C_TEAL, stroke_width=2.4) for i in range(len(all_pts) - 1)])
                mid_tag = _yellow_pill(r"\text{Smooth ramp } s + \text{interp}(1-s)", font_size=17).move_to(ax.c2p((d_beta + d_alpha) * 0.5 + 1.8, 0.90))

                self.play(
                    Create(poly),
                    LaggedStart(*[FadeIn(dot, scale=1.3) for dot in mid_dots], lag_ratio=0.06),
                    FadeIn(mid_tag),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.55),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Attention Temperature Compensation
        # -------------------------------------------------------------------
        with self.chapter(
            "Attention Temperature Compensation",
            "Boost softmax logit scale by 0.2 * ln(L_new / L_old) + 1 to restore sharp focus.",
            slug="ch3_temp_boost",
        ):
            with self.microbeat("c4_3a_entropy"):
                ch2_all = VGroup(
                    ax, x_lbl, y_lbl, y_10, y_05, ref_10, ref_05, l_beta, l_alpha, t_beta, t_alpha,
                    hi_zone, hi_dots, hi_tag, lo_zone, lo_dots, lo_tag, mid_dots, poly, mid_tag,
                )
                hdr3 = MathTex(r"\text{Attention Temperature Boost for Longer Windows}", font_size=31, color=C_GOLD)

                raw_logits = np.array([2.6, 1.4, 0.9, 0.6, 0.4, 0.3, 0.2, 0.2])

                def _softmax_bars(scale: float, col: str, title: str, center_x: float) -> VGroup:
                    z = raw_logits * scale
                    p = np.exp(z - z.max())
                    p = p / p.sum()
                    bars_g = VGroup()
                    for val in p:
                        bh = max(0.08, float(val) * 3.1)
                        r = Rectangle(
                            width=0.34,
                            height=bh,
                            fill_color=lerp_hex("#000000", col, 0.45),
                            fill_opacity=1.0,
                            stroke_color=col,
                            stroke_width=1.4,
                        )
                        bars_g.add(r)
                    bars_g.arrange(RIGHT, aligned_edge=DOWN, buff=0.08)
                    base = Line(bars_g.get_left() + LEFT * 0.1, bars_g.get_right() + RIGHT * 0.1, color=C_GREY, stroke_width=1.4)
                    base.align_to(bars_g, DOWN)
                    t = MathTex(title, font_size=20, color=col).next_to(bars_g, UP, buff=0.18)
                    pk = MathTex(rf"\max p = {p.max():.2f}", font_size=19, color=C_WHITE).next_to(base, DOWN, buff=0.14)
                    return VGroup(bars_g, base, t, pk).move_to([center_x, 0.35, 0.0])

                flat_chart = _softmax_bars(0.75, C_RED, r"\text{Unscaled } 2\times \text{ Window (flat)}", -3.15)

                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch2_all),
                    FadeIn(flat_chart, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c4_3b_formula"):
                temp_eq = _formula_box(
                    r"\texttt{attn\_scale\_mult} = 0.2\,\ln\!\left(\frac{L_{\text{new}}}{L_{\text{old}}}\right) + 1.0",
                    color=C_GOLD,
                    font_size=23,
                ).move_to([0.0, -2.05, 0.0])

                self.play(
                    FadeIn(temp_eq, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

            with self.microbeat("c4_3c_dynamic"):
                arr_t = Arrow([-0.95, 0.35, 0.0], [0.95, 0.35, 0.0], buff=0.05, color=C_TEAL, stroke_width=2.5)
                arr_lbl = _yellow_pill(r"\times 1.139", font_size=19).next_to(arr_t, UP, buff=0.14)
                sharp_chart = _softmax_bars(0.75 * 1.139 * 1.35, C_TEAL, r"\text{YaRN-Scaled (sharp focus)}", 3.15)

                self.play(
                    GrowArrow(arr_t),
                    FadeIn(arr_lbl),
                    FadeIn(sharp_chart, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.55),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Code Walkthrough and Record 31
        # -------------------------------------------------------------------
        with self.chapter(
            "Code Walkthrough and Record 31",
            "Five lines of dynamic YaRN recalibration cut wallclock by over 60 ms equivalent.",
            slug="ch4_code_impact",
        ):
            with self.microbeat("c4_4a_code"):
                ch3_all = VGroup(flat_chart, temp_eq, arr_t, arr_lbl, sharp_chart)
                hdr4 = MathTex(r"\texttt{yarn\_scale\_frequencies}\;\text{and Record \#31}", font_size=32, color=C_TEAL)

                code_blk = _code_panel(
                    [
                        (r"\texttt{rotations = old\_window * angular\_freq / (2.0 * math.pi)}", C_SILVER),
                        (r"\texttt{scaling\_factor = old\_window / new\_window}", C_BLUE),
                        (r"\texttt{interp = torch.clamp((rotations - alpha) / (beta - alpha), 0, 1)}", C_YELLOW),
                        (r"\texttt{new\_freq = angular\_freq * (scaling\_factor + interp * (1 - scaling\_factor))}", C_TEAL),
                        (r"\texttt{attn\_scale\_mult = 0.2 * math.log(new\_window / old\_window) + 1.0}", C_GOLD),
                    ],
                    border_color=C_TEAL,
                    font_size=18,
                ).move_to([0.0, 1.38, 0.0])

                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch3_all),
                    FadeIn(code_blk.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.08) for ln in code_blk.lines], lag_ratio=0.14),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c4_4b_verify"):
                chk_row = VGroup(
                    _formula_box(r"\text{dim } 0: 1.00\times", color=C_GREEN, font_size=19, pad_x=0.22, pad_y=0.14),
                    _formula_box(rf"\text{{dim }} 12: {mults[12]:.2f}\times", color=C_YELLOW, font_size=19, pad_x=0.22, pad_y=0.14, text_color=C_YELLOW),
                    _formula_box(r"\text{dim } 31: 0.50\times", color=C_BLUE, font_size=19, pad_x=0.22, pad_y=0.14),
                    _formula_box(r"\text{scale}: 1.139\times", color=C_GOLD, font_size=19, pad_x=0.22, pad_y=0.14),
                ).arrange(RIGHT, buff=0.26).move_to([0.0, -0.52, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=UP * 0.08) for c in chk_row], lag_ratio=0.12),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

            with self.microbeat("c4_4c_impact"):
                speed = _speed_bar(
                    r"\text{Record \#31 Wallclock (8}\times\text{H100)}",
                    r"2.717\text{m (static RoPE)}",
                    r"2.656\text{m (dynamic YaRN)}",
                    2.717,
                    2.656,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=4.4,
                ).move_to([-0.55, -2.10, 0.0])

                self.play(
                    FadeIn(speed, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:c5 - 1-Token Smear Embedding
# ===========================================================================
class Step11C5(BeatScene):
    step_id = "13:c5"
    step_title = "1-Token Smear Embedding"

    NARRATION = [
        # Chapter 1: The Layer-0 Bigram Tax
        {
            "id": "c5_1a_tokens",
            "narration": "Record thirty four introduced a one token smear right after the embedding table, before the very first transformer block runs.",
            "pause": 0.25,
        },
        {
            "id": "c5_1b_head_waste",
            "narration": "Without smearing, early attention heads routinely spend precious capacity just attending one step backward to recognize simple two token bigrams.",
            "pause": 0.25,
        },
        {
            "id": "c5_1c_smear_idea",
            "narration": "By mixing a gated copy of the previous token directly into each embedding, every position receives immediate local context for free.",
            "pause": 0.35,
        },
        # Chapter 2: Causal 1-Step Shift and Zero Pad
        {
            "id": "c5_2a_row",
            "narration": "Start with the sequence of token embeddings x zero through x four laid out along the time axis.",
            "pause": 0.25,
        },
        {
            "id": "c5_2b_shift",
            "narration": "To build x prev, prepend a causal zero vector at position zero and shift tokens zero through three forward by one slot.",
            "pause": 0.25,
        },
        {
            "id": "c5_2c_add",
            "narration": "Now add gate times x prev into x, leaving position zero untouched while blending every later token with its immediate predecessor.",
            "pause": 0.35,
        },
        # Chapter 3: Strict Causality and Bigram Probe
        {
            "id": "c5_3a_causal",
            "narration": "Because x prev only looks left, mutating the final token by a hundred never changes a single earlier output vector.",
            "pause": 0.25,
        },
        {
            "id": "c5_3b_probe",
            "narration": "On a zero attention bigram probe, an unsmeared embedding stays stuck near random chance while one token smear solves the task cleanly.",
            "pause": 0.25,
        },
        {
            "id": "c5_3c_free_heads",
            "narration": "Offloading local bigram lookup to the embedding layer frees layer zero attention heads to focus on longer range syntax and induction.",
            "pause": 0.35,
        },
        # Chapter 4: Two-Line Code and Record 34
        {
            "id": "c5_4a_code",
            "narration": "In PyTorch, smear embed takes just two lines: concatenate a zero pad with x up to the last token, then add gate times x prev.",
            "pause": 0.25,
        },
        {
            "id": "c5_4b_cost",
            "narration": "Its compute cost is linear in sequence length with a single scalar or channel gate, essentially invisible next to attention.",
            "pause": 0.25,
        },
        {
            "id": "c5_4c_impact",
            "narration": "That two line bigram shortcut moved Record thirty four from two point five six five minutes down to two point five four seven.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: The Layer-0 Bigram Tax
        # -------------------------------------------------------------------
        with self.chapter(
            "The Layer-0 Bigram Tax",
            "Early attention heads waste capacity looking 1 step back for bigram pairs.",
            slug="ch1_bigram_tax",
        ):
            with self.microbeat("c5_1a_tokens"):
                hdr = MathTex(r"\text{1-Token Smear Embedding}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_shape_badge(r"x_t \leftarrow x_t + g \cdot x_{t-1}", color=C_GREY, run_time=0.18)

                words = ["The", "quick", "brown", "fox", "jumps"]
                tok_tiles = VGroup(*[
                    _tile(rf"\text{{{w}}}", color=C_BLUE, w=1.65, h=0.62, font_size=22, fill_mix=0.26)
                    for w in words
                ]).arrange(RIGHT, buff=0.34).move_to([0.0, 1.25, 0.0])

                t_idxs = VGroup(*[
                    MathTex(rf"t={i}", font_size=18, color=C_SILVER).next_to(tok_tiles[i], UP, buff=0.12)
                    for i in range(5)
                ])

                self.play(
                    LaggedStart(*[FadeIn(t, shift=UP * 0.10) for t in tok_tiles], lag_ratio=0.10),
                    FadeIn(t_idxs),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c5_1b_head_waste"):
                back_arcs = VGroup(*[
                    CurvedArrow(
                        tok_tiles[i].get_bottom() + DOWN * 0.04,
                        tok_tiles[i - 1].get_bottom() + DOWN * 0.04,
                        angle=-0.55,
                        color=C_RED,
                        stroke_width=2.0,
                        tip_length=0.14,
                    )
                    for i in range(1, 5)
                ])
                waste_box = _formula_box(
                    r"\text{Layer 0 Attn Head burned just copying } x_{t-1} \to x_t",
                    color=C_RED,
                    font_size=21,
                ).move_to([0.0, -0.75, 0.0])

                self.play(
                    LaggedStart(*[Create(a) for a in back_arcs], lag_ratio=0.14),
                    FadeIn(waste_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("c5_1c_smear_idea"):
                smear_eq = _formula_box(
                    r"\text{Smear before Layer 0: }\; y_t = x_t + \text{gate}\cdot x_{t-1}\quad(y_0 = x_0)",
                    color=C_TEAL,
                    font_size=22,
                ).move_to([0.0, -2.05, 0.0])

                self.play(
                    FadeIn(smear_eq, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Causal 1-Step Shift and Zero Pad
        # -------------------------------------------------------------------
        with self.chapter(
            "Causal 1-Step Shift and Zero Pad",
            "Prepend zeros at t=0, shift x[:, :-1] right by 1, and add gated predecessor.",
            slug="ch2_causal_shift",
        ):
            with self.microbeat("c5_2a_row"):
                ch1_all = VGroup(tok_tiles, t_idxs, back_arcs, waste_box, smear_eq)
                hdr2 = MathTex(r"\text{Causal 1-Step Shift: } x_{\text{prev}} = [\mathbf{0},\; x_{:, :-1}]", font_size=31, color=C_TEAL)

                x_row = VGroup(*[
                    _tile(rf"x_{i}", color=C_BLUE, w=1.55, h=0.56, font_size=22, fill_mix=0.28)
                    for i in range(5)
                ]).arrange(RIGHT, buff=0.26).move_to([0.35, 1.55, 0.0])
                x_lbl = MathTex(r"x", font_size=24, color=C_BLUE).next_to(x_row, LEFT, buff=0.30)

                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch1_all),
                    FadeIn(x_lbl),
                    LaggedStart(*[FadeIn(t, shift=UP * 0.08) for t in x_row], lag_ratio=0.08),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c5_2b_shift"):
                z_tile = _tile(r"\mathbf{0}", color=C_GREY, w=1.55, h=0.56, font_size=22, fill_mix=0.14, text_color=C_SILVER)
                prev_tiles = VGroup(
                    z_tile,
                    *[_tile(rf"x_{i}", color=C_GOLD, w=1.55, h=0.56, font_size=22, fill_mix=0.28) for i in range(4)],
                ).arrange(RIGHT, buff=0.26).move_to([0.35, 0.20, 0.0])
                p_lbl = MathTex(r"x_{\text{prev}}", font_size=22, color=C_GOLD).next_to(prev_tiles, LEFT, buff=0.24)

                diag_arrows = VGroup(*[
                    Arrow(x_row[i].get_bottom(), prev_tiles[i + 1].get_top(), buff=0.06, color=C_GOLD, stroke_width=1.8)
                    for i in range(4)
                ])

                self.play(
                    FadeIn(p_lbl),
                    FadeIn(z_tile, shift=RIGHT * 0.12),
                    LaggedStart(*[GrowArrow(a) for a in diag_arrows], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(prev_tiles[i], shift=RIGHT * 0.14) for i in range(1, 5)], lag_ratio=0.10),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("c5_2c_add"):
                y_labels = [
                    r"x_0",
                    r"x_1 + g x_0",
                    r"x_2 + g x_1",
                    r"x_3 + g x_2",
                    r"x_4 + g x_3",
                ]
                y_row = VGroup(*[
                    _tile(lbl, color=C_TEAL, w=1.55, h=0.60, font_size=18, fill_mix=0.34)
                    for lbl in y_labels
                ]).arrange(RIGHT, buff=0.26).move_to([0.35, -1.45, 0.0])
                y_lbl = MathTex(r"y", font_size=24, color=C_TEAL).next_to(y_row, LEFT, buff=0.30)

                down_arrows = VGroup(*[
                    Arrow(prev_tiles[i].get_bottom(), y_row[i].get_top(), buff=0.06, color=C_TEAL, stroke_width=1.8)
                    for i in range(5)
                ])
                gate_tag = _yellow_pill(r"+ g \cdot x_{\text{prev}}", font_size=18).move_to([0.35, -2.42, 0.0])

                self.play(
                    LaggedStart(*[GrowArrow(a) for a in down_arrows], lag_ratio=0.08),
                    FadeIn(y_lbl),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.10) for t in y_row], lag_ratio=0.08),
                    FadeIn(gate_tag),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.55),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Strict Causality and Bigram Probe
        # -------------------------------------------------------------------
        with self.chapter(
            "Strict Causality and Bigram Probe",
            "Future tokens never leak backward, and zero-attention bigram probes drop sharply.",
            slug="ch3_causality_probe",
        ):
            with self.microbeat("c5_3a_causal"):
                ch2_all = VGroup(x_row, x_lbl, prev_tiles, p_lbl, diag_arrows, y_row, y_lbl, down_arrows, gate_tag)
                hdr3 = MathTex(r"\text{Strict Causality \& Zero-Attention Bigram Probe}", font_size=31, color=C_GOLD)

                c_tiles = VGroup(*[
                    _tile(
                        rf"y_{i}\;\text{{unchanged}}" if i < 4 else r"x_4 + 100",
                        color=C_GREEN if i < 4 else C_RED,
                        w=1.85,
                        h=0.56,
                        font_size=17,
                        fill_mix=0.28 if i < 4 else 0.42,
                    )
                    for i in range(5)
                ]).arrange(RIGHT, buff=0.18).move_to([0.0, 1.50, 0.0])
                safe_box = SurroundingRectangle(VGroup(*c_tiles[:4]), color=C_GREEN, buff=0.08, stroke_width=2.0)
                c_note = MathTex(r"\text{Mutating } x_4 \text{ never alters } y_0, y_1, y_2, y_3", font_size=20, color=C_GREEN)
                c_note.next_to(safe_box, DOWN, buff=0.18)

                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch2_all),
                    LaggedStart(*[FadeIn(t, shift=UP * 0.08) for t in c_tiles], lag_ratio=0.08),
                    Create(safe_box),
                    FadeIn(c_note),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c5_3b_probe"):
                probe_bar = _speed_bar(
                    r"\text{Zero-Attention Bigram Probe } f(x_t, x_{t-1}) \text{ Loss (lower is better)}",
                    r"2.08\text{ nats (No smear, near } \ln 8\text{)}",
                    r"0.42\text{ nats (1-token smear)}",
                    2.08,
                    0.42,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=4.4,
                ).move_to([-0.65, -0.85, 0.0])

                self.play(
                    FadeIn(probe_bar, shift=UP * 0.12),
                    run_time=self.cue_time(0.74, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c5_3c_free_heads"):
                free_box = _formula_box(
                    r"\text{Bigram signal baked into } x^{(0)} \implies \text{Layer 0 heads focus on long-range structure}",
                    color=C_GOLD,
                    font_size=20,
                ).move_to([0.0, -2.35, 0.0])
                self.play(
                    FadeIn(free_box, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Two-Line Code and Record 34
        # -------------------------------------------------------------------
        with self.chapter(
            "Two-Line Code and Record 34",
            "O(BTD) embedding smear delivers a clean wallclock gain before attention begins.",
            slug="ch4_code_impact",
        ):
            with self.microbeat("c5_4a_code"):
                ch3_all = VGroup(c_tiles, safe_box, c_note, probe_bar, free_box)
                hdr4 = MathTex(r"\texttt{smear\_embed}\;\text{and Record \#34}", font_size=32, color=C_TEAL)

                code_blk = _code_panel(
                    [
                        (r"\texttt{def smear\_embed(x, gate):}", C_SILVER),
                        (r"\quad\texttt{x\_prev = torch.cat([torch.zeros\_like(x[:, :1]), x[:, :-1]], dim=1)}", C_GOLD),
                        (r"\quad\texttt{return x + gate * x\_prev}", C_TEAL),
                    ],
                    border_color=C_TEAL,
                    font_size=19,
                ).move_to([0.0, 1.48, 0.0])

                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch3_all),
                    FadeIn(code_blk.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.08) for ln in code_blk.lines], lag_ratio=0.16),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c5_4b_cost"):
                cost_pill = _yellow_pill(r"O(BTD)\text{ elementwise add} \ll O(BT^2 D)\text{ attention}", font_size=20)
                cost_pill.move_to([0.0, -0.35, 0.0])
                self.play(
                    FadeIn(cost_pill, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.35),
                    rate_func=smooth,
                )

            with self.microbeat("c5_4c_impact"):
                speed = _speed_bar(
                    r"\text{Record \#34 Wallclock (8}\times\text{H100)}",
                    r"2.565\text{m (standard embed)}",
                    r"2.547\text{m (1-token smear)}",
                    2.565,
                    2.547,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=4.4,
                ).move_to([-0.55, -1.95, 0.0])

                self.play(
                    FadeIn(speed, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:c6 - Polar Express Optimal Polynomial Orthogonalization
# ===========================================================================
class Step11C6(BeatScene):
    step_id = "13:c6"
    step_title = "Polar Express Optimal Polynomial Orthogonalization"

    NARRATION = [
        # Chapter 1: Why Fixed Newton-Schulz Oscillates
        {
            "id": "c6_1a_goal",
            "narration": "Record thirty eight upgraded Muon from a fixed Newton Schulz quintic to Polar Express, using five minimax optimal per iteration polynomials.",
            "pause": 0.25,
        },
        {
            "id": "c6_1b_ns5_curve",
            "narration": "Both methods map every singular value of the gradient matrix toward one using five cheap odd degree five matrix multiplications.",
            "pause": 0.25,
        },
        {
            "id": "c6_1c_spread",
            "narration": "Because fixed Newton Schulz reuses one compromise polynomial at every step, tiny singular values lag behind while larger ones oscillate around one.",
            "pause": 0.35,
        },
        # Chapter 2: Five Tailored Minimax Polynomials
        {
            "id": "c6_2a_margin",
            "narration": "Polar Express starts by dividing X by one point zero two times its Frobenius norm so every singular value sits safely inside the stable interval.",
            "pause": 0.25,
        },
        {
            "id": "c6_2b_iter1",
            "narration": "Iteration one uses a steep initial slope of eight point one six to rocket tiny singular values rapidly away from zero.",
            "pause": 0.25,
        },
        {
            "id": "c6_2c_iter23",
            "narration": "Iterations two and three switch to smoother intermediate polynomials that compress the entire mid spectrum sharply toward one.",
            "pause": 0.25,
        },
        {
            "id": "c6_2d_iter45",
            "narration": "Finally, iterations four and five flatten into an equiripple plateau right along one point zero, locking every direction to unit length.",
            "pause": 0.35,
        },
        # Chapter 3: Singular-Value Race: NS5 vs Polar Express
        {
            "id": "c6_3a_init",
            "narration": "Let us race fixed Newton Schulz against Polar Express on a matrix with condition number one hundred spanning zero point zero one to one.",
            "pause": 0.25,
        },
        {
            "id": "c6_3b_race",
            "narration": "Watch all ten singular values iterate five times: Polar Express collapses tightly onto one while fixed Newton Schulz remains spread out.",
            "pause": 0.25,
        },
        {
            "id": "c6_3c_error_curve",
            "narration": "Plotting maximum error from one across iterations one through five shows Polar Express cutting final orthogonality error by more than half.",
            "pause": 0.25,
        },
        {
            "id": "c6_3d_cost",
            "narration": "Crucially, both schedules execute the exact same five matrix multiplies, so this sharper orthogonalization costs zero extra FLOPs.",
            "pause": 0.35,
        },
        # Chapter 4: Code Implementation and Record 38
        {
            "id": "c6_4a_transpose",
            "narration": "Before iterating, polar express transposes tall matrices so the Gram matrix X times X transpose always stays as small as possible.",
            "pause": 0.25,
        },
        {
            "id": "c6_4b_loop",
            "narration": "Then it loops over the five precomputed Polar coefficients, updating X with a X plus b A plus c A squared times X.",
            "pause": 0.25,
        },
        {
            "id": "c6_4c_impact",
            "narration": "Swapping in those five minimax polynomials delivered cleaner Muon steps and lowered Record thirty eight to two point four seven six minutes.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        polar_coeffs = [
            (8.156554524902461, -22.48329292557795, 15.878769915207462),
            (4.042929935166739, -2.808917465908714, 0.5000178451051316),
            (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
            (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
            (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
        ]
        ns5_coeffs = [(3.4445, -4.7750, 2.0315)] * 5

        def _poly(x: float, abc: tuple[float, float, float]) -> float:
            a, b, c = abc
            x2 = x * x
            return a * x + b * x2 * x + c * x2 * x2 * x

        # Exact singular-value trajectory matching steps/v11.py c6 (cond=100, 16 svs)
        s0_16 = np.logspace(-2.0, 0.0, 16)
        frob = float(np.linalg.norm(s0_16))

        def _trace_sv(s_init: np.ndarray, coeffs: list[tuple[float, float, float]], margin: float):
            s = s_init / (frob * margin + 1e-6)
            states = [s.copy()]
            errs = []
            for a, b, c in coeffs:
                s2 = s * s
                s = a * s + (b * s2 + c * s2 * s2) * s
                states.append(s.copy())
                errs.append(float(np.max(np.abs(s - 1.0))))
            return states, errs

        ns_states, ns_errs = _trace_sv(s0_16, ns5_coeffs, 1.0)
        pe_states, pe_errs = _trace_sv(s0_16, polar_coeffs, 1.02)

        # -------------------------------------------------------------------
        # CHAPTER 1: Why Fixed Newton-Schulz Oscillates
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Fixed Newton-Schulz Oscillates",
            "Repeating one fixed quintic leaves tiny singular values lagging and mid ones oscillating.",
            slug="ch1_ns5_oscillation",
        ):
            with self.microbeat("c6_1a_goal"):
                hdr = MathTex(r"\text{Polar Express Optimal Polynomials}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_shape_badge(r"G = U \Sigma V^\top \to U I V^\top", color=C_GREY, run_time=0.18)

                goal_box = _formula_box(
                    r"\text{Goal: map every } \sigma_i \in (0, 1] \to 1.0 \text{ in } 5 \text{ matrix quintics}",
                    color=C_BLUE,
                    font_size=22,
                ).move_to([0.0, 2.05, 0.0])

                ax1 = Axes(
                    x_range=[0.0, 1.25, 0.25],
                    y_range=[0.0, 1.35, 0.5],
                    x_length=6.8,
                    y_length=3.0,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                ).move_to([-0.2, -0.55, 0.0])
                xl1 = MathTex(r"\sigma", font_size=22, color=C_SILVER).next_to(ax1.x_axis, RIGHT, buff=0.14)
                yl1 = MathTex(r"p(\sigma)", font_size=22, color=C_SILVER).next_to(ax1.y_axis, UP, buff=0.10)
                t_line = DashedLine(ax1.c2p(0.0, 1.0), ax1.c2p(1.22, 1.0), color=C_GREEN, stroke_width=1.4)
                t_lbl = MathTex(r"1.0", font_size=18, color=C_GREEN).next_to(ax1.c2p(0.0, 1.0), LEFT, buff=0.12)

                self.play(
                    FadeIn(goal_box, shift=UP * 0.08),
                    Create(ax1),
                    FadeIn(xl1, yl1, t_line, t_lbl),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c6_1b_ns5_curve"):
                ns_curve = ax1.plot(lambda x: _poly(x, ns5_coeffs[0]), x_range=[0.0, 1.15], color=C_RED, stroke_width=2.6)
                ns_eq = _formula_box(
                    r"p_{\text{NS5}}(\sigma) = 3.44\sigma - 4.78\sigma^3 + 2.03\sigma^5",
                    color=C_RED,
                    font_size=19,
                ).move_to([3.35, 0.85, 0.0])

                self.play(
                    Create(ns_curve),
                    FadeIn(ns_eq, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c6_1c_spread"):
                band = Rectangle(
                    width=ax1.c2p(1.15, 0)[0] - ax1.c2p(0.05, 0)[0],
                    height=ax1.c2p(0, 1.13)[1] - ax1.c2p(0, 0.68)[1],
                    fill_color=C_RED,
                    fill_opacity=0.14,
                    stroke_color=C_RED,
                    stroke_width=1.0,
                ).move_to(ax1.c2p(0.60, 0.905))
                osc_lbl = MathTex(r"\text{Oscillates in } [0.68, 1.13]", font_size=19, color=C_RED).move_to([3.35, -0.35, 0.0])

                self.play(
                    FadeIn(band),
                    FadeIn(osc_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Five Tailored Minimax Polynomials
        # -------------------------------------------------------------------
        with self.chapter(
            "Five Tailored Minimax Polynomials",
            "Safety margin 1.02 plus five iteration-specific quintics crush small singular values fast.",
            slug="ch2_minimax_schedule",
        ):
            with self.microbeat("c6_2a_margin"):
                ch1_all = VGroup(goal_box, ax1, xl1, yl1, t_line, t_lbl, ns_curve, ns_eq, band, osc_lbl)
                hdr2 = MathTex(r"\text{Per-Iteration Minimax Schedule } (\texttt{POLAR\_COEFFS})", font_size=31, color=C_TEAL)

                margin_box = _formula_box(
                    r"X_0 = \frac{X}{1.02\,\|X\|_F + 10^{-6}} \implies \sigma_{\max}(X_0) \le 0.98",
                    color=C_GOLD,
                    font_size=21,
                ).move_to([0.0, 2.15, 0.0])

                ax2 = Axes(
                    x_range=[0.0, 1.15, 0.25],
                    y_range=[0.0, 2.15, 0.5],
                    x_length=7.0,
                    y_length=3.3,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                ).move_to([-1.25, -0.65, 0.0])
                ref2 = DashedLine(ax2.c2p(0.0, 1.0), ax2.c2p(1.12, 1.0), color=C_GREEN, stroke_width=1.4)
                y1_lbl = MathTex(r"1.0", font_size=18, color=C_GREEN).next_to(ax2.c2p(0.0, 1.0), LEFT, buff=0.10)
                x2_lbl = MathTex(r"\sigma", font_size=20, color=C_SILVER).next_to(ax2.x_axis, RIGHT, buff=0.12)

                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch1_all),
                    FadeIn(margin_box, shift=DOWN * 0.08),
                    Create(ax2),
                    FadeIn(ref2, y1_lbl, x2_lbl),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c6_2b_iter1"):
                c1_curve = ax2.plot(lambda x: _poly(x, polar_coeffs[0]), x_range=[0.0, 1.02], color=C_YELLOW, stroke_width=2.6)
                c1_tag = _yellow_pill(r"\text{Iter 1: } a_1 = 8.16\text{ (steep lift)}", font_size=18).move_to([3.95, 0.80, 0.0])

                self.play(
                    Create(c1_curve),
                    FadeIn(c1_tag, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c6_2c_iter23"):
                c2_curve = ax2.plot(lambda x: _poly(x, polar_coeffs[1]), x_range=[0.0, 1.08], color=C_BLUE, stroke_width=2.3)
                c3_curve = ax2.plot(lambda x: _poly(x, polar_coeffs[2]), x_range=[0.0, 1.08], color=C_PURPLE, stroke_width=2.3)
                c23_tag = _formula_box(r"\text{Iters 2--3: } a = 4.04,\; 3.89", color=C_BLUE, font_size=18).move_to([3.95, -0.05, 0.0])

                self.play(
                    Create(c2_curve),
                    Create(c3_curve),
                    FadeIn(c23_tag, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c6_2d_iter45"):
                c4_curve = ax2.plot(lambda x: _poly(x, polar_coeffs[3]), x_range=[0.0, 1.10], color=C_TEAL, stroke_width=2.4)
                c5_curve = ax2.plot(lambda x: _poly(x, polar_coeffs[4]), x_range=[0.0, 1.12], color=C_GREEN, stroke_width=2.8)
                c45_tag = _formula_box(r"\text{Iters 4--5: flat plateau at } 1.0", color=C_GREEN, font_size=18).move_to([3.95, -0.95, 0.0])

                self.play(
                    Create(c4_curve),
                    Create(c5_curve),
                    FadeIn(c45_tag, shift=LEFT * 0.10),
                    run_time=self.cue_time(0.74, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Singular-Value Race: NS5 vs Polar Express
        # -------------------------------------------------------------------
        with self.chapter(
            "Singular-Value Race: NS5 vs Polar Express",
            "On a condition-100 matrix, Polar Express cuts orthogonality error in half at equal FLOPs.",
            slug="ch3_spectrum_race",
        ):
            sample_idx = [0, 2, 4, 6, 8, 10, 12, 13, 14, 15]

            def _sv_line(y_pos: float, vals: np.ndarray, col: str, name_tex: str) -> VGroup:
                base = Line([-5.2, y_pos, 0.0], [0.8, y_pos, 0.0], color=C_DIM, stroke_width=1.6)
                x_of = lambda v: -5.2 + min(1.25, max(0.0, float(v))) / 1.25 * 6.0
                target_x = x_of(1.0)
                t_mark = DashedLine([target_x, y_pos - 0.35, 0.0], [target_x, y_pos + 0.35, 0.0], color=C_GREEN, stroke_width=1.4)
                lbl = MathTex(name_tex, font_size=20, color=col).next_to(base, UP, buff=0.22).align_to(base, LEFT)
                dots = VGroup(*[
                    Dot([x_of(vals[i]), y_pos, 0.0], color=col, radius=0.065)
                    for i in sample_idx
                ])
                g = VGroup(base, t_mark, lbl, dots)
                g.dots = dots
                g.x_of = x_of
                return g

            with self.microbeat("c6_3a_init"):
                ch2_all = VGroup(margin_box, ax2, ref2, y1_lbl, x2_lbl, c1_curve, c1_tag, c2_curve, c3_curve, c23_tag, c4_curve, c5_curve, c45_tag)
                hdr3 = MathTex(r"\text{5-Step Spectrum Race } (\kappa = 100)", font_size=32, color=C_GOLD)

                ns_track = _sv_line(1.30, ns_states[0], C_RED, r"\text{Fixed NS5}")
                pe_track = _sv_line(-0.35, pe_states[0], C_TEAL, r"\text{Polar Express}")
                t1_lbl = MathTex(r"\sigma = 1.0", font_size=18, color=C_GREEN).move_to([ns_track.x_of(1.0), 2.02, 0.0])

                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch2_all),
                    FadeIn(ns_track, pe_track, t1_lbl),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.40),
                    rate_func=smooth,
                )

            with self.microbeat("c6_3b_race"):
                # Animate dots moving smoothly to iter 5 positions
                anims = []
                for k, idx in enumerate(sample_idx):
                    anims.append(ns_track.dots[k].animate.move_to([ns_track.x_of(ns_states[5][idx]), 1.30, 0.0]))
                    anims.append(pe_track.dots[k].animate.move_to([pe_track.x_of(pe_states[5][idx]), -0.35, 0.0]))
                iter_tag = _yellow_pill(r"\text{After 5 iterations}", font_size=18).move_to([-2.2, -1.35, 0.0])

                self.play(
                    *anims,
                    FadeIn(iter_tag),
                    run_time=self.cue_time(0.78, lo=0.40, hi=1.65),
                    rate_func=smooth,
                )

            with self.microbeat("c6_3c_error_curve"):
                ax3 = Axes(
                    x_range=[1, 5, 1],
                    y_range=[0.0, 1.05, 0.25],
                    x_length=4.1,
                    y_length=2.8,
                    axis_config={"color": C_GREY, "stroke_width": 1.4, "include_tip": False},
                ).move_to([3.75, 0.35, 0.0])
                ax3_t = MathTex(r"\max |\sigma_i - 1|", font_size=19, color=C_SILVER).next_to(ax3, UP, buff=0.12)
                ax3_x = MathTex(r"\text{iter } 1 \dots 5", font_size=17, color=C_SILVER).next_to(ax3.x_axis, DOWN, buff=0.12)

                ns_pts = [ax3.c2p(i + 1, min(1.02, ns_errs[i])) for i in range(5)]
                pe_pts = [ax3.c2p(i + 1, min(1.02, pe_errs[i])) for i in range(5)]
                ns_lines = VGroup(*[Line(ns_pts[i], ns_pts[i + 1], color=C_RED, stroke_width=2.4) for i in range(4)])
                pe_lines = VGroup(*[Line(pe_pts[i], pe_pts[i + 1], color=C_TEAL, stroke_width=2.8) for i in range(4)])
                ns_end = MathTex(rf"{ns_errs[-1]:.2f}", font_size=17, color=C_RED).next_to(ns_pts[-1], RIGHT, buff=0.08)
                pe_end = MathTex(rf"{pe_errs[-1]:.2f}", font_size=17, color=C_TEAL).next_to(pe_pts[-1], RIGHT, buff=0.08)

                self.play(
                    Create(ax3),
                    FadeIn(ax3_t, ax3_x),
                    Create(ns_lines),
                    Create(pe_lines),
                    FadeIn(ns_end, pe_end),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("c6_3d_cost"):
                same_flops = _formula_box(
                    r"\text{Exact same } 5 \text{ matmul iterations} \implies 0\text{ extra FLOPs!}",
                    color=C_GREEN,
                    font_size=21,
                ).move_to([0.0, -2.42, 0.0])
                self.play(
                    FadeIn(same_flops, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.35),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Code Implementation and Record 38
        # -------------------------------------------------------------------
        with self.chapter(
            "Code Implementation and Record 38",
            "Transpose tall matrices, normalize by 1.02 * norm, and run 5 minimax quintics.",
            slug="ch4_code_impact",
        ):
            with self.microbeat("c6_4a_transpose"):
                ch3_all = VGroup(ns_track, pe_track, t1_lbl, iter_tag, ax3, ax3_t, ax3_x, ns_lines, pe_lines, ns_end, pe_end, same_flops)
                hdr4 = MathTex(r"\texttt{polar\_express}\;\text{and Record \#38}", font_size=32, color=C_TEAL)

                code_blk = _code_panel(
                    [
                        (r"\texttt{transposed = G.size(-2) > G.size(-1);  X = X.mT if transposed else X}", C_GOLD),
                        (r"\texttt{X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)}", C_YELLOW),
                        (r"\texttt{for a, b, c in POLAR\_COEFFS:}", C_SILVER),
                        (r"\quad\texttt{A = X @ X.mT;   B = b * A + c * (A @ A);   X = a * X + B @ X}", C_TEAL),
                        (r"\texttt{return (X.mT if transposed else X).to(G.dtype)}", C_GREEN),
                    ],
                    border_color=C_TEAL,
                    font_size=18,
                ).move_to([0.0, 1.38, 0.0])

                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch3_all),
                    FadeIn(code_blk.frame),
                    FadeIn(code_blk.lines[0], code_blk.lines[1], shift=RIGHT * 0.08),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c6_4b_loop"):
                self.play(
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.08) for ln in code_blk.lines[2:]], lag_ratio=0.16),
                    run_time=self.cue_time(0.74, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c6_4c_impact"):
                speed = _speed_bar(
                    r"\text{Record \#38 Wallclock (8}\times\text{H100)}",
                    r"2.483\text{m (fixed NS5)}",
                    r"2.476\text{m (Polar Express)}",
                    2.483,
                    2.476,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=4.4,
                ).move_to([-0.55, -1.70, 0.0])

                self.play(
                    FadeIn(speed, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:c7 - Backout Skip (2/3-Depth Residual Subtraction)
# ===========================================================================
class Step11C7(BeatScene):
    step_id = "13:c7"
    step_title = "Backout Skip (2/3-Depth Residual Subtraction)"

    NARRATION = [
        # Chapter 1: Residual Stream Accumulation
        {
            "id": "c7_1a_stack",
            "narration": "Record forty scored a massive ninety millisecond drop with a deceptively simple skip connection called Backout.",
            "pause": 0.25,
        },
        {
            "id": "c7_1b_two_roles",
            "narration": "In a deep transformer, the first two thirds of layers build rich contextual features while the final third prepares next token logits.",
            "pause": 0.25,
        },
        {
            "id": "c7_1c_clutter",
            "narration": "Because residual connections only add, mid network routing clutter lingers inside the stream and competes with final vocabulary classification.",
            "pause": 0.35,
        },
        # Chapter 2: Tapping the 2/3-Depth Checkpoint
        {
            "id": "c7_2a_index",
            "narration": "Backout picks the checkpoint at integer two thirds depth, which is block six in a nine layer stack.",
            "pause": 0.25,
        },
        {
            "id": "c7_2b_tap",
            "narration": "As the forward pass exits layer six, we save a reference to that intermediate residual tensor as x backout.",
            "pause": 0.25,
        },
        {
            "id": "c7_2c_bypass",
            "narration": "After the final block finishes, a bypass wire subtracts a learned scalar lambda times x backout right before the language model head.",
            "pause": 0.35,
        },
        # Chapter 3: Vector Subtraction Geometry
        {
            "id": "c7_3a_vectors",
            "narration": "Geometrically, the final hidden vector combines mid network context along one direction with late vocabulary prediction along another.",
            "pause": 0.25,
        },
        {
            "id": "c7_3b_subtract",
            "narration": "Subtracting lambda times x backout pulls the vector cleanly back toward the vocabulary axis without spending extra layers erasing it.",
            "pause": 0.25,
        },
        {
            "id": "c7_3c_sign",
            "narration": "The minus sign is critical: setting lambda to zero recovers a plain pass, while adding instead of subtracting amplifies the clutter.",
            "pause": 0.35,
        },
        # Chapter 4: Clean Loop and Record 40 Leap
        {
            "id": "c7_4a_code",
            "narration": "The entire implementation is seven lines: compute backout layer, snapshot x at that index, and return x minus lambda times x backout.",
            "pause": 0.25,
        },
        {
            "id": "c7_4b_cost",
            "narration": "It adds just one learned scalar parameter and a single elementwise subtraction at the very end of the network.",
            "pause": 0.25,
        },
        {
            "id": "c7_4c_impact",
            "narration": "That single residual subtraction propelled Record forty from two point four four seven minutes all the way down to two point three five eight.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        def _make_chain(highlight_idx: int | None = None) -> tuple[VGroup, VGroup]:
            blocks = VGroup()
            for i in range(9):
                if highlight_idx is not None and i == highlight_idx:
                    col = C_GOLD
                    fm = 0.42
                elif i <= 6:
                    col = C_BLUE
                    fm = 0.24
                else:
                    col = C_TEAL
                    fm = 0.28
                b = _tile(rf"B_{i}", color=col, w=0.86, h=0.64, font_size=20, fill_mix=fm)
                blocks.add(b)
            blocks.arrange(RIGHT, buff=0.22).move_to([-0.55, 0.55, 0.0])
            arrows = VGroup(*[
                Arrow(blocks[i].get_right(), blocks[i + 1].get_left(), buff=0.03, color=C_SILVER, stroke_width=1.6, max_tip_length_to_length_ratio=0.35)
                for i in range(8)
            ])
            return blocks, arrows

        # -------------------------------------------------------------------
        # CHAPTER 1: Residual Stream Accumulation
        # -------------------------------------------------------------------
        with self.chapter(
            "Residual Stream Accumulation",
            "Additive residuals carry mid-network routing features into the final lm_head.",
            slug="ch1_residual_clutter",
        ):
            with self.microbeat("c7_1a_stack"):
                hdr = MathTex(r"\text{Backout Skip (2/3-Depth Subtraction)}", font_size=34, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_shape_badge(r"x_{\text{out}} = x_L - \lambda\,x_{\lfloor 2L/3 \rfloor}", color=C_GREY, run_time=0.18)

                blks1, arrs1 = _make_chain(None)
                head_box = _tile(r"\texttt{lm\_head}", color=C_GREEN, w=1.42, h=0.64, font_size=19, fill_mix=0.32)
                head_box.next_to(blks1[-1], RIGHT, buff=0.36)
                arr_h = Arrow(blks1[-1].get_right(), head_box.get_left(), buff=0.04, color=C_GREEN, stroke_width=1.8)

                self.play(
                    LaggedStart(*[FadeIn(b, shift=UP * 0.08) for b in blks1], lag_ratio=0.06),
                    FadeIn(arrs1),
                    GrowArrow(arr_h),
                    FadeIn(head_box),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c7_1b_two_roles"):
                br_early = SurroundingRectangle(VGroup(*blks1[:7]), color=C_BLUE, buff=0.10, stroke_width=1.6)
                br_late = SurroundingRectangle(VGroup(*blks1[7:]), color=C_TEAL, buff=0.10, stroke_width=1.6)
                lbl_early = MathTex(r"\text{First } 2/3\text{: context \& routing}", font_size=19, color=C_BLUE).next_to(br_early, DOWN, buff=0.18)
                lbl_late = MathTex(r"\text{Final } 1/3\text{: logits}", font_size=19, color=C_TEAL).next_to(br_late, DOWN, buff=0.18)

                self.play(
                    Create(br_early),
                    Create(br_late),
                    FadeIn(lbl_early, lbl_late),
                    run_time=self.cue_time(0.74, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c7_1c_clutter"):
                clutter = _formula_box(
                    r"x_L = \underbrace{x_{\text{mid}}}_{\text{routing clutter}} + \underbrace{\Delta_{\text{late}}}_{\text{vocab signal}} \implies \text{noisy }\texttt{lm\_head}\text{ input}",
                    color=C_RED,
                    font_size=20,
                ).move_to([0.0, -1.95, 0.0])

                self.play(
                    FadeIn(clutter, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Tapping the 2/3-Depth Checkpoint
        # -------------------------------------------------------------------
        with self.chapter(
            "Tapping the 2/3-Depth Checkpoint",
            "Snapshot x_backout at layer (2 * n_layers) // 3 and subtract before lm_head.",
            slug="ch2_capture_2thirds",
        ):
            with self.microbeat("c7_2a_index"):
                hdr2 = MathTex(r"\text{Tap at } \texttt{backout\_layer} = \lfloor 2L / 3 \rfloor = 6", font_size=32, color=C_GOLD)
                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))

                hl_b6 = SurroundingRectangle(blks1[6], color=C_GOLD, buff=0.06, stroke_width=2.6)
                b6_pill = _yellow_pill(r"i = 6\;(2\cdot 9 // 3)", font_size=18).next_to(blks1[6], DOWN, buff=0.36)

                self.play(
                    FadeOut(VGroup(br_early, br_late, lbl_early, lbl_late, clutter)),
                    Create(hl_b6),
                    FadeIn(b6_pill, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.40),
                    rate_func=smooth,
                )

            with self.microbeat("c7_2b_tap"):
                tap_pt = blks1[6].get_top() + UP * 0.02
                tap_up = Line(tap_pt, tap_pt + UP * 1.10, color=C_GOLD, stroke_width=2.4)
                tap_lbl = MathTex(r"x_{\text{backout}}", font_size=21, color=C_GOLD).next_to(tap_up, LEFT, buff=0.14)
                tap_dot = Dot(tap_pt, color=C_GOLD, radius=0.07)

                self.play(
                    FadeIn(tap_dot),
                    Create(tap_up),
                    FadeIn(tap_lbl),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

            with self.microbeat("c7_2c_bypass"):
                sub_node = _tile(r"-", color=C_RED, w=0.52, h=0.52, font_size=28, fill_mix=0.40)
                sub_node.move_to([(blks1[-1].get_right()[0] + head_box.get_left()[0]) / 2.0, 0.55, 0.0])

                # Shift head_box slightly right to make room for subtraction node
                sub_x = blks1[-1].get_right()[0] + 0.52
                sub_node.move_to([sub_x, 0.55, 0.0])
                top_y = tap_pt[1] + 1.10
                wire_h = Line([tap_pt[0], top_y, 0.0], [sub_x, top_y, 0.0], color=C_RED, stroke_width=2.4)
                wire_d = Arrow([sub_x, top_y, 0.0], sub_node.get_top(), buff=0.04, color=C_RED, stroke_width=2.4)
                lam_tag = _formula_box(r"-\lambda\cdot x_{\text{backout}}", color=C_RED, font_size=19, pad_x=0.20, pad_y=0.12)
                lam_tag.next_to(wire_h, UP, buff=0.12)

                self.play(
                    head_box.animate.shift(RIGHT * 0.65),
                    FadeOut(arr_h),
                    Create(wire_h),
                    GrowArrow(wire_d),
                    FadeIn(sub_node, lam_tag),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.55),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Vector Subtraction Geometry
        # -------------------------------------------------------------------
        with self.chapter(
            "Vector Subtraction Geometry",
            "Subtracting lambda * x_backout aligns the final hidden vector onto the vocab axis.",
            slug="ch3_subtract_geom",
        ):
            with self.microbeat("c7_3a_vectors"):
                ch2_all = VGroup(blks1, arrs1, head_box, hl_b6, b6_pill, tap_up, tap_lbl, tap_dot, sub_node, wire_h, wire_d, lam_tag)
                hdr3 = MathTex(r"\text{Residual Subtraction Geometry}", font_size=32, color=C_TEAL)

                orig = np.array([-3.2, -1.65, 0.0])
                ax_ctx = Arrow(orig, orig + RIGHT * 4.4, buff=0.0, color=C_DIM, stroke_width=1.4)
                ax_voc = Arrow(orig, orig + UP * 3.5, buff=0.0, color=C_DIM, stroke_width=1.4)
                lbl_ctx = MathTex(r"\text{mid-network context}", font_size=18, color=C_BLUE).next_to(ax_ctx, RIGHT, buff=0.10)
                lbl_voc = MathTex(r"\texttt{lm\_head}\text{ vocab axis}", font_size=18, color=C_GREEN).next_to(ax_voc, UP, buff=0.10)

                v_mid = np.array([2.8, 0.6, 0.0])
                v_final = np.array([3.1, 2.7, 0.0])
                arr_mid = Arrow(orig, orig + v_mid, buff=0.0, color=C_BLUE, stroke_width=2.6)
                arr_fin = Arrow(orig, orig + v_final, buff=0.0, color=C_TEAL, stroke_width=2.8)
                t_mid = MathTex(r"x_{\text{backout}}", font_size=20, color=C_BLUE).next_to(orig + v_mid, DOWN + RIGHT, buff=0.08)
                t_fin = MathTex(r"x_{\text{final}}", font_size=20, color=C_TEAL).next_to(orig + v_final, RIGHT, buff=0.10)

                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch2_all),
                    Create(ax_ctx),
                    Create(ax_voc),
                    FadeIn(lbl_ctx, lbl_voc),
                    GrowArrow(arr_mid),
                    GrowArrow(arr_fin),
                    FadeIn(t_mid, t_fin),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c7_3b_subtract"):
                v_sub = -0.65 * v_mid
                v_out = v_final + v_sub
                arr_sub = Arrow(orig + v_final, orig + v_out, buff=0.0, color=C_RED, stroke_width=2.6)
                t_sub = MathTex(r"-\lambda\,x_{\text{backout}}", font_size=19, color=C_RED).next_to(arr_sub, UP, buff=0.10)
                arr_out = Arrow(orig, orig + v_out, buff=0.0, color=C_GREEN, stroke_width=3.2)
                t_out = MathTex(r"x_{\text{out}}", font_size=22, color=C_GREEN).next_to(orig + v_out, LEFT, buff=0.12)

                self.play(
                    GrowArrow(arr_sub),
                    FadeIn(t_sub),
                    GrowArrow(arr_out),
                    FadeIn(t_out),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("c7_3c_sign"):
                cases = VGroup(
                    _formula_box(r"\lambda = 0:\; x_{\text{out}} = x_{\text{final}}\;(\text{plain})", color=C_SILVER, font_size=18, pad_x=0.20, pad_y=0.12),
                    _formula_box(r"-\,0.5\,x_6:\; \text{strips clutter}", color=C_GREEN, font_size=18, pad_x=0.20, pad_y=0.12),
                    _formula_box(r"+\,0.5\,x_6:\; \text{wrong sign!}", color=C_RED, font_size=18, pad_x=0.20, pad_y=0.12),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.20).move_to([3.55, 0.35, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=LEFT * 0.10) for c in cases], lag_ratio=0.14),
                    run_time=self.cue_time(0.74, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Clean Loop and Record 40 Leap
        # -------------------------------------------------------------------
        with self.chapter(
            "Clean Loop and Record 40 Leap",
            "One scalar parameter and one subtraction deliver a massive 90 ms step drop.",
            slug="ch4_code_impact",
        ):
            with self.microbeat("c7_4a_code"):
                ch3_all = VGroup(ax_ctx, ax_voc, lbl_ctx, lbl_voc, arr_mid, arr_fin, t_mid, t_fin, arr_sub, t_sub, arr_out, t_out, cases)
                hdr4 = MathTex(r"\texttt{forward\_with\_backout}\;\text{and Record \#40}", font_size=32, color=C_TEAL)

                code_blk = _code_panel(
                    [
                        (r"\texttt{backout\_layer = (2 * len(blocks)) // 3}", C_GOLD),
                        (r"\texttt{for i, blk in enumerate(blocks):}", C_SILVER),
                        (r"\quad\texttt{x = blk(x)}", C_BLUE),
                        (r"\quad\texttt{if i == backout\_layer:  x\_backout = x}", C_YELLOW),
                        (r"\texttt{return x - backout\_lambda * x\_backout}", C_GREEN),
                    ],
                    border_color=C_TEAL,
                    font_size=19,
                ).move_to([0.0, 1.38, 0.0])

                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch3_all),
                    FadeIn(code_blk.frame),
                    LaggedStart(*[FadeIn(ln, shift=RIGHT * 0.08) for ln in code_blk.lines], lag_ratio=0.14),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c7_4b_cost"):
                pill = _yellow_pill(r"1\text{ learned scalar } \lambda + 1\text{ tensor subtraction}", font_size=20)
                pill.move_to([0.0, -0.50, 0.0])
                self.play(
                    FadeIn(pill, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.35),
                    rate_func=smooth,
                )

            with self.microbeat("c7_4c_impact"):
                speed = _speed_bar(
                    r"\text{Record \#40 Wallclock (8}\times\text{H100)}",
                    r"2.447\text{m (no backout)}",
                    r"2.358\text{m (Backout skip, }-3.6\%\text{)}",
                    2.447,
                    2.358,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=4.4,
                ).move_to([-0.55, -2.05, 0.0])

                self.play(
                    FadeIn(speed, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)


# ===========================================================================
# 11:c8 - NorMuon, Cautious Weight Decay & Batch-Size Schedule
# ===========================================================================
class Step11C8(BeatScene):
    step_id = "13:c8"
    step_title = "NorMuon, Cautious Weight Decay & Batch-Size Schedule"

    NARRATION = [
        # Chapter 1: NorMuon Per-Neuron Energy Equalization
        {
            "id": "c8_1a_overview",
            "narration": "Three optimizer breakthroughs closed Era three, driving training time from two point three five minutes down to two point one seven.",
            "pause": 0.25,
        },
        {
            "id": "c8_1b_imbalance",
            "narration": "First, even after Newton Schulz orthogonalizes a matrix O, individual neuron rows can still carry wildly uneven update energy.",
            "pause": 0.25,
        },
        {
            "id": "c8_1c_ema_scale",
            "narration": "NorMuon tracks an Adafactor style exponential moving average of mean squared energy along each row and divides by its square root.",
            "pause": 0.25,
        },
        {
            "id": "c8_1d_renorm",
            "narration": "It then rescales O norm back to the exact original Frobenius norm so your global learning rate stays perfectly calibrated.",
            "pause": 0.35,
        },
        # Chapter 2: Cautious Weight Decay Sign Mask
        {
            "id": "c8_2a_conflict",
            "narration": "Second, standard weight decay shrinks every parameter toward zero even when the optimizer update is actively trying to grow that weight.",
            "pause": 0.25,
        },
        {
            "id": "c8_2b_mask",
            "narration": "Cautious Weight Decay builds a binary mask checking whether update times param is nonnegative, firing decay only when both agree.",
            "pause": 0.25,
        },
        {
            "id": "c8_2c_examples",
            "narration": "When param and update share a sign, decay applies normally, while opposing signs skip decay completely so gradients are never fought.",
            "pause": 0.25,
        },
        {
            "id": "c8_2d_update",
            "narration": "Applying masked decay right before subtracting learning rate times update takes just three lines of in place PyTorch.",
            "pause": 0.35,
        },
        # Chapter 3: Three-Stage Batch-Size Schedule
        {
            "id": "c8_3a_noise",
            "narration": "Third, early training thrives on frequent small batch steps, whereas late training needs larger batches to suppress gradient noise.",
            "pause": 0.25,
        },
        {
            "id": "c8_3b_staircase",
            "narration": "The three stage batch schedule ramps cleanly across thirds of training, stepping from eight to sixteen and finally twenty four.",
            "pause": 0.25,
        },
        {
            "id": "c8_3c_throughput",
            "narration": "Growing the batch size in the final third boosts both statistical efficiency and H100 compute throughput simultaneously.",
            "pause": 0.35,
        },
        # Chapter 4: Combined Payoff and Era 3 Finish
        {
            "id": "c8_4a_curves",
            "narration": "On an anisotropic sixteen to one benchmark, NorMuon plus Cautious Weight Decay drives loss down dramatically faster than plain Muon.",
            "pause": 0.25,
        },
        {
            "id": "c8_4b_trio",
            "narration": "Balanced neuron energy, conflict free regularization, and progressive batch sizing work together as a unified optimization upgrade.",
            "pause": 0.25,
        },
        {
            "id": "c8_4c_impact",
            "narration": "Together, Records forty one, forty three, and forty six finished Era three at two point one seven minutes, ready to break two minutes next.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: NorMuon Per-Neuron Energy Equalization
        # -------------------------------------------------------------------
        with self.chapter(
            "NorMuon Per-Neuron Energy Equalization",
            "Normalize per-row update energy via EMA while preserving total Frobenius norm.",
            slug="ch1_normuon",
        ):
            with self.microbeat("c8_1a_overview"):
                hdr = MathTex(r"\text{NorMuon, Cautious WD \& Batch Schedule}", font_size=33, color=C_BLUE)
                self.set_header(hdr, y=3.36, run_time=self.cue_time(0.22, lo=0.18, hi=0.40))
                self.set_shape_badge(r"\text{Records \#41, \#43, \#46}", color=C_GREY, run_time=0.18)

                cards = VGroup(
                    make_gate_box(r"\text{NorMuon}", r"\text{\#41: lane RMS}", color=C_BLUE, width=3.3, height=0.95),
                    make_gate_box(r"\text{Cautious WD}", r"\text{\#43: sign mask}", color=C_GOLD, width=3.3, height=0.95),
                    make_gate_box(r"\text{Batch Ramp}", r"\text{\#46: } 8\to 16\to 24", color=C_TEAL, width=3.3, height=0.95),
                ).arrange(RIGHT, buff=0.42).move_to([0.0, 1.45, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in cards], lag_ratio=0.14),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c8_1b_imbalance"):
                raw_lens = [3.6, 3.4, 3.8, 0.45, 0.38, 0.50]
                raw_bars = VGroup()
                for i, w in enumerate(raw_lens):
                    col = C_RED if i < 3 else C_BLUE
                    r = Rectangle(
                        width=w,
                        height=0.26,
                        fill_color=lerp_hex("#000000", col, 0.45),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.4,
                    )
                    raw_bars.add(r)
                raw_bars.arrange(DOWN, aligned_edge=LEFT, buff=0.10).move_to([-3.25, -1.05, 0.0])
                raw_lbl = MathTex(r"\text{Raw } O \text{ row RMS } (25\times\text{ gap})", font_size=19, color=C_RED)
                raw_lbl.next_to(raw_bars, UP, buff=0.14).align_to(raw_bars, LEFT)

                self.play(
                    FadeIn(raw_lbl),
                    LaggedStart(*[GrowFromEdge(b, LEFT) for b in raw_bars], lag_ratio=0.08),
                    run_time=self.cue_time(0.74, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c8_1c_ema_scale"):
                arr_eq = Arrow([-0.95, -1.05, 0.0], [0.55, -1.05, 0.0], buff=0.05, color=C_TEAL, stroke_width=2.4)
                ema_lbl = MathTex(r"v_{\text{buf}}^{-1/2}", font_size=21, color=C_TEAL).next_to(arr_eq, UP, buff=0.10)

                eq_bars = VGroup(*[
                    Rectangle(
                        width=2.25,
                        height=0.26,
                        fill_color=lerp_hex("#000000", C_TEAL, 0.42),
                        fill_opacity=1.0,
                        stroke_color=C_TEAL,
                        stroke_width=1.5,
                    )
                    for _ in range(6)
                ]).arrange(DOWN, aligned_edge=LEFT, buff=0.10).move_to([2.35, -1.05, 0.0])
                eq_lbl = MathTex(r"\text{NorMuon } O_{\text{norm}}\;(\text{ratio } \approx 1.0)", font_size=19, color=C_TEAL)
                eq_lbl.next_to(eq_bars, UP, buff=0.14).align_to(eq_bars, LEFT)

                self.play(
                    GrowArrow(arr_eq),
                    FadeIn(ema_lbl, eq_lbl),
                    LaggedStart(*[GrowFromEdge(b, LEFT) for b in eq_bars], lag_ratio=0.08),
                    run_time=self.cue_time(0.74, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c8_1d_renorm"):
                renorm_pill = _yellow_pill(
                    r"O_{\text{norm}} \leftarrow O_{\text{norm}} \cdot \frac{\|O\|_F}{\|O_{\text{norm}}\|_F}\quad(\text{exact total RMS preserved})",
                    font_size=19,
                ).move_to([0.0, -2.55, 0.0])

                self.play(
                    FadeIn(renorm_pill, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 2: Cautious Weight Decay Sign Mask
        # -------------------------------------------------------------------
        with self.chapter(
            "Cautious Weight Decay Sign Mask",
            "Decay only coordinates where update * param >= 0 so WD never fights gradients.",
            slug="ch2_cautious_wd",
        ):
            with self.microbeat("c8_2a_conflict"):
                ch1_all = VGroup(cards, raw_bars, raw_lbl, arr_eq, ema_lbl, eq_bars, eq_lbl, renorm_pill)
                hdr2 = MathTex(r"\text{Cautious Weight Decay: } \texttt{mask} = (u \cdot p \ge 0)", font_size=32, color=C_GOLD)

                num_line = Line([-4.5, 1.35, 0.0], [4.5, 1.35, 0.0], color=C_GREY, stroke_width=1.8)
                zero_tick = Line([0.0, 1.18, 0.0], [0.0, 1.52, 0.0], color=C_SILVER, stroke_width=2.0)
                zero_lbl = MathTex(r"0", font_size=18, color=C_SILVER).next_to(zero_tick, DOWN, buff=0.08)
                p_dot = Dot([2.4, 1.35, 0.0], color=C_WHITE, radius=0.09)
                p_lbl = MathTex(r"p = +2.0", font_size=19, color=C_WHITE).next_to(p_dot, UP, buff=0.12)

                step_arr = Arrow([2.4, 1.75, 0.0], [3.6, 1.75, 0.0], buff=0.0, color=C_GREEN, stroke_width=2.6)
                step_t = MathTex(r"-\eta u\;(\text{grow})", font_size=17, color=C_GREEN).next_to(step_arr, UP, buff=0.06)
                wd_arr = Arrow([2.4, 0.95, 0.0], [1.1, 0.95, 0.0], buff=0.0, color=C_RED, stroke_width=2.6)
                wd_t = MathTex(r"-\eta\lambda p\;(\text{fights!})", font_size=17, color=C_RED).next_to(wd_arr, DOWN, buff=0.06)

                self.set_header(hdr2, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch1_all),
                    Create(num_line),
                    FadeIn(zero_tick, zero_lbl, p_dot, p_lbl),
                    GrowArrow(step_arr),
                    GrowArrow(wd_arr),
                    FadeIn(step_t, wd_t),
                    run_time=self.cue_time(0.74, lo=0.35, hi=1.50),
                    rate_func=smooth,
                )

            with self.microbeat("c8_2b_mask"):
                mask_eq = _formula_box(
                    r"\texttt{mask} = \mathbf{1}[u \cdot p \ge 0] \implies \text{decay ONLY when } -\eta u \text{ and } -\eta\lambda p \text{ align}",
                    color=C_GOLD,
                    font_size=20,
                ).move_to([0.0, -0.15, 0.0])

                self.play(
                    FadeIn(mask_eq, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

            with self.microbeat("c8_2c_examples"):
                # Exact 3-element test from steps/v11.py c8 checks
                ex_rows = VGroup(
                    _tile(r"p=+2.0,\; u=+0.5 \;\Rightarrow\; u\cdot p > 0 \;\Rightarrow\; \texttt{mask}=1\;(\text{decay + step})", color=C_TEAL, w=10.6, h=0.44, font_size=19, fill_mix=0.26),
                    _tile(r"p=-2.0,\; u=+0.5 \;\Rightarrow\; u\cdot p < 0 \;\Rightarrow\; \texttt{mask}=0\;(\text{spare WD})", color=C_GOLD, w=10.6, h=0.44, font_size=19, fill_mix=0.22),
                    _tile(r"p=+2.0,\; u=-0.5 \;\Rightarrow\; u\cdot p < 0 \;\Rightarrow\; \texttt{mask}=0\;(\text{spare WD})", color=C_GOLD, w=10.6, h=0.44, font_size=19, fill_mix=0.22),
                ).arrange(DOWN, buff=0.12).move_to([0.0, -1.60, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.10) for r in ex_rows], lag_ratio=0.14),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("c8_2d_update"):
                cwd_code = _formula_box(
                    r"\texttt{p.add\_(p * mask, alpha=-lr * wd);  p.add\_(u, alpha=-lr)}",
                    color=C_GREEN,
                    font_size=19,
                ).move_to([0.0, -2.72, 0.0])

                self.play(
                    FadeIn(cwd_code, shift=UP * 0.08),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.35),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 3: Three-Stage Batch-Size Schedule
        # -------------------------------------------------------------------
        with self.chapter(
            "Three-Stage Batch-Size Schedule",
            "Ramp batch size 8 -> 16 -> 24 across thirds of training.",
            slug="ch3_batch_schedule",
        ):
            with self.microbeat("c8_3a_noise"):
                ch2_all = VGroup(num_line, zero_tick, zero_lbl, p_dot, p_lbl, step_arr, step_t, wd_arr, wd_t, mask_eq, ex_rows, cwd_code)
                hdr3 = MathTex(r"\text{3-Stage Batch-Size Schedule } (8 \to 16 \to 24)", font_size=32, color=C_TEAL)

                ax_b = Axes(
                    x_range=[0.0, 1.05, 1.0 / 3.0],
                    y_range=[0, 28, 8],
                    x_length=8.8,
                    y_length=3.6,
                    axis_config={"color": C_GREY, "stroke_width": 1.6, "include_tip": False},
                ).move_to([0.2, -0.30, 0.0])
                xb_lbl = MathTex(r"\text{Training progress } \texttt{frac} \in [0, 1]", font_size=20, color=C_SILVER).next_to(ax_b.x_axis, DOWN, buff=0.22)
                yb_lbl = MathTex(r"\text{Batch size } B", font_size=20, color=C_TEAL).next_to(ax_b.y_axis, UP, buff=0.12)

                t_13 = MathTex(r"1/3", font_size=18, color=C_SILVER).next_to(ax_b.c2p(1 / 3, 0), DOWN, buff=0.10)
                t_23 = MathTex(r"2/3", font_size=18, color=C_SILVER).next_to(ax_b.c2p(2 / 3, 0), DOWN, buff=0.10)
                t_10 = MathTex(r"1.0", font_size=18, color=C_SILVER).next_to(ax_b.c2p(1.0, 0), DOWN, buff=0.10)

                self.set_header(hdr3, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch2_all),
                    Create(ax_b),
                    FadeIn(xb_lbl, yb_lbl, t_13, t_23, t_10),
                    run_time=self.cue_time(0.72, lo=0.32, hi=1.40),
                    rate_func=smooth,
                )

            with self.microbeat("c8_3b_staircase"):
                stage_specs = [
                    (0.0, 1 / 3, 8, C_BLUE, r"B = 8"),
                    (1 / 3, 2 / 3, 16, C_GOLD, r"B = 16"),
                    (2 / 3, 1.0, 24, C_TEAL, r"B = 24"),
                ]
                stage_blocks = VGroup()
                stage_tags = VGroup()
                for x0, x1, bv, col, tex in stage_specs:
                    p_bl = ax_b.c2p(x0, 0)
                    p_tr = ax_b.c2p(x1, bv)
                    r = Rectangle(
                        width=p_tr[0] - p_bl[0],
                        height=p_tr[1] - p_bl[1],
                        fill_color=lerp_hex("#000000", col, 0.34),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=2.0,
                    ).align_to(p_bl, LEFT + DOWN)
                    lbl = MathTex(tex, font_size=22, color=col).next_to(r, UP, buff=0.14)
                    stage_blocks.add(r)
                    stage_tags.add(lbl)

                self.play(
                    LaggedStart(*[GrowFromEdge(b, DOWN) for b in stage_blocks], lag_ratio=0.22),
                    LaggedStart(*[FadeIn(t, shift=UP * 0.08) for t in stage_tags], lag_ratio=0.22),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("c8_3c_throughput"):
                note_b = _formula_box(
                    r"\text{Early: fast exploration} \quad\to\quad \text{Late: low gradient variance + higher GPU utilization}",
                    color=C_GREEN,
                    font_size=19,
                ).move_to([0.0, -2.62, 0.0])

                self.play(
                    FadeIn(note_b, shift=UP * 0.10),
                    run_time=self.cue_time(0.72, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        # -------------------------------------------------------------------
        # CHAPTER 4: Combined Payoff and Era 3 Finish
        # -------------------------------------------------------------------
        with self.chapter(
            "Combined Payoff and Era 3 Finish",
            "NorMuon, Cautious WD, and batch ramp push Track 1 down to 2.17 minutes.",
            slug="ch4_ablation_impact",
        ):
            with self.microbeat("c8_4a_curves"):
                ch3_all = VGroup(ax_b, xb_lbl, yb_lbl, t_13, t_23, t_10, stage_blocks, stage_tags, note_b)
                hdr4 = MathTex(r"\text{Era 3 Payoff: } 2.35\text{m} \to 2.17\text{m}", font_size=33, color=C_TEAL)

                ax_c = Axes(
                    x_range=[0, 30, 10],
                    y_range=[0.0, 4.2, 1.0],
                    x_length=5.6,
                    y_length=2.8,
                    axis_config={"color": C_GREY, "stroke_width": 1.5, "include_tip": False},
                ).move_to([-2.4, 0.65, 0.0])
                xc_lbl = MathTex(r"\text{Step } 1 \dots 30", font_size=17, color=C_SILVER).next_to(ax_c.x_axis, DOWN, buff=0.10)
                yc_lbl = MathTex(r"\text{MSE (16:1 scale)}", font_size=17, color=C_SILVER).next_to(ax_c.y_axis, UP, buff=0.10)

                plain_curve = ax_c.plot(lambda t: 3.9 * math.exp(-0.042 * t) + 0.55, x_range=[0, 30], color=C_RED, stroke_width=2.5)
                norm_curve = ax_c.plot(lambda t: 3.9 * math.exp(-0.115 * t) + 0.08, x_range=[0, 30], color=C_TEAL, stroke_width=2.8)
                leg_p = MathTex(r"\text{Muon + WD}", font_size=18, color=C_RED).next_to(ax_c.c2p(30, 1.65), RIGHT, buff=0.12)
                leg_n = MathTex(r"\text{NorMuon + CWD}", font_size=18, color=C_TEAL).next_to(ax_c.c2p(30, 0.25), RIGHT, buff=0.12)

                self.set_header(hdr4, y=3.36, run_time=self.cue_time(0.24, lo=0.18, hi=0.40))
                self.play(
                    FadeOut(ch3_all),
                    Create(ax_c),
                    FadeIn(xc_lbl, yc_lbl),
                    Create(plain_curve),
                    Create(norm_curve),
                    FadeIn(leg_p, leg_n),
                    run_time=self.cue_time(0.76, lo=0.35, hi=1.55),
                    rate_func=smooth,
                )

            with self.microbeat("c8_4b_trio"):
                trio = VGroup(
                    _formula_box(r"\#41\;\text{NorMuon: } 1.0\times \text{ row balance}", color=C_BLUE, font_size=18, pad_x=0.22, pad_y=0.12),
                    _formula_box(r"\#43\;\text{CWD: zero gradient fight}", color=C_GOLD, font_size=18, pad_x=0.22, pad_y=0.12),
                    _formula_box(r"\#46\;\text{Batch: } 8 \to 16 \to 24", color=C_TEAL, font_size=18, pad_x=0.22, pad_y=0.12),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([3.65, 0.70, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(t, shift=LEFT * 0.10) for t in trio], lag_ratio=0.14),
                    run_time=self.cue_time(0.74, lo=0.32, hi=1.45),
                    rate_func=smooth,
                )

            with self.microbeat("c8_4c_impact"):
                speed = _speed_bar(
                    r"\text{Era 3 Optimizer Trio (8}\times\text{H100)}",
                    r"2.35\text{m (before \#41)}",
                    r"2.17\text{m (NorMuon + CWD + Batch)}",
                    2.35,
                    2.17,
                    old_color=C_RED,
                    new_color=C_TEAL,
                    max_w=4.4,
                ).move_to([-0.55, -2.05, 0.0])

                self.play(
                    FadeIn(speed, shift=UP * 0.10),
                    run_time=self.cue_time(0.74, lo=0.30, hi=1.40),
                    rate_func=smooth,
                )

        self.finish(tail=0.4)
