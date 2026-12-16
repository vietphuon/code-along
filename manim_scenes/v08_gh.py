"""Video 8 Parts G & H (8:g1, 8:g2, 8:g3, 8:h1, 8:h2) - 3Blue1Brown Manim CE 0.22.1 scenes.

Five narrated explainer scenes for "Let's build the GPT Tokenizer":
- Step8G1 (8:g1): Train BPE chunk by chunk (RegexTokenizer.train)
- Step8G2 (8:g2): Encode chunk by chunk, then join the ids (RegexTokenizer.encode_ordinary)
- Step8G3 (8:g3): encode: split out special tokens before BPE (RegexTokenizer.encode)
- Step8H1 (8:h1): recover_merges: rebuild GPT-4 merges from tiktoken
- Step8H2 (8:h2): GPT4Tokenizer: byte shuffle to match tiktoken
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
    CurvedArrow,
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
# Shared Sharp-Corner 3b1b Primitives for Tokenizer Scenes
# ---------------------------------------------------------------------------
def _tile(
    label: str,
    color: str = C_BLUE,
    width: float = 0.72,
    height: float = 0.54,
    font_size: int = 20,
    fill_mix: float = 0.16,
    text_color: str = C_WHITE,
    is_math: bool = False,
    stroke_width: float = 1.6,
) -> VGroup:
    """Sharp-corner 3b1b token or byte tile."""
    box = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, fill_mix),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=stroke_width,
    )
    if is_math:
        txt = MathTex(label, font_size=font_size, color=text_color)
    else:
        txt = Text(label, font=FONT_MONO, font_size=font_size, color=text_color)
    if txt.width > width - 0.10:
        txt.scale_to_fit_width(width - 0.10)
    txt.move_to(box.get_center())
    grp = VGroup(box, txt)
    grp.box = box
    grp.txt = txt
    return grp


def _gold_badge(
    label: str,
    width: float = 0.86,
    height: float = 0.48,
    font_size: int = 22,
    color: str = C_YELLOW,
    is_math: bool = True,
) -> VGroup:
    """High-contrast sharp-corner yellow/gold badge with crisp BLACK text."""
    box = Rectangle(
        width=width,
        height=height,
        fill_color=color,
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.6,
    )
    if is_math:
        txt = MathTex(label, font_size=font_size, color=BLACK)
    else:
        txt = Text(label, font=FONT_MONO, font_size=font_size, color=BLACK)
    if txt.width > width - 0.10:
        txt.scale_to_fit_width(width - 0.10)
    txt.move_to(box.get_center())
    grp = VGroup(box, txt)
    grp.box = box
    grp.txt = txt
    return grp


def _id_tray(
    ids: list[int | str],
    color: str = C_BLUE,
    cell_w: float = 0.56,
    cell_h: float = 0.44,
    gap: float = 0.05,
    font_size: int = 20,
    highlight_set: set[int] | None = None,
    hi_color: str = C_YELLOW,
) -> VGroup:
    """Horizontal tray of integer token IDs in Computer Modern MathTex."""
    hi = highlight_set or set()
    cells = VGroup()
    for idx_i, val in enumerate(ids):
        is_hi = idx_i in hi
        if is_hi:
            t = _gold_badge(str(val), width=cell_w, height=cell_h, font_size=font_size, color=hi_color, is_math=True)
        else:
            t = _tile(str(val), color=color, width=cell_w, height=cell_h, font_size=font_size, fill_mix=0.14, is_math=True)
        cells.add(t)
    cells.arrange(RIGHT, buff=gap)
    frame = Rectangle(
        width=cells.width + 0.14,
        height=cells.height + 0.14,
        fill_opacity=0.0,
        stroke_color=lerp_hex(C_DIM, color, 0.55),
        stroke_width=1.2,
    ).move_to(cells.get_center())
    grp = VGroup(frame, cells)
    grp.frame = frame
    grp.cells = cells
    return grp


def _kv_row(
    key_tex: str,
    val_text: str,
    color: str = C_BLUE,
    width: float = 4.60,
    height: float = 0.46,
    key_x_offset: float = 1.10,
    val_is_math: bool = False,
    tag_text: str = "",
) -> VGroup:
    """Sharp-corner key-value table row."""
    bg = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, 0.11),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.4,
    )
    key_mob = MathTex(key_tex, font_size=22, color=color)
    key_mob.move_to(bg.get_left() + RIGHT * (key_x_offset * 0.5))
    sep = Line(
        bg.get_top() + LEFT * (width / 2 - key_x_offset),
        bg.get_bottom() + LEFT * (width / 2 - key_x_offset),
        color=C_DIM,
        stroke_width=1.2,
    )
    if val_is_math:
        val_mob = MathTex(val_text, font_size=22, color=C_WHITE)
    else:
        val_mob = Text(val_text, font=FONT_MONO, font_size=18, color=C_WHITE)
    if tag_text:
        val_avail = (width - key_x_offset) * 0.62 - 0.20
        if val_mob.width > val_avail:
            val_mob.scale_to_fit_width(val_avail)
        val_mob.move_to(bg.get_left() + RIGHT * (key_x_offset + (width - key_x_offset) * 0.34))
        tag_mob = Text(tag_text, font=FONT_SANS, font_size=14, color=C_SILVER)
        tag_mob.move_to(bg.get_right() + LEFT * 0.92)
        grp = VGroup(bg, key_mob, sep, val_mob, tag_mob)
    else:
        val_avail = (width - key_x_offset) - 0.28
        if val_mob.width > val_avail:
            val_mob.scale_to_fit_width(val_avail)
        val_mob.move_to(bg.get_left() + RIGHT * (key_x_offset + (width - key_x_offset) * 0.50))
        grp = VGroup(bg, key_mob, sep, val_mob)
    grp.bg = bg
    grp.key_mob = key_mob
    grp.val_mob = val_mob
    return grp


def _banner(text: str, color: str = C_GREEN, width: float = 11.40, height: float = 0.68, y: float = -2.95) -> VGroup:
    """Clean bottom takeaway banner."""
    bg = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, 0.14),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.8,
    ).move_to([0.0, y, 0.0])
    lbl = Text(text, font=FONT_SANS, font_size=18, color=C_WHITE)
    if lbl.width > width - 0.40:
        lbl.scale_to_fit_width(width - 0.40)
    lbl.move_to(bg.get_center())
    return VGroup(bg, lbl)


# ===========================================================================
# SCENE 1: Step8G1 (8:g1) - Train BPE chunk by chunk
# ===========================================================================
class Step8G1(BeatScene):
    step_id = "8:g1"
    step_title = "Train BPE chunk by chunk"

    NARRATION = [
        # Chapter 1: Pre-Split into Chunks (3 cues)
        {
            "id": "g1_c1a_regex",
            "narration": "Before training begins, the regex pattern slices the raw text into isolated chunks of words, numbers, and punctuation.",
            "pause": 0.28,
        },
        {
            "id": "g1_c1b_bytes",
            "narration": "Each chunk converts independently into its own list of UTF eight byte integers, forming a list of lists.",
            "pause": 0.28,
        },
        {
            "id": "g1_c1c_walls",
            "narration": "Because chunks sit in separate lists, no consecutive pair can ever straddle a regex boundary.",
            "pause": 0.32,
        },
        # Chapter 2: Shared Pair Statistics (3 cues)
        {
            "id": "g1_c2a_stats_init",
            "narration": "In every merge round, we start with one empty dictionary called stats to collect pair counts across the whole corpus.",
            "pause": 0.28,
        },
        {
            "id": "g1_c2b_accumulate",
            "narration": "We loop over every chunk and pass the same stats dictionary into get stats so counts accumulate in place.",
            "pause": 0.30,
        },
        {
            "id": "g1_c2c_top_pair",
            "narration": "Once all chunks have voted, max picks the single most frequent pair and mints the next token ID.",
            "pause": 0.32,
        },
        # Chapter 3: Merge Inside Every Chunk (3 cues)
        {
            "id": "g1_c3a_per_chunk",
            "narration": "Next, a list comprehension runs merge on each chunk separately, replacing every match with the new ID.",
            "pause": 0.30,
        },
        {
            "id": "g1_c3b_record",
            "narration": "We record the merge pair and concatenate its two child byte strings into the vocabulary table.",
            "pause": 0.28,
        },
        {
            "id": "g1_c3c_repeat",
            "narration": "Repeating this loop for every merge builds longer word pieces while keeping spaces and punctuation cleanly separated.",
            "pause": 0.32,
        },
        # Chapter 4: Clean Learned Vocabulary (3 cues)
        {
            "id": "g1_c4a_no_cross",
            "narration": "Because every merge respects the chunk walls, no learned token ever traps a space or period inside a word.",
            "pause": 0.28,
        },
        {
            "id": "g1_c4b_saved",
            "narration": "At the end of training, the tokenizer saves merges for encoding and vocab for decoding.",
            "pause": 0.28,
        },
        {
            "id": "g1_c4c_takeaway",
            "narration": "Shared counts give global frequency statistics, while per-chunk merges guarantee structurally clean subword tokens.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Pre-Split into Chunks
        # -------------------------------------------------------------------
        with self.chapter(
            "Pre-Split into Chunks",
            "Regex pre-splitting turns text into isolated byte lists before BPE starts.",
            slug="ch1_presplit",
        ):
            with self.microbeat("g1_c1a_regex"):
                hdr1 = MathTex(r"\texttt{RegexTokenizer.train}\text{: chunk-isolated BPE}", font_size=32, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\text{re.findall}(\text{pattern},\text{text})", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                raw_box = Rectangle(
                    width=6.20,
                    height=0.58,
                    fill_color=C_CELL_BG,
                    fill_opacity=1.0,
                    stroke_color=C_GREY,
                    stroke_width=1.4,
                ).move_to([0.0, 2.25, 0.0])
                raw_txt = Text('"the cat. the rat."', font=FONT_MONO, font_size=22, color=C_WHITE).move_to(raw_box)
                raw_grp = VGroup(raw_box, raw_txt)

                chunk_specs = [
                    ("the", C_BLUE, 1.30),
                    ("␣cat", C_BLUE, 1.55),
                    (".", C_GOLD, 0.62),
                    ("␣the", C_BLUE, 1.55),
                    ("␣rat", C_BLUE, 1.55),
                    (".", C_GOLD, 0.62),
                ]
                gap_c = 0.34
                tot_w = sum(w for _, _, w in chunk_specs) + gap_c * (len(chunk_specs) - 1)
                cur_x = -tot_w / 2.0
                chunk_tiles = VGroup()
                walls = VGroup()
                chunk_xs = []
                for i, (lbl, col, w) in enumerate(chunk_specs):
                    cx = cur_x + w / 2.0
                    chunk_xs.append(cx)
                    t = _tile(lbl, color=col, width=w, height=0.60, font_size=21, fill_mix=0.16)
                    t.move_to([cx, 0.95, 0.0])
                    chunk_tiles.add(t)
                    if i < len(chunk_specs) - 1:
                        wx = cur_x + w + gap_c / 2.0
                        wall = DashedLine([wx, 1.48, 0.0], [wx, -1.65, 0.0], color=C_TEAL, stroke_width=2.2, dash_length=0.10)
                        walls.add(wall)
                    cur_x += w + gap_c

                self.play(
                    FadeIn(raw_grp, shift=DOWN * 0.10),
                    run_time=self.cue_time(0.28, lo=0.35, hi=0.75, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.14) for c in chunk_tiles], lag_ratio=0.08),
                    LaggedStart(*[Create(w) for w in walls], lag_ratio=0.08),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g1_c1b_bytes"):
                byte_lists = [
                    [116, 104, 101],
                    [32, 99, 97, 116],
                    [46],
                    [32, 116, 104, 101],
                    [32, 114, 97, 116],
                    [46],
                ]
                trays = VGroup()
                arrows_down = VGroup()
                for i, b_list in enumerate(byte_lists):
                    col = C_GOLD if len(b_list) == 1 else C_BLUE
                    # Vertical column of bytes inside each chunk so all 6 fit cleanly without horizontal collision
                    col_cells = VGroup()
                    for b in b_list:
                        col_cells.add(_tile(str(b), color=col, width=0.72, height=0.38, font_size=18, is_math=True))
                    col_cells.arrange(DOWN, buff=0.06)
                    frame = Rectangle(
                        width=col_cells.width + 0.14,
                        height=col_cells.height + 0.14,
                        fill_opacity=0.0,
                        stroke_color=lerp_hex(C_DIM, col, 0.55),
                        stroke_width=1.2,
                    ).move_to(col_cells)
                    tray = VGroup(frame, col_cells)
                    tray.move_to([chunk_xs[i], -0.62, 0.0])
                    tray.align_to([chunk_xs[i], 0.20, 0.0], UP)
                    trays.add(tray)
                    arr = Arrow(
                        chunk_tiles[i].get_bottom() + DOWN * 0.04,
                        tray.get_top() + UP * 0.04,
                        buff=0.04,
                        color=C_GREY,
                        stroke_width=1.6,
                        tip_length=0.12,
                    )
                    arrows_down.add(arr)

                list_lbl = MathTex(r"\texttt{ids} = [\;[\,116,104,101\,],\;[\,32,99,97,116\,],\;\dots\;]", font_size=24, color=C_SILVER)
                list_lbl.move_to([0.0, -2.35, 0.0])

                self.play(
                    LaggedStart(*[Create(a) for a in arrows_down], lag_ratio=0.06),
                    LaggedStart(*[FadeIn(tr, shift=DOWN * 0.12) for tr in trays], lag_ratio=0.08),
                    FadeIn(list_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g1_c1c_walls"):
                # Show forbidden cross-boundary arcs at walls 1 and 4 (cat -> . and rat -> .)
                block_marks = VGroup()
                for w_idx in (1, 4):
                    wx = walls[w_idx].get_center()[0]
                    cross = MathTex(r"\times", font_size=34, color=C_RED).move_to([wx, -0.45, 0.0])
                    halo = Rectangle(
                        width=0.44,
                        height=0.44,
                        fill_color=lerp_hex("#000000", C_RED, 0.20),
                        fill_opacity=1.0,
                        stroke_color=C_RED,
                        stroke_width=1.8,
                    ).move_to(cross)
                    block_marks.add(VGroup(halo, cross))

                wall_note = Text(
                    "Regex walls forbid pairs like (116, 46) from crossing between lists",
                    font=FONT_SANS,
                    font_size=18,
                    color=C_RED,
                ).move_to([0.0, -2.95, 0.0])

                self.play(
                    LaggedStart(*[FadeIn(b, scale=0.8) for b in block_marks], lag_ratio=0.20),
                    FadeIn(wall_note, shift=UP * 0.08),
                    LaggedStart(
                        *[ShowPassingFlash(w.copy().set_color(C_YELLOW).set_stroke(width=3.2), time_width=0.5) for w in walls],
                        lag_ratio=0.08,
                    ),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            ch1_grp = VGroup(raw_grp, chunk_tiles, walls, trays, arrows_down, list_lbl, block_marks, wall_note)

        # -------------------------------------------------------------------
        # CHAPTER 2: Shared Pair Statistics
        # -------------------------------------------------------------------
        with self.chapter(
            "Shared Pair Statistics",
            "One shared stats dict accumulates pair counts across all chunks in place.",
            slug="ch2_shared_stats",
        ):
            with self.microbeat("g1_c2a_stats_init"):
                hdr2 = MathTex(r"\texttt{for chunk\_ids in ids: get\_stats(chunk\_ids, stats)}", font_size=30, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\text{shared }\texttt{stats}\text{ dict}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(FadeOut(ch1_grp), run_time=self.cue_time(0.20, lo=0.25, hi=0.40), rate_func=smooth)

                # Left side: 4 active chunks as horizontal trays
                left_title = Text("Isolated chunk byte lists", font=FONT_SANS, font_size=18, color=C_BLUE)
                left_title.move_to([-3.25, 2.35, 0.0])

                chunk_rows_data = [
                    ("the", [116, 104, 101]),
                    ("␣cat", [32, 99, 97, 116]),
                    ("␣the", [32, 116, 104, 101]),
                    ("␣rat", [32, 114, 97, 116]),
                ]
                left_rows = VGroup()
                for lbl, vals in chunk_rows_data:
                    tag = Text(lbl, font=FONT_MONO, font_size=16, color=C_SILVER)
                    tray = _id_tray(vals, color=C_BLUE, cell_w=0.62, cell_h=0.44, gap=0.05, font_size=19)
                    row = VGroup(tag, tray)
                    tag.next_to(tray, LEFT, buff=0.22)
                    left_rows.add(row)
                left_rows.arrange(DOWN, buff=0.34, aligned_edge=RIGHT)
                left_rows.move_to([-3.25, 0.15, 0.0])

                # Right side: empty stats panel
                right_title = MathTex(r"\texttt{stats} = \{\,\}", font_size=26, color=C_TEAL)
                right_title.move_to([3.10, 2.35, 0.0])
                stats_panel = Rectangle(
                    width=5.40,
                    height=3.60,
                    fill_color=C_CELL_BG,
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.5,
                ).move_to([3.10, 0.15, 0.0])

                self.play(
                    FadeIn(left_title),
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.12) for r in left_rows], lag_ratio=0.10),
                    FadeIn(right_title),
                    FadeIn(stats_panel),
                    run_time=self.cue_time(0.88, lo=1.30, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g1_c2b_accumulate"):
                # Populate 4 pair count bars inside stats_panel
                stat_entries = [
                    (r"(97, 116)", "at", 2, C_GOLD),
                    (r"(116, 104)", "th", 2, C_BLUE),
                    (r"(104, 101)", "he", 2, C_BLUE),
                    (r"(32, 99)", "␣c", 1, C_GREY),
                ]
                stat_rows = VGroup()
                bar_max_w = 1.65
                for pair_tex, ch_lbl, cnt, col in stat_entries:
                    p_mob = MathTex(pair_tex, font_size=21, color=C_WHITE)
                    c_mob = Text(f"'{ch_lbl}'", font=FONT_MONO, font_size=15, color=C_SILVER)
                    bar = Rectangle(
                        width=bar_max_w * (cnt / 2.0),
                        height=0.30,
                        fill_color=lerp_hex("#000000", col, 0.72),
                        fill_opacity=1.0,
                        stroke_color=col,
                        stroke_width=1.4,
                    )
                    cnt_mob = MathTex(str(cnt), font_size=22, color=col)
                    row_g = VGroup(p_mob, c_mob, bar, cnt_mob)
                    p_mob.move_to([0.0, 0.0, 0.0])
                    c_mob.move_to([1.18, 0.0, 0.0])
                    bar.align_to([1.75, 0.0, 0.0], LEFT).set_y(0.0)
                    cnt_mob.next_to(bar, RIGHT, buff=0.16)
                    row_g.bar = bar
                    stat_rows.add(row_g)
                stat_rows.arrange(DOWN, buff=0.36, aligned_edge=LEFT)
                stat_rows.move_to(stats_panel.get_center() + LEFT * 0.15)

                feed_arrow = Arrow(
                    left_rows.get_right() + RIGHT * 0.10,
                    stats_panel.get_left() + LEFT * 0.10,
                    color=C_TEAL,
                    stroke_width=2.4,
                    tip_length=0.16,
                )

                self.play(
                    Create(feed_arrow),
                    LaggedStart(
                        *[ShowPassingFlash(SurroundingRectangle(r[1], color=C_TEAL, buff=0.05, stroke_width=2.4), time_width=0.5) for r in left_rows],
                        lag_ratio=0.18,
                    ),
                    LaggedStart(*[FadeIn(sr, shift=RIGHT * 0.12) for sr in stat_rows], lag_ratio=0.18),
                    run_time=self.cue_time(0.90, lo=1.50, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g1_c2c_top_pair"):
                # Highlight top pair (97, 116) and mint ID 256
                hi_box = SurroundingRectangle(stat_rows[0], color=C_YELLOW, buff=0.08, stroke_width=2.4)
                mint_badge = _gold_badge("256", width=1.10, height=0.56, font_size=26, color=C_YELLOW, is_math=True)
                mint_lbl = MathTex(r"\texttt{pair} = (97, 116) \;\rightarrow\; \texttt{idx} =", font_size=25, color=C_YELLOW)
                mint_row = VGroup(mint_lbl, mint_badge).arrange(RIGHT, buff=0.18)
                mint_row.move_to([0.0, -2.55, 0.0])

                self.play(
                    Create(hi_box),
                    FadeIn(mint_row, shift=UP * 0.12),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            ch2_grp = VGroup(left_title, left_rows, right_title, stats_panel, stat_rows, feed_arrow, hi_box, mint_row)

        # -------------------------------------------------------------------
        # CHAPTER 3: Merge Inside Every Chunk
        # -------------------------------------------------------------------
        with self.chapter(
            "Merge Inside Every Chunk",
            "Apply merge(chunk_ids, pair, idx) independently inside each chunk list.",
            slug="ch3_merge_chunks",
        ):
            with self.microbeat("g1_c3a_per_chunk"):
                hdr3 = MathTex(r"\texttt{ids = [merge(ch, pair, idx) for ch in ids]}", font_size=30, color=C_GOLD)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"(97,116)\rightarrow 256", color=C_YELLOW, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(FadeOut(ch2_grp), run_time=self.cue_time(0.20, lo=0.25, hi=0.40), rate_func=smooth)

                # Before (left) -> After (right) for 4 chunks
                before_specs = [
                    ("the", [116, 104, 101], set()),
                    ("␣cat", [32, 99, 97, 116], {2, 3}),
                    ("␣the", [32, 116, 104, 101], set()),
                    ("␣rat", [32, 114, 97, 116], {2, 3}),
                ]
                after_specs = [
                    ([116, 104, 101], set()),
                    ([32, 99, 256], {2}),
                    ([32, 116, 104, 101], set()),
                    ([32, 114, 256], {2}),
                ]
                before_grp = VGroup()
                after_grp = VGroup()
                m_arrows = VGroup()
                ys = [1.85, 0.90, -0.05, -1.00]
                for idx_r, ((lbl, b_vals, b_hi), (a_vals, a_hi)) in enumerate(zip(before_specs, after_specs)):
                    y = ys[idx_r]
                    tag = Text(lbl, font=FONT_MONO, font_size=16, color=C_SILVER).move_to([-5.30, y, 0.0])
                    b_tray = _id_tray(b_vals, color=C_BLUE, cell_w=0.60, cell_h=0.44, gap=0.05, font_size=18, highlight_set=b_hi, hi_color=C_GOLD)
                    b_tray.align_to([-4.65, y, 0.0], LEFT).set_y(y)
                    a_tray = _id_tray(a_vals, color=C_TEAL, cell_w=0.60, cell_h=0.44, gap=0.05, font_size=18, highlight_set=a_hi, hi_color=C_YELLOW)
                    a_tray.align_to([1.35, y, 0.0], LEFT).set_y(y)
                    arr = Arrow([-1.50, y, 0.0], [1.10, y, 0.0], color=C_GOLD if b_hi else C_DIM, stroke_width=2.2 if b_hi else 1.4, tip_length=0.14)
                    before_grp.add(VGroup(tag, b_tray))
                    after_grp.add(a_tray)
                    m_arrows.add(arr)

                self.play(
                    LaggedStart(*[FadeIn(b, shift=RIGHT * 0.10) for b in before_grp], lag_ratio=0.08),
                    LaggedStart(*[Create(a) for a in m_arrows], lag_ratio=0.10),
                    LaggedStart(*[FadeIn(a, shift=RIGHT * 0.14) for a in after_grp], lag_ratio=0.10),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g1_c3b_record"):
                rec_left = _kv_row(r"\texttt{merges}[(97,116)]", r"256", color=C_YELLOW, width=5.10, height=0.54, key_x_offset=3.20, val_is_math=True)
                rec_left.move_to([-2.95, -2.25, 0.0])
                rec_right = _kv_row(r"\texttt{vocab}[256]", 'b"a" + b"t" = b"at"', color=C_TEAL, width=5.40, height=0.54, key_x_offset=2.05, val_is_math=False)
                rec_right.move_to([2.90, -2.25, 0.0])

                self.play(
                    FadeIn(rec_left, shift=UP * 0.10),
                    FadeIn(rec_right, shift=UP * 0.10),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g1_c3c_repeat"):
                next_note = _banner(
                    "Round 2: (116, 104) -> 257 ('th')   |   Round 3: (257, 101) -> 258 ('the')   |   Walls stay intact",
                    color=C_BLUE,
                    y=-3.05,
                    height=0.56,
                )
                flashes = [
                    ShowPassingFlash(SurroundingRectangle(after_grp[0], color=C_BLUE, buff=0.05, stroke_width=2.4), time_width=0.55),
                    ShowPassingFlash(SurroundingRectangle(after_grp[2], color=C_BLUE, buff=0.05, stroke_width=2.4), time_width=0.55),
                ]
                self.play(
                    FadeIn(next_note, shift=UP * 0.08),
                    *flashes,
                    run_time=self.cue_time(0.88, lo=1.30, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            ch3_grp = VGroup(before_grp, after_grp, m_arrows, rec_left, rec_right, next_note)

        # -------------------------------------------------------------------
        # CHAPTER 4: Clean Learned Vocabulary
        # -------------------------------------------------------------------
        with self.chapter(
            "Clean Learned Vocabulary",
            "Per-chunk BPE saves clean merges and vocab with zero cross-boundary pollution.",
            slug="ch4_clean_vocab",
        ):
            with self.microbeat("g1_c4a_no_cross"):
                hdr4 = MathTex(r"\text{Result: Clean Subword Vocabulary}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\text{0 interior spaces}", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(FadeOut(ch3_grp), run_time=self.cue_time(0.20, lo=0.25, hi=0.40), rate_func=smooth)

                v_title = Text("Learned RegexTokenizer vocab", font=FONT_SANS, font_size=18, color=C_TEAL)
                v_title.move_to([-2.95, 2.25, 0.0])

                v_rows = VGroup(
                    _kv_row("256", 'b"at"', C_TEAL, width=5.10, height=0.48, key_x_offset=1.00, tag_text="clean suffix"),
                    _kv_row("257", 'b"th"', C_TEAL, width=5.10, height=0.48, key_x_offset=1.00, tag_text="clean stem"),
                    _kv_row("258", 'b"the"', C_BLUE, width=5.10, height=0.48, key_x_offset=1.00, tag_text="whole word"),
                    _kv_row("259", 'b" the"', C_BLUE, width=5.10, height=0.48, key_x_offset=1.00, tag_text="leading space only"),
                )
                v_rows.arrange(DOWN, buff=0.18)
                v_rows.move_to([-2.95, 0.45, 0.0])

                chk_panel = Rectangle(
                    width=5.10,
                    height=2.48,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.09),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.6,
                ).move_to([3.05, 0.45, 0.0])
                chk_title = Text("Boundary Guarantees", font=FONT_SANS, font_size=18, color=C_GREEN).move_to([3.05, 1.32, 0.0])
                chk1 = Text("No space after byte 0 in any token", font=FONT_SANS, font_size=16, color=C_WHITE).move_to([3.05, 0.65, 0.0])
                chk2 = Text("No letter + punctuation merges", font=FONT_SANS, font_size=16, color=C_WHITE).move_to([3.05, 0.08, 0.0])
                chk3 = Text("Global pair counts across all chunks", font=FONT_SANS, font_size=16, color=C_SILVER).move_to([3.05, -0.48, 0.0])
                chk_grp = VGroup(chk_panel, chk_title, chk1, chk2, chk3)

                self.play(
                    FadeIn(v_title),
                    LaggedStart(*[FadeIn(r, shift=DOWN * 0.10) for r in v_rows], lag_ratio=0.12),
                    FadeIn(chk_grp, shift=LEFT * 0.14),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g1_c4b_saved"):
                m_box = Rectangle(
                    width=4.80,
                    height=0.82,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.6,
                ).move_to([-2.95, -1.65, 0.0])
                m_txt = VGroup(
                    MathTex(r"\texttt{self.merges}", font_size=24, color=C_BLUE),
                    Text("used in encode()", font=FONT_SANS, font_size=15, color=C_SILVER),
                ).arrange(DOWN, buff=0.06).move_to(m_box)

                vb_box = Rectangle(
                    width=4.80,
                    height=0.82,
                    fill_color=lerp_hex("#000000", C_TEAL, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.6,
                ).move_to([3.05, -1.65, 0.0])
                vb_txt = VGroup(
                    MathTex(r"\texttt{self.vocab}", font_size=24, color=C_TEAL),
                    Text("used in decode()", font=FONT_SANS, font_size=15, color=C_SILVER),
                ).arrange(DOWN, buff=0.06).move_to(vb_box)

                saved_grp = VGroup(m_box, m_txt, vb_box, vb_txt)
                self.play(
                    FadeIn(saved_grp, shift=UP * 0.12),
                    run_time=self.cue_time(0.86, lo=1.10, hi=2.60, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g1_c4c_takeaway"):
                take = _banner(
                    "Accumulate get_stats across chunks  |  Merge inside each chunk  |  Clean subword tokens",
                    color=C_GREEN,
                    y=-2.90,
                )
                self.play(
                    FadeIn(take, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(m_box, color=C_YELLOW, buff=0.04, stroke_width=2.4), time_width=0.55),
                    ShowPassingFlash(SurroundingRectangle(vb_box, color=C_YELLOW, buff=0.04, stroke_width=2.4), time_width=0.55),
                    run_time=self.cue_time(0.88, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 2: Step8G2 (8:g2) - Encode chunk by chunk, then join the ids
# ===========================================================================
class Step8G2(BeatScene):
    step_id = "8:g2"
    step_title = "Encode chunk by chunk, then join the ids"

    NARRATION = [
        # Chapter 1: Regex Split at Encode Time (3 cues)
        {
            "id": "g2_c1a_why_split",
            "narration": "Encoding new text must apply the exact same regex split used during training so token boundaries stay consistent.",
            "pause": 0.28,
        },
        {
            "id": "g2_c1b_encode_bytes",
            "narration": "Each text chunk is encoded into its own raw UTF eight byte sequence before any merges run.",
            "pause": 0.28,
        },
        {
            "id": "g2_c1c_isolate",
            "narration": "Processing chunks one by one stops the encoder from accidentally merging bytes across a boundary like an apostrophe.",
            "pause": 0.32,
        },
        # Chapter 2: Inside _encode_chunk (3 cues)
        {
            "id": "g2_c2a_rank_scan",
            "narration": "Inside encode chunk, we scan all adjacent byte pairs and look up each pair's rank in self merges.",
            "pause": 0.28,
        },
        {
            "id": "g2_c2b_min_merge",
            "narration": "We always merge the pair with the lowest merge index first, replaying the exact order learned during training.",
            "pause": 0.30,
        },
        {
            "id": "g2_c2c_stop",
            "narration": "When no remaining pair exists in self merges, the while loop breaks and returns that chunk's final token IDs.",
            "pause": 0.32,
        },
        # Chapter 3: Concatenate with ids.extend (3 cues)
        {
            "id": "g2_c3a_loop",
            "narration": "Encode ordinary loops over every chunk, calls encode chunk, and appends all resulting IDs with ids extend.",
            "pause": 0.28,
        },
        {
            "id": "g2_c3b_extend_vs_append",
            "narration": "Using extend flattens each chunk list into one continuous integer sequence instead of nesting lists inside lists.",
            "pause": 0.30,
        },
        {
            "id": "g2_c3c_compress",
            "narration": "The flat output sequence is much shorter than the raw byte stream while preserving every single character.",
            "pause": 0.32,
        },
        # Chapter 4: Lossless Round-Trip (3 cues)
        {
            "id": "g2_c4a_decode_back",
            "narration": "Passing those flat IDs into decode looks up each token's bytes in vocab and concatenates them back together.",
            "pause": 0.28,
        },
        {
            "id": "g2_c4b_exact",
            "narration": "Decoding as UTF eight recovers the exact original string character for character, including spaces and punctuation.",
            "pause": 0.28,
        },
        {
            "id": "g2_c4c_takeaway",
            "narration": "Splitting by regex, merging per chunk, and extending into one flat list makes ordinary BPE encoding fast and faithful.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Regex Split at Encode Time
        # -------------------------------------------------------------------
        with self.chapter(
            "Regex Split at Encode Time",
            "Split incoming text with the compiled pattern before touching BPE merges.",
            slug="ch1_encode_split",
        ):
            with self.microbeat("g2_c1a_why_split"):
                hdr1 = MathTex(r"\texttt{encode\_ordinary(text)}\text{: split then encode}", font_size=32, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\text{same regex as train}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                in_box = Rectangle(
                    width=5.40,
                    height=0.58,
                    fill_color=C_CELL_BG,
                    fill_opacity=1.0,
                    stroke_color=C_GREY,
                    stroke_width=1.4,
                ).move_to([0.0, 2.30, 0.0])
                in_txt = Text('"the cat\'s hat!"', font=FONT_MONO, font_size=22, color=C_WHITE).move_to(in_box)
                in_grp = VGroup(in_box, in_txt)

                chunk_specs = [
                    ("the", C_BLUE, 1.35),
                    ("␣cat", C_BLUE, 1.65),
                    ("'s", C_PURPLE, 1.05),
                    ("␣hat", C_BLUE, 1.65),
                    ("!", C_GOLD, 0.72),
                ]
                gap_c = 0.36
                tot_w = sum(w for _, _, w in chunk_specs) + gap_c * (len(chunk_specs) - 1)
                cur_x = -tot_w / 2.0
                chunk_tiles = VGroup()
                walls = VGroup()
                chunk_xs = []
                for i, (lbl, col, w) in enumerate(chunk_specs):
                    cx = cur_x + w / 2.0
                    chunk_xs.append(cx)
                    t = _tile(lbl, color=col, width=w, height=0.60, font_size=21, fill_mix=0.16)
                    t.move_to([cx, 1.05, 0.0])
                    chunk_tiles.add(t)
                    if i < len(chunk_specs) - 1:
                        wx = cur_x + w + gap_c / 2.0
                        walls.add(DashedLine([wx, 1.50, 0.0], [wx, -1.35, 0.0], color=C_TEAL, stroke_width=2.0, dash_length=0.10))
                    cur_x += w + gap_c

                self.play(FadeIn(in_grp, shift=DOWN * 0.10), run_time=self.cue_time(0.28, lo=0.35, hi=0.70, leave=0.25), rate_func=smooth)
                self.play(
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.14) for c in chunk_tiles], lag_ratio=0.10),
                    LaggedStart(*[Create(w) for w in walls], lag_ratio=0.10),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g2_c1b_encode_bytes"):
                raw_bytes_list = [
                    [116, 104, 101],
                    [32, 99, 97, 116],
                    [39, 115],
                    [32, 104, 97, 116],
                    [33],
                ]
                byte_cols = VGroup()
                arrs = VGroup()
                for i, bl in enumerate(raw_bytes_list):
                    col = chunk_specs[i][1]
                    cells = VGroup(*[_tile(str(b), color=col, width=0.74, height=0.36, font_size=17, is_math=True) for b in bl])
                    cells.arrange(DOWN, buff=0.05)
                    fr = Rectangle(
                        width=cells.width + 0.12,
                        height=cells.height + 0.12,
                        fill_opacity=0.0,
                        stroke_color=lerp_hex(C_DIM, col, 0.55),
                        stroke_width=1.2,
                    ).move_to(cells)
                    col_g = VGroup(fr, cells)
                    col_g.move_to([chunk_xs[i], -0.45, 0.0])
                    col_g.align_to([chunk_xs[i], 0.30, 0.0], UP)
                    byte_cols.add(col_g)
                    arrs.add(Arrow(chunk_tiles[i].get_bottom() + DOWN * 0.04, col_g.get_top() + UP * 0.04, buff=0.04, color=C_GREY, stroke_width=1.5, tip_length=0.12))

                self.play(
                    LaggedStart(*[Create(a) for a in arrs], lag_ratio=0.08),
                    LaggedStart(*[FadeIn(b, shift=DOWN * 0.10) for b in byte_cols], lag_ratio=0.08),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g2_c1c_isolate"):
                wall_hi = SurroundingRectangle(walls[1], color=C_PURPLE, buff=0.08, stroke_width=2.2)
                iso_note = _banner(
                    "Apostrophe wall blocks cross-chunk merges:  \"'the\" -> [39, 116, 104, 101]",
                    color=C_PURPLE,
                    y=-2.65,
                    height=0.60,
                )
                self.play(
                    Create(wall_hi),
                    FadeIn(iso_note, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(chunk_tiles[2], color=C_YELLOW, buff=0.05, stroke_width=2.6), time_width=0.55),
                    run_time=self.cue_time(0.90, lo=1.30, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            ch1_grp = VGroup(in_grp, chunk_tiles, walls, byte_cols, arrs, wall_hi, iso_note)

        # -------------------------------------------------------------------
        # CHAPTER 2: Inside _encode_chunk
        # -------------------------------------------------------------------
        with self.chapter(
            "Inside _encode_chunk",
            "Repeatedly merge the pair with the lowest merge index until no pair is in self.merges.",
            slug="ch2_encode_chunk",
        ):
            with self.microbeat("g2_c2a_rank_scan"):
                hdr2 = MathTex(r'\texttt{\_encode\_chunk(b" cat")}\text{: earliest merge wins}', font_size=30, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\min_{p}\;\texttt{merges.get}(p,\infty)", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(FadeOut(ch1_grp), run_time=self.cue_time(0.20, lo=0.25, hi=0.40), rate_func=smooth)

                step1_lbl = Text("Initial bytes:", font=FONT_SANS, font_size=18, color=C_SILVER).move_to([-4.60, 2.05, 0.0])
                step1_tray = _id_tray([32, 99, 97, 116], color=C_BLUE, cell_w=0.92, cell_h=0.58, gap=0.12, font_size=24)
                step1_tray.move_to([0.30, 2.05, 0.0])

                # Pair rank callouts below adjacent cells
                p1 = MathTex(r"(32,99)\mapsto\infty", font_size=22, color=C_GREY).move_to([-1.15, 1.10, 0.0])
                p2 = MathTex(r"(99,97)\mapsto\infty", font_size=22, color=C_GREY).move_to([0.30, 1.10, 0.0])
                p3 = MathTex(r"(97,116)\mapsto 256", font_size=22, color=C_YELLOW).move_to([1.95, 1.10, 0.0])
                pairs_r1 = VGroup(p1, p2, p3)

                self.play(
                    FadeIn(step1_lbl),
                    FadeIn(step1_tray, shift=DOWN * 0.12),
                    LaggedStart(*[FadeIn(p, shift=UP * 0.08) for p in pairs_r1], lag_ratio=0.18),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g2_c2b_min_merge"):
                p3_hi = SurroundingRectangle(p3, color=C_YELLOW, buff=0.07, stroke_width=2.2)

                step2_lbl = Text("Merge 1 (256):", font=FONT_SANS, font_size=18, color=C_GOLD).move_to([-4.60, 0.05, 0.0])
                step2_tray = _id_tray([32, 99, 256], color=C_BLUE, cell_w=0.92, cell_h=0.58, gap=0.12, font_size=24, highlight_set={2}, hi_color=C_YELLOW)
                step2_tray.move_to([0.30, 0.05, 0.0])

                p2a = MathTex(r"(32,99)\mapsto\infty", font_size=22, color=C_GREY).move_to([-0.55, -0.78, 0.0])
                p2b = MathTex(r"(99,256)\mapsto 263", font_size=22, color=C_YELLOW).move_to([1.45, -0.78, 0.0])

                step3_lbl = Text("Merge 2 (263):", font=FONT_SANS, font_size=18, color=C_TEAL).move_to([-4.60, -1.70, 0.0])
                step3_tray = _id_tray([32, 263], color=C_TEAL, cell_w=0.92, cell_h=0.58, gap=0.12, font_size=24, highlight_set={1}, hi_color=C_GOLD)
                step3_tray.move_to([0.30, -1.70, 0.0])

                self.play(
                    Create(p3_hi),
                    FadeIn(step2_lbl),
                    FadeIn(step2_tray, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.42, lo=0.70, hi=1.50, leave=0.25),
                    rate_func=smooth,
                )
                self.play(
                    FadeIn(p2a),
                    FadeIn(p2b),
                    FadeIn(step3_lbl),
                    FadeIn(step3_tray, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.88, lo=0.90, hi=1.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g2_c2c_stop"):
                stop_box = Rectangle(
                    width=5.60,
                    height=0.64,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.8,
                ).move_to([0.30, -2.80, 0.0])
                stop_txt = MathTex(r"(32,263)\notin\texttt{merges}\;\Rightarrow\;\texttt{break}\;\rightarrow\;[32,263]", font_size=23, color=C_GREEN).move_to(stop_box)
                stop_grp = VGroup(stop_box, stop_txt)

                self.play(
                    FadeIn(stop_grp, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(step3_tray, color=C_GREEN, buff=0.06, stroke_width=2.8), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            ch2_grp = VGroup(step1_lbl, step1_tray, pairs_r1, p3_hi, step2_lbl, step2_tray, p2a, p2b, step3_lbl, step3_tray, stop_grp)

        # -------------------------------------------------------------------
        # CHAPTER 3: Concatenate with ids.extend
        # -------------------------------------------------------------------
        with self.chapter(
            "Concatenate with ids.extend",
            "Join every chunk's encoded IDs into one flat integer list.",
            slug="ch3_extend_ids",
        ):
            with self.microbeat("g2_c3a_loop"):
                hdr3 = MathTex(r"\texttt{ids.extend(self.\_encode\_chunk(chunk\_bytes))}", font_size=30, color=C_GOLD)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\text{flat list of ints}", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(FadeOut(ch2_grp), run_time=self.cue_time(0.20, lo=0.25, hi=0.40), rate_func=smooth)

                per_chunk_ids = [
                    ("the", [258], C_BLUE),
                    ("␣cat", [32, 263], C_TEAL),
                    ("'s", [39, 115], C_PURPLE),
                    ("␣hat", [32, 104, 256], C_BLUE),
                    ("!", [33], C_GOLD),
                ]
                top_cards = VGroup()
                for lbl, id_list, col in per_chunk_ids:
                    t_lbl = Text(lbl, font=FONT_MONO, font_size=17, color=col)
                    t_tray = _id_tray(id_list, color=col, cell_w=0.62, cell_h=0.44, gap=0.05, font_size=19)
                    card = VGroup(t_lbl, t_tray).arrange(DOWN, buff=0.12)
                    top_cards.add(card)
                top_cards.arrange(RIGHT, buff=0.34, aligned_edge=UP)
                top_cards.move_to([0.0, 1.70, 0.0])

                flat_ids = [258, 32, 263, 39, 115, 32, 104, 256, 33]
                flat_colors = [C_BLUE, C_TEAL, C_TEAL, C_PURPLE, C_PURPLE, C_BLUE, C_BLUE, C_BLUE, C_GOLD]
                flat_cells = VGroup()
                for val, col in zip(flat_ids, flat_colors):
                    flat_cells.add(_tile(str(val), color=col, width=0.84, height=0.56, font_size=22, fill_mix=0.18, is_math=True))
                flat_cells.arrange(RIGHT, buff=0.08)
                flat_cells.move_to([0.0, -0.35, 0.0])
                flat_frame = Rectangle(
                    width=flat_cells.width + 0.20,
                    height=flat_cells.height + 0.20,
                    fill_opacity=0.0,
                    stroke_color=C_WHITE,
                    stroke_width=1.5,
                ).move_to(flat_cells)
                flat_lbl = MathTex(r"\texttt{ids} =", font_size=26, color=C_WHITE).next_to(flat_frame, LEFT, buff=0.22)
                flat_grp = VGroup(flat_lbl, flat_frame, flat_cells)

                join_arrows = VGroup()
                targets_x = [flat_cells[0].get_x(), flat_cells[1].get_x() + 0.45, flat_cells[3].get_x() + 0.45, flat_cells[6].get_x(), flat_cells[8].get_x()]
                for i, card in enumerate(top_cards):
                    join_arrows.add(
                        Arrow(
                            card.get_bottom() + DOWN * 0.06,
                            [targets_x[i], flat_frame.get_top()[1] + 0.06, 0.0],
                            buff=0.04,
                            color=per_chunk_ids[i][2],
                            stroke_width=1.8,
                            tip_length=0.12,
                        )
                    )

                self.play(
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.12) for c in top_cards], lag_ratio=0.10),
                    LaggedStart(*[Create(a) for a in join_arrows], lag_ratio=0.10),
                    FadeIn(flat_lbl),
                    Create(flat_frame),
                    LaggedStart(*[FadeIn(c, shift=DOWN * 0.10) for c in flat_cells], lag_ratio=0.06),
                    run_time=self.cue_time(0.90, lo=1.50, hi=3.20, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g2_c3b_extend_vs_append"):
                ok_box = Rectangle(
                    width=5.55,
                    height=0.66,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.5,
                ).move_to([-2.98, -1.65, 0.0])
                ok_txt = Text("ids.extend(chunk_ids) -> [258, 32, 263, ...]", font=FONT_MONO, font_size=15, color=C_GREEN)
                if ok_txt.width > ok_box.width - 0.28:
                    ok_txt.scale_to_fit_width(ok_box.width - 0.28)
                ok_txt.move_to(ok_box)

                bad_box = Rectangle(
                    width=5.55,
                    height=0.66,
                    fill_color=lerp_hex("#000000", C_RED, 0.10),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.5,
                ).move_to([2.98, -1.65, 0.0])
                bad_txt = Text("ids.append(chunk_ids) -> [[258], [32, 263]]", font=FONT_MONO, font_size=15, color=C_RED)
                if bad_txt.width > bad_box.width - 0.28:
                    bad_txt.scale_to_fit_width(bad_box.width - 0.28)
                bad_txt.move_to(bad_box)

                cmp_grp = VGroup(ok_box, ok_txt, bad_box, bad_txt)
                self.play(
                    FadeIn(cmp_grp, shift=UP * 0.10),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g2_c3c_compress"):
                # Compression bar at bottom
                raw_bar = Rectangle(width=5.60, height=0.34, fill_color=lerp_hex("#000000", C_GREY, 0.60), fill_opacity=1.0, stroke_color=C_GREY, stroke_width=1.2)
                raw_bar.align_to([-2.80, -2.55, 0.0], LEFT).set_y(-2.55)
                raw_l = MathTex(r"14\text{ UTF-8 bytes}", font_size=21, color=C_SILVER).next_to(raw_bar, LEFT, buff=0.20)

                tok_bar = Rectangle(width=5.60 * (9.0 / 14.0), height=0.34, fill_color=lerp_hex("#000000", C_TEAL, 0.78), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.6)
                tok_bar.align_to([-2.80, -3.05, 0.0], LEFT).set_y(-3.05)
                tok_l = MathTex(r"9\text{ token IDs}", font_size=21, color=C_TEAL).next_to(tok_bar, LEFT, buff=0.20)
                ratio_l = MathTex(r"1.56\times\text{ shorter}", font_size=22, color=C_YELLOW).next_to(tok_bar, RIGHT, buff=0.22)

                bars_grp = VGroup(raw_l, raw_bar, tok_l, tok_bar, ratio_l)
                self.play(
                    FadeIn(raw_l), GrowFromEdge(raw_bar, LEFT),
                    FadeIn(tok_l), GrowFromEdge(tok_bar, LEFT),
                    FadeIn(ratio_l, shift=RIGHT * 0.08),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            ch3_grp = VGroup(top_cards, join_arrows, flat_grp, cmp_grp, bars_grp)

        # -------------------------------------------------------------------
        # CHAPTER 4: Lossless Round-Trip
        # -------------------------------------------------------------------
        with self.chapter(
            "Lossless Round-Trip",
            "decode joins vocab bytes for every ID and restores the exact original string.",
            slug="ch4_roundtrip",
        ):
            with self.microbeat("g2_c4a_decode_back"):
                hdr4 = MathTex(r"\texttt{decode(encode\_ordinary(text)) == text}", font_size=32, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\text{lossless UTF-8}", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(FadeOut(ch3_grp), run_time=self.cue_time(0.20, lo=0.25, hi=0.40), rate_func=smooth)

                dec_pairs = [
                    ("258", 'b"the"', C_BLUE),
                    ("32", 'b" "', C_GREY),
                    ("263", 'b"cat"', C_TEAL),
                    ("39", 'b"\'"', C_PURPLE),
                    ("115", 'b"s"', C_PURPLE),
                    ("32", 'b" "', C_GREY),
                    ("104", 'b"h"', C_BLUE),
                    ("256", 'b"at"', C_BLUE),
                    ("33", 'b"!"', C_GOLD),
                ]
                id_row = VGroup()
                byte_row = VGroup()
                d_arrows = VGroup()
                for id_s, b_s, col in dec_pairs:
                    it = _tile(id_s, color=col, width=0.96, height=0.48, font_size=20, is_math=True)
                    bt = _tile(b_s, color=col, width=0.96, height=0.48, font_size=14, fill_mix=0.10)
                    id_row.add(it)
                    byte_row.add(bt)
                id_row.arrange(RIGHT, buff=0.12).move_to([0.0, 1.85, 0.0])
                byte_row.arrange(RIGHT, buff=0.12).move_to([0.0, 0.45, 0.0])
                for it, bt in zip(id_row, byte_row):
                    d_arrows.add(Arrow(it.get_bottom() + DOWN * 0.04, bt.get_top() + UP * 0.04, buff=0.04, color=C_SILVER, stroke_width=1.4, tip_length=0.10))

                self.play(
                    LaggedStart(*[FadeIn(it, shift=DOWN * 0.10) for it in id_row], lag_ratio=0.05),
                    LaggedStart(*[Create(a) for a in d_arrows], lag_ratio=0.05),
                    LaggedStart(*[FadeIn(bt, shift=DOWN * 0.10) for bt in byte_row], lag_ratio=0.05),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g2_c4b_exact"):
                out_box = Rectangle(
                    width=6.40,
                    height=0.72,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.15),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.8,
                ).move_to([0.0, -1.15, 0.0])
                out_txt = Text('"the cat\'s hat!"   (exact match)', font=FONT_MONO, font_size=21, color=C_GREEN).move_to(out_box)
                join_lbl = MathTex(r'\texttt{b"".join(...).decode("utf-8")}', font_size=22, color=C_SILVER).move_to([0.0, -0.35, 0.0])
                out_grp = VGroup(join_lbl, out_box, out_txt)

                self.play(
                    FadeIn(join_lbl),
                    FadeIn(out_box, shift=UP * 0.10),
                    FadeIn(out_txt),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g2_c4c_takeaway"):
                take = _banner(
                    "re.findall(pattern, text)   ->   _encode_chunk(chunk_bytes)   ->   ids.extend(chunk_ids)",
                    color=C_GREEN,
                    y=-2.70,
                )
                self.play(
                    FadeIn(take, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(out_box, color=C_YELLOW, buff=0.05, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.30, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 3: Step8G3 (8:g3) - encode: split out special tokens before BPE
# ===========================================================================
class Step8G3(BeatScene):
    step_id = "8:g3"
    step_title = "encode: split out special tokens before BPE"

    NARRATION = [
        # Chapter 1: Why Special Tokens Need a Policy (3 cues)
        {
            "id": "g3_c1a_problem",
            "narration": "Special tokens like end of text are control markers that must map to one dedicated ID, never chopped up by BPE.",
            "pause": 0.28,
        },
        {
            "id": "g3_c1b_policy",
            "narration": "The allowed special parameter guards against prompt injection by choosing which special markers are permitted.",
            "pause": 0.28,
        },
        {
            "id": "g3_c1c_fastpath",
            "narration": "If no special tokens are allowed for this call, encode skips straight to encode ordinary.",
            "pause": 0.30,
        },
        # Chapter 2: Building the Capturing Regex (3 cues)
        {
            "id": "g3_c2a_escape",
            "narration": "Because special tokens contain pipe characters that regex treats as alternation, we escape every token with re escape.",
            "pause": 0.28,
        },
        {
            "id": "g3_c2b_capture",
            "narration": "We join the escaped tokens with pipes and wrap the whole pattern in capturing parentheses.",
            "pause": 0.28,
        },
        {
            "id": "g3_c2c_resplit",
            "narration": "Those parentheses tell re split to keep every matched special token right inside the resulting list of parts.",
            "pause": 0.32,
        },
        # Chapter 3: Routing Ordinary vs Special Parts (3 cues)
        {
            "id": "g3_c3a_branch",
            "narration": "Now we iterate over the split parts and route each piece down one of two distinct paths.",
            "pause": 0.28,
        },
        {
            "id": "g3_c3b_special_append",
            "narration": "When a part matches the special dictionary, we look up its single integer ID and append it directly to ids.",
            "pause": 0.30,
        },
        {
            "id": "g3_c3c_ordinary_extend",
            "narration": "Every ordinary text segment goes to encode ordinary, and its list of BPE token IDs is extended into ids.",
            "pause": 0.32,
        },
        # Chapter 4: Custom Subsets & Round-Trip (3 cues)
        {
            "id": "g3_c4a_subset",
            "narration": "Passing a custom set allows only the listed markers, so unlisted markers fall back to ordinary BPE bytes.",
            "pause": 0.28,
        },
        {
            "id": "g3_c4b_decode",
            "narration": "During decoding, regular IDs read from vocab while special IDs read from inverse special tokens.",
            "pause": 0.28,
        },
        {
            "id": "g3_c4c_takeaway",
            "narration": "Escaping, capturing with re split, and branching append versus extend cleanly integrates special tokens around BPE.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Why Special Tokens Need a Policy
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Special Tokens Need a Policy",
            "Control markers must stay atomic and be gated by allowed_special.",
            slug="ch1_special_policy",
        ):
            with self.microbeat("g3_c1a_problem"):
                hdr1 = MathTex(r"\texttt{encode(text, allowed\_special)}\text{: atomic control IDs}", font_size=30, color=C_GOLD)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\text{special}\rightarrow\text{single ID}", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                sp_input = VGroup(
                    _tile("the cat", color=C_BLUE, width=2.20, height=0.58, font_size=20),
                    _gold_badge("<|endoftext|>", width=3.10, height=0.58, font_size=19, color=C_GOLD, is_math=False),
                    _tile("the hat", color=C_BLUE, width=2.20, height=0.58, font_size=20),
                ).arrange(RIGHT, buff=0.06).move_to([0.0, 2.20, 0.0])

                # Wrong chop vs Right atomic
                bad_lbl = Text("Naive BPE chops marker:", font=FONT_SANS, font_size=16, color=C_RED).move_to([-3.25, 1.10, 0.0])
                bad_chops = VGroup(
                    *[_tile(s, color=C_RED, width=0.68, height=0.42, font_size=14) for s in ["<", "|", "end", "of", "text", "|>"]]
                ).arrange(RIGHT, buff=0.05).move_to([-3.25, 0.48, 0.0])

                good_lbl = Text("Special token lookup:", font=FONT_SANS, font_size=16, color=C_GREEN).move_to([3.25, 1.10, 0.0])
                good_tile = _gold_badge("266", width=1.45, height=0.52, font_size=26, color=C_YELLOW, is_math=True).move_to([3.25, 0.48, 0.0])

                self.play(
                    FadeIn(sp_input, shift=DOWN * 0.12),
                    FadeIn(bad_lbl),
                    LaggedStart(*[FadeIn(b, shift=DOWN * 0.08) for b in bad_chops], lag_ratio=0.08),
                    FadeIn(good_lbl),
                    FadeIn(good_tile, scale=0.85),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g3_c1b_policy"):
                pol_title = Text("allowed_special security modes", font=FONT_SANS, font_size=17, color=C_SILVER).move_to([0.0, -0.30, 0.0])
                pol_rows = VGroup(
                    _kv_row(r'\texttt{"none\_raise"}', "default: raise AssertionError if found", C_RED, width=9.60, height=0.44, key_x_offset=2.60),
                    _kv_row(r'\texttt{"none"}', "ignore specials; encode as ordinary text", C_GREY, width=9.60, height=0.44, key_x_offset=2.60),
                    _kv_row(r'\texttt{"all"}', "allow every registered special token", C_GREEN, width=9.60, height=0.44, key_x_offset=2.60),
                    _kv_row(r'\texttt{set(...)}', "allow only the explicitly named subset", C_TEAL, width=9.60, height=0.44, key_x_offset=2.60),
                ).arrange(DOWN, buff=0.10).move_to([0.0, -1.68, 0.0])

                self.play(
                    FadeIn(pol_title),
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.12) for r in pol_rows], lag_ratio=0.14),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g3_c1c_fastpath"):
                fp = _banner(
                    "Fast path:  if not special: return self.encode_ordinary(text)",
                    color=C_BLUE,
                    y=-3.05,
                    height=0.54,
                )
                self.play(
                    FadeIn(fp, shift=UP * 0.08),
                    ShowPassingFlash(SurroundingRectangle(pol_rows[1], color=C_BLUE, buff=0.04, stroke_width=2.2), time_width=0.55),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.70, leave=0.25),
                    rate_func=smooth,
                )

            ch1_grp = VGroup(sp_input, bad_lbl, bad_chops, good_lbl, good_tile, pol_title, pol_rows, fp)

        # -------------------------------------------------------------------
        # CHAPTER 2: Building the Capturing Regex
        # -------------------------------------------------------------------
        with self.chapter(
            "Building the Capturing Regex",
            "Escape special tokens and wrap in (...) so re.split preserves matched delimiters.",
            slug="ch2_capturing_regex",
        ):
            with self.microbeat("g3_c2a_escape"):
                hdr2 = MathTex(r'\texttt{special\_pattern = "(" + "|".join(re.escape(k)) + ")"}', font_size=26, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\texttt{re.escape}\text{ guards }\texttt{|}", color=C_RED, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(FadeOut(ch1_grp), run_time=self.cue_time(0.20, lo=0.25, hi=0.40), rate_func=smooth)

                raw_sp = _tile("<|endoftext|>", color=C_RED, width=3.50, height=0.64, font_size=22).move_to([-3.30, 1.85, 0.0])
                raw_note = Text("unescaped | means regex OR!", font=FONT_SANS, font_size=15, color=C_RED).next_to(raw_sp, DOWN, buff=0.14)

                esc_arr = Arrow([-1.35, 1.85, 0.0], [0.45, 1.85, 0.0], color=C_TEAL, stroke_width=2.2)
                esc_lbl = Text("re.escape", font=FONT_MONO, font_size=16, color=C_TEAL).next_to(esc_arr, UP, buff=0.08)

                esc_sp = _tile(r"\<\|endoftext\|\>", color=C_TEAL, width=4.40, height=0.64, font_size=21).move_to([2.90, 1.85, 0.0])
                esc_note = Text("literal characters only", font=FONT_SANS, font_size=15, color=C_TEAL).next_to(esc_sp, DOWN, buff=0.14)

                esc_grp = VGroup(raw_sp, raw_note, esc_arr, esc_lbl, esc_sp, esc_note)
                self.play(
                    FadeIn(raw_sp, shift=RIGHT * 0.10),
                    FadeIn(raw_note),
                    Create(esc_arr),
                    FadeIn(esc_lbl),
                    FadeIn(esc_sp, shift=RIGHT * 0.14),
                    FadeIn(esc_note),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g3_c2b_capture"):
                # Show capturing parentheses wrapping the alternation
                lp = _gold_badge("(", width=0.52, height=0.66, font_size=28, color=C_YELLOW, is_math=False)
                mid = _tile(r"\<\|endoftext\|\>|\<\|im\_start\|\>", color=C_BLUE, width=7.20, height=0.66, font_size=19)
                rp = _gold_badge(")", width=0.52, height=0.66, font_size=28, color=C_YELLOW, is_math=False)
                pat_row = VGroup(lp, mid, rp).arrange(RIGHT, buff=0.08).move_to([0.0, 0.15, 0.0])
                cap_note = Text("Capturing group (...) retains matched special tokens in re.split output", font=FONT_SANS, font_size=17, color=C_YELLOW)
                cap_note.move_to([0.0, -0.52, 0.0])

                self.play(
                    FadeIn(mid, shift=DOWN * 0.10),
                    FadeIn(lp, shift=RIGHT * 0.16),
                    FadeIn(rp, shift=LEFT * 0.16),
                    FadeIn(cap_note, shift=UP * 0.08),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g3_c2c_resplit"):
                res_lbl = MathTex(r"\texttt{special\_chunks} =", font_size=24, color=C_SILVER).move_to([-4.65, -1.85, 0.0])
                part0 = _tile('"the cat"', color=C_BLUE, width=2.25, height=0.64, font_size=20)
                part1 = _gold_badge('"<|endoftext|>"', width=3.35, height=0.64, font_size=19, color=C_GOLD, is_math=False)
                part2 = _tile('"the hat"', color=C_BLUE, width=2.25, height=0.64, font_size=20)
                parts_row = VGroup(part0, part1, part2).arrange(RIGHT, buff=0.26).move_to([1.10, -1.85, 0.0])

                self.play(
                    FadeIn(res_lbl),
                    LaggedStart(*[FadeIn(p, shift=DOWN * 0.14) for p in parts_row], lag_ratio=0.16),
                    ShowPassingFlash(SurroundingRectangle(part1, color=C_YELLOW, buff=0.06, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            ch2_grp = VGroup(esc_grp, pat_row, cap_note, res_lbl, parts_row)

        # -------------------------------------------------------------------
        # CHAPTER 3: Routing Ordinary vs Special Parts
        # -------------------------------------------------------------------
        with self.chapter(
            "Routing Ordinary vs Special Parts",
            "Append special IDs directly and extend ordinary BPE chunks into one flat list.",
            slug="ch3_routing",
        ):
            with self.microbeat("g3_c3a_branch"):
                hdr3 = MathTex(r"\texttt{if part in special: append \; else: extend}", font_size=30, color=C_BLUE)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\text{two-lane router}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(FadeOut(ch2_grp), run_time=self.cue_time(0.20, lo=0.25, hi=0.40), rate_func=smooth)

                src_box = _tile("part in special_chunks", color=C_SILVER, width=3.40, height=0.64, font_size=17).move_to([-4.25, 0.70, 0.0])

                lane_sp = Rectangle(
                    width=5.40,
                    height=0.92,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.6,
                ).move_to([1.95, 1.55, 0.0])
                lane_sp_txt = VGroup(
                    Text("if part in special:", font=FONT_MONO, font_size=16, color=C_GOLD),
                    Text("ids.append(special[part])", font=FONT_MONO, font_size=16, color=C_WHITE),
                ).arrange(DOWN, buff=0.08).move_to(lane_sp)

                lane_ord = Rectangle(
                    width=5.40,
                    height=0.92,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.6,
                ).move_to([1.95, -0.15, 0.0])
                lane_ord_txt = VGroup(
                    Text("else (ordinary text):", font=FONT_MONO, font_size=16, color=C_BLUE),
                    Text("ids.extend(self.encode_ordinary(part))", font=FONT_MONO, font_size=15, color=C_WHITE),
                ).arrange(DOWN, buff=0.08).move_to(lane_ord)

                arr_top = Arrow(src_box.get_right() + RIGHT * 0.06, lane_sp.get_left() + LEFT * 0.06, color=C_GOLD, stroke_width=2.0)
                arr_bot = Arrow(src_box.get_right() + RIGHT * 0.06, lane_ord.get_left() + LEFT * 0.06, color=C_BLUE, stroke_width=2.0)

                router_grp = VGroup(src_box, lane_sp, lane_sp_txt, lane_ord, lane_ord_txt, arr_top, arr_bot)
                self.play(
                    FadeIn(src_box, shift=RIGHT * 0.10),
                    Create(arr_top), Create(arr_bot),
                    FadeIn(lane_sp, shift=LEFT * 0.10), FadeIn(lane_sp_txt),
                    FadeIn(lane_ord, shift=LEFT * 0.10), FadeIn(lane_ord_txt),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g3_c3b_special_append"):
                sp_pill = _gold_badge('"<|endoftext|>" -> 266', width=4.20, height=0.56, font_size=18, color=C_YELLOW, is_math=False)
                sp_pill.move_to([1.95, 2.52, 0.0])

                self.play(
                    FadeIn(sp_pill, shift=DOWN * 0.12),
                    ShowPassingFlash(SurroundingRectangle(lane_sp, color=C_YELLOW, buff=0.05, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g3_c3c_ordinary_extend"):
                # Assembled output tape at bottom
                out_vals = [258, 32, 263, 266, 258, 32, 104, 256]
                out_cells = VGroup()
                for idx_v, val in enumerate(out_vals):
                    if val == 266:
                        out_cells.add(_gold_badge("266", width=0.86, height=0.56, font_size=22, color=C_YELLOW, is_math=True))
                    else:
                        out_cells.add(_tile(str(val), color=C_BLUE, width=0.86, height=0.56, font_size=22, is_math=True))
                out_cells.arrange(RIGHT, buff=0.08).move_to([0.35, -1.95, 0.0])
                out_lbl = MathTex(r"\texttt{ids} =", font_size=26, color=C_WHITE).next_to(out_cells, LEFT, buff=0.22)
                b0 = Text("the cat", font=FONT_SANS, font_size=15, color=C_BLUE).next_to(VGroup(out_cells[0], out_cells[2]), DOWN, buff=0.14)
                b1 = Text("special", font=FONT_SANS, font_size=15, color=C_YELLOW).next_to(out_cells[3], DOWN, buff=0.14)
                b2 = Text("the hat", font=FONT_SANS, font_size=15, color=C_BLUE).next_to(VGroup(out_cells[4], out_cells[7]), DOWN, buff=0.14)
                out_grp = VGroup(out_lbl, out_cells, b0, b1, b2)

                self.play(
                    ShowPassingFlash(SurroundingRectangle(lane_ord, color=C_TEAL, buff=0.05, stroke_width=2.6), time_width=0.55),
                    FadeIn(out_lbl),
                    LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in out_cells], lag_ratio=0.06),
                    FadeIn(b0), FadeIn(b1), FadeIn(b2),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            ch3_grp = VGroup(router_grp, sp_pill, out_grp)

        # -------------------------------------------------------------------
        # CHAPTER 4: Custom Subsets & Round-Trip
        # -------------------------------------------------------------------
        with self.chapter(
            "Custom Subsets & Round-Trip",
            "Selective sets allow named markers while decode reads vocab and inverse_special_tokens.",
            slug="ch4_subset_decode",
        ):
            with self.microbeat("g3_c4a_subset"):
                hdr4 = MathTex(r'\texttt{allowed\_special = \{"<|endoftext|>"\}}', font_size=30, color=C_TEAL)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\text{selective allow-list}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(FadeOut(ch3_grp), run_time=self.cue_time(0.20, lo=0.25, hi=0.40), rate_func=smooth)

                sub_in = VGroup(
                    _gold_badge("<|endoftext|>", width=3.10, height=0.56, font_size=18, color=C_GOLD, is_math=False),
                    _tile("<|im_start|>", color=C_BLUE, width=2.90, height=0.56, font_size=18),
                ).arrange(RIGHT, buff=0.14).move_to([0.0, 2.05, 0.0])

                left_res = VGroup(
                    Text("Allowed -> single ID", font=FONT_SANS, font_size=16, color=C_YELLOW),
                    _gold_badge("266", width=1.10, height=0.48, font_size=24, color=C_YELLOW, is_math=True),
                ).arrange(DOWN, buff=0.12).move_to([-2.40, 0.72, 0.0])

                right_res = VGroup(
                    Text("Not allowed -> ordinary BPE bytes", font=FONT_SANS, font_size=16, color=C_BLUE),
                    _id_tray([60, 124, 105, 109, "...", 62], color=C_BLUE, cell_w=0.62, cell_h=0.44, gap=0.05, font_size=17),
                ).arrange(DOWN, buff=0.12).move_to([2.40, 0.72, 0.0])

                sub_grp = VGroup(sub_in, left_res, right_res)
                self.play(
                    FadeIn(sub_in, shift=DOWN * 0.10),
                    FadeIn(left_res, shift=DOWN * 0.12),
                    FadeIn(right_res, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g3_c4b_decode"):
                dec_l = _kv_row(r"\texttt{idx in vocab}", "regular BPE bytes", C_BLUE, width=5.20, height=0.54, key_x_offset=2.35)
                dec_l.move_to([-2.95, -0.95, 0.0])
                dec_r = _kv_row(r"\texttt{idx in inv\_special}", "special marker UTF-8", C_GOLD, width=5.40, height=0.54, key_x_offset=2.70)
                dec_r.move_to([2.95, -0.95, 0.0])

                rt_lbl = MathTex(r'\texttt{decode(encode(s, "all")) == s}', font_size=25, color=C_GREEN).move_to([0.0, -1.85, 0.0])

                self.play(
                    FadeIn(dec_l, shift=UP * 0.10),
                    FadeIn(dec_r, shift=UP * 0.10),
                    FadeIn(rt_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("g3_c4c_takeaway"):
                take = _banner(
                    "re.escape  +  capturing (...)  +  re.split  ->  append(special) / extend(ordinary)",
                    color=C_GREEN,
                    y=-2.85,
                )
                self.play(
                    FadeIn(take, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(dec_r, color=C_YELLOW, buff=0.05, stroke_width=2.4), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.30, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 4: Step8H1 (8:h1) - recover_merges: rebuild GPT-4 merges from tiktoken
# ===========================================================================
class Step8H1(BeatScene):
    step_id = "8:h1"
    step_title = "recover_merges: rebuild GPT-4 merges from tiktoken"

    NARRATION = [
        # Chapter 1: What tiktoken Gives Us (3 cues)
        {
            "id": "h1_c1a_missing",
            "narration": "Unlike minbpe, tiktoken does not publish the merge pairs that built GPT four, only a flat table called mergeable ranks.",
            "pause": 0.28,
        },
        {
            "id": "h1_c1b_skip_bytes",
            "narration": "The first two hundred fifty six entries are single raw bytes, which were never formed by a merge and can be skipped.",
            "pause": 0.28,
        },
        {
            "id": "h1_c1c_question",
            "narration": "For every multi-byte token, we need to discover which two parent pieces merged together at the final step.",
            "pause": 0.32,
        },
        # Chapter 2: Replaying bpe with max_rank (3 cues)
        {
            "id": "h1_c2a_init_bytes",
            "narration": "The helper function bpe starts by breaking the target token back into individual single byte pieces.",
            "pause": 0.28,
        },
        {
            "id": "h1_c2b_lowest_rank",
            "narration": "In each loop step, it checks every adjacent pair in mergeable ranks and merges the pair with the smallest rank.",
            "pause": 0.30,
        },
        {
            "id": "h1_c2c_stop_ceiling",
            "narration": "When the next candidate reaches max rank, the loop stops immediately, leaving the exact two parent byte strings.",
            "pause": 0.32,
        },
        # Chapter 3: Recording (ix0, ix1) -> rank (3 cues)
        {
            "id": "h1_c3a_lookup",
            "narration": "We look up both parent byte strings in mergeable ranks to get their integer IDs ix zero and ix one.",
            "pause": 0.28,
        },
        {
            "id": "h1_c3b_tree",
            "narration": "Running this across the mini table reconstructs the entire binary merge tree from leaves to root.",
            "pause": 0.30,
        },
        {
            "id": "h1_c3c_gpt4_example",
            "narration": "On GPT four's cl100k base, the very first recovered merge at rank two fifty six joins two space bytes into a double space.",
            "pause": 0.32,
        },
        # Chapter 4: Full GPT-4 Merge Table Recovered (3 cues)
        {
            "id": "h1_c4a_scale",
            "narration": "Looping over all one hundred thousand two hundred fifty six entries recovers all one hundred thousand non-byte merges cleanly.",
            "pause": 0.28,
        },
        {
            "id": "h1_c4b_invariant",
            "narration": "Every single recovered merge satisfies the invariant that both parent ranks are strictly smaller than the new token rank.",
            "pause": 0.28,
        },
        {
            "id": "h1_c4c_takeaway",
            "narration": "Capping bpe at max rank turns a flat rank table back into the exact merge hierarchy our RegexTokenizer needs.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: What tiktoken Gives Us
        # -------------------------------------------------------------------
        with self.chapter(
            "What tiktoken Gives Us",
            "tiktoken exposes flat bytes -> rank entries instead of (p0, p1) -> idx merge pairs.",
            slug="ch1_mergeable_ranks",
        ):
            with self.microbeat("h1_c1a_missing"):
                hdr1 = MathTex(r"\texttt{recover\_merges(mergeable\_ranks)}", font_size=32, color=C_BLUE)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\text{bytes}\rightarrow\text{rank}", color=C_BLUE, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                # Left: mini mergeable_ranks table
                mr_title = Text("tiktoken: mergeable_ranks", font=FONT_SANS, font_size=18, color=C_BLUE).move_to([-3.10, 2.30, 0.0])
                mr_rows = VGroup(
                    _kv_row(r'\texttt{b"a"}', "0", C_GREY, width=4.60, height=0.44, key_x_offset=1.80, val_is_math=True, tag_text="1 byte"),
                    _kv_row(r'\texttt{b"b"}', "1", C_GREY, width=4.60, height=0.44, key_x_offset=1.80, val_is_math=True, tag_text="1 byte"),
                    _kv_row(r'\texttt{b"c"}', "2", C_GREY, width=4.60, height=0.44, key_x_offset=1.80, val_is_math=True, tag_text="1 byte"),
                    _kv_row(r'\texttt{b"ab"}', "3", C_TEAL, width=4.60, height=0.44, key_x_offset=1.80, val_is_math=True, tag_text="merged"),
                    _kv_row(r'\texttt{b"abc"}', "4", C_BLUE, width=4.60, height=0.44, key_x_offset=1.80, val_is_math=True, tag_text="merged"),
                ).arrange(DOWN, buff=0.10).move_to([-3.10, 0.55, 0.0])

                # Right: missing merges dict
                mg_title = Text("minbpe needs: merges", font=FONT_SANS, font_size=18, color=C_GOLD).move_to([3.10, 2.30, 0.0])
                mg_box = Rectangle(
                    width=4.80,
                    height=2.60,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.08),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.6,
                ).move_to([3.10, 0.55, 0.0])
                mg_q = MathTex(r"(p_0,\, p_1) \;\mapsto\; \text{rank}\;?", font_size=28, color=C_GOLD).move_to([3.10, 0.85, 0.0])
                mg_sub = Text("Not stored in tiktoken!", font=FONT_SANS, font_size=16, color=C_SILVER).move_to([3.10, 0.15, 0.0])
                mg_grp = VGroup(mg_title, mg_box, mg_q, mg_sub)

                self.play(
                    FadeIn(mr_title),
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.10) for r in mr_rows], lag_ratio=0.10),
                    FadeIn(mg_grp, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h1_c1b_skip_bytes"):
                skip_box = SurroundingRectangle(VGroup(mr_rows[0], mr_rows[2]), color=C_GREY, buff=0.07, stroke_width=2.0)
                skip_lbl = Text("len(token) == 1  ->  continue (256 raw bytes)", font=FONT_MONO, font_size=15, color=C_SILVER)
                skip_lbl.move_to([-3.10, -1.35, 0.0])

                self.play(
                    Create(skip_box),
                    FadeIn(skip_lbl, shift=UP * 0.08),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h1_c1c_question"):
                q_box = Rectangle(
                    width=10.60,
                    height=0.84,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.6,
                ).move_to([0.0, -2.55, 0.0])
                q_txt = MathTex(
                    r'\texttt{b"abc"}\;(\text{rank }4)\;=\; (\texttt{b"a"},\texttt{b"bc"})\;\text{ or }\;(\texttt{b"ab"},\texttt{b"c"})\;?',
                    font_size=24,
                    color=C_WHITE,
                ).move_to(q_box)
                q_grp = VGroup(q_box, q_txt)

                self.play(
                    FadeIn(q_grp, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(mr_rows[4], color=C_YELLOW, buff=0.05, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.30, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            ch1_grp = VGroup(mr_title, mr_rows, mg_grp, skip_box, skip_lbl, q_grp)

        # -------------------------------------------------------------------
        # CHAPTER 2: Replaying bpe with max_rank
        # -------------------------------------------------------------------
        with self.chapter(
            "Replaying bpe with max_rank",
            "Split token into raw bytes and merge lowest ranks strictly below max_rank.",
            slug="ch2_bpe_max_rank",
        ):
            with self.microbeat("h1_c2a_init_bytes"):
                hdr2 = MathTex(r'\texttt{bpe(mergeable\_ranks, b"abc", max\_rank=4)}', font_size=29, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\text{ceiling: }\texttt{rank} < 4", color=C_RED, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(FadeOut(ch1_grp), run_time=self.cue_time(0.20, lo=0.25, hi=0.40), rate_func=smooth)

                # Ceiling line
                ceil_line = DashedLine([-5.60, 2.35, 0.0], [5.60, 2.35, 0.0], color=C_RED, stroke_width=2.2, dash_length=0.14)
                ceil_lbl = MathTex(r"\texttt{max\_rank} = 4\text{ (stop if rank}\ge 4\text{)}", font_size=21, color=C_RED).move_to([3.20, 2.62, 0.0])

                s0_lbl = Text("Start parts:", font=FONT_SANS, font_size=18, color=C_SILVER).move_to([-4.55, 1.45, 0.0])
                s0_tiles = VGroup(
                    _tile('b"a"', color=C_BLUE, width=1.20, height=0.58, font_size=20),
                    _tile('b"b"', color=C_BLUE, width=1.20, height=0.58, font_size=20),
                    _tile('b"c"', color=C_BLUE, width=1.20, height=0.58, font_size=20),
                ).arrange(RIGHT, buff=0.22).move_to([0.20, 1.45, 0.0])

                self.play(
                    Create(ceil_line),
                    FadeIn(ceil_lbl),
                    FadeIn(s0_lbl),
                    LaggedStart(*[FadeIn(t, shift=DOWN * 0.12) for t in s0_tiles], lag_ratio=0.12),
                    run_time=self.cue_time(0.90, lo=1.30, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h1_c2b_lowest_rank"):
                cand1 = MathTex(r'\texttt{b"a"}+\texttt{b"b"}=\texttt{b"ab"}\mapsto \text{rank }3 < 4', font_size=22, color=C_GREEN).move_to([-1.80, 0.50, 0.0])
                cand2 = MathTex(r'\texttt{b"b"}+\texttt{b"c"}=\texttt{b"bc"}\mapsto \text{None}', font_size=22, color=C_GREY).move_to([2.90, 0.50, 0.0])

                s1_lbl = Text("After step 1:", font=FONT_SANS, font_size=18, color=C_TEAL).move_to([-4.55, -0.55, 0.0])
                s1_tiles = VGroup(
                    _gold_badge('b"ab"', width=1.65, height=0.60, font_size=21, color=C_YELLOW, is_math=False),
                    _tile('b"c"', color=C_BLUE, width=1.20, height=0.60, font_size=20),
                ).arrange(RIGHT, buff=0.28).move_to([0.20, -0.55, 0.0])

                self.play(
                    FadeIn(cand1, shift=UP * 0.08),
                    FadeIn(cand2, shift=UP * 0.08),
                    FadeIn(s1_lbl),
                    FadeIn(s1_tiles, shift=DOWN * 0.12),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h1_c2c_stop_ceiling"):
                stop_bar = Rectangle(
                    width=10.40,
                    height=0.84,
                    fill_color=lerp_hex("#000000", C_RED, 0.12),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.8,
                ).move_to([0.0, -2.15, 0.0])
                stop_tex = MathTex(
                    r'\texttt{b"ab"}+\texttt{b"c"} \mapsto \text{rank }4 \ge \texttt{max\_rank}\;\Rightarrow\;\texttt{break}\;\rightarrow\;(\texttt{b"ab"},\,\texttt{b"c"})',
                    font_size=22,
                    color=C_WHITE,
                ).move_to(stop_bar)
                assert_lbl = MathTex(r"\texttt{assert len(pair) == 2}", font_size=22, color=C_GREEN).move_to([0.0, -2.95, 0.0])

                self.play(
                    FadeIn(stop_bar, shift=UP * 0.10),
                    FadeIn(stop_tex),
                    FadeIn(assert_lbl),
                    ShowPassingFlash(SurroundingRectangle(s1_tiles, color=C_GREEN, buff=0.07, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            ch2_grp = VGroup(ceil_line, ceil_lbl, s0_lbl, s0_tiles, cand1, cand2, s1_lbl, s1_tiles, stop_bar, stop_tex, assert_lbl)

        # -------------------------------------------------------------------
        # CHAPTER 3: Recording (ix0, ix1) -> rank
        # -------------------------------------------------------------------
        with self.chapter(
            "Recording (ix0, ix1) -> rank",
            "Look up parent ranks and reconstruct the full binary merge tree.",
            slug="ch3_merge_tree",
        ):
            with self.microbeat("h1_c3a_lookup"):
                hdr3 = MathTex(r"\texttt{merges[(ix0, ix1)] = rank}", font_size=32, color=C_GOLD)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\text{parent ranks}\rightarrow\text{child}", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(FadeOut(ch2_grp), run_time=self.cue_time(0.20, lo=0.25, hi=0.40), rate_func=smooth)

                lk_box = Rectangle(
                    width=10.60,
                    height=0.86,
                    fill_color=C_CELL_BG,
                    fill_opacity=1.0,
                    stroke_color=C_TEAL,
                    stroke_width=1.6,
                ).move_to([0.0, 2.15, 0.0])
                lk_tex = MathTex(
                    r'\texttt{ix0}=\texttt{mr[b"ab"]}=3,\quad \texttt{ix1}=\texttt{mr[b"c"]}=2 \;\Rightarrow\; \texttt{merges[(3, 2)] = 4}',
                    font_size=24,
                    color=C_WHITE,
                ).move_to(lk_box)

                self.play(
                    FadeIn(lk_box, shift=DOWN * 0.10),
                    FadeIn(lk_tex),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h1_c3b_tree"):
                # Left binary tree: mini example
                t1_title = Text("Mini merge tree", font=FONT_SANS, font_size=17, color=C_BLUE).move_to([-3.20, 1.20, 0.0])
                n_root = _gold_badge('4: b"abc"', width=1.95, height=0.50, font_size=17, color=C_YELLOW, is_math=False).move_to([-3.20, 0.45, 0.0])
                n_ab = _tile('3: b"ab"', color=C_TEAL, width=1.65, height=0.48, font_size=17).move_to([-4.30, -0.75, 0.0])
                n_c = _tile('2: b"c"', color=C_GREY, width=1.45, height=0.48, font_size=17).move_to([-2.10, -0.75, 0.0])
                n_a = _tile('0: b"a"', color=C_GREY, width=1.30, height=0.44, font_size=16).move_to([-5.10, -1.95, 0.0])
                n_b = _tile('1: b"b"', color=C_GREY, width=1.30, height=0.44, font_size=16).move_to([-3.50, -1.95, 0.0])

                e1 = Line(n_ab.get_top(), n_root.get_bottom() + LEFT * 0.35, color=C_TEAL, stroke_width=1.8)
                e2 = Line(n_c.get_top(), n_root.get_bottom() + RIGHT * 0.35, color=C_GREY, stroke_width=1.8)
                e3 = Line(n_a.get_top(), n_ab.get_bottom() + LEFT * 0.30, color=C_GREY, stroke_width=1.6)
                e4 = Line(n_b.get_top(), n_ab.get_bottom() + RIGHT * 0.30, color=C_GREY, stroke_width=1.6)
                mini_tree = VGroup(t1_title, e1, e2, e3, e4, n_a, n_b, n_ab, n_c, n_root)

                self.play(
                    FadeIn(t1_title),
                    FadeIn(n_a), FadeIn(n_b), Create(e3), Create(e4), FadeIn(n_ab),
                    FadeIn(n_c), Create(e1), Create(e2), FadeIn(n_root),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h1_c3c_gpt4_example"):
                # Right binary tree: real GPT-4 cl100k_base spaces merge
                t2_title = Text("Real GPT-4 (cl100k_base)", font=FONT_SANS, font_size=17, color=C_GOLD).move_to([3.10, 1.20, 0.0])
                g_root = _gold_badge('262: "    "', width=2.25, height=0.50, font_size=17, color=C_GOLD, is_math=False).move_to([3.10, 0.45, 0.0])
                g_l = _tile('256: "  "', color=C_TEAL, width=1.80, height=0.48, font_size=17).move_to([1.95, -0.75, 0.0])
                g_r = _tile('256: "  "', color=C_TEAL, width=1.80, height=0.48, font_size=17).move_to([4.25, -0.75, 0.0])
                g_s1 = _tile('220: " "', color=C_BLUE, width=1.45, height=0.44, font_size=16).move_to([1.15, -1.95, 0.0])
                g_s2 = _tile('220: " "', color=C_BLUE, width=1.45, height=0.44, font_size=16).move_to([2.75, -1.95, 0.0])

                ge1 = Line(g_l.get_top(), g_root.get_bottom() + LEFT * 0.35, color=C_TEAL, stroke_width=1.8)
                ge2 = Line(g_r.get_top(), g_root.get_bottom() + RIGHT * 0.35, color=C_TEAL, stroke_width=1.8)
                ge3 = Line(g_s1.get_top(), g_l.get_bottom() + LEFT * 0.30, color=C_BLUE, stroke_width=1.6)
                ge4 = Line(g_s2.get_top(), g_l.get_bottom() + RIGHT * 0.30, color=C_BLUE, stroke_width=1.6)
                gpt4_tree = VGroup(t2_title, ge1, ge2, ge3, ge4, g_s1, g_s2, g_l, g_r, g_root)

                self.play(
                    FadeIn(t2_title),
                    FadeIn(g_s1), FadeIn(g_s2), Create(ge3), Create(ge4), FadeIn(g_l),
                    FadeIn(g_r), Create(ge1), Create(ge2), FadeIn(g_root),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            ch3_grp = VGroup(lk_box, lk_tex, mini_tree, gpt4_tree)

        # -------------------------------------------------------------------
        # CHAPTER 4: Full GPT-4 Merge Table Recovered
        # -------------------------------------------------------------------
        with self.chapter(
            "Full GPT-4 Merge Table Recovered",
            "100,000 merges recovered cleanly with strict parent-rank ordering.",
            slug="ch4_full_recovery",
        ):
            with self.microbeat("h1_c4a_scale"):
                hdr4 = MathTex(r"\text{cl100k\_base: }100{,}000\text{ Merges Recovered}", font_size=34, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"100{,}256 - 256 = 100{,}000", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(FadeOut(ch3_grp), run_time=self.cue_time(0.20, lo=0.25, hi=0.40), rate_func=smooth)

                # Stacked horizontal bar representing 256 raw bytes + 100,000 merges
                b_raw = Rectangle(width=1.40, height=0.72, fill_color=lerp_hex("#000000", C_GREY, 0.55), fill_opacity=1.0, stroke_color=C_GREY, stroke_width=1.6)
                b_raw.move_to([-4.60, 1.50, 0.0])
                b_raw_t = MathTex(r"256", font_size=24, color=C_WHITE).move_to(b_raw)
                b_raw_s = Text("raw bytes (skipped)", font=FONT_SANS, font_size=15, color=C_SILVER).next_to(b_raw, DOWN, buff=0.16)

                b_mrg = Rectangle(width=9.20, height=0.72, fill_color=lerp_hex("#000000", C_TEAL, 0.62), fill_opacity=1.0, stroke_color=C_TEAL, stroke_width=1.8)
                b_mrg.next_to(b_raw, RIGHT, buff=0.06)
                b_mrg_t = MathTex(r"100{,}000\text{ recovered BPE merges}", font_size=26, color=C_WHITE).move_to(b_mrg)
                b_mrg_s = Text("ranks 256 .. 100,255 -> (ix0, ix1) pairs", font=FONT_SANS, font_size=15, color=C_TEAL).next_to(b_mrg, DOWN, buff=0.16)

                scale_grp = VGroup(b_raw, b_raw_t, b_raw_s, b_mrg, b_mrg_t, b_mrg_s)
                self.play(
                    GrowFromEdge(b_raw, LEFT), FadeIn(b_raw_t), FadeIn(b_raw_s),
                    GrowFromEdge(b_mrg, LEFT), FadeIn(b_mrg_t), FadeIn(b_mrg_s),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h1_c4b_invariant"):
                inv_box = Rectangle(
                    width=10.66,
                    height=1.10,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.11),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.6,
                ).move_to([0.0, -0.55, 0.0])
                inv_tex = MathTex(
                    r"\forall\,((p_0, p_1),\, r) \in \texttt{merges}:\quad p_0 < r \;\;\text{and}\;\; p_1 < r",
                    font_size=28,
                    color=C_GREEN,
                ).move_to([0.0, -0.35, 0.0])
                inv_sub = Text("Strict topological order guarantees deterministic BPE replay", font=FONT_SANS, font_size=16, color=C_SILVER).move_to([0.0, -0.85, 0.0])
                inv_grp = VGroup(inv_box, inv_tex, inv_sub)

                self.play(
                    FadeIn(inv_grp, shift=UP * 0.12),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h1_c4c_takeaway"):
                take = _banner(
                    "mergeable_ranks   ->   bpe(..., max_rank=rank)   ->   self.merges[(ix0, ix1)] = rank",
                    color=C_GREEN,
                    y=-2.50,
                )
                self.play(
                    FadeIn(take, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(inv_box, color=C_YELLOW, buff=0.05, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.30, hi=2.90, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)


# ===========================================================================
# SCENE 5: Step8H2 (8:h2) - GPT4Tokenizer: byte shuffle to match tiktoken
# ===========================================================================
class Step8H2(BeatScene):
    step_id = "8:h2"
    step_title = "GPT4Tokenizer: byte shuffle to match tiktoken"

    NARRATION = [
        # Chapter 1: Why Raw Bytes Don't Match tiktoken (3 cues)
        {
            "id": "h2_c1a_mismatch",
            "narration": "Even after recovering all one hundred thousand merges, our tokenizer still fails to match tiktoken on plain text.",
            "pause": 0.28,
        },
        {
            "id": "h2_c1b_history",
            "narration": "For historical GPT two reasons, OpenAI permuted the two hundred fifty six raw byte values so printable characters came first.",
            "pause": 0.30,
        },
        {
            "id": "h2_c1c_shuffle_dict",
            "narration": "We capture that exact permutation in byte shuffle by mapping each raw byte i to its rank in mergeable ranks.",
            "pause": 0.32,
        },
        # Chapter 2: Permuting Bytes in _encode_chunk (3 cues)
        {
            "id": "h2_c2a_encode_step",
            "narration": "Inside GPT four tokenizer's encode chunk, we permute every incoming raw byte through byte shuffle before any BPE merges run.",
            "pause": 0.28,
        },
        {
            "id": "h2_c2b_super_bpe",
            "narration": "Then we hand those permuted bytes to super encode chunk, which runs the exact same BPE merge loop as before.",
            "pause": 0.28,
        },
        {
            "id": "h2_c2c_spaces",
            "narration": "Now four leading spaces map to four copies of rank two twenty, which merge cleanly into GPT four's single token two sixty two.",
            "pause": 0.32,
        },
        # Chapter 3: Un-Permuting Bytes in decode (3 cues)
        {
            "id": "h2_c3a_inverse",
            "narration": "Because vocab stores permuted byte sequences, decoding needs the reverse dictionary called inverse byte shuffle.",
            "pause": 0.28,
        },
        {
            "id": "h2_c3b_unpermute",
            "narration": "Decode first joins vocab bytes for every token ID, then maps each permuted byte back to its true UTF eight value.",
            "pause": 0.30,
        },
        {
            "id": "h2_c3c_utf8",
            "narration": "Only after un-permuting do we decode as UTF eight with errors replace, restoring the exact original characters.",
            "pause": 0.32,
        },
        # Chapter 4: Bit-Exact cl100k_base Parity (4 cues)
        {
            "id": "h2_c4a_pipeline",
            "narration": "Encoding and decoding now form a symmetric sandwich, with byte shuffle on the way in and inverse byte shuffle on the way out.",
            "pause": 0.28,
        },
        {
            "id": "h2_c4b_specials",
            "narration": "Registering GPT four's five special tokens completes the class, handling end of text and fill in the middle markers identically.",
            "pause": 0.28,
        },
        {
            "id": "h2_c4c_verify",
            "narration": "Across English, Korean, emojis, leading spaces, and special tokens, our pure Python class matches tiktoken ID for ID.",
            "pause": 0.30,
        },
        {
            "id": "h2_c4d_takeaway",
            "narration": "With regex splitting, recovered merges, and the byte shuffle wrapper, we have rebuilt the GPT four tokenizer from scratch.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        # -------------------------------------------------------------------
        # CHAPTER 1: Why Raw Bytes Don't Match tiktoken
        # -------------------------------------------------------------------
        with self.chapter(
            "Why Raw Bytes Don't Match tiktoken",
            "GPT-4 permutes the 256 raw byte IDs before BPE merges.",
            slug="ch1_byte_permutation",
        ):
            with self.microbeat("h2_c1a_mismatch"):
                hdr1 = MathTex(r"\texttt{GPT4Tokenizer}\text{: the 256-byte permutation}", font_size=32, color=C_GOLD)
                self.set_header(hdr1, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"0..255\;\leftrightarrow\;0..255", color=C_GOLD, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                m_box = Rectangle(
                    width=10.60,
                    height=0.86,
                    fill_color=lerp_hex("#000000", C_RED, 0.11),
                    fill_opacity=1.0,
                    stroke_color=C_RED,
                    stroke_width=1.6,
                ).move_to([0.0, 2.25, 0.0])
                m_txt = MathTex(
                    r'\text{Raw UTF-8 } \texttt{" hi"} = [32, 104, 105] \;\neq\; \text{tiktoken byte ranks } [220, 71, 72]',
                    font_size=24,
                    color=C_WHITE,
                ).move_to(m_box)

                self.play(
                    FadeIn(m_box, shift=DOWN * 0.10),
                    FadeIn(m_txt),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h2_c1b_history"):
                # Two horizontal strips showing how printable ASCII (33..126) moved to 0..93 and space (32) moved to 220
                top_lbl = Text("Raw UTF-8 byte order (0..255):", font=FONT_SANS, font_size=16, color=C_SILVER).move_to([-3.65, 1.25, 0.0])
                s_raw = VGroup(
                    _tile("0..31 ctrl", color=C_GREY, width=1.80, height=0.50, font_size=15),
                    _tile("32 ' '", color=C_RED, width=1.10, height=0.50, font_size=15),
                    _tile("33..126 '!'..'~'", color=C_BLUE, width=4.30, height=0.50, font_size=16),
                    _tile("127..255", color=C_PURPLE, width=3.10, height=0.50, font_size=15),
                ).arrange(RIGHT, buff=0.06).move_to([0.0, 0.65, 0.0])

                bot_lbl = Text("tiktoken rank order (0..255):", font=FONT_SANS, font_size=16, color=C_TEAL).move_to([-3.65, -0.10, 0.0])
                s_tk = VGroup(
                    _tile("0..93 '!'..'~'", color=C_BLUE, width=4.30, height=0.50, font_size=16),
                    _tile("94..187 latin", color=C_PURPLE, width=3.10, height=0.50, font_size=15),
                    _tile("188..219", color=C_GREY, width=1.80, height=0.50, font_size=15),
                    _gold_badge("220 ' '", width=1.10, height=0.50, font_size=15, color=C_YELLOW, is_math=False),
                ).arrange(RIGHT, buff=0.06).move_to([0.0, -0.70, 0.0])

                strips = VGroup(top_lbl, s_raw, bot_lbl, s_tk)
                self.play(
                    FadeIn(top_lbl), FadeIn(s_raw, shift=RIGHT * 0.12),
                    FadeIn(bot_lbl), FadeIn(s_tk, shift=LEFT * 0.12),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h2_c1c_shuffle_dict"):
                f_tex = MathTex(
                    r"\texttt{self.byte\_shuffle} = \{\,i : \texttt{mergeable\_ranks[bytes([i])]} \text{ for } i \in 0..255\,\}",
                    font_size=23,
                    color=C_YELLOW,
                ).move_to([0.0, -1.75, 0.0])

                ex_pills = VGroup(
                    _tile("32 ' ' -> 220", color=C_GOLD, width=2.35, height=0.48, font_size=16),
                    _tile("65 'A' -> 32", color=C_BLUE, width=2.25, height=0.48, font_size=16),
                    _tile("104 'h' -> 71", color=C_TEAL, width=2.35, height=0.48, font_size=16),
                    _tile("105 'i' -> 72", color=C_TEAL, width=2.35, height=0.48, font_size=16),
                ).arrange(RIGHT, buff=0.20).move_to([0.0, -2.55, 0.0])

                self.play(
                    FadeIn(f_tex, shift=UP * 0.08),
                    LaggedStart(*[FadeIn(p, shift=UP * 0.10) for p in ex_pills], lag_ratio=0.12),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            ch1_grp = VGroup(m_box, m_txt, strips, f_tex, ex_pills)

        # -------------------------------------------------------------------
        # CHAPTER 2: Permuting Bytes in _encode_chunk
        # -------------------------------------------------------------------
        with self.chapter(
            "Permuting Bytes in _encode_chunk",
            "Permute incoming UTF-8 bytes with byte_shuffle before running super()._encode_chunk.",
            slug="ch2_encode_shuffle",
        ):
            with self.microbeat("h2_c2a_encode_step"):
                hdr2 = MathTex(r"\texttt{\_encode\_chunk}\text{: permute before BPE}", font_size=32, color=C_TEAL)
                self.set_header(hdr2, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\text{raw}\rightarrow\texttt{byte\_shuffle}", color=C_TEAL, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(FadeOut(ch1_grp), run_time=self.cue_time(0.20, lo=0.25, hi=0.40), rate_func=smooth)

                raw_t = _id_tray([32, 104, 105], color=C_BLUE, cell_w=0.82, cell_h=0.54, gap=0.08, font_size=22)
                raw_t.move_to([-4.25, 1.55, 0.0])
                raw_sub = Text('raw UTF-8: b" hi"', font=FONT_MONO, font_size=15, color=C_BLUE).next_to(raw_t, UP, buff=0.14)

                shuf_gate = Rectangle(
                    width=2.55,
                    height=0.82,
                    fill_color=lerp_hex("#000000", C_GOLD, 0.16),
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.8,
                ).move_to([-0.55, 1.55, 0.0])
                shuf_lbl = Text("byte_shuffle[b]", font=FONT_MONO, font_size=17, color=C_GOLD).move_to(shuf_gate)

                perm_t = _id_tray([220, 71, 72], color=C_TEAL, cell_w=0.82, cell_h=0.54, gap=0.08, font_size=22)
                perm_t.move_to([3.45, 1.55, 0.0])
                perm_sub = Text("permuted bytes", font=FONT_SANS, font_size=15, color=C_TEAL).next_to(perm_t, UP, buff=0.14)

                a1 = Arrow(raw_t.get_right() + RIGHT * 0.06, shuf_gate.get_left() + LEFT * 0.06, color=C_GOLD, stroke_width=2.0)
                a2 = Arrow(shuf_gate.get_right() + RIGHT * 0.06, perm_t.get_left() + LEFT * 0.06, color=C_TEAL, stroke_width=2.0)

                enc_top = VGroup(raw_sub, raw_t, a1, shuf_gate, shuf_lbl, a2, perm_sub, perm_t)
                self.play(
                    FadeIn(raw_sub), FadeIn(raw_t, shift=RIGHT * 0.10),
                    Create(a1), FadeIn(shuf_gate), FadeIn(shuf_lbl),
                    Create(a2), FadeIn(perm_sub), FadeIn(perm_t, shift=RIGHT * 0.12),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h2_c2b_super_bpe"):
                bpe_box = Rectangle(
                    width=6.40,
                    height=0.72,
                    fill_color=lerp_hex("#000000", C_BLUE, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_BLUE,
                    stroke_width=1.6,
                ).move_to([0.0, 0.15, 0.0])
                bpe_txt = Text("ids = super()._encode_chunk(text_bytes)", font=FONT_MONO, font_size=17, color=C_WHITE)
                if bpe_txt.width > bpe_box.width - 0.36:
                    bpe_txt.scale_to_fit_width(bpe_box.width - 0.36)
                bpe_txt.move_to(bpe_box)
                a_down = Arrow([3.45, 1.15, 0.0], [1.60, 0.55, 0.0], color=C_BLUE, stroke_width=2.0)

                self.play(
                    Create(a_down),
                    FadeIn(bpe_box, shift=DOWN * 0.10),
                    FadeIn(bpe_txt),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h2_c2c_spaces"):
                # 4 leading spaces -> [32,32,32,32] -> [220,220,220,220] -> [256, 256] -> [262]
                sp_lbl = Text("4-space indent:", font=FONT_SANS, font_size=17, color=C_GOLD).move_to([-4.95, -1.60, 0.0])
                sp_raw = _id_tray([32, 32, 32, 32], color=C_GREY, cell_w=0.52, cell_h=0.44, gap=0.04, font_size=17).move_to([-2.40, -1.60, 0.0])
                sp_arr1 = MathTex(r"\rightarrow", font_size=26, color=C_GOLD).move_to([-0.85, -1.60, 0.0])
                sp_shf = _id_tray([220, 220, 220, 220], color=C_TEAL, cell_w=0.56, cell_h=0.44, gap=0.04, font_size=16).move_to([0.85, -1.60, 0.0])
                sp_arr2 = MathTex(r"\rightarrow", font_size=26, color=C_YELLOW).move_to([2.55, -1.60, 0.0])
                sp_256 = _id_tray([256, 256], color=C_BLUE, cell_w=0.60, cell_h=0.44, gap=0.04, font_size=17).move_to([3.70, -1.60, 0.0])
                sp_arr3 = MathTex(r"\rightarrow", font_size=26, color=C_YELLOW).move_to([4.75, -1.60, 0.0])
                sp_262 = _gold_badge("262", width=0.82, height=0.52, font_size=22, color=C_YELLOW, is_math=True).move_to([5.55, -1.60, 0.0])
                sp_row = VGroup(sp_lbl, sp_raw, sp_arr1, sp_shf, sp_arr2, sp_256, sp_arr3, sp_262)

                self.play(
                    LaggedStart(*[FadeIn(m, shift=RIGHT * 0.08) for m in sp_row], lag_ratio=0.10),
                    ShowPassingFlash(SurroundingRectangle(sp_262, color=C_WHITE, buff=0.05, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            ch2_grp = VGroup(enc_top, a_down, bpe_box, bpe_txt, sp_row)

        # -------------------------------------------------------------------
        # CHAPTER 3: Un-Permuting Bytes in decode
        # -------------------------------------------------------------------
        with self.chapter(
            "Un-Permuting Bytes in decode",
            "Join vocab bytes, invert the byte permutation, then decode UTF-8.",
            slug="ch3_decode_inverse",
        ):
            with self.microbeat("h2_c3a_inverse"):
                hdr3 = MathTex(r"\texttt{decode}\text{: un-permute with }\texttt{inverse\_byte\_shuffle}", font_size=29, color=C_PURPLE)
                self.set_header(hdr3, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\text{inverse permutation}", color=C_PURPLE, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(FadeOut(ch2_grp), run_time=self.cue_time(0.20, lo=0.25, hi=0.40), rate_func=smooth)

                inv_f = MathTex(
                    r"\texttt{self.inverse\_byte\_shuffle} = \{\,v : k \text{ for } k, v \in \texttt{byte\_shuffle.items()}\,\}",
                    font_size=23,
                    color=C_PURPLE,
                ).move_to([0.0, 2.25, 0.0])

                rev_pills = VGroup(
                    _tile("220 -> 32 ' '", color=C_PURPLE, width=2.45, height=0.48, font_size=16),
                    _tile("71 -> 104 'h'", color=C_PURPLE, width=2.45, height=0.48, font_size=16),
                    _tile("72 -> 105 'i'", color=C_PURPLE, width=2.45, height=0.48, font_size=16),
                ).arrange(RIGHT, buff=0.28).move_to([0.0, 1.40, 0.0])

                self.play(
                    FadeIn(inv_f, shift=DOWN * 0.10),
                    LaggedStart(*[FadeIn(p, shift=DOWN * 0.10) for p in rev_pills], lag_ratio=0.14),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h2_c3b_unpermute"):
                d_in = _id_tray([220, 71, 72], color=C_TEAL, cell_w=0.82, cell_h=0.54, gap=0.08, font_size=22).move_to([-4.25, -0.25, 0.0])
                d_in_l = Text("b''.join(vocab[idx])", font=FONT_MONO, font_size=15, color=C_TEAL).next_to(d_in, UP, buff=0.14)

                inv_gate = Rectangle(
                    width=3.20,
                    height=0.82,
                    fill_color=lerp_hex("#000000", C_PURPLE, 0.16),
                    fill_opacity=1.0,
                    stroke_color=C_PURPLE,
                    stroke_width=1.8,
                ).move_to([-0.25, -0.25, 0.0])
                inv_gate_t = Text("inverse_byte_shuffle[b]", font=FONT_MONO, font_size=15, color=C_PURPLE).move_to(inv_gate)

                d_out = _id_tray([32, 104, 105], color=C_BLUE, cell_w=0.82, cell_h=0.54, gap=0.08, font_size=22).move_to([3.95, -0.25, 0.0])
                d_out_l = Text("true UTF-8 bytes", font=FONT_SANS, font_size=15, color=C_BLUE).next_to(d_out, UP, buff=0.14)

                da1 = Arrow(d_in.get_right() + RIGHT * 0.06, inv_gate.get_left() + LEFT * 0.06, color=C_PURPLE, stroke_width=2.0)
                da2 = Arrow(inv_gate.get_right() + RIGHT * 0.06, d_out.get_left() + LEFT * 0.06, color=C_BLUE, stroke_width=2.0)

                dec_pipe = VGroup(d_in_l, d_in, da1, inv_gate, inv_gate_t, da2, d_out_l, d_out)
                self.play(
                    FadeIn(d_in_l), FadeIn(d_in, shift=RIGHT * 0.10),
                    Create(da1), FadeIn(inv_gate), FadeIn(inv_gate_t),
                    Create(da2), FadeIn(d_out_l), FadeIn(d_out, shift=RIGHT * 0.12),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.10, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h2_c3c_utf8"):
                u_box = Rectangle(
                    width=10.20,
                    height=0.72,
                    fill_color=lerp_hex("#000000", C_GREEN, 0.14),
                    fill_opacity=1.0,
                    stroke_color=C_GREEN,
                    stroke_width=1.8,
                ).move_to([0.0, -2.05, 0.0])
                u_txt = Text('bytes([32, 104, 105]).decode("utf-8", errors="replace")  ->  " hi"', font=FONT_MONO, font_size=16, color=C_GREEN)
                if u_txt.width > u_box.width - 0.40:
                    u_txt.scale_to_fit_width(u_box.width - 0.40)
                u_txt.move_to(u_box)

                self.play(
                    FadeIn(u_box, shift=UP * 0.10),
                    FadeIn(u_txt),
                    ShowPassingFlash(SurroundingRectangle(d_out, color=C_GREEN, buff=0.06, stroke_width=2.6), time_width=0.6),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            ch3_grp = VGroup(inv_f, rev_pills, dec_pipe, u_box, u_txt)

        # -------------------------------------------------------------------
        # CHAPTER 4: Bit-Exact cl100k_base Parity
        # -------------------------------------------------------------------
        with self.chapter(
            "Bit-Exact cl100k_base Parity",
            "Symmetric byte shuffle + special tokens give 100% parity with tiktoken.",
            slug="ch4_parity",
        ):
            with self.microbeat("h2_c4a_pipeline"):
                hdr4 = MathTex(r'\texttt{GPT4Tokenizer} \equiv \texttt{tiktoken.get\_encoding("cl100k\_base")}', font_size=28, color=C_GREEN)
                self.set_header(hdr4, y=3.38, run_time=self.cue_time(0.22, lo=0.28, hi=0.48))
                self.set_shape_badge(r"\text{bit-exact parity}", color=C_GREEN, run_time=self.cue_time(0.14, lo=0.18, hi=0.32))

                self.play(FadeOut(ch3_grp), run_time=self.cue_time(0.20, lo=0.25, hi=0.40), rate_func=smooth)

                stages = [
                    ("UTF-8", C_BLUE, 1.35),
                    ("shuffle", C_GOLD, 1.50),
                    ("BPE", C_TEAL, 1.20),
                    ("IDs", C_YELLOW, 1.15),
                    ("vocab", C_TEAL, 1.35),
                    ("unshuffle", C_PURPLE, 1.75),
                    ("UTF-8", C_GREEN, 1.35),
                ]
                pipe_mobs = VGroup()
                for i, (lbl, col, w) in enumerate(stages):
                    if col == C_YELLOW:
                        m = _gold_badge(lbl, width=w, height=0.56, font_size=18, color=C_YELLOW, is_math=False)
                    else:
                        m = _tile(lbl, color=col, width=w, height=0.56, font_size=17)
                    pipe_mobs.add(m)
                pipe_mobs.arrange(RIGHT, buff=0.26).move_to([0.0, 2.05, 0.0])

                pipe_arrs = VGroup()
                for i in range(len(pipe_mobs) - 1):
                    pipe_arrs.add(
                        Arrow(
                            pipe_mobs[i].get_right() + RIGHT * 0.02,
                            pipe_mobs[i + 1].get_left() + LEFT * 0.02,
                            buff=0.02,
                            color=C_SILVER,
                            stroke_width=1.6,
                            tip_length=0.10,
                        )
                    )

                self.play(
                    LaggedStart(*[FadeIn(m, shift=RIGHT * 0.08) for m in pipe_mobs], lag_ratio=0.08),
                    LaggedStart(*[Create(a) for a in pipe_arrs], lag_ratio=0.08),
                    run_time=self.cue_time(0.90, lo=1.40, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h2_c4b_specials"):
                sp_title = Text("GPT4_SPECIAL_TOKENS (5 markers)", font=FONT_SANS, font_size=17, color=C_GOLD).move_to([-3.00, 1.05, 0.0])
                sp_rows = VGroup(
                    _kv_row("100257", "<|endoftext|>", C_GOLD, width=4.90, height=0.40, key_x_offset=1.35),
                    _kv_row("100258", "<|fim_prefix|>", C_GOLD, width=4.90, height=0.40, key_x_offset=1.35),
                    _kv_row("100259", "<|fim_middle|>", C_GOLD, width=4.90, height=0.40, key_x_offset=1.35),
                    _kv_row("100260", "<|fim_suffix|>", C_GOLD, width=4.90, height=0.40, key_x_offset=1.35),
                    _kv_row("100276", "<|endofprompt|>", C_GOLD, width=4.90, height=0.40, key_x_offset=1.35),
                ).arrange(DOWN, buff=0.08).move_to([-3.00, -0.45, 0.0])

                self.play(
                    FadeIn(sp_title),
                    LaggedStart(*[FadeIn(r, shift=RIGHT * 0.10) for r in sp_rows], lag_ratio=0.10),
                    run_time=self.cue_time(0.88, lo=1.20, hi=2.80, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h2_c4c_verify"):
                v_title = Text("Parity checks vs tiktoken", font=FONT_SANS, font_size=17, color=C_GREEN).move_to([3.05, 1.05, 0.0])
                v_rows = VGroup(
                    _kv_row(r"\text{PASS}", "English + Korean + emoji", C_GREEN, width=5.10, height=0.52, key_x_offset=1.15),
                    _kv_row(r"\text{PASS}", "4 leading spaces -> [262, ...]", C_GREEN, width=5.10, height=0.52, key_x_offset=1.15),
                    _kv_row(r"\text{PASS}", "All 5 GPT-4 special tokens", C_GREEN, width=5.10, height=0.52, key_x_offset=1.15),
                    _kv_row(r"\text{PASS}", "Exact UTF-8 decode round-trip", C_GREEN, width=5.10, height=0.52, key_x_offset=1.15),
                ).arrange(DOWN, buff=0.12).move_to([3.05, -0.45, 0.0])

                self.play(
                    FadeIn(v_title),
                    LaggedStart(*[FadeIn(r, shift=LEFT * 0.10) for r in v_rows], lag_ratio=0.14),
                    run_time=self.cue_time(0.90, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

            with self.microbeat("h2_c4d_takeaway"):
                take = _banner(
                    "GPT4_SPLIT_PATTERN  +  recover_merges  +  byte_shuffle  =  Pure-Python GPT-4 Tokenizer",
                    color=C_GREEN,
                    y=-2.65,
                )
                self.play(
                    FadeIn(take, shift=UP * 0.10),
                    ShowPassingFlash(SurroundingRectangle(pipe_mobs, color=C_YELLOW, buff=0.08, stroke_width=2.6), time_width=0.7),
                    run_time=self.cue_time(0.88, lo=1.30, hi=3.00, leave=0.25),
                    rate_func=smooth,
                )

        self.finish(tail=0.5)
