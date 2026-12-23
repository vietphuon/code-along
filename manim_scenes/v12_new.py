"""Lesson 12 New Split Steps: 3-Case SDPA, Smear KVCache, SSSL Memory, Execution Surfaces & Multi-Turn KV (Manim CE 0.22.1).

Five Grant Sanderson 3b1b explainer scenes matching the 5 new split steps in steps/v12.py:
  - Step12A3 (12:a3): 3-case SDPA causal mask (prefill, Tq=1 decode & chunked 1<Tq<Tk)
  - Step12A4 (12:a4): KVCache prev_embedding smear state & single-layer advance(T) clock
  - Step12A5 (12:a5): KV-cache memory math: SSSL sliding window & 1024-step growth
  - Step12B3 (12:b3): Runtime use_calculator vs. HumanEval execution.py & macOS rlimit caveat
  - Step12C3 (12:c3): Multi-turn KV prefix reuse vs. re-prefill & context overflow guard
"""
from __future__ import annotations

from manim import (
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
    GrowArrow,
    GrowFromEdge,
    LaggedStart,
    Line,
    MathTex,
    Rectangle,
    VGroup,
    Write,
    smooth,
)

from style_3b1b import (
    AttentionGrid,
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
)


def _panel(
    tex: str,
    color: str = C_TEAL,
    font_size: int = 20,
    px: float = 0.30,
    py: float = 0.18,
    mix: float = 0.14,
) -> VGroup:
    lbl = MathTex(tex, font_size=font_size, color=color)
    box = Rectangle(
        width=lbl.width + px,
        height=lbl.height + py,
        fill_color=lerp_hex("#000000", color, mix),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.5,
    )
    lbl.move_to(box.get_center())
    g = VGroup(box, lbl)
    g.box = box
    g.lbl = lbl
    return g


def _cell(tex: str, width: float, height: float, color: str, font_size: int = 16) -> VGroup:
    rect = Rectangle(
        width=width,
        height=height,
        fill_color=lerp_hex("#000000", color, 0.28),
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.4,
    )
    lbl = MathTex(tex, font_size=font_size, color=C_WHITE)
    if lbl.width > width - 0.08:
        lbl.scale_to_fit_width(width - 0.08)
    lbl.move_to(rect.get_center())
    g = VGroup(rect, lbl)
    g.rect = rect
    g.lbl = lbl
    return g


# ===========================================================================
# 12:a3 — 3-case SDPA causal mask (prefill, Tq=1 decode & chunked 1<Tq<Tk)
# ===========================================================================
class Step12A3(BeatScene):
    step_id = "12:a3"
    step_title = "3-case SDPA causal mask (prefill, decode & chunked)"

    NARRATION = [
        {
            "id": "a3_1a_trap",
            "narration": "PyTorch's is causal equals true flag aligns its lower-triangular mask to the top-left corner of a rectangular attention matrix.",
            "pause": 0.25,
        },
        {
            "id": "a3_1b_break",
            "narration": "When queries are shorter than cached keys, top-left alignment falsely masks out later keys and silently corrupts chunked prefill.",
            "pause": 0.30,
        },
        {
            "id": "a3_2a_three",
            "narration": "Cached attention splits cleanly into three cases: square prefill uses is causal true, single-token decode uses is causal false, and hybrid chunks build an explicit boolean mask.",
            "pause": 0.30,
        },
        {
            "id": "a3_2b_exact",
            "narration": "That hybrid mask sets all T-k minus T-q prefix columns to true and places a causal triangle on the last T-q columns, matching full one-shot attention bit for bit.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        with self.chapter("PyTorch Top-Left Causal Trap", "is_causal=True breaks whenever Tq < Tk.", slug="a3_ch1"):
            with self.microbeat("a3_1a_trap"):
                self.set_header(
                    MathTex(r"\text{3-Case Cached SDPA Mask}\; (T_q \times T_k)", font_size=31, color=C_WHITE),
                    y=3.30,
                    run_time=self.cue_time(0.25, 0.35, 0.7),
                )
                g_bad = AttentionGrid(n=3, n_cols=6, cell_w=0.46, cell_h=0.46, gap=0.04).move_to([-2.9, 1.25, 0])
                for r in range(3):
                    for c in range(6):
                        col = C_RED if c <= r else C_DIM
                        g_bad.rects[r][c].set_fill(lerp_hex("#000000", col, 0.48 if c <= r else 0.12), opacity=1.0)
                t_bad = MathTex(r"\texttt{is\_causal=True}\;\text{on }(3\times 6)\;\times", font_size=19, color=C_RED).next_to(g_bad, UP, buff=0.14)
                self.play(FadeIn(t_bad), FadeIn(g_bad), run_time=self.cue_time(0.72, 0.5, 1.4))

            with self.microbeat("a3_1b_break"):
                bad_note = _panel(r"\text{Top-left tril masks out keys } k_3, k_4, k_5!", C_RED, 18).move_to([2.9, 1.25, 0])
                arr = Arrow(g_bad.get_right() + RIGHT * 0.10, bad_note.get_left() + LEFT * 0.10, color=C_RED, stroke_width=2.0)
                self.play(GrowArrow(arr), FadeIn(bad_note, shift=LEFT * 0.14), run_time=self.cue_time(0.68, 0.45, 1.3))

        with self.chapter("Three Exact SDPA Cases", "Square, Tq=1 decode, and hybrid [ones | tril].", slug="a3_ch2"):
            with self.microbeat("a3_2a_three"):
                g1 = AttentionGrid(n=4, n_cols=4, cell_w=0.38, cell_h=0.38, gap=0.03)
                for r in range(4):
                    for c in range(4):
                        g1.rects[r][c].set_fill(lerp_hex("#000000", C_BLUE if c <= r else C_DIM, 0.48 if c <= r else 0.10), opacity=1.0)
                l1 = MathTex(r"\text{(1) } T_q=T_k:\;\texttt{causal=True}", font_size=17, color=C_BLUE).next_to(g1, DOWN, buff=0.14)
                c1 = VGroup(g1, l1)

                g2 = AttentionGrid(n=1, n_cols=6, cell_w=0.38, cell_h=0.38, gap=0.03)
                for c in range(6):
                    g2.rects[0][c].set_fill(lerp_hex("#000000", C_TEAL, 0.48), opacity=1.0)
                l2 = MathTex(r"\text{(2) } T_q=1:\;\texttt{causal=False}", font_size=17, color=C_TEAL).next_to(g2, DOWN, buff=0.14)
                c2 = VGroup(g2, l2)

                g3 = AttentionGrid(n=3, n_cols=6, cell_w=0.38, cell_h=0.38, gap=0.03)
                for r in range(3):
                    for c in range(6):
                        if c < 3:
                            g3.rects[r][c].set_fill(lerp_hex("#000000", C_GOLD, 0.45), opacity=1.0)
                        elif c - 3 <= r:
                            g3.rects[r][c].set_fill(lerp_hex("#000000", C_GREEN, 0.50), opacity=1.0)
                        else:
                            g3.rects[r][c].set_fill(lerp_hex("#000000", C_DIM, 0.12), opacity=1.0)
                l3 = MathTex(r"\text{(3) } 1<T_q<T_k:\;[\mathbf{1}\mid \text{tril}]", font_size=17, color=C_GREEN).next_to(g3, DOWN, buff=0.14)
                c3 = VGroup(g3, l3)

                row3 = VGroup(c1, c2, c3).arrange(RIGHT, buff=0.75, aligned_edge=DOWN).move_to([0, -1.25, 0])
                if row3.width > 12.2:
                    row3.scale_to_fit_width(12.2)
                self.play(LaggedStart(FadeIn(c1, shift=UP * 0.14), FadeIn(c2, shift=UP * 0.14), FadeIn(c3, shift=UP * 0.14), lag_ratio=0.18), run_time=self.cue_time(0.75, 0.55, 1.5))

            with self.microbeat("a3_2b_exact"):
                ok = _panel(r"\text{Prefix } [:, :T_k-T_q]=\text{True},\; \text{new } [:, T_k-T_q:]=\text{tril} \;\Rightarrow\; \text{bit-exact parity!}", C_GREEN, 18).move_to([0, -2.85, 0])
                self.play(FadeIn(ok, shift=UP * 0.12), run_time=self.cue_time(0.68, 0.45, 1.3))
        self.finish(tail=0.5)


# ===========================================================================
# 12:a4 — KVCache prev_embedding smear state & single-layer advance(T) clock
# ===========================================================================
class Step12A4(BeatScene):
    step_id = "12:a4"
    step_title = "KVCache prev_embedding smear state & advance(T) clock"

    NARRATION = [
        {
            "id": "a4_1a_smear",
            "narration": "NanoChat's bigram smear blends each token's embedding with the previous token's raw embedding before entering the transformer blocks.",
            "pause": 0.25,
        },
        {
            "id": "a4_1b_break",
            "narration": "During cached single-token decoding, T equals one, so x minus one is empty and the previous token would vanish without extra cache state.",
            "pause": 0.30,
        },
        {
            "id": "a4_2a_prev",
            "narration": "The KV cache therefore stores previous embedding, prepending it to the incoming chunk before computing the sigmoid smear gate, then saving the last raw token for the next call.",
            "pause": 0.30,
        },
        {
            "id": "a4_2b_clock",
            "narration": "Finally, advance of T increments the cache sequence lengths once per forward pass, and prefill clones both the sequence clock and previous embedding into every batch rollout.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        with self.chapter("Bigram Smear at T=1 Decode", "Without prev_embedding, x[:, :-1] is empty at T=1.", slug="a4_ch1"):
            with self.microbeat("a4_1a_smear"):
                self.set_header(
                    MathTex(r"\texttt{SmearKVCache}:\;\texttt{prev\_embedding}\;\&\;\texttt{advance(T)}", font_size=30, color=C_WHITE),
                    y=3.30,
                    run_time=self.cue_time(0.25, 0.35, 0.7),
                )
                pref = VGroup(
                    _cell(r"x_0", 1.0, 0.54, C_BLUE, 18),
                    _cell(r"x_1", 1.0, 0.54, C_BLUE, 18),
                    _cell(r"x_2", 1.0, 0.54, C_GOLD, 18),
                ).arrange(RIGHT, buff=0.14).move_to([-2.8, 1.85, 0])
                p_lbl = MathTex(r"\text{Prefill chunk } (T=3)", font_size=18, color=C_BLUE).next_to(pref, UP, buff=0.12)
                sm_eq = MathTex(r"y_t = x_t + \lambda\,\sigma(W_g x_t[:24])\, x_{t-1}", font_size=21, color=C_SILVER).move_to([2.6, 1.85, 0])
                self.play(FadeIn(p_lbl), FadeIn(pref), Write(sm_eq), run_time=self.cue_time(0.75, 0.55, 1.5))

            with self.microbeat("a4_1b_break"):
                dec_tok = _cell(r"x_3\;(T=1)", 1.35, 0.54, C_TEAL, 17).move_to([1.5, 0.45, 0])
                q_miss = MathTex(r"x_{t-1} = \text{? (empty } x[:, :-1]\text{!)}", font_size=19, color=C_RED).next_to(dec_tok, RIGHT, buff=0.35)
                self.play(FadeIn(dec_tok, shift=DOWN * 0.14), FadeIn(q_miss), run_time=self.cue_time(0.7, 0.5, 1.4))

        with self.chapter("prev_embedding & advance(T) Clock", "Save x[:, -1:] and clone state on prefill(other).", slug="a4_ch2"):
            with self.microbeat("a4_2a_prev"):
                cache_box = _panel(r"\texttt{kv\_cache.prev\_embedding} = x_2", C_GOLD, 19).move_to([-2.9, 0.45, 0])
                ar1 = Arrow(pref[2].get_bottom(), cache_box.get_top(), color=C_GOLD, stroke_width=2.0, buff=0.08)
                ar2 = Arrow(cache_box.get_right(), dec_tok.get_left(), color=C_GREEN, stroke_width=2.2, buff=0.08)
                q_ok = MathTex(r"x_{t-1} = x_2\;\checkmark", font_size=19, color=C_GREEN).next_to(dec_tok, RIGHT, buff=0.35)
                self.play(FadeIn(cache_box), GrowArrow(ar1), GrowArrow(ar2), FadeOut(q_miss), FadeIn(q_ok), run_time=self.cue_time(0.75, 0.55, 1.5))

            with self.microbeat("a4_2b_clock"):
                steps = VGroup(
                    _panel(r"\texttt{prev\_seq = cat([prev\_emb, x[:,:-1]])}", C_TEAL, 17, px=0.22),
                    _panel(r"\texttt{prev\_emb.copy\_(x[:,-1:])}", C_GOLD, 17, px=0.22),
                    _panel(r"\texttt{advance(T)}\;\&\;\texttt{prefill(other)}", C_GREEN, 17, px=0.22),
                ).arrange(RIGHT, buff=0.24).move_to([0, -1.55, 0])
                if steps.width > 12.2:
                    steps.scale_to_fit_width(12.2)
                clock_note = MathTex(r"\texttt{cache\_seqlens}: 0 \xrightarrow{+3} 3 \xrightarrow{\text{clone } B} 3 \xrightarrow{+1} 4", font_size=21, color=C_SILVER).move_to([0, -2.65, 0])
                self.play(LaggedStart(*[FadeIn(s, shift=UP * 0.14) for s in steps], lag_ratio=0.15), Write(clock_note), run_time=self.cue_time(0.75, 0.55, 1.5))
        self.finish(tail=0.5)


# ===========================================================================
# 12:a5 — KV-cache memory math: SSSL sliding window & 1024-step growth
# ===========================================================================
class Step12A5(BeatScene):
    step_id = "12:a5"
    step_title = "KV-cache memory math: SSSL sliding window & 1024-step growth"

    NARRATION = [
        {
            "id": "a5_1a_formula",
            "narration": "Every cached layer stores both keys and values across batch, effective length, KV heads, head dimension, and dtype bytes.",
            "pause": 0.25,
        },
        {
            "id": "a5_1b_sssl",
            "narration": "NanoChat's SSSL window pattern caps three of every four layers at a short window equal to one quarter of context, rounded up to a multiple of one twenty-eight.",
            "pause": 0.30,
        },
        {
            "id": "a5_2a_save",
            "narration": "Only every fourth layer and the final layer keep full context, cutting total KV memory and bandwidth by more than fifty percent.",
            "pause": 0.25,
        },
        {
            "id": "a5_2b_grow",
            "narration": "Early NanoChat also grew KV buffers lazily in one-thousand-twenty-four-token chunks so short chats allocate minimal VRAM before scaling smoothly to long sequences.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        with self.chapter("KV Bytes & SSSL Sliding Window", "3 of 4 layers cap at short_w = ceil(T/4, 128).", slug="a5_ch1"):
            with self.microbeat("a5_1a_formula"):
                self.set_header(
                    MathTex(r"\text{KV-Cache Memory: SSSL Sliding Window \& 1024-Step Growth}", font_size=29, color=C_WHITE),
                    y=3.30,
                    run_time=self.cue_time(0.25, 0.35, 0.7),
                )
                eq = _panel(r"\text{bytes/layer} = 2 \cdot B \cdot T_{\text{eff}} \cdot H_{kv} \cdot D \cdot \text{dtype\_bytes}", C_BLUE, 21).move_to([0, 2.25, 0])
                self.play(FadeIn(eq, shift=DOWN * 0.14), run_time=self.cue_time(0.7, 0.5, 1.4))

            with self.microbeat("a5_1b_sssl"):
                # 8 layers S S S L S S S L
                layers = VGroup()
                pattern = ["S", "S", "S", "L", "S", "S", "S", "L"]
                for i, p in enumerate(pattern):
                    w = 4.6 if p == "L" else 1.25
                    col = C_GOLD if p == "L" else C_TEAL
                    bar = Rectangle(width=w, height=0.28, fill_color=lerp_hex("#000000", col, 0.45), fill_opacity=1.0, stroke_color=col, stroke_width=1.2)
                    lbl = MathTex(rf"L_{i}\;({p})", font_size=15, color=col).next_to(bar, LEFT, buff=0.14)
                    layers.add(VGroup(lbl, bar))
                layers.arrange(DOWN, buff=0.08, aligned_edge=LEFT).move_to([-2.4, -0.35, 0])
                self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.14) for r in layers], lag_ratio=0.08), run_time=self.cue_time(0.78, 0.6, 1.6))

        with self.chapter(">50% Memory Savings & Lazy 1024 Growth", "Final layer stays L; capacity rounds up to 1024 multiples.", slug="a5_ch2"):
            with self.microbeat("a5_2a_save"):
                save_card = _panel(
                    r"\text{SSSL vs. All-L:}\;\mathbf{-56.25\%}\;\text{KV VRAM!}",
                    C_GREEN,
                    20,
                ).move_to([3.35, 0.45, 0])
                rule_card = _panel(
                    r"\text{short\_w} = \lceil \text{seq\_len}/4 \rceil_{128},\;\text{last layer} = L",
                    C_TEAL,
                    17,
                    px=0.22,
                ).move_to([3.35, -0.45, 0])
                self.play(FadeIn(save_card, shift=LEFT * 0.16), FadeIn(rule_card, shift=LEFT * 0.16), run_time=self.cue_time(0.72, 0.5, 1.4))

            with self.microbeat("a5_2b_grow"):
                grow = _panel(
                    r"\text{Lazy growth: }\texttt{cap} = \lceil T / 1024 \rceil \times 1024 \;\;(1024 \to 2048 \to 3072)",
                    C_YELLOW,
                    18,
                ).move_to([0, -2.70, 0])
                self.play(FadeIn(grow, shift=UP * 0.14), run_time=self.cue_time(0.7, 0.5, 1.4))
        self.finish(tail=0.5)


# ===========================================================================
# 12:b3 — Runtime use_calculator vs. HumanEval execution.py & macOS rlimit caveat
# ===========================================================================
class Step12B3(BeatScene):
    step_id = "12:b3"
    step_title = "Runtime use_calculator vs. HumanEval execution.py"

    NARRATION = [
        {
            "id": "b3_1a_myth",
            "narration": "Many walkthroughs claim that chat tool calls run arbitrary Python inside execution dot py, but NanoChat keeps two completely separate execution surfaces.",
            "pause": 0.25,
        },
        {
            "id": "b3_1b_calc",
            "narration": "During live chat, engine dot py routes python start exclusively to in-process use calculator, allowing only safe arithmetic and string dot-count with zero imports or definitions.",
            "pause": 0.30,
        },
        {
            "id": "b3_2a_he",
            "narration": "Only the HumanEval benchmark calls execution dot py, spawning an isolated subprocess with timeouts and disabled OS functions to grade untrusted code.",
            "pause": 0.30,
        },
        {
            "id": "b3_2b_mac",
            "narration": "Crucially, execution dot py skips R-limit A-S memory limits on macOS Darwin, because Darwin's virtual memory accounting would kill the Python interpreter before user code even runs.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        with self.chapter("Two Distinct Execution Surfaces", "Chat runtime uses use_calculator; HumanEval uses execution.py.", slug="b3_ch1"):
            with self.microbeat("b3_1a_myth"):
                self.set_header(
                    MathTex(r"\text{Two Execution Surfaces: }\texttt{use\_calculator}\text{ vs. }\texttt{execution.py}", font_size=29, color=C_WHITE),
                    y=3.30,
                    run_time=self.cue_time(0.25, 0.35, 0.7),
                )
                top = _panel(r"\text{NanoChat Code Execution Router}", C_SILVER, 20).move_to([0, 2.25, 0])
                self.play(FadeIn(top, shift=DOWN * 0.14), run_time=self.cue_time(0.65, 0.45, 1.2))

            with self.microbeat("b3_1b_calc"):
                left_h = _panel(r"\textbf{1) Chat Runtime}\;(\texttt{engine.py})", C_TEAL, 19).move_to([-3.3, 0.75, 0])
                left_b = VGroup(
                    _panel(r"\texttt{use\_calculator()}\;\text{(in-process)}", C_TEAL, 17, px=0.22),
                    _panel(r"\text{Allows: arithmetic } + \texttt{.count()}", C_GREEN, 17, px=0.22),
                    _panel(r"\text{Blocks: }\texttt{def},\;\texttt{import},\;\texttt{**},\;\texttt{\_\_}", C_RED, 17, px=0.22),
                ).arrange(DOWN, buff=0.16).move_to([-3.3, -0.95, 0])
                ar_l = Arrow(top.get_bottom() + LEFT * 0.4, left_h.get_top(), color=C_TEAL, stroke_width=2.0, buff=0.08)
                self.play(GrowArrow(ar_l), FadeIn(left_h), LaggedStart(*[FadeIn(x, shift=UP * 0.12) for x in left_b], lag_ratio=0.14), run_time=self.cue_time(0.75, 0.55, 1.5))

        with self.chapter("HumanEval Subprocess & macOS Darwin Caveat", "RLIMIT_AS/DATA skipped on darwin.", slug="b3_ch2"):
            with self.microbeat("b3_2a_he"):
                right_h = _panel(r"\textbf{2) HumanEval Eval}\;(\texttt{execution.py})", C_BLUE, 19).move_to([3.3, 0.75, 0])
                right_b = VGroup(
                    _panel(r"\text{Subprocess sandbox + timeout}", C_BLUE, 17, px=0.22),
                    _panel(r"\text{Allows arbitrary }\texttt{def}\text{ + unit tests}", C_BLUE, 17, px=0.22),
                    _panel(r"\text{Linux: }\texttt{RLIMIT\_AS = ON}\;\checkmark", C_GREEN, 17, px=0.22),
                ).arrange(DOWN, buff=0.16).move_to([3.3, -0.95, 0])
                ar_r = Arrow(top.get_bottom() + RIGHT * 0.4, right_h.get_top(), color=C_BLUE, stroke_width=2.0, buff=0.08)
                self.play(GrowArrow(ar_r), FadeIn(right_h), LaggedStart(*[FadeIn(x, shift=UP * 0.12) for x in right_b], lag_ratio=0.14), run_time=self.cue_time(0.75, 0.55, 1.5))

            with self.microbeat("b3_2b_mac"):
                warn = _panel(r"\text{macOS (}\texttt{darwin}\text{): }\texttt{setrlimit(RLIMIT\_AS)}\text{ skipped — virtual memory accounting kills Python!}", C_GOLD, 18).move_to([0, -2.70, 0])
                self.play(FadeIn(warn, shift=UP * 0.14), run_time=self.cue_time(0.72, 0.5, 1.4))
        self.finish(tail=0.5)


# ===========================================================================
# 12:c3 — Multi-turn KV prefix reuse vs. re-prefill & context overflow guard
# ===========================================================================
class Step12C3(BeatScene):
    step_id = "12:c3"
    step_title = "Multi-turn KV prefix reuse vs. re-prefill & overflow guard"

    NARRATION = [
        {
            "id": "c3_1a_naive",
            "narration": "In chat CLI dot py, every new user turn feeds the entire growing conversation back into Engine generate, re-prefilling all past turns from scratch.",
            "pause": 0.25,
        },
        {
            "id": "c3_1b_quad",
            "narration": "Across N turns, re-prefilling sums one plus two up to N, creating quadratic O of N squared prefill work and rising time to first token.",
            "pause": 0.30,
        },
        {
            "id": "c3_2a_reuse",
            "narration": "Production servers persist the KV cache across turns so each turn prefills only the new user tokens, cutting total prefill cost to linear O of N.",
            "pause": 0.30,
        },
        {
            "id": "c3_2b_evict",
            "narration": "When the history plus the next reply would exceed max sequence length, the guard evicts the oldest complete user-assistant pair while keeping the leading BOS token pinned.",
            "pause": 0.45,
        },
    ]

    def construct(self) -> None:
        with self.chapter("chat_cli O(N^2) Re-Prefill vs. O(N) Prefix Cache", "Persisting KV across turns eliminates redundant prefill.", slug="c3_ch1"):
            with self.microbeat("c3_1a_naive"):
                self.set_header(
                    MathTex(r"\text{Multi-Turn KV Prefix Reuse vs. }\texttt{chat\_cli}\text{ Re-Prefill}", font_size=30, color=C_WHITE),
                    y=3.30,
                    run_time=self.cue_time(0.25, 0.35, 0.7),
                )
                lt = MathTex(r"\textbf{chat\_cli Re-Prefill: } O(N^2)", font_size=20, color=C_RED).move_to([-3.3, 2.30, 0])
                # 4 staircase bars
                bars_n = VGroup()
                for i, w in enumerate([1.0, 2.0, 3.0, 4.0], 1):
                    b = Rectangle(width=w, height=0.34, fill_color=lerp_hex("#000000", C_RED, 0.42), fill_opacity=1.0, stroke_color=C_RED, stroke_width=1.3)
                    tl = MathTex(rf"T_{i}", font_size=16, color=C_SILVER).next_to(b, LEFT, buff=0.14)
                    bars_n.add(VGroup(tl, b))
                bars_n.arrange(DOWN, buff=0.14, aligned_edge=LEFT).move_to([-3.1, 0.85, 0])
                self.play(FadeIn(lt), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.14) for r in bars_n], lag_ratio=0.14), run_time=self.cue_time(0.75, 0.55, 1.5))

            with self.microbeat("c3_1b_quad"):
                q_eq = MathTex(r"\sum_{k=1}^{N} k \propto N^2 \;\text{(growing TTFT!)}", font_size=19, color=C_RED).move_to([-3.1, -0.55, 0])
                self.play(Write(q_eq), run_time=self.cue_time(0.68, 0.45, 1.3))

        with self.chapter("Linear Prefix Reuse & Turn-Pair Eviction", "Drop oldest (u, a) pair while keeping <|bos|>.", slug="c3_ch2"):
            with self.microbeat("c3_2a_reuse"):
                rt = MathTex(r"\textbf{Persistent KV Cache: } O(N)", font_size=20, color=C_GREEN).move_to([3.3, 2.30, 0])
                bars_c = VGroup()
                for i in range(1, 5):
                    b = Rectangle(width=1.0, height=0.34, fill_color=lerp_hex("#000000", C_GREEN, 0.45), fill_opacity=1.0, stroke_color=C_GREEN, stroke_width=1.3)
                    tl = MathTex(rf"T_{i}", font_size=16, color=C_SILVER).next_to(b, LEFT, buff=0.14)
                    ul = MathTex(r"\text{new } u_i\text{ only}", font_size=15, color=C_TEAL).next_to(b, RIGHT, buff=0.16)
                    bars_c.add(VGroup(tl, b, ul))
                bars_c.arrange(DOWN, buff=0.14, aligned_edge=LEFT).move_to([3.1, 0.85, 0])
                c_eq = MathTex(r"\sum_{k=1}^{N} u_k = O(N)\;\text{(flat TTFT!)}", font_size=19, color=C_GREEN).move_to([3.1, -0.55, 0])
                self.play(FadeIn(rt), LaggedStart(*[FadeIn(r, shift=LEFT * 0.14) for r in bars_c], lag_ratio=0.14), Write(c_eq), run_time=self.cue_time(0.75, 0.55, 1.5))

            with self.microbeat("c3_2b_evict"):
                win = VGroup(
                    _cell(r"\texttt{<|bos|>}", 1.45, 0.54, C_YELLOW, 16),
                    _cell(r"\text{(u1, a1) pop!}", 2.0, 0.54, C_RED, 16),
                    _cell(r"\text{(u2, a2)}", 1.7, 0.54, C_BLUE, 16),
                    _cell(r"\text{(u3, a3)}", 1.7, 0.54, C_TEAL, 16),
                    _cell(r"\text{new u4}", 1.45, 0.54, C_GREEN, 16),
                ).arrange(RIGHT, buff=0.10).move_to([0, -2.15, 0])
                w_lbl = MathTex(r"\text{Overflow guard (}>\texttt{max\_seq\_len}\text{): evict oldest pair, keep }\texttt{<|bos|>}", font_size=18, color=C_GOLD).next_to(win, UP, buff=0.14)
                self.play(FadeIn(w_lbl), FadeIn(win), run_time=self.cue_time(0.50, 0.4, 0.9))
                self.play(win[1].animate.shift(DOWN * 0.45).set_opacity(0.32), run_time=self.cue_time(0.55, 0.4, 1.0))
        self.finish(tail=0.5)
