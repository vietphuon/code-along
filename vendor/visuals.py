"""Visuals for the Code-Along page.

A panel beside one step (owner's pick "Hand-made SVG" and approved brief, 2 Nov, ~/code/_notes/visuals/BRIEF-svg.md):
STEPVIS['video:step'](n) in STEP_JS returns the panel, and render() puts it beside the step's code.
The panels draw in Manim's units and colors, in plain SVG. Sample and notes: ~/code/_notes/visuals/samples/svg-c1.js.

Visuals above a part's steps: a Manim clip and a live panel (owner's pick "Visuals: C", 2 Nov).

A part opts in with V.part(..., visual={'clip': 'v02-C.mp4', 'live': 'sampling'}).
The clip is published next to the page (Artifact `files`); sources live in ~/code/_notes/visuals/.
The live panel draws the owner's own small tensors when a Mac result carries them (names entry [name, desc, values]),
else the reference data from names.txt, and says which one it shows.
"""
import json, pathlib

VIS = pathlib.Path.home() / 'code/_notes/visuals'


def data(videos):
    """JS constants the live panels need, only for the panels some part uses."""
    out = ''
    if any(v.n == 2 for v in videos):   # the Video 2 step panels
        d = json.loads((VIS / 'partC-data.json').read_text())
        keep = {k: d[k] for k in ('itos', 'N', 'row0', 'row0_sum', 'p0', 'c2_ix', 'names')}
        out += 'const SAMPLING = ' + json.dumps(keep, separators=(',', ':')) + ';\n'
        # C3 counts from the 40 names in its own given code, and the 5 names its reference answer draws (CPython's random)
        c3 = next(s for v in videos if v.n == 2 for s in v.steps if s['id'] == 'c3')
        code = c3['box']
        for m, a in c3['blanks']:
            code = code.replace(m, a)
        ns = {}
        exec(c3['given'] + '\n' + code, ns)
        out += 'const DG = ' + (VIS / 'partDG-data.json').read_text() + ';   // PyTorch numbers for D1 to G2, from visuals/dg_data.py\n'
        out += 'const C3REF = ' + json.dumps({'N': ns['N'], 'names': ns['names']}, separators=(',', ':')) + ';\n'
    return out


def clips(videos):
    """{published name: source path} for the Artifact `files` map."""
    out = {}
    for v in videos:
        for p in v.parts.values():
            if p[3] and p[3].get('clip'):
                src = VIS / 'clips' / p[3]['clip']
                assert src.exists(), src
                out[p[3]['clip']] = str(src)
    return out


CSS = '''
.vis{display:grid;gap:12px;min-width:0}
.vis video{width:100%;border-radius:10px;background:#000;display:block}
.screen{background:#0e1116;color:#e9edf2;border-radius:10px;padding:14px;display:grid;gap:14px;min-width:0}
.screen>*{min-width:0}
.screen h3{margin:0;font:500 12px var(--mono);color:#8e98a6;letter-spacing:.04em}
.screen .src{font:12px var(--mono);color:#8e98a6}
.screen .src em{font-style:normal;color:#5cd0b3}
.screen .scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
.screen svg{width:100%;min-width:500px;height:auto;display:block}
.screen .row{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.screen button{font:500 13px var(--mono);color:#e9edf2;background:#171b22;border:1px solid #2a303a;border-radius:8px;padding:8px 12px;cursor:pointer}
.screen button:hover{border-color:#58c4dd}
.screen button[aria-pressed="true"]{border-color:#ffd94a;color:#ffd94a}
.screen .readout{font:13px var(--mono);min-height:1.6em}
.screen .readout em{font-style:normal;color:#ffd94a}
.screen .sub{border-top:1px solid #2a303a;padding-top:12px;display:grid;gap:10px;min-width:0}
.screen .nm{font:500 22px var(--mono);letter-spacing:.08em;color:#5cd0b3;min-height:1.4em}
.screen .bar{transition:y .7s ease,height .7s ease,fill .3s}
.screen .needle{transition:transform .9s cubic-bezier(.2,.8,.2,1)}
@media (prefers-reduced-motion:reduce){.screen .bar,.screen .needle{transition:none}}
'''

JS = r'''
// ---------- visuals above a part: the clip, then the live panel ----------
let LIVE_UPD = [];            // update functions of the panels on screen; render() clears it, a Run calls them
function partVisual(n, vis) {
  const box = el('div', 'vis');
  if (vis.clip) {
    const vd = document.createElement('video');
    vd.controls = true; vd.preload = 'metadata'; vd.setAttribute('playsinline', ''); vd.src = vis.clip;
    const miss = el('p', 'muted', 'The clip did not load here.'); miss.hidden = true;
    vd.addEventListener('error', () => { miss.hidden = false; });
    box.append(vd, miss);
  }
  if (vis.live && LIVE[vis.live]) box.appendChild(LIVE[vis.live](n));
  return box;
}
// a name the owner's Mac run set: [name, desc, values?]
function ownName(n, step, name) {
  const r = RES[n] && RES[n].steps && RES[n].steps[step];
  return (r && r.names || []).find(x => x[0] === name) || null;
}
const SVGNS = 'http://www.w3.org/2000/svg';
function sv(tag, a, parent) { const e = document.createElementNS(SVGNS, tag); for (const k in a) e.setAttribute(k, a[k]); if (parent) parent.appendChild(e); return e; }
const MONO = 'ui-monospace,Menlo,monospace';
const LIVE = {};   // part-level live panels; part C's "sampling" panel became the step panels below
'''

# ---------- a panel beside one step ----------
CSS += '''
/* a step with a panel: the code on the left, the panel on the right; the panel goes under the code below 900 px */
main:has(.q.withvis){max-width:1240px}
main:has(.q.withvis)>*,main:has(.q.withvis) #steps>:not(.withvis){width:100%;max-width:760px;justify-self:center;box-sizing:border-box}
main:has(.q.withvis) #steps{max-width:none}
.q.withvis{grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:18px;align-items:start}
.q.withvis>*{min-width:0}
.qmain{display:grid;gap:10px;min-width:0}
.qvis{position:sticky;top:12px}
@media (max-width:900px){.q.withvis{grid-template-columns:minmax(0,1fr)}.qvis{position:static}}
.sp{background:#000;color:#e9edf2;border-radius:10px;padding:10px;display:grid;gap:8px;min-width:0}
.sp svg{width:100%;height:auto;display:block;aspect-ratio:16/9;border-radius:6px;background:#000}
.sp-stage{position:relative;min-width:0}.sp-meme{position:absolute;height:auto;pointer-events:none;border-radius:4px}.sp svg.sp-ring{inset:0;width:100%;height:100%;background:none}
.sp-info{font:13px var(--mono);color:#8e98a6;min-height:1.6em;padding-inline:4px}
.sp-info em{font-style:normal;color:#ffff00}
.sp-why{font:13px var(--mono);color:#ffff00;padding:6px 4px 0}
.sp-beats{display:flex;flex-wrap:wrap;gap:6px}
.sp button{font:500 13px var(--mono);color:#e9edf2;background:#171b22;border:1px solid #2a303a;border-radius:8px;padding:8px 12px;cursor:pointer;min-height:40px}
.sp button:hover{border-color:#58c4dd}
.sp button[aria-pressed="true"]{border-color:#ffff00;color:#ffff00}
@media (max-width:520px){.sp{padding:6px}}
/* unlock as you type: locked, typed but not run (dashed), run (solid), check failed (red) */
.sp.locked svg{opacity:.18}
.sp-info code{color:#e9edf2}
.sp button[data-state="lock"]{opacity:.45;border-style:dotted}
.sp button[data-state="lock"]::after{content:" \\1F512"}
.sp button[data-state="ref"]{border-style:dashed;border-color:#58c4dd}
.sp button[data-state="bad"]{border-color:#fc6255;color:#fc6255}
/* 3b1b kit: CMU Serif (Computer Modern, SIL Open Font License 1.1), regular face, subset to printable ASCII and a few math signs */
@font-face{font-family:'CMU Serif';font-display:swap;src:url(data:font/woff2;base64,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) format('woff2')}
.sp-strip{display:flex;flex-wrap:wrap;align-items:center;gap:2px 7px;padding:0 4px;font:15px 'CMU Serif','Latin Modern Roman','STIX Two Text',Georgia,serif;line-height:1.5}
.sp-strip .ar{color:#666}
.sp-strip .dim{opacity:.4}
.sp-strip .now{color:#000!important;border-radius:4px;padding:0 7px}
.sp-strip .note{margin-left:auto;color:#8e98a6;font-size:13px}
'''

JS += r'''
// ---------- a panel beside one step (owner's pick "Hand-made SVG", 2 Nov) ----------
// STEPVIS['video:step'](n) returns the panel; render() puts it beside the step's code.
const STEPVIS = {};
const SP = {BLUE: [0x58, 0xc4, 0xdd], YELLOW: [0xff, 0xff, 0x00], MONO: 'Menlo, ui-monospace, monospace', SANS: 'system-ui, -apple-system, sans-serif'};
SP.smooth = e => e * e * e * (10 - 15 * e + 6 * e * e);   // Manim's smooth (spec section 6)
SP.part = (w, t) => SP.smooth(Math.min(1, Math.max(0, (t - w[0]) / (w[1] - w[0]))));   // where a piece is at time t of a beat, w = [start, end]
SP.mix = (a, b, e) => a + (b - a) * e;
SP.rgb = e => '#' + SP.BLUE.map((c, j) => Math.round(SP.mix(c, SP.YELLOW[j], e)).toString(16).padStart(2, '0')).join('');
// a black screen in Manim's units (14.22 x 8, y up), an info line, and one button per beat
function stepPanel(beats, hint, go) {
  const box = el('div', 'sp'), svg = sv('svg', {viewBox: '-7.111 -4 14.222 8', role: 'img'}, box);
  const info = el('div', 'sp-info'), bar = el('div', 'sp-beats');
  info.setAttribute('aria-live', 'polite'); box.append(info, bar);
  const P = {box, svg, bar, timer: 0, at: 0, hint, go, lockMsg: null};
  box.panel = P;
  P.say = s => { info.innerHTML = s || P.hint; };
  P.el = (tag, at, parent) => sv(tag, at, parent || svg);
  P.group = () => P.el('g', {});
  P.text = (s, x, y, fs, fill, fam, anchor, parent) => {
    const t = P.el('text', {x, y: -y, 'font-size': fs * 0.0115, fill, 'font-family': fam || SP.SANS, 'text-anchor': anchor || 'start', 'dominant-baseline': 'middle'}, parent);
    t.textContent = s; return t;
  };
  // a timer, not requestAnimationFrame: that one stalls in hidden or throttled frames
  P.tween = (ms, paint) => {
    clearTimeout(P.timer);
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { paint(1); return; }
    const t0 = performance.now();
    const tick = () => { const t = Math.min(1, (performance.now() - t0) / ms); paint(t); if (t < 1) P.timer = setTimeout(tick, 1000 / 60); };
    tick();
  };
  P.press = k => { P.at = k; bar.querySelectorAll('button[data-k]').forEach(b => b.setAttribute('aria-pressed', String(+b.dataset.k === k))); };
  beats.forEach((s, i) => {
    const b = el('button', null, (i + 1) + ' · ' + esc(s)); b.type = 'button'; b.dataset.k = i + 1;
    b.addEventListener('click', () => { if (b.dataset.state === 'lock' && P.lockMsg) { P.say(P.lockMsg(i + 1)); return; } P.press(i + 1); go(i + 1); }); bar.appendChild(b);
  });
  P.say(null);
  return P;
}

'''

JS += r'''
// names a page run (a step that runs here, in Brython) set: [[name, desc], ...], keyed 'video:step'
const LOCALRES = {};
const ownLocal = (n, step, name) => (LOCALRES[n + ':' + step] || []).find(x => x[0] === name) || null;


'''

JS += r'''
// ---------- helpers for the panel files in panels/ ----------
SP.at = (k, t) => (b, w) => k > b ? 1 : k < b ? 0 : SP.part(w, t);   // a piece that moves in beat b: done, waiting, or at time t
SP.put = (r, g) => { r.setAttribute('x', g[0]); r.setAttribute('y', -(g[1] + g[3])); r.setAttribute('width', Math.max(g[2], 0)); r.setAttribute('height', Math.max(g[3], 0)); };   // g = x, bottom y, w, h
SP.mixG = (a, b, e) => a.map((v, j) => SP.mix(v, b[j], e));
SP.fades = (list, k, t) => list.forEach((g, i) => g.setAttribute('opacity', k === i + 1 ? SP.part([0, 0.3], t) : 0));   // one title per beat
SP.vals = x => x && x[2] && x[2].length ? x[2] : null;   // the values a Mac run brought back, or null
SP.ints = s => (String(s).match(/-?\d+/g) || []).map(Number);
SP.heads = (P, list) => list.map(([s, color]) => { const g = P.group(); P.text(s, -6.66, 3.45, 34, color, SP.MONO, 'start', g); return g; });
const pairsOf = ws => { const out = []; ws.forEach(w => { const ch = ['.', ...w, '.']; for (let i = 0; i + 1 < ch.length; i++) out.push([ch[i], ch[i + 1]]); }); return out; };
const rowP = N => N.map(r => { const s = r.reduce((a, b) => a + b, 0); return r.map(v => v / s); });


'''

JS += r'''
// ---------- the 3b1b panel kit (visuals/3b1b-panel-spec.md): for panels redone to the spec. Other panels do not use it. ----------
SP.SERIF = "'CMU Serif','Latin Modern Roman','STIX Two Text',Georgia,serif";
SP.WHITE = '#F0F0F0';
SP.rect = (P, x, top, w, h, a, parent) => P.el('rect', Object.assign({x, y: -top, width: w, height: h}, a || {}), parent);   // y up: top is the upper edge
const SP_HEX = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
// number colour, as his value_to_color: BLUE_E to BLUE_B for v >= 0, RED_E to RED_B below 0; near 0 is dark, |v| >= max is light
SP.vc = (v, max) => { const a = Math.min(1, Math.abs(v) / (max || 10)), lo = SP_HEX(v >= 0 ? '#1C758A' : '#CF5044'), hi = SP_HEX(v >= 0 ? '#9CDCEB' : '#FF8080'); return 'rgb(' + lo.map((c, j) => Math.round(SP.mix(c, hi[j], a))).join(',') + ')'; };
SP.sgn = (v, d) => { const a = Math.abs(v).toFixed(d === undefined ? 1 : d); return (v < 0 && +a !== 0 ? '−' : '+') + a; };   // a weight: explicit sign, one decimal
SP.dim = (g, e, low, base) => g.setAttribute('opacity', SP.mix(base === undefined ? 1 : base, low === undefined ? 0.3 : low, e));   // e = 0: normal, e = 1: dimmed to low
SP.fade = (g, o) => g.setAttribute('opacity', o);
SP.to = (g, x, y, s) => g.setAttribute('transform', 'translate(' + x + ' ' + (-y) + ')' + (s === undefined ? '' : ' scale(' + s + ')'));   // y up, as P.text
SP.vdots = (P, x, y, parent, color) => { const g = P.el('g', {fill: color || SP.WHITE}, parent); [-1, 0, 1].forEach(j => P.el('circle', {cx: x, cy: -y + j * 0.1, r: 0.03}, g)); return g; };   // CMU Serif has no vertical dots glyph
SP.hdots = (P, x, y, parent, color) => { const g = P.el('g', {fill: color || SP.WHITE}, parent); [-1, 0, 1].forEach(j => P.el('circle', {cx: x + j * 0.13, cy: -y, r: 0.03}, g)); return g; };
// plays [[ms, paint, holdAfter?], ...], with a hold of holdMs (default 700) between moves; paint(t) gets raw time 0..1, so use SP.at or SP.part for easing and t itself for linear.
// Every timer is P.timer, so P.tween or clearTimeout(P.timer) cancels the whole chain. Reduced motion paints each move at 1.
SP.moves = (P, list, holdMs) => {
  clearTimeout(P.timer);
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) { SP.settle(list); return; }
  let i = 0;
  const run = () => {
    const m = list[i++], t0 = performance.now();
    const tick = () => {
      const t = Math.min(1, (performance.now() - t0) / m[0]); m[1](t);
      if (t < 1) P.timer = setTimeout(tick, 1000 / 60);
      else if (i < list.length) P.timer = setTimeout(run, m[2] !== undefined ? m[2] : holdMs === undefined ? 700 : holdMs);
    };
    tick();
  };
  if (list.length) run();
};
SP.settle = list => list.forEach(m => m[1](1));   // the end of a list of moves, at once
// a curly brace from (x0, y0) to (x1, y1); going left to right its tip points down. Words sit past the tip. Returns {g, path, words}: fade path and words apart.
SP.brace = (P, x0, y0, x1, y1, words, o) => {
  o = o || {};
  const g = P.el('g', {}, o.parent), L = Math.hypot(x1 - x0, y1 - y0), d = o.depth || 0.2, r = d / 2, ang = Math.atan2(-(y1 - y0), x1 - x0);
  const path = P.el('path', {d: 'M0 0q0 ' + r + ' ' + r + ' ' + r + 'H' + (L / 2 - r) + 'q' + r + ' 0 ' + r + ' ' + r + 'q0 ' + (-r) + ' ' + r + ' ' + (-r) + 'H' + (L - r) + 'q' + r + ' 0 ' + r + ' ' + (-r),
    fill: 'none', stroke: o.color || SP.WHITE, 'stroke-width': 0.026, transform: 'translate(' + x0 + ' ' + (-y0) + ') rotate(' + ang * 180 / Math.PI + ')'}, g);
  const nx = -Math.sin(ang), ny = Math.cos(ang), gap = d + (o.gap || 0.33), mx = (x0 + x1) / 2 + nx * gap, my = (y0 + y1) / 2 - ny * gap;
  const t = P.text(words || '', mx, my, o.fs || 36, o.color || SP.WHITE, SP.SERIF, o.anchor || 'middle', g);
  return {g, path, words: t};
};
// a bracketed matrix. rows and cols: label lists, null = a row or column of dots. o = {pitch, colw, fs, max (for SP.vc), head (x of the row heads, default -0.35), parent, hit (data-h prefix per row), ids (the id per row for hit)}.
// M.set((r, c) => value) writes the numbers in place, colour on the text. Local x = 0 is the left bracket, local y = 0 is row 0. Move it with SP.to(M.g, x, y).
SP.matrix = (P, rows, cols, o) => {
  const g = P.el('g', {}, o.parent), pitch = o.pitch || 0.46, colw = o.colw || 1.25, fs = o.fs || 32, W = cols.length * colw;
  const top = pitch / 2 + 0.02, bot = -(rows.length - 1) * pitch - pitch / 2 - 0.02, hook = 0.1;
  const colX = c => (c + 0.5) * colw, rowY = r => -r * pitch;
  const brk = [[hook, 0, 0], [W - hook, W, W]].map(([a, b]) => P.el('path', {d: 'M' + a + ' ' + (-top) + 'H' + b + 'V' + (-bot) + 'H' + a, fill: 'none', stroke: SP.WHITE, 'stroke-width': 0.03}, g));
  const colG = P.el('g', {}, g);
  cols.forEach((s, c) => { if (s !== null && s !== '') P.text(s, colX(c), top + 0.24, 26, '#999999', SP.SERIF, 'middle', colG); });
  const rowG = [], cell = [];
  rows.forEach((s, r) => {
    const G = P.el('g', {}, g); rowG.push(G); cell.push([]);
    if (s === null) { cols.forEach((_, c) => SP.vdots(P, colX(c), rowY(r), G)); SP.vdots(P, o.head === undefined ? -0.35 : o.head, rowY(r), G, '#BBBBBB'); return; }
    if (o.hit) { G.dataset.h = o.hit + (o.ids ? o.ids[r] : r); G.style.cursor = 'pointer'; SP.rect(P, (o.head === undefined ? -0.35 : o.head) - 0.25, rowY(r) + pitch / 2, W + 0.6, pitch, {fill: 'transparent'}, G); }
    if (s !== '') P.text(s, o.head === undefined ? -0.35 : o.head, rowY(r), fs, '#BBBBBB', SP.SERIF, 'middle', G);
    cols.forEach((h, c) => { cell[r].push(h === null ? (SP.hdots(P, colX(c), rowY(r), G), null) : P.text('', colX(c), rowY(r), fs, SP.WHITE, SP.SERIF, 'middle', G)); });
  });
  const set = val => rows.forEach((s, r) => { if (s !== null) cols.forEach((h, c) => { if (h !== null) { const v = val(r, c); cell[r][c].textContent = (o.fmt || SP.sgn)(v); cell[r][c].setAttribute('fill', SP.vc(v, o.max || 2)); } }); });
  const dash = on => brk.forEach(b => { if (on) b.setAttribute('stroke-dasharray', '0.09 0.07'); else b.removeAttribute('stroke-dasharray'); });
  return {g, rowG, cell, colG, set, dash, colX, rowY, W, top, bot, pitch};
};
// a named one-hot list (his target list, xent 005082): per row a word, a thin axis and 0; the true row has a full bar and 1. rows: labels, null = dots. hot: position of the true row.
// o = {pitch, fs, axis (length), parent, color}. Local y = 0 is row 0; move it with SP.to. L.hotBox = the box [x, top, w, h] round the 1.
SP.onehot = (P, rows, hot, o) => {
  const g = P.el('g', {}, o.parent), pitch = o.pitch || 0.46, fs = o.fs || 32, ax = o.axis || 1.8, col = o.color || SP.BLUE_C, x0 = 0.65, xv = x0 + ax + 0.42, W = xv + 0.32;
  const top = pitch / 2 + 0.04, bot = -(rows.length - 1) * pitch - pitch / 2 - 0.04;
  const frame = SP.rect(P, 0, top, W, top - bot, {fill: 'none', stroke: col, 'stroke-width': 0.022, rx: 0.05}, g);
  const rowG = rows.map((s, r) => {
    const G = P.el('g', {}, g), y = -r * pitch;
    if (s === null) { SP.vdots(P, 0.3, y, G, '#BBBBBB'); SP.vdots(P, x0 + ax / 2, y, G, '#888888'); SP.vdots(P, xv, y, G); return G; }
    P.text(s, 0.3, y, fs, r === hot ? SP.WHITE : '#BBBBBB', SP.SERIF, 'middle', G);
    if (r === hot) SP.rect(P, x0, y + 0.1, ax, 0.2, {fill: col}, G);
    else P.el('line', {x1: x0, x2: x0 + ax, y1: -y, y2: -y, stroke: '#888888', 'stroke-width': 0.018}, G);
    P.text(r === hot ? '1' : '0', xv, y, fs, r === hot ? SP.WHITE : '#BBBBBB', SP.SERIF, 'middle', G);
    return G;
  });
  return {g, rowG, frame, W, top, bot, hotBox: [xv - 0.24, -hot * pitch + pitch / 2 - 0.01, 0.48, pitch - 0.02]};
};
// a thin yellow box. SP.box: plain; b = [x, top y, w, h].
SP.box = (P, b, parent, color) => SP.rect(P, b[0], b[1], b[2], b[3], {fill: 'none', stroke: color || '#FFFF00', 'stroke-width': 0.035}, parent);
// a result box drawn round by stroke-dashoffset (about 800 ms, his winner box). set(e): e = 0 nothing, e = 1 closed. Only for a final mark.
SP.drawBox = (P, b, parent, color) => {
  const r = SP.box(P, b, parent, color); r.setAttribute('pathLength', 1); r.setAttribute('stroke-dasharray', '1 1');
  return {el: r, set: e => { r.setAttribute('stroke-dashoffset', 1 - e); r.setAttribute('opacity', e > 0 ? 1 : 0); }};
};
// the role strip, above the canvas, in the panel box. parts: [[label, role], ...], role = data, learned, target or recipe. now: the label of this step's tensor, filled.
// Learned tensors that are not now are dimmed, and recipes too unless o.plainRecipe. S.note(s): a short source note at the right end, off the canvas.
SP.ROLE = {data: '#58C4DD', learned: '#5CD0B3', target: '#83C167', recipe: '#BBBBBB'};
SP.strip = (P, parts, now, o) => {
  const s = el('div', 'sp-strip');
  parts.forEach(([label, role], i) => {
    if (i) s.appendChild(el('span', 'ar', '→'));
    const t = el('span', label === now ? 'now' : role === 'learned' || (role === 'recipe' && !(o && o.plainRecipe)) ? 'dim' : null); t.textContent = label;
    if (label === now) t.style.background = SP.ROLE[role]; else t.style.color = SP.ROLE[role];
    s.appendChild(t);
  });
  const note = el('span', 'note'); s.appendChild(note);
  P.box.insertBefore(s, P.svg);
  return {el: s, note: x => { note.textContent = x || ''; }};
};
SP.BLUE_C = '#58C4DD';

'''

JS += r'''
// ---------- unlock as you type (owner's pick "Unlock: 3", 2 Nov) ----------
// A panel step unlocks when a regex finds its line in the code box: dashed, reference data, "not run yet".
// A Run of this same code makes the typed steps solid; a failed check turns its step red.
// UNLOCK['video:step'] = {beats: [[regex, ...] per panel step], show: [the line to type, per step],
//   checks: [panel step of each check] (optional: every check belongs to the last step)}.
// A step whose line is given in the box uses ANY, so it is open from the start; a step that only
// shows a result (sums to 1, 10 steps) repeats the regex of the line before it.
// A panel whose buttons are controls, not lines, uses {gate: [regex, ...], show: 'line'}: the whole panel unlocks on it.
const UNLOCK = {}, ANY = /(?:)/;
// One why line per step that brings a new tensor or operation, shown from the first time the step unlocks (owner's pick "Why: 1", 5 Nov).
// Times are where Karpathy says it. "mine" means he does not state the point there.
const WHY = {
  '1:a1': 'A Value wraps a number. It will also remember how that number was made.',   // 0:19:30, 0:24:10
  '1:a2': 'The result keeps a and b as its children, so the graph can be walked back later.',   // 0:24:10
  '1:b1': 'A small nudge measures how much L moves. That rate is the gradient.',   // 0:32:40
  '1:b2': 'L = d * f, so dL/dd is f. Start at L and walk backward.',   // 0:35:00
  '1:b3': 'The chain rule multiplies the rates along the path. A plus node has a local rate of 1.',   // 0:43:20
  '1:b5': 'Move each leaf along its gradient, and L goes up.',   // 0:51:10
  '1:c1': 'This is a simple math model of a neuron: inputs times weights, plus a bias.',   // 0:53:30
  '1:c2': 'tanh can be one operation, because you only need its local derivative.',   // 0:58:50
  '1:d1': '_backward stores how to pass the output gradient into the inputs.',   // 1:09:50
  '1:d4': 'A node can run _backward only after everything that uses it has run. The sort gives that order.',   // mine, step at 1:17:32
  '2:a1': 'One character predicts the next. This pair is all a bigram model sees.',   // mine
  '2:b1': 'Rows are the first character, columns the next. Each cell counts that pair.',   // 0:12:40
  '2:c1': 'Dividing by the sum turns counts into probabilities that add up to 1.',   // 0:26:05
  '2:c2': 'This draws a character at random. Likely characters come up more often.',   // 0:26:35
  '2:c4': 'Each row must add up to 1, so divide every row by its own sum. These numbers are the model.',   // 0:38:10, 0:50:20
  '2:d1': 'Log likelihood scores the whole model with a single number.',   // 0:51:07
  '2:d2': 'A count of 0 makes a bigram infinitely unlikely. Adding 1 removes the zeros.',   // 1:02:20
  '2:e1': 'xs is the data going in. ys is the right answer. The net learns from these, not from counts.',   // 1:05:45
  '2:e2': 'An integer makes no sense as input to a weight. One-hot makes it a vector of 27 inputs.',   // 1:10:30
  '2:e3': 'W is the weights of the one layer: the count table, filled by the loss instead of by counting. The one-hot picks a row. exp makes each log count positive, so it can act as a count. exp, then divide by the row sum, is the nn.Softmax(dim=1) in your notebooks.',   // 1:48:27, 1:21:45, 1:27:26
  '2:f1': 'The loss is the average negative log likelihood. It is low when the right character gets a high probability.',   // 1:30:50
  '2:f2': 'W is the only parameter, so each update changes W to lower the loss.',   // 1:41:30
  '2:g1': 'Pushing W toward zero makes the probabilities more uniform, the same effect as adding counts.',   // 1:52:10
  '2:g2': 'The one-hot plucks a row of W, so this samples just as the count table did.',   // 1:55:10
  '3:a1': 'X is the data going in, three characters. Y is the right answer.',   // 0:09:50
  '3:b1': 'C is the first layer of the model. Indexing is one-hot @ C, written faster.',   // 0:15:34
  '3:b2': 'A layer wants one flat row per example, not three separate embeddings.',   // 0:19:30
  '3:b3': 'The hidden layer mixes the three characters. Tanh keeps this from being one big linear map.',   // mine
  '3:b4': '27 outputs, because 27 characters can come next. These are logits, as in Video 2.',   // 0:29:20
  '3:c1': 'These five tensors are the weights of the model. In an nn.Module, as in your notebooks, W1, b1, W2, b2 would be nn.Linear layers. C would be nn.Embedding, which your notebooks never use.',   // mine
  '3:c2': 'The same loss as your three lines, with a faster forward and backward pass. It does the exp and divide inside and stays safe on a large logit, so your CrossEntropyLoss takes raw logits.',   // 0:33:30, 0:35:13
  '3:c3': 'This is the train loop from your PyTorch recipe: forward, loss, zero grad, backward, step. The update by hand is what optimizer.step() does for plain SGD.',   // mine
  '3:d1': 'A small random part of the data gives a rough gradient, much faster.',   // 0:42:40
  '3:d2': 'Try many learning rates, and keep the one in the valley of the loss.',   // 0:50:38
  '3:e1': 'A big model can memorise the data. Held-out names show if it really learned.',   // 0:53:45
};
const LOCALCHK = {};   // 'n:id' -> {checks, error, code} of the last page run
const codeOnly = src => src.split('\n').map(l => l.replace(/#.*$/, '').trim()).filter(Boolean).join('\n');
// the owner's 19 meme placements (6 Nov), from visuals/meme-originals/placed-picks.json. Files: memes/ beside the page. A place is a percent of the canvas, a ring is in canvas px of 698 x 393.
const MEMES = {"1:b5":[{"k":1,"f":"g087.gif","l":67.91,"t":64.29,"w":24.36,"alt":"follow pls?"},{"k":5,"f":"g091.gif","l":75.36,"t":1.53,"w":20.92,"alt":"its js so beautiful"}],"1:d5":[{"k":3,"f":"g014.gif","l":61.6,"t":10.2,"w":25.5,"alt":"Family at the door"}],"2:c2":[{"k":2,"f":"g069.gif","l":47.28,"t":49,"w":43.27,"alt":"USELESS INFO!","ring":[447,27.0,64.0,15.0]}],"2:d1":[{"k":4,"f":"g123.gif","l":5.16,"t":22.9,"w":25.5,"alt":"Crying face"}],"2:d2":[{"k":0,"f":"g029.gif","l":68.48,"t":1.53,"w":23.21,"alt":"Who is That?","ring":[350.0,290.0,30.0,74.0]}],"2:e3":[{"k":0,"f":"g134.gif","l":67.34,"t":22.9,"w":32.09,"alt":"WHAT DOES HE EVEN DO?"}],"2:g1":[{"k":3,"f":"g031.gif","l":12.03,"t":31.12,"w":28.37,"alt":"HE LOST HIS MIND","ring":[151.0,25.0,26.0,14.0]}],"2:g2":[{"k":0,"f":"g101.gif","l":59.03,"t":21.37,"w":30.66,"alt":"WHY IS HE STILL TALKING?"}],"3:b1":[{"k":2,"f":"g093.gif","l":71.63,"t":10.71,"w":25.5,"alt":"GEM ALERT"}],"3:c2":[{"k":3,"f":"owner.webp","l":71.92,"t":13.23,"w":27.22,"alt":"Two geniuses"}],"3:d1":[{"k":1,"f":"g059.gif","l":55.87,"t":40.31,"w":42.69,"alt":"*RANDOM KID*"}],"3:d3":[{"k":4,"f":"g150.gif","l":56.45,"t":2.04,"w":35.82,"alt":"Kid dancing"}],"3:e3":[{"k":4,"f":"g144.gif","l":18.91,"t":30.53,"w":30.66,"alt":"Lion and ape, face to face"}],"4:b1":[{"k":2,"f":"g104.gif","l":49.28,"t":30.1,"w":27.79,"alt":"not even close","ring":[139.0,125.0,64.0,12.0]}],"4:b2":[{"k":2,"f":"g050.gif","l":66,"t":2,"w":27.22,"alt":"DON'T LISTEN TO HIM"}],"4:b3":[{"k":2,"f":"g066.gif","l":57.88,"t":24.94,"w":32.95,"alt":"ALMOST GOAL?"}],"4:c1":[{"k":0,"f":"g120.gif","l":4.58,"t":66.67,"w":15.19,"alt":"Facepalm"}],"4:f9":[{"k":2,"f":"g133.gif","l":70.2,"t":26.02,"w":19.77,"alt":"Deep in thought"}]};
// a meme comes 1.2 s after the canvas stops changing at its beat, and goes when another beat is pressed. It never catches a click.
function memeWire(box, key) {
  const P = box.panel, L = MEMES[key];
  if (!P || !L) return;
  const st = el('div', 'sp-stage'); P.svg.before(st); st.append(P.svg);
  const press = P.press; let ob = null, tm = 0;
  const clear = () => { if (ob) ob.disconnect(); ob = null; clearTimeout(tm); st.querySelectorAll('.sp-meme').forEach(e => e.remove()); };
  const show = k => L.filter(m => m.k === k).forEach(m => {
    const i = el('img', 'sp-meme'); i.src = 'memes/' + m.f; i.alt = m.alt; i.style.cssText = 'left:' + m.l + '%;top:' + m.t + '%;width:' + m.w + '%';
    i.onerror = () => i.remove(); st.append(i);
    if (m.ring) { const s = sv('svg', {viewBox: '0 0 698 393', class: 'sp-meme sp-ring'}, st); sv('ellipse', {cx: m.ring[0], cy: m.ring[1], rx: m.ring[2], ry: m.ring[3], fill: 'none', stroke: '#FF2A1F', 'stroke-width': 3}, s); }
  });
  const watch = k => {
    clear(); if (!L.some(m => m.k === k)) return;
    const arm = () => { clearTimeout(tm); tm = setTimeout(() => { ob.disconnect(); ob = null; show(k); }, 1200); };
    ob = new MutationObserver(arm); ob.observe(P.svg, {attributes: true, childList: true, subtree: true}); arm();
  };
  P.press = k => { press(k); watch(k); };
  watch(P.at);
}
function unlockWire(box, n, s, ta) {
  const P = box.panel, U = UNLOCK[n + ':' + s.id];
  if (!P || !U || !ta) return;
  const gate = !!U.gate, beats = gate ? [U.gate] : U.beats, show = gate ? [U.show] : U.show, nb = beats.length;
  const btns = gate ? [] : [...P.bar.querySelectorAll('button[data-k]')], hint0 = P.hint;
  let was = null, timer = 0, whyShown = false;
  P.lockMsg = k => 'Type <code>' + esc(show[k - 1]) + '</code> in the code box to unlock step ' + k + '.';
  // the run of exactly this code, or null when there is none or the code changed after it
  const result = () => { const r = s.kind === 'mac' ? macResult(n, s) : LOCALCHK[n + ':' + s.id]; return r && r.code === plain(ta.value) ? r : null; };
  function scan(auto) {
    const src = codeOnly(plain(ta.value)), r = result();
    const typed = beats.map(rs => rs.some(re => re.test(src)));
    const bad = new Set();
    if (r && r.checks) r.checks.forEach((c, i) => { if (!c[1]) bad.add(gate ? 1 : (U.checks && U.checks[i]) || nb); });
    const state = typed.map((t, i) => !t ? (bad.has(i + 1) ? 'bad' : 'lock') : !r || r.error ? 'ref' : bad.has(i + 1) ? 'bad' : bad.size ? 'ref' : 'run');
    btns.forEach((b, i) => { b.dataset.state = state[i]; b.title = {lock: 'locked: type its line', ref: 'not run yet: reference data', run: 'run: your code', bad: 'a check for this line failed'}[state[i]]; });
    const missed = state.findIndex((x, i) => x === 'bad' && !typed[i]);   // a failed check whose step's line is not typed yet
    const first = !typed.some(Boolean);
    // a panel with P.zero draws its own first frame, step 0 (the inputs, before any line); other panels dim
    box.classList.toggle('locked', first && !P.zero);
    if (!first && !whyShown && WHY[n + ':' + s.id]) { whyShown = true; box.appendChild(el('div', 'sp-why', 'Why: ' + esc(WHY[n + ':' + s.id]))); }
    if (first) { P.press(0); if (P.zero && (!was || was.some(Boolean))) P.go(0); }
    P.hint = first ? 'Type <code>' + esc(show[0]) + '</code> to start.' : hint0;
    const fresh = was ? typed.map((t, i) => t && !was[i]) : typed;
    const top = fresh.lastIndexOf(true) + 1;
    if (top) {   // play the step that the new line unlocked
      if (btns.length && (P.at !== top || !was)) { P.press(top); P.go(top); }
      const mine = src.split('\n').find(l => beats[top - 1].some(re => re !== ANY && re.test(l)));   // the owner's own spelling of the line
      if (auto && mine) P.say((gate ? 'Unlocked' : 'Step ' + top + ' unlocked') + ' by <code>' + esc(mine) + '</code>. ' + (state[top - 1] === 'ref' ? 'Reference data until you click Run checks.' : ''));
    } else if (!auto || first) P.say(first && !(r && (r.error || bad.size)) ? null : r && r.error ? 'Your code did not run, so the panel keeps the reference data.'
      : bad.size ? 'A check failed.' + (gate ? '' : (missed >= 0 ? ' Step ' + (missed + 1) + ' is red but its line is not found: type <code>' + esc(show[missed]) + '</code> or check its spelling.' : ' The red step shows the line to fix.')) : r && state.includes('run') ? 'Your code ran. The solid steps use your run.' + (hint0 ? ' ' + hint0 : '') : null);
    was = typed;
  }
  ta.addEventListener('code', () => { clearTimeout(timer); timer = setTimeout(() => scan(true), 350); });
  LIVE_UPD.push(() => scan(false));
  scan(false);
}


const ROWSUM = c => new RegExp('\\b' + c + '\\s*=\\s*(counts\\s*/\\s*(counts\\.sum\\(|torch\\.sum\\(\\s*counts)|F\\.softmax\\(|torch\\.softmax\\()');
'''

# panels redone after the 3b1b harvest (2 Nov): one file per group, loaded last; each file sets its own STEPVIS and UNLOCK entries
import pathlib as _pl
_PD = _pl.Path(__file__).parent / 'panels'
# CA_PANELS=v2,v1 builds with only those videos' panel files (a publish of reviewed panels only); unset: all
import os as _os
_ON = lambda f: '.draft' not in f.name and (not _os.environ.get('CA_PANELS') or f.name.split('-')[0] in _os.environ['CA_PANELS'].split(','))
# reference data of a group: panels/vN-<group>.json becomes PANELDATA['<group>']
JS += '\nconst PANELDATA = {};\n' + ''.join("PANELDATA['%s'] = %s;\n" % (f.stem[3:], f.read_text().strip()) for f in sorted(_PD.glob('v[0-9]-*.json')) if _ON(f))
# each panel file is its own <script> after JS, so a parse error in one file loses only that file's panels
PANEL_SCRIPTS = [f.read_text() for f in sorted(_PD.glob('v[0-9]-*.js')) if _ON(f)]   # drafts never load
