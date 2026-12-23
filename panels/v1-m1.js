// Video 1 parts A and B (a1 to b5): the Value object, then backprop by hand. Group m1, built 2 Nov 2026.
// One running example in all nine panels (M37): L = (a*b + c) * f with a = 2, b = -3, c = 10, f = -2, drawn like
// Karpathy's draw_dot graph: a box per Value (label, data, grad) and a small circle per operation.
// Part A grows the graph line by line (M24). Part B sends the gradients back along it (M20, M24, M25).
// Own values: a4 and b5 read the reprs of the page run (ownLocal). A Value's repr has no grad, and a1 to a3 and b1
// set no Value at all, so those panels run the same code once more in Brython after a run (M1_own) to read numbers.

const M1_C = {blue: '#58C4DD', yellow: '#FFFF00', red: '#FC6255', teal: '#5CD0B3', white: '#FFFFFF', grey: '#BBBBBB', dim: '#888888', dark: '#555555'};
const M1_REF = {a: 2, b: -3, c: 10, f: -2};
const M1_POS = {a: [-5.2, 2.35], b: [-5.2, 0.95], e: [-1.8, 1.65], c: [-1.8, 0.25], d: [1.6, 0.95], f: [1.6, -0.45], L: [5.0, 0.25]};
const M1_OPS = {e: ['*', 'a', 'b'], d: ['+', 'e', 'c'], L: ['*', 'd', 'f']};   // result: [op, left input, right input]
const M1_ALL = ['a', 'b', 'c', 'f', 'e', 'd', 'L'], M1_LEAF = ['a', 'b', 'c', 'f'];
const M1_BW = 2.2, M1_BH = 1.0, M1_R = 0.3, M1_TX = 0.98;   // M1_TX: text inset from the box centre
const M1_fwd = v => { const o = Object.assign({}, v); o.e = o.a * o.b; o.d = o.e + o.c; o.L = o.d * o.f; return o; };
const M1_grad = v => ({L: 1, d: v.f, f: v.d, e: v.f, c: v.f, a: v.b * v.f, b: v.a * v.f});
const M1_neg = s => String(s).replace('-', '−');   // a true minus sign on the canvas
const M1_fmt = x => { if (x === null || x === undefined || x === '' || !isFinite(+x)) return '?'; const r = +(+x).toFixed(4); return M1_neg(Number.isInteger(r) ? r.toFixed(1) : String(r)); };
const M1_hf = g => { const r = +(+g).toFixed(3); return M1_neg(r === 1 ? '+' : r === -1 ? '-' : r > 0 ? '+' + r : String(r)) + 'h'; };   // +h, -2h, +6h
const M1_same = (p, q) => p !== null && p !== undefined && Math.abs(p - q) < 1e-6;

// ---------- the graph: boxes, op circles, edges with a wave on top ----------
function M1_box(P, parent, k, label) {
  const [x, y] = M1_POS[k], w = M1_BW, h = M1_BH, g = P.el('g', {}, parent);
  const r = P.el('rect', {x: x - w / 2, y: -(y + h / 2), width: w, height: h, rx: 0.08, fill: '#000000', stroke: M1_C.dim, 'stroke-width': 0.037}, g);
  P.el('line', {x1: x - w / 2, x2: x + w / 2, y1: -(y - 0.04), y2: -(y - 0.04), stroke: '#333333', 'stroke-width': 0.025}, g);
  const lab = P.text(label, x - M1_TX, y + 0.22, 36, M1_C.white, SP.SERIF, 'start', g);
  const dat = P.text('', x + M1_TX, y + 0.22, 36, M1_C.blue, SP.SERIF, 'end', g);
  const gl = P.text('grad', x - M1_TX, y - 0.26, 26, M1_C.dim, SP.SERIF, 'start', g);
  const grd = P.text('', x + M1_TX, y - 0.26, 32, M1_C.yellow, SP.SERIF, 'end', g);
  [lab, dat, gl, grd].forEach(t => { t.style.pointerEvents = 'none'; });
  g.dataset.node = k;
  return {g, r, lab, dat, gl, grd, x, y};
}
// a border that turns yellow and stays at his line width: e = 0 grey, e = 1 yellow (V3)
const M1_mk = e => { const a = SP_HEX(M1_C.dim), b = SP_HEX(M1_C.yellow); return 'rgb(' + a.map((c, j) => Math.round(SP.mix(c, b[j], e))).join(',') + ')'; };
// o: op (box opacity), lop (name opacity), d / dc / dop (data text, colour, opacity), g / gc / gop (grad), flash (0..1 turns the border yellow)
function M1_set(B, o) {
  if ('op' in o) B.g.setAttribute('opacity', o.op);
  if ('lop' in o) B.lab.setAttribute('opacity', o.lop);
  if ('d' in o) { B.dat.textContent = o.d; B.dat.setAttribute('font-size', (o.d.length <= 5 ? 36 : o.d.length === 6 ? 34 : 30) * 0.0115); }   // -7.2865 still fits the box
  if (o.dc) B.dat.setAttribute('fill', o.dc);
  if ('dop' in o) B.dat.setAttribute('opacity', o.dop);
  if ('g' in o) B.grd.textContent = o.g;
  if (o.gc) B.grd.setAttribute('fill', o.gc);
  if ('gop' in o) { B.grd.setAttribute('opacity', o.gop); B.gl.setAttribute('opacity', o.gop); }
  const f = o.flash || 0;
  B.r.setAttribute('stroke', M1_mk(f));
}
function M1_graph(P, parent, ids, labels) {
  const G = {box: {}, op: {}, edge: {}, wave: {}};
  for (const k in M1_OPS) {
    if (!ids.includes(k)) continue;
    const [s, l, r] = M1_OPS[k], ox = M1_POS[k][0] - M1_BW / 2 - M1_R, oy = M1_POS[k][1];
    [l, r].forEach(src => {
      const [sx, sy] = M1_POS[src], x1 = sx + M1_BW / 2, dx = ox - x1, dy = oy - sy, len = Math.hypot(dx, dy);
      const d = 'M ' + x1 + ' ' + -sy + ' L ' + (ox - dx / len * M1_R) + ' ' + -(oy - dy / len * M1_R);
      G.edge[src + '>' + k] = P.el('path', {d, stroke: M1_C.dim, 'stroke-width': 0.037, fill: 'none'}, parent);
      G.wave[src + '>' + k] = P.el('path', {d, stroke: M1_C.yellow, 'stroke-width': 0.05, fill: 'none', pathLength: 1, 'stroke-dasharray': '1 1', 'stroke-dashoffset': 1, opacity: 0}, parent);
    });
    const g = P.el('g', {}, parent);
    const c = P.el('circle', {cx: ox, cy: -oy, r: M1_R, fill: '#000000', stroke: M1_C.dim, 'stroke-width': 0.037}, g);
    const t = P.text(s, ox, oy - 0.03, 38, M1_C.white, SP.SERIF, 'middle', g);
    G.op[k] = {g, c, t, x: ox, y: oy};
  }
  ids.forEach(k => { G.box[k] = M1_box(P, parent, k, labels && k in labels ? labels[k] : k); });
  return G;
}
// draw p (0..1) of the yellow copy of an edge, forward from its input or back from its op; fade (0..1) hides it again
function M1_wave(G, key, p, fade, back) {
  const w = G.wave[key]; w.setAttribute('stroke-dashoffset', back ? p - 1 : 1 - p); w.setAttribute('opacity', p > 0 ? 1 - fade : 0);
}
// sop: the symbol's own opacity (an empty circle comes first). The serif * sits high, so it moves down to the centre.
function M1_opSet(O, op, col, sym, sop) {
  O.g.setAttribute('opacity', op); O.c.setAttribute('stroke', col || M1_C.dim);
  if (sym !== undefined) { O.t.textContent = sym; O.t.setAttribute('y', -(O.y - (sym === '*' ? 0.13 : 0.03))); }
  O.t.setAttribute('opacity', sop === undefined ? 1 : sop);
}
// V1: everything not in keep goes down to low. keep holds node names, 'op:k' for the op circle of k, and edges 'a>e'. Call it after the frame has set each opacity.
function M1_dimTo(G, keep, e, low) {
  const f = SP.mix(1, low === undefined ? 0.3 : low, e), scale = g => g.setAttribute('opacity', (+(g.getAttribute('opacity') || 1)) * f);
  for (const q in G.box) if (!keep.includes(q)) scale(G.box[q].g);
  for (const q in G.op) if (!keep.includes('op:' + q)) scale(G.op[q].g);
  for (const q in G.edge) if (!keep.includes(q)) scale(G.edge[q]);
}
// a zoomed graph keeps his line widths on screen
function M1_lw(G, s) {
  for (const q in G.box) G.box[q].r.setAttribute('stroke-width', 0.037 / s);
  for (const q in G.op) G.op[q].c.setAttribute('stroke-width', 0.037 / s);
  for (const q in G.edge) { G.edge[q].setAttribute('stroke-width', 0.037 / s); G.wave[q].setAttribute('stroke-width', 0.05 / s); }
}
// graph point (x, y) drawn at (X + s(x - cx), Y + s(y - cy))
function M1_zoom(g, s, cx, cy, X, Y) { g.setAttribute('transform', 'translate(' + (X - s * cx) + ' ' + (-Y + s * cy) + ') scale(' + s + ')'); }
// one code line per beat at the top (beat 0 = the given code); each line is [[text, colour], ...]
function M1_heads(P, list, fs) {
  return list.map(segs => {
    const g = P.group(), t = P.text('', -6.66, 3.45, fs || 34, M1_C.white, SP.MONO, 'start', g);
    t.style.whiteSpace = 'pre';
    segs.forEach(([s, c]) => { const sp = P.el('tspan', {fill: c}, t); sp.textContent = s; });
    return g;
  });
}
function M1_headK(H, k, mv, t) { H.forEach((g, i) => g.setAttribute('opacity', i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0)); }
// a few coloured pieces of text in one line
function M1_line(P, x, y, fs, anchor, segs, parent) {
  const t = P.text('', x, y, fs, M1_C.white, SP.SERIF, anchor, parent);
  const sp = segs.map(([s, c]) => { const e = P.el('tspan', {fill: c}, t); e.textContent = s; return e; });
  return {t, sp, set: (i, s, c) => { if (s !== null) sp[i].textContent = s; if (c) sp[i].setAttribute('fill', c); }};
}
function M1_fly(t, from, to, e, fade) { t.setAttribute('x', SP.mix(from[0], to[0], e)); t.setAttribute('y', -SP.mix(from[1], to[1], e)); t.setAttribute('opacity', e > 0 ? 1 - (fade || 0) : 0); }
const M1_datAt = k => [M1_POS[k][0] + M1_TX, M1_POS[k][1] + 0.22];
const M1_grdAt = k => [M1_POS[k][0] + M1_TX, M1_POS[k][1] - 0.26];

// ---------- plays: the 3b1b method. Each panel has frame(k, mv, t), a plan of moves, and SP.moves with holds ----------
// a piece that moves in beat b, move m, window w of that move: done, waiting, or at time t. mv = M1_REST is the end of the beat.
const M1_REST = 9, M1_A = (k, mv, t) => (b, m, w) => k > b ? 1 : k < b ? 0 : mv > m ? 1 : mv < m ? 0 : SP.part(w || [0, 1], t);
// plan: {beat: [[ms, move, hold?], ...]}. One line can unlock several beats, and the framework plays only the last: the first play starts at the first open beat not played yet.
function M1_plays(P, Z, plan) {
  let played = 0;
  const rest = () => { clearTimeout(P.timer); Z.frame(P.at, M1_REST, 1); };
  const go = k => {
    if (!k) { played = 0; rest(); return; }
    let f = k;
    for (;;) { const b = P.bar.querySelector('button[data-k="' + (f - 1) + '"]'); if (f - 1 <= played || !b || b.dataset.state === 'lock') break; f--; }
    const list = [];
    for (let b = f; b <= k; b++) {
      list.push([1, () => P.press(b), 0], ...plan[b].map(([ms, m, hold]) => [ms, t => Z.frame(b, m, t), hold]));
      if (b < k) list.push([1, () => Z.frame(b, M1_REST, 1)]);
    }
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => Z.frame(k, M1_REST, 1)]], 450);
  };
  return {rest, go, replay: k => { const p = played; played = Math.max(p, k); go(k); played = p; }};
}

// ---------- own values ----------
// a4, b5: a page run lists each Value with its repr, "Value(data=-6.0)"
const M1_repr = (n, id, k) => { const x = ownLocal(n, id, k), m = x && /data=\s*(-?[\d.]+(?:e[-+]?\d+)?)/.exec(String(x[1])); return m ? +m[1] : null; };
// the other steps: after a run of this step (LOCALCHK holds its code), run the given code, the same code and one
// Python expression once more in Brython, and read the expression as JSON. Once per run; null when anything fails.
const M1_PROBE = {};
function M1_own(n, id, expr, tf) {   // tf: an optional change to the code before the run (b1 reads lol()'s locals)
  const key = n + ':' + id, r = LOCALCHK[key];
  if (!r || r.error || typeof __BRYTHON__ === 'undefined') return null;
  if (M1_PROBE[key] && M1_PROBE[key].code === r.code) return M1_PROBE[key].out;
  const s = ((typeof BYN !== 'undefined' && BYN[n] && BYN[n].steps) || []).find(x => x.id === id);
  const src = (s && s.given ? s.given + '\n' : '') + (tf ? tf(r.code) : r.code) + '\nimport json as _m1j\nfrom browser import window as _m1w\ntry:\n    _m1w.M1_OUT = _m1j.dumps(' + expr + ')\nexcept Exception:\n    _m1w.M1_OUT = "null"\n';
  let out = null;
  window.M1_OUT = 'null';
  try { __BRYTHON__.runPythonSource(src, {name: 'm1own_' + id}); out = JSON.parse(window.M1_OUT); } catch (e) { out = null; }
  M1_PROBE[key] = {code: r.code, out};
  return out;
}
// every Value the code made: {name: [data, grad]}
const M1_VALS = "{_k: [_v.data, _v.grad] for _k, _v in list(globals().items()) if type(_v).__name__ == 'Value'}";

// ---------- drag a leaf up or down: its number changes by 1, and the graph follows ----------
function M1_drag(P, G, leaves, Z) {
  let dr = null;
  const svgY = e => { const ctm = P.svg.getScreenCTM(); if (!ctm) return null; const m = ctm.inverse(); return -(e.clientX * m.b + e.clientY * m.d + m.f); };
  const leafOf = e => { const g = e.target && e.target.closest && e.target.closest('[data-node]'); return g && leaves.includes(g.dataset.node) ? g.dataset.node : null; };
  leaves.forEach(k => { G.box[k].g.style.cursor = 'ns-resize'; });
  P.svg.addEventListener('pointerdown', e => {
    const k = leafOf(e); if (!k) return;
    const y0 = svgY(e); if (y0 === null) return;
    dr = {k, y0, v0: Z.leaf[k]};
    try { P.svg.setPointerCapture(e.pointerId); } catch (x) {}
    e.preventDefault();
  });
  P.svg.addEventListener('pointermove', e => {
    if (!dr) return;
    const y = svgY(e); if (y === null) return;
    const v = Math.max(-9, Math.min(12, dr.v0 + Math.round((y - dr.y0) / 0.25)));
    if (v !== Z.leaf[dr.k]) { Z.leaf[dr.k] = v; Z.dragged = true; Z.redraw(); P.say('<em>' + dr.k + '</em> = ' + M1_fmt(v)); }
  });
  const up = () => { dr = null; };
  P.svg.addEventListener('pointerup', up); P.svg.addEventListener('pointercancel', up);
  P.svg.addEventListener('touchstart', e => { if (leafOf(e)) e.preventDefault(); }, {passive: false});   // a touch elsewhere still scrolls
}

// ---------- one panel: the graph, the code line per beat, a source line, the drag and Reset ----------
function M1_panel(n, id, beats, hint, plan, opt) {
  const Z = {n, id, leaf: Object.assign({}, M1_REF), dragged: false};
  const P = stepPanel(beats, hint, k => Z.pl.go(k));
  P.zero = true; Z.P = P;
  Z.root = P.group();
  if (opt.under) opt.under(Z);
  Z.G = M1_graph(P, Z.root, opt.ids || M1_ALL, opt.labels);
  Z.heads = M1_heads(P, opt.heads, opt.fs);
  const st = SP.strip(P, [], null);   // only the source note, off the canvas, as in 3:b1. These panels have no pipeline map.
  Z.src = {set textContent(s) { st.note(s); }};
  Z.pl = M1_plays(P, Z, plan);
  Z.redraw = () => { Z.data(); Z.pl.rest(); };
  if (opt.drag) {
    M1_drag(P, Z.G, opt.drag, Z);
    const b = el('button', null, 'Reset numbers'); b.type = 'button';
    b.addEventListener('click', () => { Z.leaf = Object.assign({}, M1_REF); Z.dragged = false; Z.redraw(); P.say(null); });
    P.bar.appendChild(b);
  }
  Z.start = () => { Z.data(); Z.pl.go(0); LIVE_UPD.push(Z.redraw); return P.box; };
  return Z;
}
const M1_SRC = (own, dragged, what) => own ? 'your ' + (what || 'numbers') + ', from your run' : dragged ? 'your dragged numbers' : 'reference numbers';
// the sub-graph a, b, out of part A, zoomed in
const M1_Z1 = [1.55, -3.5, 1.65, -1.0, 0.45];
const M1_map = (z, x, y) => [z[3] + z[0] * (x - z[1]), z[4] + z[0] * (y - z[2])];

// A1 · Karpathy: a Value is a number that remembers where it came from: data, grad, _prev, _op.
// "we need some data structures that maintain these expressions" (0:19:15). M22, M26, M35.
// One card per Value (review 3): the four slots are rows of the card. Step 0: the card of out = Value(-1.0, (a, b), '+')
// with four empty rows; each line fills one row. a and b are cards too, with an empty _prev and _op.
const M1_SLOT = ['data', 'grad', '_prev', '_op'], M1_SLOTC = [M1_C.blue, M1_C.yellow, M1_C.white, M1_C.teal];
function M1_card(P, x, top, w, rh, fs, title) {
  const g = P.group();
  const rect = P.el('rect', {x, y: -top, width: w, height: rh * 5, rx: 0.1, fill: '#000000', stroke: M1_C.dim, 'stroke-width': 0.037}, g);
  P.text(title, x + 0.15, top - rh / 2, fs, M1_C.white, SP.SERIF, 'start', g);
  P.el('line', {x1: x, x2: x + w, y1: -(top - rh), y2: -(top - rh), stroke: '#333333', 'stroke-width': 0.025}, g);
  const hl = M1_SLOT.map((_, i) => SP.box(P, [x + 0.05, top - rh * (i + 1) - 0.03, w - 0.1, rh - 0.06], g));
  const names = M1_SLOT.map((s, i) => P.text(s, x + 0.15, top - rh * (i + 1.5), fs * 0.85, M1_SLOTC[i], SP.SERIF, 'start', g));
  const vals = M1_SLOT.map((s, i) => P.text('', x + w - 0.15, top - rh * (i + 1.5), fs, M1_SLOTC[i], SP.SERIF, 'end', g));
  return {g, rect, hl, names, vals, x, top, w, rh, mid: top - rh * 3};
}
STEPVIS['1:a1'] = n => {
  const row = [[500, 0, 300], [800, 1]];   // the thin box on the row, then its value
  const Z = M1_panel(n, 'a1', ['self.data', 'self.grad', 'self._prev', 'self._op'], 'Each line fills one row of the card.', {1: row, 2: row, 3: [[500, 0, 300], [700, 1, 300], [1000, 2, 300], [800, 3]], 4: [[500, 0, 300], [900, 1]]}, {
    ids: [],
    heads: [[['out = Value(', M1_C.grey], ['-1.0', M1_C.blue], [', ', M1_C.grey], ['(a, b)', M1_C.white], [', ', M1_C.grey], ["'+'", M1_C.teal], [')', M1_C.grey]],
      [['self.data = data', M1_C.blue]], [['self.grad = 0.0', M1_C.yellow]], [['self._prev = set(_children)', M1_C.white]], [['self._op = _op', M1_C.teal]]]});
  const {P} = Z;
  const ca = M1_card(P, -5.15, 2.7, 2.75, 0.5, 30, 'a'), cb = M1_card(P, -5.15, -0.3, 2.75, 0.5, 30, 'b');
  const co = M1_card(P, 0.1, 1.65, 5.0, 0.66, 40, 'out'), R = 0.4, OX = co.x - R, OY = co.mid, VM = [1, 1, 3, 1];   // VM: the move of each beat that writes the value
  // _prev: an edge from each child card into the op circle on the left of out's card
  const W = {edge: {}, wave: {}};
  [['a', ca], ['b', cb]].forEach(([q, c]) => {
    const x1 = c.x + c.w, y1 = c.mid, dx = OX - x1, dy = OY - y1, len = Math.hypot(dx, dy);
    const d = 'M ' + x1 + ' ' + -y1 + ' L ' + (OX - dx / len * R) + ' ' + -(OY - dy / len * R);
    W.edge[q] = P.el('path', {d, stroke: M1_C.dim, 'stroke-width': 0.037, fill: 'none'});
    W.wave[q] = P.el('path', {d, stroke: M1_C.yellow, 'stroke-width': 0.05, fill: 'none', pathLength: 1, 'stroke-dasharray': '1 1', 'stroke-dashoffset': 1, opacity: 0});
  });
  const opG = P.group(), opC = P.el('circle', {cx: OX, cy: -OY, r: R, fill: '#000000', stroke: M1_C.teal, 'stroke-width': 0.037}, opG), opT = P.text('+', OX, OY - 0.03, 44, M1_C.white, SP.SERIF, 'middle', opG);
  let o = null;
  Z.data = () => { o = M1_own(n, 'a1', "(lambda A, B: (lambda v: [getattr(v, 'data', None), getattr(v, 'grad', None), type(getattr(v, '_prev', None)).__name__, hasattr(v, '_prev') and A in v._prev and B in v._prev, getattr(v, '_op', None)])(Value(-1.0, (A, B), '+')))(Value(2.0), Value(-3.0))"); };
  Z.frame = (k, mv, t) => {
    const A = M1_A(k, mv, t);
    M1_headK(Z.heads, k, mv, t);
    const val = o ? [M1_fmt(o[0]), M1_fmt(o[1]), o[2] === 'set' && o[3] ? '{a, b}' : String(o[2]), JSON.stringify(o[4])] : ['−1.0', '0.0', '{a, b}', "'+'"];
    const ok = o ? [o[0] === -1, o[1] === 0, o[2] === 'set' && !!o[3], o[4] === '+'] : [true, true, true, true];
    const show = val.map(s => s.replace(/"/g, "'"));
    [[ca, '2.0'], [cb, '−3.0']].forEach(([c, d]) => {
      c.g.setAttribute('opacity', 0.35 + 0.65 * A(3, 1));
      [d, '0.0', 'set()', "''"].forEach((s, i) => { c.vals[i].textContent = s; });
      c.hl.forEach(b => SP.fade(b, 0));
    });
    M1_SLOT.forEach((s, i) => {
      const b = i + 1, now = SP.mix(0.3, 1, A(b, 0)), old = SP.mix(1, 0.75, A(b + 1, 0));   // M35: the row of this line is lit, the others dim
      co.names[i].setAttribute('opacity', b < 4 ? now * old : now);
      co.vals[i].textContent = show[i]; co.vals[i].setAttribute('fill', ok[i] ? M1_SLOTC[i] : M1_C.red); co.vals[i].setAttribute('opacity', A(b, VM[i]) * (b < 4 ? old : 1));
      SP.fade(co.hl[i], b === k ? A(b, 0) : 0);
    });
    // beat 3: both ends first, the empty circle and the bright cards, then the edges
    ['a', 'b'].forEach(q => { const p = A(3, 2); W.edge[q].setAttribute('opacity', p > 0 ? 1 : 0); W.edge[q].setAttribute('stroke', ok[2] ? M1_C.dim : M1_C.red); M1_wave(W, q, p, A(4, 0)); });
    SP.fade(opG, A(3, 1));
    opC.setAttribute('stroke', ok[3] ? M1_C.teal : M1_C.red); opT.textContent = o && typeof o[4] === 'string' ? o[4] : '+'; SP.fade(opT, A(4, 1));
    Z.src.textContent = o ? 'your Value class, from your run' : 'reference';
  };
  return Z.start();
};

// A2 · Karpathy: a + b calls a.__add__(b); it adds the plain numbers and wraps the sum in a new Value that
// remembers its inputs and the '+'. "python will internally call a dot add of b" (0:20:39). M26, M35.
// The one line plays as three beats, one per part of it, coloured like the part of the picture it makes.
STEPVIS['1:a2'] = n => {
  const LINE = (lit) => [['out = Value(', M1_C.grey], ['self.data + other.data', lit === 1 ? M1_C.blue : M1_C.dark], [', ', M1_C.grey],
    ['(self, other)', lit === 2 ? M1_C.white : M1_C.dark], [', ', M1_C.grey], ["'+'", lit === 3 ? M1_C.teal : M1_C.dark], [')', M1_C.grey]];
  const Z = M1_panel(n, 'a2', ['self.data + other.data', '(self, other)', "'+'"], 'One line, three beats: one per part. Drag a or b.', {1: [[1000, 0], [900, 1]], 2: [[500, 0, 250], [900, 1, 250], [500, 2]], 3: [[800, 0]]}, {
    ids: ['a', 'b', 'e'], labels: {e: 'out'}, drag: ['a', 'b'], fs: 28,
    heads: [[['a + b', M1_C.white], ['  calls  ', M1_C.grey], ['a.__add__(b)', M1_C.white]], LINE(1), LINE(2), LINE(3)]});
  const {P, G} = Z;
  M1_zoom(Z.root, ...M1_Z1); M1_lw(G, M1_Z1[0]);
  const [sx, sy] = M1_map(M1_Z1, -6.3, 2.35), [ox, oy] = M1_map(M1_Z1, -6.3, 0.95);
  const tags = P.group();
  P.text('self', sx - 0.15, sy, 32, M1_C.grey, SP.SERIF, 'end', tags); P.text('other', ox - 0.15, oy, 32, M1_C.grey, SP.SERIF, 'end', tags);
  const fa = P.text('', 0, 0, 36, M1_C.blue, SP.SERIF, 'end', Z.root), fb = P.text('', 0, 0, 36, M1_C.blue, SP.SERIF, 'end', Z.root);
  const sum = M1_line(P, 0, -2.95, 40, 'middle', [['', M1_C.blue], [' + ', M1_C.grey], ['', M1_C.blue], [' = ', M1_C.grey], ['', M1_C.blue]]);
  let v, o = null;
  Z.data = () => {
    o = Z.dragged ? null : M1_own(n, 'a2', '(lambda r: [r.data, len(r._prev), r._op])(Value(2.0) + Value(-3.0))');
    v = {a: Z.leaf.a, b: Z.leaf.b, out: o ? o[0] : Z.leaf.a + Z.leaf.b};
  };
  Z.frame = (k, mv, t) => {
    const A = M1_A(k, mv, t);
    M1_headK(Z.heads, k, mv, t);
    M1_set(G.box.a, {op: 1, d: M1_fmt(v.a), g: '0.0', gc: M1_C.dark}); M1_set(G.box.b, {op: 1, d: M1_fmt(v.b), g: '0.0', gc: M1_C.dark});
    const okD = M1_same(v.out, v.a + v.b), okP = !o || o[1] === 2, okO = !o || o[2] === '+';
    // move 1: the empty box comes up and the two copies fly into it. Move 2: the sum writes and the number fills.
    M1_set(G.box.e, {op: 0.25 + 0.75 * A(1, 0, [0, 0.4]), lop: A(1, 0, [0.5, 1]), d: M1_fmt(v.out), dc: okD ? M1_C.blue : M1_C.red, dop: A(1, 1), g: '0.0', gc: M1_C.dark, gop: A(1, 1), flash: k === 1 ? A(1, 1, [0, 0.4]) : 0});
    const e = A(1, 0, [0.1, 1]), fade = A(1, 1, [0, 0.4]);
    fa.textContent = M1_fmt(v.a); fb.textContent = M1_fmt(v.b);
    M1_fly(fa, M1_datAt('a'), M1_datAt('e'), e, fade); M1_fly(fb, M1_datAt('b'), M1_datAt('e'), e, fade);
    sum.set(0, M1_fmt(v.a)); sum.set(2, M1_fmt(v.b)); sum.set(4, M1_fmt(v.out), okD ? M1_C.blue : M1_C.red);
    SP.fade(sum.t, A(1, 1) * SP.mix(1, 0.45, A(2, 0)));
    // beat 2: the empty circle, then the edges into it, then the names of the two ends
    ['a>e', 'b>e'].forEach(q => { const p = A(2, 1); G.edge[q].setAttribute('opacity', p > 0 ? 1 : 0); G.edge[q].setAttribute('stroke', okP ? M1_C.dim : M1_C.red); M1_wave(G, q, p, A(3, 0)); });
    M1_opSet(G.op.e, A(2, 0), okO ? (k === 3 ? M1_C.teal : M1_C.dim) : M1_C.red, o && typeof o[2] === 'string' ? o[2] : '+', A(3, 0));
    SP.fade(tags, A(2, 2));
    Z.src.textContent = M1_SRC(!!o, Z.dragged, '__add__');
  };
  return Z.start();
};

// A3 · Karpathy: multiply has the shape of add; only the arithmetic and the op string change. Then a*b + c works.
// "multiply i think it won't surprise you will be fairly similar" (0:21:26). M29 (a ghost of the + version), M26.
STEPVIS['1:a3'] = n => {
  const LINE = (lit) => [['out = Value(', M1_C.grey], ['self.data * other.data', lit === 1 ? M1_C.blue : M1_C.dark], [', (self, other), ', M1_C.dark],
    ["'*'", lit === 2 ? M1_C.teal : M1_C.dark], [')', M1_C.grey]];
  const Z1 = M1_Z1, Z2 = [1.15, -1.8, 1.3, -0.6, 0.6];
  let ghost;
  const Z = M1_panel(n, 'a3', ['self.data * other.data', "'*'", 'a*b + c'], 'One line, three beats: its two changes, then a*b + c. Drag a, b or c.',
    {1: [[600, 0, 250], [1000, 1], [900, 2]], 2: [[800, 0]], 3: [[1100, 0], [700, 1], [500, 2, 250], [900, 3, 250], [500, 4, 250], [900, 5]]}, {
    ids: ['a', 'b', 'c', 'e', 'd'], labels: {e: 'out', d: 'd'}, drag: ['a', 'b', 'c'], fs: 28,
    heads: [[['a * b', M1_C.white], ['  calls  ', M1_C.grey], ['a.__mul__(b)', M1_C.white]], LINE(1), LINE(2),
      [['a*b + c', M1_C.white], ['  calls  ', M1_C.grey], ['(a*b).__add__(c)', M1_C.white]]],
    under: Z => {   // M29: a small grey copy of the A2 picture (a + b = -1.0) at the top right
      const P0 = Z.P, inner = P0.el('g', {}, P0.group());
      ghost = inner.parentNode;
      const GG = M1_graph(P0, inner, ['a', 'b', 'e'], {e: 'out'});
      inner.querySelectorAll('[data-node]').forEach(e => e.removeAttribute('data-node'));   // not draggable
      [['a', '2.0'], ['b', '−3.0'], ['e', '−1.0']].forEach(([q, d]) => M1_set(GG.box[q], {op: 1, d, g: '0.0'}));
      M1_opSet(GG.op.e, 1, M1_C.dim, '+');
      M1_lw(GG, 0.5);
      inner.querySelectorAll('text').forEach(t => t.setAttribute('fill', '#8a8a8a'));
      M1_zoom(inner, 0.5, -3.5, 1.65, 5.15, 1.85);
      P0.text('A2: a + b', 5.15, 2.85, 26, M1_C.dim, SP.SERIF, 'middle', ghost);
    }});
  const {P, G} = Z;
  const [sx, sy] = M1_map(Z1, -6.3, 2.35), [ox, oy] = M1_map(Z1, -6.3, 0.95), tags = P.group();
  P.text('self', sx - 0.15, sy, 32, M1_C.grey, SP.SERIF, 'end', tags); P.text('other', ox - 0.15, oy, 32, M1_C.grey, SP.SERIF, 'end', tags);
  const fa = P.text('', 0, 0, 36, M1_C.blue, SP.SERIF, 'end', Z.root), fb = P.text('', 0, 0, 36, M1_C.blue, SP.SERIF, 'end', Z.root);
  const mul = M1_line(P, 0, -2.95, 40, 'middle', [['', M1_C.blue], [' * ', M1_C.grey], ['', M1_C.blue], [' = ', M1_C.grey], ['', M1_C.blue]]);
  const add = M1_line(P, 0, -2.95, 40, 'middle', [['', M1_C.blue], [' + ', M1_C.grey], ['', M1_C.blue], [' = ', M1_C.grey], ['', M1_C.blue]]);
  let v, o = null;
  Z.data = () => {
    o = Z.dragged ? null : M1_own(n, 'a3', '(lambda A, B, C: (lambda r: [r.data, r._op, (r + C).data])(A * B))(Value(2.0), Value(-3.0), Value(10.0))');
    const p = Z.leaf.a * Z.leaf.b;
    v = {a: Z.leaf.a, b: Z.leaf.b, c: Z.leaf.c, out: o ? o[0] : p, d: o ? o[2] : p + Z.leaf.c, op: o && typeof o[1] === 'string' ? o[1] : '*'};
  };
  Z.frame = (k, mv, t) => {
    const A = M1_A(k, mv, t), zm = A(3, 0), F = M1_fmt;
    M1_headK(Z.heads, k, mv, t);
    M1_zoom(Z.root, ...Z1.map((q, i) => SP.mix(q, Z2[i], zm))); M1_lw(G, SP.mix(Z1[0], Z2[0], zm));
    SP.fade(tags, 1 - A(3, 0, [0, 0.3]));
    SP.fade(ghost, 1 - zm);
    const okD = M1_same(v.out, v.a * v.b), okO = v.op === '*', okE = M1_same(v.d, v.out + v.c);
    M1_set(G.box.a, {op: 1, d: F(v.a), g: '0.0', gc: M1_C.dark}); M1_set(G.box.b, {op: 1, d: F(v.b), g: '0.0', gc: M1_C.dark});
    // beat 1: both ends first (the empty circle, the empty box), then the edges and the two copies, then the number and the line
    ['a>e', 'b>e'].forEach(q => { G.edge[q].setAttribute('opacity', A(1, 1, [0, 0.5])); M1_wave(G, q, 0, 0); });
    G.box.e.lab.textContent = zm >= 1 ? 'e' : 'out';   // the name changes in place, at the end of the zoom
    M1_set(G.box.e, {op: 0.25 + 0.75 * A(1, 0), lop: A(1, 1, [0, 0.5]), d: F(v.out), dc: okD ? M1_C.blue : M1_C.red, dop: A(1, 2), g: '0.0', gc: M1_C.dark, gop: A(1, 2), flash: k === 1 ? A(1, 2, [0, 0.4]) : 0});
    const e = A(1, 1, [0.1, 1]), fade = A(1, 2, [0, 0.4]);
    fa.textContent = F(v.a); fb.textContent = F(v.b);
    M1_fly(fa, M1_datAt('a'), M1_datAt('e'), e, fade); M1_fly(fb, M1_datAt('b'), M1_datAt('e'), e, fade);
    M1_opSet(G.op.e, A(1, 0), okO ? (k === 2 ? M1_C.teal : M1_C.dim) : M1_C.red, v.op, A(2, 0));
    mul.set(0, F(v.a)); mul.set(2, F(v.b)); mul.set(4, F(v.out), okD ? M1_C.blue : M1_C.red);
    // the * line stays: it moves up and dims before the + line comes
    const up = A(3, 1);
    SP.fade(mul.t, A(1, 2) * SP.mix(1, 0.45, up)); mul.t.setAttribute('y', -SP.mix(-2.95, -2.3, up));
    // beat 3: zoom out. Hold. c enters. Hold. The empty circle and box, the edges, the +. Hold. d fills and the + line writes.
    M1_set(G.box.c, {op: A(3, 1), d: F(v.c), g: '0.0', gc: M1_C.dark});
    ['e>d', 'c>d'].forEach(q => { const p = A(3, 3); G.edge[q].setAttribute('opacity', p > 0 ? 1 : 0); M1_wave(G, q, p, A(3, 5)); });
    M1_opSet(G.op.d, A(3, 2), M1_C.dim, '+', A(3, 4));
    M1_set(G.box.d, {op: A(3, 2), lop: A(3, 5, [0, 0.5]), d: F(v.d), dc: okE ? M1_C.blue : M1_C.red, dop: A(3, 5, [0.3, 1]), g: '0.0', gc: M1_C.dark, gop: A(3, 5, [0.3, 1]), flash: A(3, 5, [0.3, 0.7])});
    add.set(0, F(v.out)); add.set(2, F(v.c)); add.set(4, F(v.d), okE ? M1_C.blue : M1_C.red);
    SP.fade(add.t, A(3, 5, [0.3, 1]));
    M1_dimTo(G, ['c', 'e', 'd', 'op:d', 'e>d', 'c>d'], up, 0.4);
    Z.src.textContent = M1_SRC(!!o, Z.dragged, '__mul__');
  };
  return Z.start();
};

// A4 · Karpathy: each operator line builds one node; chained, they make the expression graph, read left to right.
// "this here is visualizing the forward pass" (0:29:24). M24 (a wave along the new edges), M26, M37.
// Step 0: the four leaves that the box already makes. The line under the graph shrinks to one number as the nodes fill.
STEPVIS['1:a4'] = n => {
  const mv4 = [[600, 0, 250], [900, 1, 250], [500, 2, 250], [800, 3]];   // the empty circle and box; the edges; the symbol; the name, then the number
  const Z = M1_panel(n, 'a4', ['e = a*b', 'd = e + c', 'L = d * f'], 'Drag a, b, c or f up or down.', {1: mv4, 2: mv4, 3: mv4}, {
    drag: M1_LEAF, heads: [[['a, b, c, f', M1_C.blue]], [['e = a*b', M1_C.yellow]], [['d = e + c', M1_C.yellow]], [['L = d * f', M1_C.yellow]]]});
  const {P, G} = Z, R = ['e', 'd', 'L'];
  const ex = M1_line(P, 0, -1.9, 40, 'middle', [['L = ', M1_C.dim], ['(', M1_C.dim], ['a*b', M1_C.dim], [' + c', M1_C.dim], [')', M1_C.dim], [' * f', M1_C.dim]]);
  const num = P.text('', 0, -2.85, 36, M1_C.blue, SP.SERIF, 'middle');
  const LIT = [[], [2], [1, 3, 4], [0, 5]];
  let v, own = false, ops = null;
  Z.data = () => {
    const got = {}; M1_ALL.forEach(k => { got[k] = M1_repr(n, 'a4', k); });
    own = !Z.dragged && got.L !== null && M1_LEAF.every(k => got[k] !== null);
    v = own ? got : M1_fwd(Z.leaf);
    ops = own ? M1_own(n, 'a4', "{_k: _v._op for _k, _v in list(globals().items()) if type(_v).__name__ == 'Value'}") : null;   // a repr has no _op
  };
  Z.frame = (k, mv, t) => {
    const A = M1_A(k, mv, t), want = M1_fwd({a: v.a, b: v.b, c: v.c, f: v.f}), F = M1_fmt;
    M1_headK(Z.heads, k, mv, t);
    M1_LEAF.forEach(q => M1_set(G.box[q], {op: 1, d: F(v[q]), g: '0.0', gc: M1_C.dark}));
    R.forEach((q, i) => {
      const b = i + 1, [, l, r] = M1_OPS[q], p = A(b, 1), ok = M1_same(v[q], want[q]);
      [l, r].forEach(s => { G.edge[s + '>' + q].setAttribute('opacity', p > 0 ? 1 : 0); M1_wave(G, s + '>' + q, p, A(b + 1, 0)); });
      const sym = ops && typeof ops[q] === 'string' ? ops[q] : M1_OPS[q][0];
      M1_opSet(G.op[q], A(b, 0), sym === M1_OPS[q][0] ? M1_C.dim : M1_C.red, sym, A(b, 2));
      M1_set(G.box[q], {op: A(b, 0), lop: A(b, 3, [0, 0.45]), d: F(v[q]), dc: ok ? M1_C.blue : M1_C.red, dop: A(b, 3, [0.35, 0.8]), g: '0.0', gc: M1_C.dark, gop: A(b, 3, [0.35, 0.8]), flash: k === b ? A(b, 3, [0.35, 0.8]) : 0});
    });
    ex.sp.forEach((s, i) => s.setAttribute('fill', (LIT[k] || []).includes(i) ? M1_C.yellow : M1_C.dim));
    // the forward pass, in numbers: each node, once it fills, replaces its part of the expression
    const done = [0, 1, 2, 3].filter(b => b === 0 || A(b, 3) >= 0.5).pop();
    num.textContent = ['(' + F(v.a) + ' * ' + F(v.b) + ' + ' + F(v.c) + ') * ' + F(v.f), '(' + F(v.e) + ' + ' + F(v.c) + ') * ' + F(v.f), F(v.d) + ' * ' + F(v.f), F(v.L)][done];
    num.setAttribute('fill', done === 3 && !M1_same(v.L, want.L) ? M1_C.red : done === 3 ? M1_C.yellow : M1_C.blue);
    Z.src.textContent = M1_SRC(own, Z.dragged);
  };
  return Z.start();
};

// ---------- part B: number lines (M20) under the graph ----------
// one row: an axis, a name, the dot before a nudge (grey), the dot after it, and a bracket with the change
function M1_row(P, y, x0, x1) {
  const g = P.group();
  P.el('line', {x1: x0, x2: x1, y1: -y, y2: -y, stroke: M1_C.dark, 'stroke-width': 0.03}, g);
  const name = P.text('', x0 - 0.2, y, 34, M1_C.blue, SP.SERIF, 'end', g);
  const ghost = P.el('circle', {r: 0.09, cy: -y, fill: M1_C.dim}, g), dot = P.el('circle', {r: 0.1, cy: -y, fill: M1_C.blue}, g);
  const br = P.el('path', {fill: 'none', 'stroke-width': 0.035}, g);
  const lab = P.text('', 0, y + 0.42, 28, M1_C.blue, SP.SERIF, 'middle', g);
  const vl = [P.text('', 0, y - 0.32, 24, M1_C.dim, SP.SERIF, 'end', g), P.text('', 0, y - 0.32, 24, M1_C.grey, SP.SERIF, 'start', g)];
  return {g, name, ghost, dot, br, lab, vl, y,
    // the dot moves from xa by dx (picture units), p of the way; the bracket and its label come with q
    set(xa, dx, p, q, col, text, vals) {
      const xb = xa + dx * p;
      ghost.setAttribute('cx', xa); dot.setAttribute('cx', xb); dot.setAttribute('fill', col);
      const lo = Math.min(xa, xa + dx), hi = Math.max(xa, xa + dx);
      br.setAttribute('d', 'M ' + lo + ' ' + -(y + 0.14) + ' V ' + -(y + 0.26) + ' H ' + hi + ' V ' + -(y + 0.14));
      br.setAttribute('stroke', col); br.setAttribute('opacity', q); lab.setAttribute('opacity', q);
      if (this.side) { lab.setAttribute('x', hi + 0.2); lab.setAttribute('text-anchor', 'start'); } else lab.setAttribute('x', (lo + hi) / 2);   // side: the label sits right of its bracket
      lab.setAttribute('fill', col); lab.textContent = text;
      vl.forEach(t => t.setAttribute('opacity', vals ? q : 0));
      if (vals) {   // the left dot's number to its left, the right dot's to its right
        const L = dx >= 0 ? vals[0] : vals[1], R = dx >= 0 ? vals[1] : vals[0];
        vl[0].setAttribute('x', lo - 0.06); vl[0].textContent = L; vl[1].setAttribute('x', hi + 0.06); vl[1].textContent = R;
      }
    }};
}

// B1 · Karpathy: the derivative is rise over run: run the expression twice, the second time with b a little bigger.
// "so this is the rise over run" (0:33:35). M20 (wiggle b, watch L), M24 (the change runs along the graph), M29.
// Step 0: the graph of the first run, L1 = -8. After a Run the picture is the learner's own second run: the input
// their code nudged, their L2 and their slope (M1_own reads lol()'s locals). The rise bracket splits into runs of h.
// The h buttons show the slope stays -4 for any h: L is a straight line in b.
const M1_LOLTF = code => code.replace(/^([ \t]+)return\b[ \t]*([^#\n]*)/gm, (m, ind, ex) => ind + '_m1ret = (' + ex.trim() + ')\n' + ind + 'return [_m1ret, dict(locals())]');
STEPVIS['1:b1'] = n => {
  let H = 0.001;
  const Z = M1_panel(n, 'b1', ['b.data += h', '(L2 - L1)/h'], 'Drag a, b, c or f, or pick an h.', {1: [[900, 0], [1500, 1], [900, 2]], 2: [[1000, 0], [500, 1], [700, 2]]}, {
    drag: M1_LEAF, heads: [[['L1 = L.data', M1_C.yellow]], [['b.data += h', M1_C.blue], ['    h = 0.001', M1_C.grey]], [['return ', M1_C.grey], ['(L2 - L1)', M1_C.yellow], ['/', M1_C.grey], ['h', M1_C.blue]]]});
  const {P, G} = Z, h1 = Z.heads[1].querySelectorAll('tspan');
  const rb = M1_row(P, -1.75, -5.6, 6.4), rl = M1_row(P, -3.0, -5.6, 6.4);
  rl.name.textContent = 'L'; rl.name.setAttribute('fill', M1_C.yellow);
  const ticks = P.group();
  const f1 = M1_line(P, 6.75, 2.75, 32, 'end', [['(L2 − L1)', M1_C.yellow], [' / ', M1_C.grey], ['h', M1_C.blue]]);
  const f2 = M1_line(P, 6.75, 2.15, 34, 'end', [['', M1_C.yellow], [' / ', M1_C.grey], ['', M1_C.blue], [' = ', M1_C.grey], ['', M1_C.white]]);
  const f4 = P.text('same slope for any h', 6.75, 1.6, 26, M1_C.grey, SP.SERIF, 'end');
  const PATH = {a: ['e', 'd', 'L'], b: ['e', 'd', 'L'], c: ['d', 'L'], f: ['L']};
  let v1, v2, L1, hh, q, slope, refS, own = null;
  Z.data = () => {
    v1 = M1_fwd(Z.leaf);
    const o = Z.dragged || H !== 0.001 ? null : M1_own(n, 'b1', "(lambda r: {'s': r[0], 'L1': r[1].get('L1'), 'h': r[1].get('h'), 'v': {k: r[1][k].data for k in ['a', 'b', 'c', 'd', 'e', 'f', 'L'] if type(r[1].get(k)).__name__ == 'Value'}})(lol())", M1_LOLTF);
    own = o && typeof o.s === 'number' && o.v && typeof o.v.L === 'number' ? o : null;
    v2 = own ? Object.assign({}, v1, own.v) : M1_fwd(Object.assign({}, Z.leaf, {b: Z.leaf.b + H}));
    hh = own && typeof own.h === 'number' ? own.h : H;
    L1 = own && typeof own.L1 === 'number' ? own.L1 : v1.L;
    q = M1_LEAF.find(k => Math.abs(v2[k] - v1[k]) > 1e-12) || 'b';   // the input the code nudged
    slope = own ? own.s : (v2.L - L1) / hh;
    refS = M1_grad(v1).b;
  };
  const hb = [0.001, 0.1, 1].map(s => {
    const b = el('button', null, 'h ' + s); b.type = 'button'; b.setAttribute('aria-pressed', String(s === H)); P.bar.appendChild(b);
    b.addEventListener('click', () => {
      H = s; hb.forEach((x, j) => x.setAttribute('aria-pressed', String([0.001, 0.1, 1][j] === s)));
      Z.data();
      if (P.at) Z.pl.replay(P.at); else Z.pl.rest();
      P.say('h = ' + s + ': the slope is <em>' + M1_fmt(slope) + '</em> again. L is a straight line in b.');
    });
    return b;
  });
  Z.frame = (k, mv, t) => {
    const A = M1_A(k, mv, t), F = M1_fmt, run = v2[q] - v1[q], m = run ? (v2.L - L1) / run : 0, s = Math.round(m);
    const u = Math.min(0.7, 6.6 / Math.max(1, Math.abs(s))), x0 = s < 0 ? 2.8 : -2.8, wrong = q !== 'b', okS = M1_same(slope, refS);
    M1_headK(Z.heads, k, mv, t);
    h1[0].textContent = q + '.data += h'; h1[0].setAttribute('fill', wrong ? M1_C.red : M1_C.blue); h1[1].textContent = '    h = ' + hh;
    // beat 1. Move 1: the nudged input goes up by h. Move 2: the change runs along the graph to L. Move 3: L's dot and the rise.
    const chain = [q].concat(PATH[q]), nc = chain.length - 1, w = j => [(j - 1) / nc, (j - 1 + 0.8) / nc];   // j = 1 .. nc: the node that gets the change
    M1_ALL.forEach(a => M1_set(G.box[a], {op: 1, d: F(v1[a]), dc: M1_C.blue, g: '0.0', gc: M1_C.dark}));
    chain.forEach((a, j) => {
      const p = j ? A(1, 1, [w(j)[1] - 0.25 / nc, w(j)[1]]) : A(1, 0, [0.3, 0.7]), next = j < nc ? A(1, 1, [w(j + 1)[1] - 0.25 / nc, w(j + 1)[1]]) : 0;
      M1_set(G.box[a], {d: F(p >= 0.5 ? (a === 'L' ? v2.L : v2[a]) : (a === 'L' ? L1 : v1[a])), dc: p >= 0.5 ? (j === 0 && wrong ? M1_C.red : M1_C.yellow) : M1_C.blue, flash: k === 1 ? p * (1 - next) : 0});
    });
    for (const a in G.wave) M1_wave(G, a, 0, 0);
    chain.slice(1).forEach((a, j) => M1_wave(G, chain[j] + '>' + a, A(1, 1, w(j + 1)), A(2, 0)));
    for (const a in G.edge) G.edge[a].setAttribute('opacity', 1);
    for (const a in G.op) M1_opSet(G.op[a], 1, M1_C.dim);
    const show = A(1, 0, [0, 0.25]);
    SP.fade(rb.g, show); SP.fade(rl.g, show);
    rb.name.textContent = q; rb.name.setAttribute('fill', wrong ? M1_C.red : M1_C.blue);
    rb.set(x0, u, A(1, 0, [0.15, 0.7]), A(1, 0, [0.5, 1]), wrong ? M1_C.red : M1_C.blue, 'h', [F(v1[q]), F(v2[q])]);
    rl.set(x0, s * u, A(1, 2, [0, 0.6]), A(1, 2, [0.4, 1]), M1_C.yellow, 'L2 − L1', [F(L1), F(v2.L)]);
    // beat 2: the graph dims. The rise is |slope| runs long. Then the fraction, then its value, in one line.
    M1_dimTo(G, [], A(2, 0, [0, 0.5]));
    while (ticks.firstChild) ticks.firstChild.remove();
    const mm = Math.abs(s);
    if (mm > 1 && mm <= 24) for (let j = 1; j < mm; j++) {
      const p = A(2, 0, [0.1 + 0.8 * (j - 1) / mm, 0.1 + 0.8 * j / mm]);
      if (p > 0) P.el('line', {x1: x0 + Math.sign(s) * j * u, x2: x0 + Math.sign(s) * j * u, y1: -(rl.y + 0.1), y2: -(rl.y + 0.3), stroke: M1_C.blue, 'stroke-width': 0.035, opacity: p}, ticks);
    }
    SP.fade(f1.t, A(2, 1));
    f2.set(0, F(v2.L - L1)); f2.set(2, String(hh));
    f2.set(4, own ? M1_neg((r => Number.isInteger(r) ? r.toFixed(1) : String(r))(+own.s.toPrecision(10))) : F(slope), okS ? M1_C.white : M1_C.red); SP.fade(f2.t, A(2, 2));
    SP.fade(f4, H !== 0.001 ? A(2, 2) : 0);
    Z.src.textContent = M1_SRC(!!own, Z.dragged, 'lol()');
  };
  return Z.start();
};

// B2 · Karpathy: the gradient at the output is 1; for L = d * f, nudging d moves L by f, so dL/dd = f, and dL/df = d.
// "symmetrically dl by d f will just be d" (0:36:13). M20 with a signed area: d along x, f along y (f = -2 goes down),
// so L = d*f is a rectangle below the axis. Nudging f by h moves its edge by h: a strip of length d.
// Nudging d by h adds a strip of height f, which goes down. Step 1: L nudged by h moves L by h (x1).
// A negative area or strip is an outline, a positive one is filled: red stays the colour of a failed check (gap V4).
STEPVIS['1:b2'] = n => {
  const strip2 = [[900, 0], [1100, 1]];   // the strip on the area picture; then the number flies to the grad slot, with the formula
  const Z = M1_panel(n, 'b2', ['L.grad = 1.0', 'f.grad = d.data', 'd.grad = f.data'], 'Drag a, b, c or f up or down.', {1: [[800, 0], [800, 1], [700, 2]], 2: strip2, 3: strip2}, {
    drag: M1_LEAF, heads: [[['L = d * f', M1_C.blue]], [['L.grad = ', M1_C.grey], ['1.0', M1_C.yellow]], [['f.grad = ', M1_C.grey], ['d.data', M1_C.blue]], [['d.grad = ', M1_C.grey], ['f.data', M1_C.blue]]]});
  const {P, G} = Z;
  const pic = P.group(), OX = -2.0, OY = -2.0;
  P.el('line', {x1: -6.4, x2: 0.9, y1: -OY, y2: -OY, stroke: M1_C.dark, 'stroke-width': 0.03}, pic);
  P.el('line', {x1: OX, x2: OX, y1: 0.95, y2: 3.45, stroke: M1_C.dark, 'stroke-width': 0.03}, pic);
  const rect = P.el('rect', {'stroke-width': 0.03}, pic);
  const sf = P.el('rect', {'stroke-width': 0.03}, pic), sd = P.el('rect', {'stroke-width': 0.03}, pic);
  const ld = P.text('', 0, 0, 28, M1_C.blue, SP.SERIF, 'middle', pic), lf = P.text('', 0, 0, 28, M1_C.blue, SP.SERIF, 'end', pic);
  const lL = P.text('', 0, 0, 28, M1_C.grey, SP.SERIF, 'middle', pic);
  const tf = P.text('h · d', 0, 0, 26, M1_C.blue, SP.SERIF, 'middle', pic), td = P.text('h · f', 0, 0, 26, M1_C.blue, SP.SERIF, 'start', pic);
  // step 1: nudge L itself by h and L moves by h
  const r1 = M1_row(P, -1.75, 2.9, 6.4), r2 = M1_row(P, -2.75, 2.9, 6.4);
  r1.name.textContent = 'L'; r2.name.textContent = 'L'; r2.name.setAttribute('fill', M1_C.yellow);
  // one line per code line; an old line dims and stays
  const fm = [2.65, 2.15, 1.65].map(y => M1_line(P, 2.85, y, 32, 'start', [['', M1_C.yellow], [' = ', M1_C.grey], ['', M1_C.blue], ['', M1_C.grey], ['', M1_C.yellow]]));
  const fly = P.text('', 0, 0, 36, M1_C.blue, SP.SERIF, 'end', Z.root);
  let v, g, own = null;
  Z.data = () => {
    v = M1_fwd(Z.leaf); g = M1_grad(v);
    const o = Z.dragged ? null : M1_own(n, 'b2', M1_VALS);
    own = o && o.L ? o : null;
  };
  const box = (r, x0, x1, y0, y1) => SP.put(r, [Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0)]);
  const sign = (r, z, op) => { r.setAttribute('stroke', M1_C.blue); r.setAttribute('fill', z >= 0 ? M1_C.blue : 'none'); r.setAttribute('fill-opacity', op); };
  Z.frame = (k, mv, t) => {
    const A = M1_A(k, mv, t), F = M1_fmt;
    M1_headK(Z.heads, k, mv, t);
    for (const q in G.edge) { G.edge[q].setAttribute('opacity', 1); M1_wave(G, q, 0, 0); }
    for (const q in G.op) M1_opSet(G.op[q], 1, M1_C.dim);
    M1_ALL.forEach(q => M1_set(G.box[q], {op: 1, d: F(v[q]), g: '0.0', gc: M1_C.dark}));
    // beat b sets the grad of node q to the number from src, in move mw of the beat
    [['L', 1, null, 2], ['f', 2, 'd', 1], ['d', 3, 'f', 1]].forEach(([q, b, src, mw]) => {
      const mine = own && own[q] ? own[q][1] : null, val = mine !== null ? mine : g[q], ok = mine === null || M1_same(mine, g[q]);
      const p = A(b, mw, b === 1 ? [0, 0.6] : [0.65, 0.9]);
      M1_set(G.box[q], {g: p > 0 ? F(val) : '0.0', gc: p > 0 ? (ok ? M1_C.yellow : M1_C.red) : M1_C.dark, flash: k === b ? p : 0});
      if (src) M1_wave(G, q + '>L', A(b, mw, [0, 0.6]), A(b + 1, 0), true);
      const fl = fm[b - 1];
      fl.set(0, 'dL/d' + q); fl.set(2, src || ''); fl.set(3, src ? ' = ' : ''); fl.set(4, F(val), ok ? M1_C.yellow : M1_C.red);
      SP.fade(fl.t, A(b, mw, [0, 0.6]) * SP.mix(1, 0.5, A(b + 1, 0)));
    });
    // the number that one line copies flies from the other input's data to this grad slot; the source stays
    if (k >= 2) {
      const [q, src] = k === 2 ? ['f', 'd'] : ['d', 'f'];
      fly.textContent = F(v[src]); M1_fly(fly, M1_datAt(src), M1_grdAt(q), A(k, 1, [0.05, 0.7]), A(k, 1, [0.7, 0.85]));
      if (A(k, 1, [0.05, 0.7]) <= 0 || mv === M1_REST) SP.fade(fly, 0);
    } else SP.fade(fly, 0);
    // step 1: two number lines, L nudged by h and L moved by h; dim once the next lines play
    const dimR = SP.mix(1, 0.3, A(2, 0, [0, 0.4]));
    [r1, r2].forEach(r => SP.fade(r.g, A(1, 0, [0, 0.3]) * dimR));
    r1.set(3.6, 1.2, A(1, 0, [0.2, 0.8]), A(1, 0, [0.5, 1]), M1_C.blue, '+h');
    r2.set(3.6, 1.2, A(1, 1, [0, 0.6]), A(1, 1, [0.4, 1]), M1_C.yellow, '+h  (×1)');
    // the signed area: d along x, f along y. It waits at 0.3 until a line uses it.
    SP.fade(pic, SP.mix(0.3, 1, A(2, 0, [0, 0.35])));
    const sx = Math.min(0.6, (v.d >= 0 ? 2.2 : 4.2) / Math.max(1, Math.abs(v.d))), sy = Math.min(0.6, (v.f >= 0 ? 1.0 : 1.3) / Math.max(1, Math.abs(v.f)));
    const XD = OX + v.d * sx, YF = OY + v.f * sy, T = 0.24;
    box(rect, OX, XD, OY, YF); sign(rect, v.L, 0.2);
    ld.setAttribute('x', (OX + XD) / 2); ld.setAttribute('y', -(OY + (v.f < 0 ? 0.25 : -0.25))); ld.textContent = 'd = ' + F(v.d);
    lf.setAttribute('x', OX + (v.d >= 0 ? -0.15 : 0.15)); lf.setAttribute('text-anchor', v.d >= 0 ? 'end' : 'start'); lf.setAttribute('y', -((OY + YF) / 2)); lf.textContent = 'f = ' + F(v.f);
    lL.setAttribute('x', (OX + XD) / 2); lL.setAttribute('y', -((OY + YF) / 2)); lL.textContent = 'L = ' + F(v.L);
    // nudge f by h: its edge moves up by h, a strip as long as d (worth h·d)
    const pf = A(2, 0, [0.2, 0.9]), pd = A(3, 0, [0.2, 0.9]);
    box(sf, OX, OX + (XD - OX) * pf, YF, YF + T); sign(sf, v.d, 0.7); SP.fade(sf, pf > 0 ? 1 : 0);
    tf.setAttribute('x', (OX + XD) / 2); tf.setAttribute('y', -(v.f < 0 ? YF - 0.25 : YF + T + 0.22)); SP.fade(tf, A(2, 0, [0.6, 1]));
    // nudge d by h: its edge moves right by h, a strip as tall as f, down when f < 0 (worth h·f)
    box(sd, XD, XD + T, OY, OY + (YF - OY) * pd); sign(sd, v.f, 0.7); SP.fade(sd, pd > 0 ? 1 : 0);
    td.setAttribute('x', Math.max(XD, XD + T) + 0.12); td.setAttribute('y', -((OY + YF) / 2)); SP.fade(td, A(3, 0, [0.6, 1]));
    // the line is about L = d * f, so the rest of the graph dims (V1)
    M1_dimTo(G, ['L', 'd', 'f', 'op:L', 'd>L', 'f>L'], A(1, 0, [0, 0.4]));
    Z.src.textContent = M1_SRC(!!own, Z.dragged, 'grads');
  };
  return Z.start();
};

// B3 and B4 share this: number lines under the graph (M20). Nudge one input by h; the node moves by the local
// derivative times h; L moves by that times the grad from above. Then the grad runs back along the edge (M24).
// Four rows: the first input, the second input, the node, L. In step 2 the first input's row stays, dim, so both
// inputs are on screen (review 3). Each factor is written on its own bracket.
function M1_chain(n, id, beats, heads, rows) {
  const mv3 = [[1000, 0], [900, 1], [1100, 2]];   // the nudge and the node row; the L row; the wave back and the grad
  const Z = M1_panel(n, id, beats, 'Drag a, b, c or f up or down.', {1: mv3, 2: mv3}, {drag: M1_LEAF, heads});
  const {P, G} = Z, X0 = -4.0, X1 = 6.4, XA = 0.8;
  const R = [-1.5, -2.1, -2.7, -3.3].map(y => M1_row(P, y, X0, X1));
  R.forEach(r => { r.side = true; r.lab.setAttribute('y', -(r.y + 0.2)); r.lab.setAttribute('font-size', 26 * 0.0115); });
  const slot = SP.box(P, [0, 0, 1.06, 0.42], Z.root);   // the number in use: b4 boxes the other input's data
  const fm = [M1_line(P, 2.85, 2.6, 30, 'start', [['', M1_C.yellow], [' = ', M1_C.grey], ['', M1_C.blue], [' * ', M1_C.grey], ['', M1_C.yellow]]),
    M1_line(P, 2.85, 2.05, 30, 'start', [['= ', M1_C.grey], ['', M1_C.blue], [' * ', M1_C.grey], ['', M1_C.yellow], [' = ', M1_C.grey], ['', M1_C.yellow]])];
  let v, g, own = null;
  Z.data = () => {
    v = M1_fwd(Z.leaf); g = M1_grad(v);
    const o = Z.dragged ? null : M1_own(n, id, M1_VALS);
    own = o && o.L ? o : null;
  };
  Z.frame = (k, mv, t) => {
    const A = M1_A(k, mv, t), F = M1_fmt, kb = k || 1, sh = k ? 1 : 0;
    M1_headK(Z.heads, k, mv, t);
    for (const q in G.edge) { G.edge[q].setAttribute('opacity', 1); M1_wave(G, q, 0, 0); }
    const r = rows[kb - 1], lit = A(kb, 0, [0.6, 1]);
    for (const q in G.op) M1_opSet(G.op[q], 1, q === r.out ? M1_mk(k ? lit : 0) : M1_C.dim);   // the node that does the local work is marked
    M1_ALL.forEach(q => M1_set(G.box[q], {op: 1, d: F(v[q]), g: rows.given.includes(q) ? F(g[q]) : '0.0', gc: rows.given.includes(q) ? M1_C.yellow : M1_C.dark}));
    // the grads this step's lines set
    rows.forEach((w, i) => {
      const q = w.node, b = i + 1, mine = own && own[q] ? own[q][1] : null, val = mine !== null ? mine : g[q], ok = mine === null || M1_same(mine, g[q]);
      const pg = A(b, 2, [0.6, 0.9]);
      M1_set(G.box[q], {g: pg > 0 ? F(val) : '0.0', gc: pg > 0 ? (ok ? M1_C.yellow : M1_C.red) : M1_C.dark, flash: k === b ? pg : 0});
      M1_wave(G, q + '>' + w.out, A(b, 2, [0, 0.65]), A(b + 1, 0), true);
      if (b === kb) fm[1].set(5, F(val), ok ? M1_C.yellow : M1_C.red);
    });
    // the number lines replay for the beat on screen
    const loc = r.local(v), up = g[r.out];
    const u = Math.min(0.55, 4.6 / Math.max(1, Math.abs(loc), Math.abs(loc * up)));
    R[0].name.textContent = rows[0].node; R[1].name.textContent = rows[1].node; R[2].name.textContent = r.out; R[3].name.textContent = 'L';
    R[2].name.setAttribute('fill', M1_C.blue); R[3].name.setAttribute('fill', M1_C.yellow);
    const act = R[kb - 1], other = R[2 - kb];
    SP.fade(act.g, sh); act.set(XA, u, A(kb, 0, [0, 0.45]), A(kb, 0, [0.25, 0.6]), M1_C.blue, '+h');
    if (k === 2) { SP.fade(other.g, 0.35); other.set(XA, u, 1, 1, M1_C.blue, '+h'); } else SP.fade(other.g, 0);
    SP.fade(R[2].g, sh); SP.fade(R[3].g, sh);
    R[2].set(XA, loc * u, A(kb, 0, [0.45, 0.85]), A(kb, 0, [0.65, 1]), M1_C.blue, '×' + r.lname + ' → ' + M1_hf(loc));
    R[3].set(XA, loc * up * u, A(kb, 1, [0, 0.6]), A(kb, 1, [0.4, 1]), M1_C.yellow, '×' + r.out + '.grad → ' + M1_hf(loc * up));
    fm[0].set(0, r.node + '.grad'); fm[0].set(2, r.lname); fm[0].set(4, r.out + '.grad');
    fm[1].set(1, F(loc)); fm[1].set(3, F(up));
    const fo = sh * A(kb, 2, [0, 0.65]); fm.forEach(f => SP.fade(f.t, fo));
    // b4: the number being multiplied gets a thin box while its × label shows
    if (r.other && k) { const [x, y] = M1_POS[r.other]; slot.setAttribute('x', x + 0.02); slot.setAttribute('y', -(y + 0.44)); SP.fade(slot, lit); } else SP.fade(slot, 0);
    M1_dimTo(G, rows.keep, k ? A(1, 0, [0, 0.4]) : 0);
    Z.src.textContent = M1_SRC(!!own, Z.dragged, 'grads');
  };
  return Z.start();
}

// B3 · Karpathy: a plus node routes the gradient: its local derivative is 1, so c and e both get d.grad = -2.
// "literally just routes the gradient" (0:45:33). M20: nudge c by h, d moves by h, L by -2h. M24 backwards.
STEPVIS['1:b3'] = n => {
  const rows = [{node: 'c', out: 'd', lname: '1', local: () => 1}, {node: 'e', out: 'd', lname: '1', local: () => 1}];
  rows.given = ['L', 'f', 'd'];
  rows.keep = ['c', 'e', 'd', 'L', 'op:d', 'op:L', 'c>d', 'e>d', 'd>L'];
  return M1_chain(n, 'b3', ['c.grad = d.grad', 'e.grad = d.grad'],
    [[['d = e + c', M1_C.blue]], [['c.grad = ', M1_C.grey], ['d.grad', M1_C.yellow]], [['e.grad = ', M1_C.grey], ['d.grad', M1_C.yellow]]], rows);
};

// B4 · Karpathy: a times node only knows its own job: de/da is b, the other input; times the grad from above.
// "i'm a little times node inside a massive graph" (0:48:00). M20 (three number lines), M24 backwards, M26.
STEPVIS['1:b4'] = n => {
  const rows = [{node: 'a', out: 'e', lname: 'b', other: 'b', local: v => v.b}, {node: 'b', out: 'e', lname: 'a', other: 'a', local: v => v.a}];
  rows.given = ['L', 'f', 'd', 'c', 'e'];
  rows.keep = ['a', 'b', 'e', 'd', 'L', 'op:e', 'op:d', 'op:L', 'a>e', 'b>e', 'e>d', 'd>L'];
  return M1_chain(n, 'b4', ['a.grad = b.data * e.grad', 'b.grad = a.data * e.grad'],
    [[['e = a * b', M1_C.blue]], [['a.grad = ', M1_C.grey], ['b.data', M1_C.blue], [' * ', M1_C.grey], ['e.grad', M1_C.yellow]],
      [['b.grad = ', M1_C.grey], ['a.data', M1_C.blue], [' * ', M1_C.grey], ['e.grad', M1_C.yellow]]], rows);
};

// B5 · Karpathy: push each leaf a little along its gradient, run the forward pass again, and L goes up.
// "this is basically one step of an optimization" (0:52:38). M25 (nudge arrows), M24 (the forward wave), M17, M29.
// Step 0: the graph with all grads. The lr buttons (step size) show a big step going the wrong way.
STEPVIS['1:b5'] = n => {
  let step = 0.01;
  const HEAD = q => [[q + '.data += ', M1_C.blue], [String(step), M1_C.white], [' * ', M1_C.grey], [q + '.grad', M1_C.yellow]];
  const leaf = [[800, 0, 250], [800, 1]];   // the arrow, then the number
  const Z = M1_panel(n, 'b5', ['a.data', 'b.data', 'c.data', 'f.data', 'L = d * f'], 'Drag a, b, c or f up or down.', {1: leaf, 2: leaf, 3: leaf, 4: leaf, 5: [[600, 0], [1000, 1], [1000, 2], [1000, 3], [900, 4]]}, {
    drag: M1_LEAF, heads: [[['grad', M1_C.yellow], [' of a, b, c and f', M1_C.grey]], HEAD('a'), HEAD('b'), HEAD('c'), HEAD('f'), [['e, d, L again', M1_C.blue]]]});
  const {P, G} = Z, CX = [-6.0, -4.3, -2.6, -0.9], BY = -2.5;
  const colsG = P.group(), cols = M1_LEAF.map((q, i) => {
    const g = P.el('g', {}, colsG);
    P.el('line', {x1: CX[i] - 0.5, x2: CX[i] + 0.5, y1: -BY, y2: -BY, stroke: M1_C.dark, 'stroke-width': 0.03}, g);
    P.text(q, CX[i], -1.35, 32, M1_C.blue, SP.SERIF, 'middle', g);
    const ar = P.el('path', {'stroke-width': 0.05, fill: 'none'}, g), hd = P.el('path', {}, g);
    const lab = P.text('', CX[i], -3.6, 24, M1_C.grey, SP.SERIF, 'middle', g);
    return {g, ar, hd, lab};
  });
  const rl = M1_row(P, -2.5, 1.3, 6.4);
  rl.name.textContent = 'L'; rl.name.setAttribute('fill', M1_C.yellow);
  // step size: the same step, a bigger one, one that overshoots
  const sb = [0.01, 0.1, 1].map(s => { const b = el('button', null, 'lr ' + s); b.type = 'button'; b.setAttribute('aria-pressed', String(s === step)); P.bar.appendChild(b);
    b.addEventListener('click', () => {
      step = s; sb.forEach((x, j) => x.setAttribute('aria-pressed', String([0.01, 0.1, 1][j] === s)));
      Z.heads.forEach((h, i) => { if (i >= 1 && i <= 4) h.querySelector('tspan:nth-child(2)').textContent = String(s); });
      Z.data();
      if (P.at) Z.pl.replay(P.at); else Z.pl.rest();
      P.say('lr ' + s + ': L goes from ' + M1_fmt(v0.L) + ' to <em>' + M1_fmt(v1.L) + '</em>' + (v1.L > v0.L ? ', up' : ', down: the step is too big'));
    }); return b; });
  let v0, g0, v1, own = false;
  Z.data = () => {
    v0 = M1_fwd(Z.leaf); g0 = M1_grad(v0);
    const want = M1_fwd({a: v0.a + step * g0.a, b: v0.b + step * g0.b, c: v0.c + step * g0.c, f: v0.f + step * g0.f});
    const got = {}; M1_ALL.forEach(k => { got[k] = M1_repr(n, 'b5', k); });
    own = !Z.dragged && step === 0.01 && got.L !== null && M1_LEAF.every(k => got[k] !== null);
    v1 = own ? got : want; Z.want = want;
  };
  Z.frame = (k, mv, t) => {
    const A = M1_A(k, mv, t), F = M1_fmt, want = Z.want;
    M1_headK(Z.heads, k, mv, t);
    for (const q in G.edge) G.edge[q].setAttribute('opacity', 1);
    for (const q in G.op) M1_opSet(G.op[q], 1, M1_C.dim);
    const big = Math.max(...M1_LEAF.map(q => Math.abs(v1[q] - v0[q]))) || 1;
    M1_LEAF.forEach((q, i) => {
      const b = i + 1, pm = A(b, 1, [0, 0.5]), ok = M1_same(v1[q], want[q]);
      M1_set(G.box[q], {op: 1, d: F(pm >= 0.5 ? v1[q] : v0[q]), dc: pm >= 0.5 ? (ok ? M1_C.yellow : M1_C.red) : M1_C.blue, g: F(g0[q]), gc: M1_C.yellow, flash: k === b ? pm : 0});
      // M25: an arrow per leaf, as long as the change the code made (lr times grad), blue up for +, red down for -
      const C = cols[i], len = (v1[q] - v0[q]) / big * 0.9 * A(b, 0), col = v1[q] >= v0[q] ? M1_C.blue : M1_C.red, y2 = BY + len, dir = Math.sign(len);
      C.ar.setAttribute('d', 'M ' + CX[i] + ' ' + -BY + ' V ' + -(y2 - dir * 0.1)); C.ar.setAttribute('stroke', col);
      C.hd.setAttribute('d', Math.abs(len) > 0.15 ? 'M ' + (CX[i] - 0.085) + ' ' + -(y2 - dir * 0.17) + ' L ' + CX[i] + ' ' + -y2 + ' L ' + (CX[i] + 0.085) + ' ' + -(y2 - dir * 0.17) + ' Z' : '');
      C.hd.setAttribute('fill', col); C.ar.setAttribute('opacity', len ? 1 : 0);
      C.lab.textContent = F(v0[q]) + ' → ' + F(v1[q]); C.lab.setAttribute('fill', ok ? M1_C.grey : M1_C.red); SP.fade(C.lab, A(b, 1));
    });
    SP.fade(colsG, SP.mix(1, 0.3, A(5, 0)));
    // beat 5: the forward pass again, one node a move: e, then d, then L, then L's dot
    [['e', 1, ['a>e', 'b>e']], ['d', 2, ['e>d', 'c>d']], ['L', 3, ['d>L', 'f>L']]].forEach(([q, m, es]) => {
      const p = A(5, m, [0.55, 0.85]), ok = M1_same(v1[q], want[q]);
      M1_set(G.box[q], {op: 1, d: F(p >= 0.5 ? v1[q] : v0[q]), dc: p >= 0.5 ? (ok ? M1_C.yellow : M1_C.red) : M1_C.blue, g: F(g0[q]), gc: M1_C.yellow, flash: k === 5 ? p * (q === 'L' ? 1 : 1 - A(5, m + 1, [0, 0.3])) : 0});
      es.forEach(e => M1_wave(G, e, A(5, m, [0, 0.6]), A(5, m + 1, [0, 0.4])));
    });
    const lo = Math.min(v0.L, v1.L), hi = Math.max(v0.L, v1.L), span = Math.max(hi - lo, 1e-9), U = 4.2 / span, up = v1.L >= v0.L;
    SP.fade(rl.g, A(5, 0));
    const xa = up ? 1.7 : 5.9;
    rl.set(xa, (v1.L - v0.L) * U, A(5, 4, [0, 0.7]), A(5, 4, [0.4, 1]), up ? M1_C.blue : M1_C.red, up ? 'up' : 'down', [F(v0.L), F(v1.L)]);
    Z.src.textContent = M1_SRC(own, Z.dragged);
  };
  return Z.start();
};

// ---------- unlock: one panel step per line (the box text is the learner's whole code; comments are stripped) ----------
UNLOCK['1:a1'] = {beats: [[/\bself\.data\s*=(?!=)/], [/\bself\.grad\s*=(?!=)/], [/\bself\._prev\s*=(?!=)/], [/\bself\._op\s*=(?!=)/]],
  show: ['self.data = data', 'self.grad = 0.0', 'self._prev = set(_children)', 'self._op = _op'], checks: [1, 2, 3, 4]};
const M1_ADD = /self\.data\s*\+\s*other\.data|other\.data\s*\+\s*self\.data|sum\(\s*[\[(]\s*(self|other)\.data/;
UNLOCK['1:a2'] = {beats: [[M1_ADD], [/,\s*(_children\s*=\s*)?[(\[]\s*(self\s*,\s*other|other\s*,\s*self)\s*,?\s*[)\]]/], [/['"]\+['"]/, /(self|other)\.data\s*\+\s*(self|other)\.data.*['"][^'"]*['"]\s*\)/]],
  show: ["out = Value(self.data + other.data, (self, other), '+')", "out = Value(self.data + other.data, (self, other), '+')", "out = Value(self.data + other.data, (self, other), '+')"], checks: [1, 2, 3]};
const M1_MUL = /self\.data\s*\*\s*other\.data|other\.data\s*\*\s*self\.data/, M1_MULOP = [/['"]\*['"]/, /(self|other)\.data\s*\*\s*(self|other)\.data.*['"][^'"]*['"]\s*\)/];
UNLOCK['1:a3'] = {beats: [[M1_MUL], M1_MULOP, M1_MULOP],
  show: ["out = Value(self.data * other.data, (self, other), '*')", "out = Value(self.data * other.data, (self, other), '*')", "out = Value(self.data * other.data, (self, other), '*')"], checks: [1, 1, 2]};
UNLOCK['1:a4'] = {beats: [[/(^|;)\s*e\s*=(?!=)/m], [/(^|;)\s*d\s*=(?!=)/m], [/(^|;)\s*L\s*=(?!=)/m]], show: ['e = a*b', 'd = e + c', 'L = d * f'], checks: [1, 2, 3, 3]};
UNLOCK['1:b1'] = {beats: [[/\bb\.data\s*(\+=|=\s*b\.data\s*\+|=\s*-?3(\.0*)?\s*\+\s*h\b)/, /\bb\s*=\s*Value\(\s*-?3(\.0*)?\s*\+\s*h\b/], [/\bL2\s*-\s*L1\b/]],
  show: ['b.data += h', 'return (L2 - L1)/h'], checks: [2]};
UNLOCK['1:b2'] = {beats: [[/\bL\.grad\s*\+?=(?!=)/], [/\bf\.grad\s*\+?=(?!=)/], [/\bd\.grad\s*\+?=(?!=)/]], show: ['L.grad = 1.0', 'f.grad = d.data', 'd.grad = f.data'], checks: [1, 2, 3]};
UNLOCK['1:b3'] = {beats: [[/\bc\.grad\s*\+?=(?!=)/], [/\be\.grad\s*\+?=(?!=)/]], show: ['c.grad = d.grad', 'e.grad = d.grad'], checks: [1, 2]};
UNLOCK['1:b4'] = {beats: [[/\ba\.grad\s*\+?=(?!=)/], [/\bb\.grad\s*\+?=(?!=)/]], show: ['a.grad = b.data * e.grad', 'b.grad = a.data * e.grad'], checks: [1, 2]};
const M1_FOR = /\bfor\s+\w+\s+in\s*[\[(][^\])]*\bf\b[^\])]*[\])]/;
const M1_STEP = q => [new RegExp('\\b' + q + '\\.data\\s*([-+]=|=\\s*' + q + '\\.data\\s*[-+])'), M1_FOR];
UNLOCK['1:b5'] = {beats: [M1_STEP('a'), M1_STEP('b'), M1_STEP('c'), M1_STEP('f'), M1_STEP('f')],
  show: ['a.data += 0.01 * a.grad', 'b.data += 0.01 * b.grad', 'c.data += 0.01 * c.grad', 'f.data += 0.01 * f.grad', 'f.data += 0.01 * f.grad']};
