// Video 1 parts C and D (c1 to d5): a neuron with tanh, backprop through it by hand, then autograd. Group m2, built 2 Nov 2026.
// One running example in all ten panels (M37): Karpathy's neuron, x1 = 2, x2 = 0, w1 = -3, w2 = 1, b = 6.8814,
// so n = 0.8814 and o = tanh(n) = 0.7071. Drawn like panels/v1-m1.js (draw_dot: a box per Value with data and grad,
// a small circle per operation). The helpers below are copies of its M1_ code under the M2_ prefix.
// Own values: c1 reads the reprs of the page run (ownLocal). A repr has no grad, and the part D boxes set no Value,
// so the other panels run the given code, the learner's code and a short probe once more in Brython (M2_own).

const M2_C = {blue: '#58C4DD', yellow: '#FFFF00', red: '#FC6255', teal: '#5CD0B3', white: '#FFFFFF', grey: '#BBBBBB', dim: '#888888', dark: '#555555'};
const M2_REF = {x1: 2, x2: 0, w1: -3, w2: 1, b: 6.8813735870195432};
const M2_LEAF = ['x1', 'x2', 'w1', 'w2', 'b'];
const M2_ALL = ['x2', 'w2', 'x1', 'w1', 'x2w2', 'x1w1', 'x1w1x2w2', 'b', 'n', 'o'];
const M2_K = [-6.0, -3.1, -0.2, 2.6, 5.95];   // the five columns of the graph, left to right
const M2_POS = {x2: [M2_K[0], 2.45], w2: [M2_K[0], 1.4], x1: [M2_K[0], 0.1], w1: [M2_K[0], -0.95], x2w2: [M2_K[1], 1.925], x1w1: [M2_K[1], -0.425],
  x1w1x2w2: [M2_K[2], 0.75], b: [M2_K[2], -0.95], n: [M2_K[3], -0.1], o: [M2_K[4], -0.1]};
const M2_OPS = {x2w2: ['*', 'x2', 'w2'], x1w1: ['*', 'x1', 'w1'], x1w1x2w2: ['+', 'x1w1', 'x2w2'], n: ['+', 'x1w1x2w2', 'b'], o: ['tanh', 'n']};   // result: [op, inputs]
const M2_NEURON = {pos: M2_POS, ops: M2_OPS};
const M2_TOPO = ['x1', 'w1', 'x1w1', 'x2', 'w2', 'x2w2', 'x1w1x2w2', 'b', 'n', 'o'];   // one valid order, children first
const M2_BW = 1.9, M2_BH = 0.86, M2_R = 0.26;
const M2_fwd = v => { const o = Object.assign({}, v); o.x1w1 = o.x1 * o.w1; o.x2w2 = o.x2 * o.w2; o.x1w1x2w2 = o.x1w1 + o.x2w2; o.n = o.x1w1x2w2 + o.b; o.o = Math.tanh(o.n); return o; };
// the local derivative of node k with respect to its input c
const M2_local = (k, c, v) => { const op = M2_OPS[k]; return op[0] === '+' ? 1 : op[0] === 'tanh' ? 1 - v.o * v.o : v[op[1] === c ? op[2] : op[1]]; };
// the grads: o.grad = 1, then each node's _backward in this order (default: reversed topo)
function M2_back(v, order) {
  const g = {}; M2_ALL.forEach(k => { g[k] = 0; }); g.o = 1;
  (order || M2_TOPO.slice().reverse()).forEach(k => { if (M2_OPS[k]) M2_OPS[k].slice(1).forEach(c => { g[c] += M2_local(k, c, v) * g[k]; }); });
  return g;
}
const M2_pick = (v, ks) => { const o = {}; ks.forEach(k => { o[k] = v[k]; }); return o; };
const M2_fmt = x => { if (x === null || x === undefined || x === '' || !isFinite(+x)) return '?'; const r = +(+x).toFixed(4); return (Number.isInteger(r) ? r.toFixed(1) : String(r)).replace('-', '−'); };
const M2_lit = f => f > 0 ? '#' + [0x88, 0x88, 0x88].map((c, j) => Math.round(SP.mix(c, SP.YELLOW[j], f)).toString(16).padStart(2, '0')).join('') : M2_C.dim;   // a border that turns yellow and holds
const M2_same = (p, q) => p !== null && p !== undefined && Math.abs(p - q) < 1e-6;

// ---------- the graph: boxes, op circles, edges with a wave on top (copied from M1_box, M1_graph) ----------
// ts: the scale the graph is drawn at, so a small graph keeps the floor of 19 on screen. noword: no "grad" word.
function M2_box(P, parent, k, x, y, label, bw, ts, noword) {
  const w = bw || M2_BW, h = M2_BH, g = P.el('g', {}, parent), TX = w / 2 - 0.11, fl = fs => Math.max(fs, 19 / (ts || 1));
  const r = P.el('rect', {x: x - w / 2, y: -(y + h / 2), width: w, height: h, rx: 0.08, fill: '#000000', stroke: M2_C.dim, 'stroke-width': 0.037}, g);
  P.el('line', {x1: x - w / 2, x2: x + w / 2, y1: -(y - 0.03), y2: -(y - 0.03), stroke: '#333333', 'stroke-width': 0.025}, g);
  const lab = label.length > 5 ? P.text(label, x - w / 2, y + h / 2 + 0.2, fl(26), M2_C.grey, SP.SERIF, 'start', g)   // a long name sits above its box
    : P.text(label, x - TX, y + 0.2, fl(label.length > 2 ? 26 : 32), M2_C.grey, SP.SERIF, 'start', g);
  const dat = P.text('', x + TX, y + 0.2, 32, M2_C.blue, SP.SERIF, 'end', g);
  const gl = P.text(noword ? '' : 'grad', x - TX, y - 0.22, 22, M2_C.dim, SP.SERIF, 'start', g);
  const grd = P.text('', x + TX, y - 0.22, 28, M2_C.yellow, SP.SERIF, 'end', g);
  [lab, dat, gl, grd].forEach(t => { t.style.pointerEvents = 'none'; });
  g.dataset.node = k;
  return {g, r, lab, dat, gl, grd, x, y, tx: TX, fl};
}
// o: op (box opacity), lop (name opacity), d / dc / dop (data text, colour, opacity), g / gc / gop (grad), flash (0..1 turns the border yellow: colour only, width stays)
function M2_set(B, o) {
  if ('op' in o) B.g.setAttribute('opacity', o.op);
  if ('lop' in o) B.lab.setAttribute('opacity', o.lop);
  if ('d' in o) { B.dat.textContent = o.d; const L = String(o.d).length; B.dat.setAttribute('font-size', B.fl(L > 6 ? 24 : L > 5 ? 26 : 32) * 0.0115); }
  if (o.dc) B.dat.setAttribute('fill', o.dc);
  if ('dop' in o) B.dat.setAttribute('opacity', o.dop);
  if ('g' in o) { B.grd.textContent = o.g; B.grd.setAttribute('font-size', B.fl(String(o.g).length > 5 ? 23 : 28) * 0.0115); }
  if (o.gc) B.grd.setAttribute('fill', o.gc);
  if ('gop' in o) { B.grd.setAttribute('opacity', o.gop); B.gl.setAttribute('opacity', o.gop); }
  const f = o.flash || 0;
  B.r.setAttribute('stroke', M2_lit(f));
}
// L = {pos, ops}: the graph of the nodes in ids; a one-input op (tanh) is a pill, the others a circle
function M2_graph(P, parent, L, ids, labels) {
  const G = {box: {}, op: {}, edge: {}, wave: {}}, BW = L.bw || M2_BW;
  for (const k in L.ops) {
    if (!ids.includes(k)) continue;
    const [s, ...ins] = L.ops[k], pill = s.length > 1, hw = pill ? 0.42 : M2_R, ox = L.pos[k][0] - BW / 2 - hw - 0.04, oy = L.pos[k][1];
    ins.forEach(src => {
      if (!ids.includes(src)) return;
      const [sx, sy] = L.pos[src], x1 = sx + BW / 2, dx = ox - x1, dy = oy - sy, len = Math.hypot(dx, dy);
      const e = pill ? [ox - hw, oy] : [ox - dx / len * M2_R, oy - dy / len * M2_R];
      const d = 'M ' + x1 + ' ' + -sy + ' L ' + e[0] + ' ' + -e[1];
      G.edge[src + '>' + k] = P.el('path', {d, stroke: M2_C.dim, 'stroke-width': 0.035, fill: 'none'}, parent);
      G.wave[src + '>' + k] = P.el('path', {d, stroke: M2_C.yellow, 'stroke-width': 0.05, fill: 'none', pathLength: 1, 'stroke-dasharray': '1 1', 'stroke-dashoffset': 1, opacity: 0}, parent);
    });
    const g = P.el('g', {}, parent);
    const c = pill ? P.el('rect', {x: ox - hw, y: -(oy + 0.22), width: 2 * hw, height: 0.44, rx: 0.22, fill: '#000000', stroke: M2_C.dim, 'stroke-width': 0.035}, g)
      : P.el('circle', {cx: ox, cy: -oy, r: M2_R, fill: '#000000', stroke: M2_C.dim, 'stroke-width': 0.035}, g);
    const t = P.text(s, ox, oy - (s === '*' ? 0.1 : 0.03), pill ? 26 : 34, M2_C.white, SP.SERIF, 'middle', g);
    G.op[k] = {g, c, t, x: ox, y: oy, hw};
  }
  ids.forEach(k => { G.box[k] = M2_box(P, parent, k, L.pos[k][0], L.pos[k][1], labels && k in labels ? labels[k] : k, BW, L.ts, L.noword); });
  return G;
}
// draw p (0..1) of the yellow copy of an edge, forward from its input or back from its op; fade (0..1) hides it again
function M2_wave(w, p, fade, back) { w.setAttribute('stroke-dashoffset', back ? p - 1 : 1 - p); w.setAttribute('opacity', p > 0 ? 1 - fade : 0); }
function M2_opSet(O, op, col, sym) { O.g.setAttribute('opacity', op); O.c.setAttribute('stroke', col || M2_C.dim); O.t.setAttribute('opacity', sym === undefined ? 1 : sym); }
// V1: the boxes, ops and edges outside the set go to low. from, to: names, 'op:name' and 'a>b'; null means all of them. e runs from "from" to "to".
// Call it last in a frame: it multiplies the opacity that the frame has just set.
function M2_dim(G, from, to, e, low) {
  const lo = low === undefined ? 0.3 : low, has = (s, q) => !s || s.includes(q), one = (el, q) => { const a = has(from, q) ? 1 : lo, b = has(to, q) ? 1 : lo, o = el.getAttribute('opacity'); el.setAttribute('opacity', (o === null ? 1 : +o) * SP.mix(a, b, e)); };
  for (const q in G.box) one(G.box[q].g, q);
  for (const q in G.op) one(G.op[q].g, 'op:' + q);
  for (const q in G.edge) one(G.edge[q], q);
}
function M2_zoom(g, s, cx, cy, X, Y) { g.setAttribute('transform', 'translate(' + (X - s * cx) + ' ' + (-Y + s * cy) + ') scale(' + s + ')'); }
// one code line per beat at the top (beat 0 = the given code); each line is [[text, colour], ...]
function M2_heads(P, list, fs) {
  return list.map(segs => {
    const g = P.group(), t = P.text('', -6.66, 3.45, fs || 30, M2_C.white, SP.MONO, 'start', g);
    segs.forEach(([s, c]) => { const sp = P.el('tspan', {fill: c}, t); sp.textContent = s; });
    return g;
  });
}
function M2_headK(H, k, mv, t) { H.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0)); }
// a few coloured pieces of text in one line
function M2_line(P, x, y, fs, anchor, segs, parent) {
  const t = P.text('', x, y, fs, M2_C.white, SP.SERIF, anchor, parent);
  const sp = segs.map(([s, c, sup], i) => { const a = {fill: c}; if (sup) { a.dy = -0.13; a['font-size'] = fs * 0.008; } else if (i && segs[i - 1][2]) a.dy = 0.13; const e = P.el('tspan', a, t); e.textContent = s; return e; });   // sup: a raised piece (CMU Serif here has no ²)
  return {t, sp, set: (i, s, c) => { if (s !== null) sp[i].textContent = s; if (c) sp[i].setAttribute('fill', c); }};
}
function M2_fly(t, from, to, e, fade) { t.setAttribute('x', SP.mix(from[0], to[0], e)); t.setAttribute('y', -SP.mix(from[1], to[1], e)); t.setAttribute('opacity', e > 0 && e < 1 ? 1 - (fade || 0) : 0); }
const M2_datAt = B => [B.x + B.tx, B.y + 0.2];
const M2_grdAt = B => [B.x + B.tx, B.y - 0.22];

// ---------- plays ----------
// plan[k] (or plan(k)): the moves of beat k, [[ms, hold after], ...]. frame(k, mv, t) paints move mv of beat k at time t; mv = M2_REST is the end of the beat.
// A line that unlocks several beats plays each beat not yet played, in order (rate lead), with the button of each pressed. go(0) starts over.
const M2_REST = 9;
const M2_B = (k, mv, t) => { const at = SP.at(mv, t); return (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]); };   // a piece of beat b, move i, window w of that move
function M2_moves(P, plan, frame, lead) {
  const S = {k: 0, mv: M2_REST, t: 1, played: 0};
  const paint = (k, mv, t) => { S.k = k; S.mv = mv; S.t = t; frame(k, mv, t); };
  const list = (k, f) => (typeof plan === 'function' ? plan(k) : plan[k]).map(([ms, h], i) => [ms * f, t => paint(k, i, t), (h || 0) * f]);
  return {S, still: () => frame(S.k, S.mv, S.t), go: k => {
    clearTimeout(P.timer);
    if (!k) { S.played = 0; paint(0, M2_REST, 1); return; }
    const before = [];
    for (let b = S.played + 1; b < k; b++) before.push([1, () => P.press(b), 0], ...list(b, lead || 0.6), [1, () => paint(b, M2_REST, 1), 300]);
    if (before.length) before.push([1, () => P.press(k), 0]);
    S.played = Math.max(S.played, k);
    SP.moves(P, [...before, ...list(k, 1), [1, () => paint(k, M2_REST, 1), 0]], 450);
  }};
}

// ---------- own values ----------
// c1: a page run lists each Value with its repr, "Value(data=-6.0)"
const M2_repr = (n, id, k) => { const x = ownLocal(n, id, k), m = x && /data=\s*(-?[\d.]+(?:e[-+]?\d+)?)/.exec(String(x[1])); return m ? +m[1] : null; };
// the other steps: after a run of this step (LOCALCHK holds its code), run the given code, the same code and a few
// Python lines that set _m2o once more in Brython, and read _m2o as JSON. Once per run; null when anything fails.
const M2_PROBE = {};
function M2_own(n, id, py) {
  const key = n + ':' + id, r = LOCALCHK[key];
  if (!r || r.error || typeof __BRYTHON__ === 'undefined') return null;
  if (M2_PROBE[key] && M2_PROBE[key].code === r.code) return M2_PROBE[key].out;
  const s = ((typeof BYN !== 'undefined' && BYN[n] && BYN[n].steps) || []).find(x => x.id === id);
  const body = py.trim().split('\n').map(l => '    ' + l).join('\n');
  const src = (s && s.given ? s.given + '\n' : '') + r.code + '\nimport json as _m2j\nfrom browser import window as _m2w\ntry:\n' + body + '\n    _m2w.M2_OUT = _m2j.dumps(_m2o)\nexcept Exception:\n    _m2w.M2_OUT = "null"\n';
  let out = null;
  window.M2_OUT = 'null';
  try { __BRYTHON__.runPythonSource(src, {name: 'm2own_' + id}); out = JSON.parse(window.M2_OUT); } catch (e) { out = null; }
  M2_PROBE[key] = {code: r.code, out};
  return out;
}
// every Value the code made: {name: [data, grad]}
const M2_VALS = "_m2o = {_k: [_v.data, _v.grad] for _k, _v in list(globals().items()) if type(_v).__name__ == 'Value'}";
// the neuron with the learner's Value class: o.backward(), the order of the _backward calls, and every [data, grad]
const M2_RUN = `
_m2v = {'x1': Value(2.0), 'x2': Value(0.0), 'w1': Value(-3.0), 'w2': Value(1.0), 'b': Value(6.8813735870195432)}
_m2v['x1w1'] = _m2v['x1'] * _m2v['w1']
_m2v['x2w2'] = _m2v['x2'] * _m2v['w2']
_m2v['x1w1x2w2'] = _m2v['x1w1'] + _m2v['x2w2']
_m2v['n'] = _m2v['x1w1x2w2'] + _m2v['b']
_m2v['o'] = _m2v['n'].tanh()
_m2c = []
for _k, _x in list(_m2v.items()):
    _x._backward = (lambda f, k: lambda: (_m2c.append(k), f()))(_x._backward, _k)
_m2v['o'].backward()
_m2o = [_m2c, {_k: [_x.data, _x.grad] for _k, _x in _m2v.items()}]`;

// ---------- drag a leaf up or down: its number changes by 1, and the graph follows (copied from M1_drag) ----------
function M2_drag(P, G, leaves, Z) {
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
    if (v !== Z.leaf[dr.k]) { Z.leaf[dr.k] = v; Z.dragged = true; Z.redraw(); P.say('<em>' + dr.k + '</em> = ' + M2_fmt(v) + (Z.tell ? Z.tell() : '')); }
  });
  const up = () => { dr = null; };
  P.svg.addEventListener('pointerup', up); P.svg.addEventListener('pointercancel', up);
  P.svg.addEventListener('touchstart', e => { if (leafOf(e)) e.preventDefault(); }, {passive: false});   // a touch elsewhere still scrolls
}
function M2_button(P, label, f) { const b = el('button', null, label); b.type = 'button'; b.addEventListener('click', f); P.bar.appendChild(b); return b; }

// ---------- one panel: the graph, the code line per beat, a source line, the drag and Reset (copied from M1_panel) ----------
function M2_panel(n, id, beats, hint, plan, opt) {
  const Z = {n, id, leaf: Object.assign({}, M2_REF), dragged: false};
  const P = stepPanel(beats, hint, k => Z.pl.go(k));
  P.zero = true; Z.P = P;
  Z.root = P.group();
  if (opt.under) opt.under(Z);
  Z.G = M2_graph(P, Z.root, opt.layout || M2_NEURON, opt.ids || M2_ALL, opt.labels);
  Z.heads = M2_heads(P, opt.heads, opt.fs);
  Z.src = P.text('', 6.81, -3.72, 24, M2_C.grey, SP.SERIF, 'end');
  Z.pl = M2_moves(P, plan, (k, mv, t) => Z.frame(k, mv, t), opt.lead);
  Z.redraw = () => { Z.data(); Z.pl.still(); };
  Z.replay = () => { Z.data(); const top = Math.max(P.at || 0, Z.pl.S.k); if (top) { Z.pl.S.played = 0; Z.pl.go(top); } else Z.pl.still(); };
  if (opt.drag) {
    M2_drag(P, Z.G, opt.drag, Z);
    M2_button(P, 'Reset numbers', () => { Z.leaf = Object.assign({}, M2_REF); Z.dragged = false; Z.redraw(); P.say(null); });
  }
  Z.start = () => { Z.data(); Z.pl.go(0); LIVE_UPD.push(Z.redraw); return P.box; };
  return Z;
}
const M2_SRC = (own, dragged, what) => own ? 'your ' + (what || 'numbers') + ', from your run' : dragged ? 'your dragged numbers' : 'reference numbers';
const M2_grads = (n, id, dragged) => { const o = dragged ? null : M2_own(n, id, M2_VALS); return o && o.o && o.n ? o : null; };

// C1 · Karpathy: a neuron is a small formula: each input times its weight, add them, add the bias. He writes it in
// small steps, so each middle result is a node. "in small steps so that we actually have pointers" (0:56:09). M24, M26, M35.
// Step 0: the five Values that the box makes. Each line adds one node; the sum under the graph shrinks to one number.
STEPVIS['1:c1'] = n => {
  const R = ['x1w1', 'x2w2', 'x1w1x2w2', 'n'];
  const Z = M2_panel(n, 'c1', ['x1w1 = x1*w1', 'x2w2 = x2*w2', 'x1w1x2w2 = x1w1 + x2w2', 'n = x1w1x2w2 + b'], 'Drag x1, x2, w1, w2 or b up or down.', b => [[700, 400], [900, 400], [1000]], {
    ids: M2_ALL.filter(k => k !== 'o'), drag: M2_LEAF,
    heads: [[['x1, x2, w1, w2, b', M2_C.blue]], [['x1w1 = x1*w1', M2_C.yellow]], [['x2w2 = x2*w2', M2_C.yellow]], [['x1w1x2w2 = x1w1 + x2w2', M2_C.yellow]], [['n = x1w1x2w2 + b', M2_C.yellow]]]});
  const {P, G} = Z;
  // the textbook neuron he draws first (0:53:12): inputs, a weight on each arrow, the bias above, the cell body adds up
  const CX = 5.7, CY = 0.35, CR = 0.6, TB = P.group();
  const arrow = (x1, y1, x2, y2) => { const g = P.el('g', {}, TB), a = Math.atan2(y2 - y1, x2 - x1), h = 0.16;
    const l = P.el('path', {d: 'M ' + x1 + ' ' + -y1 + ' L ' + x2 + ' ' + -y2, 'stroke-width': 0.037, fill: 'none'}, g);
    const t = P.el('path', {d: 'M ' + x2 + ' ' + -y2 + ' L ' + (x2 - h * Math.cos(a - 0.45)) + ' ' + -(y2 - h * Math.sin(a - 0.45)) + ' L ' + (x2 - h * Math.cos(a + 0.45)) + ' ' + -(y2 - h * Math.sin(a + 0.45)) + ' Z'}, g);
    return {g, set: c => { l.setAttribute('stroke', c); t.setAttribute('fill', c); }}; };
  const onBody = (x, y) => { const a = Math.atan2(y - CY, x - CX); return [CX + CR * Math.cos(a), CY + CR * Math.sin(a)]; };
  const tb = [['x1', 'w1', 1.75], ['x2', 'w2', -1.05]].map(([q, w, y]) => {
    const [ex, ey] = onBody(4.35, y), ar = arrow(4.35, y, ex, ey);
    return {ar, q: P.text(q, 4.1, y, 30, M2_C.blue, SP.SERIF, 'end', TB), w: P.text(w, (4.35 + ex) / 2 + 0.22, (y + ey) / 2 + (y > CY ? 0.28 : -0.28), 26, M2_C.dim, SP.SERIF, 'middle', TB)};
  });
  const body = P.el('circle', {cx: CX, cy: -CY, r: CR, fill: '#000000', 'stroke-width': 0.037}, TB), sig = P.text('Σ', CX, CY - 0.03, 38, M2_C.dim, SP.SERIF, 'middle', TB);
  const bias = P.el('circle', {cx: CX, cy: -2.35, r: 0.3, fill: '#000000', 'stroke-width': 0.037}, TB), bT = P.text('b', CX, 2.35, 28, M2_C.blue, SP.SERIF, 'middle', TB);
  const bAr = arrow(CX, 2.05, CX, CY + CR), out = arrow(CX + CR, CY, 6.95, CY), nT = P.text('n', 6.85, CY - 0.3, 28, M2_C.blue, SP.SERIF, 'end', TB);
  P.text('trigger happiness', CX, 2.9, 24, M2_C.dim, SP.SERIF, 'middle', TB);
  const ex = M2_line(P, 0, -2.2, 34, 'middle', [['n = ', M2_C.dim], ['x1*w1', M2_C.dim], [' + ', M2_C.dim], ['x2*w2', M2_C.dim], [' + ', M2_C.dim], ['b', M2_C.dim]]);
  const num = P.text('', 0, -2.95, 32, M2_C.blue, SP.SERIF, 'middle');
  const LIT = [[], [1], [3], [1, 2, 3], [0, 4, 5]];
  let v, own = false;
  Z.data = () => {
    const got = {}; M2_ALL.forEach(k => { got[k] = M2_repr(n, 'c1', k); });
    own = !Z.dragged && M2_LEAF.every(k => got[k] !== null) && R.some(k => got[k] !== null);
    v = own ? got : M2_fwd(Z.leaf);
  };
  Z.frame = (k, mv, t) => {
    const B = M2_B(k, mv, t), F = M2_fmt, want = M2_fwd(M2_pick(v, M2_LEAF));
    M2_headK(Z.heads, k, mv, t);
    M2_LEAF.forEach(q => M2_set(G.box[q], {op: 1, d: F(v[q]), g: '0.0', gc: M2_C.dark}));
    R.forEach((q, i) => {
      const b = i + 1, ok = M2_same(v[q], want[q]), p = B(b, 1), nm = B(b, 2, [0.3, 0.8]);
      // the empty box and op circle first, then the edges and the wave, then the symbol and the number. The name comes after the box.
      M2_OPS[q].slice(1).forEach(s => { G.edge[s + '>' + q].setAttribute('opacity', p > 0 ? 1 : 0); M2_wave(G.wave[s + '>' + q], p, B(b, 2, [0, 0.5])); });
      M2_opSet(G.op[q], B(b, 0), M2_C.dim, B(b, 2, [0, 0.4]));
      M2_set(G.box[q], {op: B(b, 0), lop: B(b, 1, [0, 0.4]), d: F(v[q]), dc: ok ? M2_C.blue : M2_C.red, dop: nm, gop: nm, g: '0.0', gc: M2_C.dark, flash: k === b ? nm : 0});
    });
    ex.sp.forEach((s, i) => s.setAttribute('fill', (LIT[k] || []).includes(i) ? M2_C.yellow : M2_C.dim));
    // the textbook picture lights the part of each line and holds it for the beat: an input arrow, the other one, the body, the bias
    const lit = b => k === 0 ? M2_C.dim : k === b ? M2_lit(B(b, 0)) : k > b ? M2_C.grey : M2_C.dark;
    tb.forEach((T, i) => { const c = lit(i + 1); T.ar.set(c); T.w.setAttribute('fill', c === M2_C.dark ? M2_C.dim : c); });
    body.setAttribute('stroke', lit(3)); sig.setAttribute('fill', lit(3)); bias.setAttribute('stroke', lit(4)); bAr.set(lit(4));
    const oe = B(4, 2); out.set(oe > 0 ? lit(4) : M2_C.dark); SP.fade(nT, oe);
    // the sum in numbers: each node, once it fills, replaces its part
    const done = [0, 1, 2, 3, 4].filter(b => b === 0 || B(b, 2, [0, 0.8]) >= 1).pop(), p1 = F(v.x1) + ' * ' + F(v.w1), p2 = F(v.x2) + ' * ' + F(v.w2);
    num.textContent = [p1 + ' + ' + p2 + ' + ' + F(v.b), F(v.x1w1) + ' + ' + p2 + ' + ' + F(v.b), F(v.x1w1) + ' + ' + F(v.x2w2) + ' + ' + F(v.b), F(v.x1w1x2w2) + ' + ' + F(v.b), F(v.n)][done];
    num.setAttribute('fill', done === 4 && !M2_same(v.n, want.n) ? M2_C.red : done === 4 ? M2_C.yellow : M2_C.blue);
    Z.src.textContent = M2_SRC(own, Z.dragged);
  };
  return Z.start();
};

// ---------- the tanh plot (M23, M17): n along the bottom, o = tanh(n) up the side, a dot, two guides, a tangent ----------
const M2_PX = -3.75, M2_PSX = 0.95, M2_PY = -0.55, M2_PSY = 1.95;
const M2_px = v => M2_PX + v * M2_PSX, M2_py = v => M2_PY + v * M2_PSY;
const M2_curvePath = f => { let d = ''; for (let i = 0; i <= 120; i++) { const v = -3 + i * 0.05; d += (i ? ' L ' : 'M ') + M2_px(v).toFixed(3) + ' ' + (-M2_py(f(v))).toFixed(3); } return d; };
function M2_plot(P, parent) {
  const g = P.el('g', {}, parent), Q = {g};
  const ln = (x1, y1, x2, y2, c, dash, w) => P.el('line', {x1, y1: -y1, x2, y2: -y2, stroke: c, 'stroke-width': w || 0.03, 'stroke-dasharray': dash || 'none'}, g);
  ln(M2_px(-3.15), M2_py(0), M2_px(3.15), M2_py(0), M2_C.dark);
  ln(M2_px(0), M2_py(-1.2), M2_px(0), M2_py(1.2), M2_C.dark);
  [1, -1].forEach(s => { ln(M2_px(-3), M2_py(s), M2_px(3), M2_py(s), '#3a3a3a', '0.08 0.08'); P.text(String(s).replace('-', '−'), M2_px(-3) - 0.1, M2_py(s), 24, M2_C.dim, SP.SERIF, 'end', g); });
  [-2, -1, 1, 2].forEach(s => P.text(String(s).replace('-', '−'), M2_px(s), M2_py(0) - 0.22, 22, M2_C.dark, SP.SERIF, 'middle', g));
  Q.an = P.text('n', M2_px(3.15) + 0.12, M2_py(0), 28, M2_C.blue, SP.SERIF, 'start', g);
  Q.ao = P.text('o', M2_px(0), M2_py(1.2) + 0.2, 28, M2_C.blue, SP.SERIF, 'middle', g);
  Q.curve = P.el('path', {d: M2_curvePath(Math.tanh), stroke: M2_C.white, 'stroke-width': 0.045, fill: 'none', pathLength: 1, 'stroke-dasharray': '1 1'}, g);
  Q.mine = P.el('path', {stroke: M2_C.red, 'stroke-width': 0.045, fill: 'none', pathLength: 1, 'stroke-dasharray': '1 1', opacity: 0}, g);
  Q.vg = ln(0, 0, 0, 0, M2_C.blue, '0.06 0.06'); Q.hg = ln(0, 0, 0, 0, M2_C.blue, '0.06 0.06');
  Q.tan = ln(0, 0, 0, 0, M2_C.teal, null, 0.037);
  Q.nl = P.text('', 0, M2_py(0) - 0.75, 28, M2_C.blue, SP.SERIF, 'middle', g);
  Q.ol = P.text('', 0, 0, 28, M2_C.blue, SP.SERIF, 'end', g);
  Q.sl = P.text('', 0, 0, 28, M2_C.teal, SP.SERIF, 'start', g);
  Q.dot = P.el('circle', {r: 0.11, fill: M2_C.yellow}, g);
  // nv: n, ov: o; c: how much of the curve, d: the dot rising from the axis, h: the guide to o, s: the tangent (slope sl)
  Q.set = (nv, ov, a) => {
    Q.curve.setAttribute('stroke-dashoffset', 1 - a.c);
    Q.an.textContent = a.nname || 'n'; Q.ao.textContent = a.oname || 'o';
    const X = M2_px(nv), oy = M2_py(SP.mix(0, Math.max(-1.7, Math.min(1.7, ov)), a.d));
    Q.dot.setAttribute('cx', X); Q.dot.setAttribute('cy', -oy); Q.dot.setAttribute('opacity', a.d > 0 ? 1 : 0);
    [Q.vg, Q.hg].forEach(l => l.setAttribute('opacity', a.d > 0 ? 1 : 0));
    Q.vg.setAttribute('x1', X); Q.vg.setAttribute('x2', X); Q.vg.setAttribute('y1', -M2_py(0)); Q.vg.setAttribute('y2', -oy);
    Q.hg.setAttribute('x1', X); Q.hg.setAttribute('x2', SP.mix(X, M2_px(0), a.h)); Q.hg.setAttribute('y1', -oy); Q.hg.setAttribute('y2', -oy); Q.hg.setAttribute('opacity', a.h > 0 ? 1 : 0);
    Q.nl.setAttribute('x', X); Q.nl.setAttribute('y', -(nv < -0.3 ? M2_py(0) + 0.4 : M2_py(0) - 0.75)); Q.nl.textContent = (a.nname || 'n') + ' = ' + M2_fmt(nv);
    Q.ol.textContent = (a.oname || 'o') + ' = ' + M2_fmt(ov); Q.ol.setAttribute('y', -oy); Q.ol.setAttribute('opacity', a.h);
    Q.ol.setAttribute('x', nv >= 0 ? M2_px(0) - 0.15 : M2_px(0) + 0.15); Q.ol.setAttribute('text-anchor', nv >= 0 ? 'end' : 'start');
    const s = 1 - ov * ov, dx = M2_PSX, dy = s * M2_PSY, L = 1.5 / Math.hypot(dx, dy) * (a.s || 0);
    Q.tan.setAttribute('x1', X - dx * L); Q.tan.setAttribute('x2', X + dx * L); Q.tan.setAttribute('y1', -(oy - dy * L)); Q.tan.setAttribute('y2', -(oy + dy * L));
    Q.tan.setAttribute('opacity', a.s > 0 ? 1 : 0);
    Q.sl.textContent = 'slope ' + M2_fmt(s); const far = Math.abs(nv) > 1.2; Q.sl.setAttribute('x', !far ? X + dx * L + 0.1 : nv > 0 ? X - 0.1 : X + 0.1); Q.sl.setAttribute('y', -(far ? oy + 0.35 : oy + dy * L)); Q.sl.setAttribute('text-anchor', far && nv > 0 ? 'end' : 'start'); Q.sl.setAttribute('opacity', a.s >= 1 ? 1 : 0);
  };
  return Q;
}
// drag along the plot to set n (-3 to 3)
function M2_plotDrag(P, Z, tell) {
  let on = false;
  const pt = e => { const ctm = P.svg.getScreenCTM(); if (!ctm) return null; const m = ctm.inverse(); return [e.clientX * m.a + e.clientY * m.c + m.e, -(e.clientX * m.b + e.clientY * m.d + m.f)]; };
  const inPlot = p => !!p && p[0] >= M2_px(-3.3) && p[0] <= M2_px(3.3) && p[1] >= M2_py(-1.3) && p[1] <= M2_py(1.3);
  const set = e => { const p = pt(e); if (!p) return; const v = Math.max(-3, Math.min(3, Math.round((p[0] - M2_PX) / M2_PSX * 20) / 20)); Z.nv = v; Z.dragged = true; Z.redraw(); P.say(tell()); };
  P.svg.addEventListener('pointerdown', e => { if (!inPlot(pt(e))) return; on = true; Z.hands = true; try { P.svg.setPointerCapture(e.pointerId); } catch (x) {} e.preventDefault(); set(e); });
  P.svg.addEventListener('pointermove', e => { if (on) set(e); });
  const up = () => { if (on) { on = false; Z.hands = false; Z.pl.still(); } }; P.svg.addEventListener('pointerup', up); P.svg.addEventListener('pointercancel', up);   // the plot lights while a hand is on it
  P.svg.addEventListener('touchstart', e => { if (e.touches && e.touches[0] && inPlot(pt(e.touches[0]))) e.preventDefault(); }, {passive: false});
  M2_button(P, 'Reset n', () => { Z.nv = M2_fwd(M2_REF).n; Z.dragged = false; Z.redraw(); P.say(null); });
}
// the n -> tanh -> o pair beside the plot
const M2_SIDE = {pos: {n: [1.4, 2.05], o: [5.6, 2.05]}, ops: {o: ['tanh', 'n']}, bw: 2.3};

// C2 · Karpathy: tanh squashes any number into -1 to 1, and it can be one node: any function whose slope we know.
// "create functions at arbitrary points of abstraction" (0:58:19). M23 (squish the line onto the curve), M26.
// Step 0: self (x = 0.8814) and empty axes. Line 1 draws the curve and lifts the dot; line 2 makes the node.
STEPVIS['1:c2'] = n => {
  const N0 = M2_fwd(M2_REF).n;
  const Z = M2_panel(n, 'c2', ['t = tanh(x)', "out = Value(t, (self, ), 'tanh')"], 'Drag along the curve to move x.', {1: [[1000, 450], [800, 450], [1000]], 2: [[700, 350], [800, 350], [900]]}, {
    layout: M2_SIDE, ids: ['n', 'o'], labels: {n: 'self', o: 'out'}, under: Z => { Z.Q = M2_plot(Z.P, Z.root); },
    heads: [[['x = self.data', M2_C.blue]], [['t = (math.exp(2*x) - 1)/(math.exp(2*x) + 1)', M2_C.yellow]],
      [['out = Value(', M2_C.grey], ['t', M2_C.blue], [', ', M2_C.grey], ['(self, )', M2_C.white], [', ', M2_C.grey], ["'tanh'", M2_C.teal], [')', M2_C.grey]]], fs: 28});
  const {P, G, Q} = Z;
  Z.nv = N0;
  const f1 = M2_line(P, 0.45, 0.75, 28, 'start', [['math.exp(2*x) = ', M2_C.grey], ['', M2_C.blue]]);
  const f2 = M2_line(P, 0.45, 0.1, 28, 'start', [['(', M2_C.grey], ['', M2_C.blue], [' − 1)/(', M2_C.grey], ['', M2_C.blue], [' + 1)', M2_C.grey]]);
  const f3 = M2_line(P, 0.45, -0.6, 32, 'start', [['t = ', M2_C.grey], ['', M2_C.yellow]]);
  let o = null, t_, mineBad = false;
  Z.data = () => {
    o = M2_own(n, 'c2', '_m2o = [Value(0.8813735870195432).tanh().data, Value(0.5).tanh()._op, len(Value(0.5).tanh()._prev)] + [Value(_i / 4).tanh().data for _i in range(-12, 13)]');
    if (o && (!Array.isArray(o) || o.length !== 28)) o = null;
    mineBad = !!o && o.slice(3).some((y, i) => !M2_same(y, Math.tanh((i - 12) / 4)));
    if (mineBad) Q.mine.setAttribute('d', o.slice(3).map((y, i) => (i ? 'L ' : 'M ') + M2_px((i - 12) / 4).toFixed(3) + ' ' + (-M2_py(Math.max(-1.6, Math.min(1.6, +y || 0)))).toFixed(3)).join(' '));
    t_ = o && !Z.dragged ? o[0] : Math.tanh(Z.nv);
  };
  Z.frame = (k, mv, t) => {
    const B = M2_B(k, mv, t), F = M2_fmt, e2 = Math.exp(2 * Z.nv), okT = M2_same(t_, Math.tanh(Z.nv)), okN = !o || (o[1] === 'tanh' && o[2] === 1);
    M2_headK(Z.heads, k, mv, t);
    // axis and curve, then the point, then the readout, then the formula
    const cv = B(1, 0), dimE = Z.hands ? 0 : B(2, 0);
    Q.set(Z.nv, t_, {c: cv, d: B(1, 1, [0, 0.6]), h: B(1, 1, [0.5, 1]), nname: 'x', oname: 't'});
    Q.mine.setAttribute('stroke-dashoffset', 1 - cv); Q.mine.setAttribute('opacity', mineBad ? 1 : 0);
    Q.ol.setAttribute('fill', okT ? M2_C.blue : M2_C.red);
    f1.set(1, F(e2)); f2.set(1, F(e2)); f2.set(3, F(e2)); f3.set(1, F(t_), okT ? M2_C.yellow : M2_C.red);
    const lo = SP.mix(1, 0.3, dimE);
    SP.fade(Q.g, lo); SP.fade(f1.t, B(1, 2, [0, 0.4]) * lo); SP.fade(f2.t, B(1, 2, [0.3, 0.7]) * lo); SP.fade(f3.t, B(1, 2, [0.6, 1]) * lo);
    // the node: an empty pill and box, then the edge and wave, then tanh and the number
    const p = B(2, 1), nm = B(2, 2, [0.3, 0.8]);
    M2_set(G.box.n, {op: 1, d: F(Z.nv), g: '0.0', gc: M2_C.dark, flash: k === 2 ? B(2, 0) * (1 - B(2, 2, [0, 0.4])) : 0});
    G.edge['n>o'].setAttribute('opacity', p > 0 ? 1 : 0); G.edge['n>o'].setAttribute('stroke', okN ? M2_C.dim : M2_C.red);
    M2_wave(G.wave['n>o'], p, B(2, 2, [0, 0.5]));
    M2_opSet(G.op.o, B(2, 0), okN ? M2_C.teal : M2_C.red, B(2, 2, [0, 0.4]));
    M2_set(G.box.o, {op: B(2, 0), lop: B(2, 1, [0, 0.4]), d: F(t_), dc: okT ? M2_C.blue : M2_C.red, dop: nm, gop: nm, g: '0.0', gc: M2_C.dark, flash: k === 2 ? nm : 0});
    Z.src.textContent = o && !Z.dragged ? 'your tanh, from your run' + (mineBad ? ': the red curve' : '') : Z.dragged ? 'your dragged x' : 'reference numbers';
  };
  M2_plotDrag(P, Z, () => 'x = <em>' + M2_fmt(Z.nv) + '</em>: t = <em>' + M2_fmt(Math.tanh(Z.nv)) + '</em>' + (Math.abs(Z.nv) > 2 ? ', in the flat tail' : ''));
  return Z.start();
};

// C3 and D3 share this: the plot with a tangent at n, and the pair n -> tanh -> o. The tangent's slope is 1 - o².
function M2_tanhPanel(n, id, beats, hint, plan, heads, opt) {
  const N0 = M2_fwd(M2_REF).n;
  const Z = M2_panel(n, id, beats, hint, plan, {lead: opt.lead, layout: M2_SIDE, ids: ['n', 'o'], labels: opt.labels, heads, fs: 28, under: Z => { Z.Q = M2_plot(Z.P, Z.root); }});
  Z.nv = N0;
  Z.note = Z.P.text('', 0.45, -1.6, 26, M2_C.red, SP.SERIF, 'start');
  // a wrong own grad: the line shows only the result, and the note says what it should be
  Z.wrong = (ln, segs, val, want, op) => { const bad = !!Z.own && !M2_same(val, want); segs.forEach(([i, t]) => ln.set(i, bad ? '' : t)); Z.note.textContent = bad ? 'your run gives ' + M2_fmt(val) + ', not ' + M2_fmt(want) : ''; Z.note.setAttribute('opacity', op); };
  opt.build(Z);
  Z.data = () => {
    Z.ov = Math.tanh(Z.nv); Z.slope = 1 - Z.ov * Z.ov;
    Z.own = Z.dragged ? null : opt.own();
  };
  Z.frame = (k, mv, t) => { M2_headK(Z.heads, k, mv, t); opt.frame(k, M2_B(k, mv, t)); };
  M2_plotDrag(Z.P, Z, () => 'n = <em>' + M2_fmt(Z.nv) + '</em>: slope 1 - ' + (opt.oname || 'o') + '² = <em>' + M2_fmt(Z.slope) + '</em>' + (Z.slope < 0.05 ? ', flat: the gradient dies here' : ''));
  return Z;
}

// C3 · Karpathy: start with o.grad = 1; tanh's local slope is 1 - o² = 0.5, the steepness of the S-curve at n.
// "the local derivative of this 10 h operation here is 0.5" (1:04:18). M17 (a tangent on the curve), M26.
// Step 0: the curve with o = tanh(n) on it, every grad 0. Drag n into a tail: the tangent goes flat, n.grad goes to 0.
STEPVIS['1:c3'] = n => {
  let f1, f2, base;
  const Z = M2_tanhPanel(n, 'c3', ['o.grad = 1.0', 'n.grad = (1 - o.data**2) * o.grad'], 'Drag n along the curve into a flat tail.', {1: [[1000]], 2: [[1000, 450], [900, 200], [800]]},
    [[['o = n.tanh()', M2_C.blue]], [['o.grad = ', M2_C.grey], ['1.0', M2_C.yellow]], [['n.grad = ', M2_C.grey], ['(1 - o.data**2)', M2_C.teal], [' * ', M2_C.grey], ['o.grad', M2_C.yellow]]], {
      build: Z => {
        const P = Z.P;
        base = P.text('base case', M2_SIDE.pos.o[0], 1.35, 26, M2_C.dim, SP.SERIF, 'middle');
        f1 = M2_line(P, 0.45, -0.25, 30, 'start', [['1 − ', M2_C.teal], ['', M2_C.blue], ['2', M2_C.teal, 1], [' = ', M2_C.teal], ['', M2_C.teal]]);
        f2 = M2_line(P, 0.45, -0.95, 30, 'start', [['n.grad = ', M2_C.grey], ['', M2_C.teal], [' × ', M2_C.grey], ['', M2_C.yellow], [' = ', M2_C.grey], ['', M2_C.yellow]]);
      },
      own: () => { const o = M2_grads(n, 'c3', false); return o ? {og: o.o[1], ng: o.n[1]} : null; },
      frame: (k, B) => {
        const {Q, G} = Z, F = M2_fmt, og = Z.own ? Z.own.og : 1, ng = Z.own ? Z.own.ng : Z.slope * og, okO = og === 1, okN = M2_same(ng, Z.slope * 1);
        const pO = B(1, 0, [0, 0.4]), pN = B(2, 2, [0, 0.5]);
        Q.set(Z.nv, Z.ov, {c: 1, d: 1, h: 1, s: B(2, 0, [0, 0.6])});
        SP.fade(Q.g, Z.hands ? 1 : SP.mix(1, 0.4, B(2, 1, [0, 0.5])));   // the plot dims while the wave runs
        M2_set(G.box.n, {op: 1, d: F(Z.nv), g: pN > 0 ? F(ng) : '0.0', gc: pN > 0 ? (okN ? M2_C.yellow : M2_C.red) : M2_C.dark, flash: k === 2 ? pN : 0});
        M2_set(G.box.o, {op: 1, d: F(Z.ov), g: pO > 0 ? F(og) : '0.0', gc: pO > 0 ? (okO ? M2_C.yellow : M2_C.red) : M2_C.dark, flash: k === 1 ? pO : 0});
        G.edge['n>o'].setAttribute('opacity', 1); M2_opSet(G.op.o, 1, k === 2 ? M2_lit(B(2, 1, [0, 0.4])) : M2_C.dim);
        M2_wave(G.wave['n>o'], B(2, 1), B(2, 2, [0, 0.5]), true);
        base.setAttribute('opacity', B(1, 0, [0.4, 1]));
        f1.set(1, F(Z.ov)); f1.set(4, F(Z.slope)); SP.fade(f1.t, B(2, 0, [0.35, 1]));
        f2.set(5, F(ng), okN ? M2_C.yellow : M2_C.red); SP.fade(f2.t, B(2, 2, [0.3, 1]));
        Z.wrong(f2, [[1, F(Z.slope)], [2, ' × '], [3, F(og)], [4, ' = ']], ng, Z.slope, B(2, 2, [0.3, 1]));
        Z.src.textContent = M2_SRC(!!Z.own, Z.dragged, 'grads');
      }});
  return Z.start();
};

// C4 · Karpathy: a plus node hands the gradient above to each input unchanged; here twice in a row, so four 0.5s.
// "a plus is just a distributor of gradient" (1:04:58). M24 (the wave runs backwards), M26 (the 0.5 is copied).
// Step 0: the whole neuron, o.grad = 1 and n.grad = 0.5 from c3. Drag a leaf: n.grad changes and the copies follow.
STEPVIS['1:c4'] = n => {
  const rows = [['x1w1x2w2', 'n'], ['b', 'n'], ['x1w1', 'x1w1x2w2'], ['x2w2', 'x1w1x2w2']];
  const G2 = (q, up) => [[q + '.grad = ', M2_C.grey], [up + '.grad', M2_C.yellow]];
  const Z = M2_panel(n, 'c4', rows.map(([q, up]) => q + '.grad = ' + up + '.grad'), 'Drag a leaf: n.grad changes, the copies follow.', b => [[700, 300], [1000, 300], [800, b === 4 ? 500 : 0], ...(b === 4 ? [[700]] : [])], {
    drag: M2_LEAF, heads: [[['n.grad = (1 - o.data**2) * o.grad', M2_C.grey]], ...rows.map(([q, up]) => G2(q, up))]});
  const {P, G} = Z;
  const one = P.text('×1', 0, 0, 26, M2_C.teal, SP.SERIF, 'middle');
  const fly = P.text('', 0, 0, 28, M2_C.yellow, SP.SERIF, 'end');
  const fm = M2_line(P, -6.66, -2.3, 32, 'start', [['', M2_C.yellow], [' = 1 × ', M2_C.teal], ['', M2_C.yellow], [' = ', M2_C.grey], ['', M2_C.yellow]]);
  let v, g, own = null;
  Z.data = () => { v = M2_fwd(Z.leaf); g = M2_back(v); own = M2_grads(n, 'c4', Z.dragged); if (own) { v = {}; M2_ALL.forEach(k => { v[k] = own[k] ? own[k][0] : NaN; }); g = M2_back(v); } };
  Z.tell = () => ': n.grad = <em>' + M2_fmt(g.n) + '</em>, so each copy is ' + M2_fmt(g.n);
  const keep = i => { const [q, up] = rows[i]; return [q, up, 'op:' + up, q + '>' + up]; };
  Z.frame = (k, mv, t) => {
    const B = M2_B(k, mv, t), F = M2_fmt, kb = Math.min(4, Math.max(1, k));
    M2_headK(Z.heads, k, mv, t);
    for (const q in G.edge) { G.edge[q].setAttribute('opacity', 1); M2_wave(G.wave[q], 0, 0); }
    for (const q in G.op) M2_opSet(G.op[q], 1, M2_C.dim);
    M2_ALL.forEach(q => M2_set(G.box[q], {op: 1, d: F(v[q]), g: q === 'o' || q === 'n' ? F(own ? own[q][1] : g[q]) : '0.0', gc: q === 'o' || q === 'n' ? M2_C.yellow : M2_C.dark}));
    rows.forEach(([q, up], i) => {
      const b = i + 1, mine = own && own[q] ? own[q][1] : null, val = mine !== null ? mine : g[q], ok = mine === null || M2_same(mine, g[q]), pg = B(b, 2, [0, 0.4]);
      M2_set(G.box[q], {g: pg > 0 ? F(val) : '0.0', gc: pg > 0 ? (ok ? M2_C.yellow : M2_C.red) : M2_C.dark, flash: k === b ? pg : 0});
      M2_wave(G.wave[q + '>' + up], B(b, 1), B(b, 2, [0.4, 1]), true);
      if (b === kb) fm.set(4, F(val), ok ? M2_C.yellow : M2_C.red);
    });
    // the copy: the grad above flies to the input's grad slot; a ×1 sits on the plus node. Both stay at rest.
    const [q, up] = rows[kb - 1], O = G.op[up];
    if (k) M2_opSet(O, 1, M2_lit(B(kb, 0, [0, 0.5])));
    one.setAttribute('x', O.x); one.setAttribute('y', -(O.y + 0.48)); SP.fade(one, k ? B(kb, 0) : 0);
    fly.textContent = F(own ? own[up][1] : g[up]); M2_fly(fly, M2_grdAt(G.box[up]), M2_grdAt(G.box[q]), k ? B(kb, 1) : 0);
    fm.set(0, q + '.grad'); fm.set(2, F(own ? own[up][1] : g[up]));
    SP.fade(fm.t, k ? B(kb, 2, [0, 0.6]) : 0);
    Z.src.textContent = M2_SRC(!!own, Z.dragged, 'grads');
    // the rest dims while one edge is the point; after the last line the whole graph is the result
    if (k) { if (B(4, 3) > 0) M2_dim(G, keep(3), null, B(4, 3)); else M2_dim(G, kb > 1 ? keep(kb - 2) : null, keep(kb - 1), B(kb, 0)); }
  };
  return Z.start();
};

// C5 · Karpathy: at a times node the local slope is the other input. x2 is 0, so wiggling w2 changes nothing: grad 0.
// "if i wiggle w2 how is the output changing it's not changing" (1:07:36). M19 (sign, word, size), M26, M34.
// Step 0: the graph up to the sum, the plus grads from c4 (0.5). Each line: the other input's data flies to the grad slot.
STEPVIS['1:c5'] = n => {
  const rows = [['x2', 'x2w2', 'w2'], ['w2', 'x2w2', 'x2'], ['x1', 'x1w1', 'w1'], ['w1', 'x1w1', 'x1']];
  const Z = M2_panel(n, 'c5', rows.map(([q, up, o]) => q + '.grad = ' + o + '.data * ' + up + '.grad'), 'Drag x2 up to 1: does w2 get a gradient?', b => [[900, 300], [800, 400], [1000, b === 4 ? 500 : 0], ...(b === 4 ? [[700]] : [])], {
    ids: M2_ALL.filter(k => k !== 'n' && k !== 'o'), drag: M2_LEAF,
    heads: [[['x1w1.grad = x2w2.grad = 0.5', M2_C.grey]], ...rows.map(([q, up, o]) => [[q + '.grad = ', M2_C.grey], [o + '.data', M2_C.blue], [' * ', M2_C.grey], [up + '.grad', M2_C.yellow]])]});
  const {P, G} = Z;
  // M19: one row per leaf, a bar from 0 (right is raise, left is lower) and a word
  const BX = 3.75, BW = 1.15, ROW = {x2: 2.45, w2: 1.4, x1: 0.1, w1: -0.95, b: -1.9};
  P.el('line', {x1: BX, x2: BX, y1: -2.85, y2: -(-2.3), stroke: M2_C.dark, 'stroke-width': 0.03});
  const bars = {};
  M2_LEAF.forEach(q => {
    const y = ROW[q], g = P.group();
    P.text(q, 1.55, y, 30, M2_C.blue, SP.SERIF, 'start', g);
    const r = P.el('rect', {height: 0.36, y: -(y + 0.18)}, g), w = P.text('', 5.05, y, 28, M2_C.grey, SP.SERIF, 'start', g);
    bars[q] = {g, r, w};
  });
  const fly = P.text('', 0, 0, 28, M2_C.blue, SP.SERIF, 'end');
  const f1 = M2_line(P, -6.66, -2.3, 30, 'start', [['', M2_C.yellow], [' = ', M2_C.grey], ['', M2_C.blue], [' × ', M2_C.grey], ['', M2_C.yellow], [' = ', M2_C.grey], ['', M2_C.yellow]]);
  let v, g, own = null;
  Z.data = () => { v = M2_fwd(Z.leaf); g = M2_back(v); own = M2_grads(n, 'c5', Z.dragged); if (own) { v = {}; M2_ALL.forEach(k => { v[k] = own[k] ? own[k][0] : NaN; }); g = M2_back(v); } };
  Z.tell = () => ': w2.grad = <em>' + M2_fmt(g.w2) + '</em>' + (Math.abs(g.w2) < 1e-12 ? ', no effect' : '');
  const word = (q, val) => { const big = Math.max(...M2_LEAF.map(k => Math.abs(g[k]))) || 1, r = Math.abs(val) / big; return Math.abs(val) < 1e-9 ? 'no effect' : (val > 0 ? 'raise' : 'lower') + (r > 0.66 ? ' a lot' : r < 0.33 ? ' a little' : ''); };
  const keep = i => { const [q, up, o] = rows[i]; return [q, o, up, 'op:' + up, q + '>' + up, o + '>' + up]; };
  Z.frame = (k, mv, t) => {
    const B = M2_B(k, mv, t), F = M2_fmt, kb = Math.min(4, Math.max(1, k)), big = Math.max(...M2_LEAF.map(q => Math.abs(g[q]))) || 1;
    M2_headK(Z.heads, k, mv, t);
    for (const q in G.edge) { G.edge[q].setAttribute('opacity', 1); M2_wave(G.wave[q], 0, 0); }
    for (const q in G.op) M2_opSet(G.op[q], 1, M2_C.dim);
    const given = ['x1w1x2w2', 'b', 'x1w1', 'x2w2'];
    M2_ALL.forEach(q => { if (G.box[q]) M2_set(G.box[q], {op: 1, d: F(v[q]), g: given.includes(q) ? F(own && own[q] ? own[q][1] : g[q]) : '0.0', gc: given.includes(q) ? M2_C.yellow : M2_C.dark}); });
    const shown = {b: 1};
    rows.forEach(([q, up], i) => {
      const b = i + 1, mine = own && own[q] ? own[q][1] : null, val = mine !== null ? mine : g[q], ok = mine === null || M2_same(mine, g[q]), pg = B(b, 2, [0.75, 1]);
      M2_set(G.box[q], {g: pg > 0 ? F(val) : '0.0', gc: pg > 0 ? (ok ? M2_C.yellow : M2_C.red) : M2_C.dark, flash: k === b ? B(b, 0) : 0});
      M2_wave(G.wave[q + '>' + up], B(b, 0, [0.3, 1]), B(b, 1, [0, 0.5]), true);
      shown[q] = B(b, 1);
      if (b === kb) f1.set(6, F(val), ok ? M2_C.yellow : M2_C.red);
    });
    // a feeling, then a number: the bar and its word first, the grad after
    M2_LEAF.forEach(q => {
      const R = bars[q], val = q === 'b' || !own || !own[q] ? g[q] : own[q][1], w = Math.abs(val) / big * BW * shown[q], col = Math.abs(val) < 1e-9 ? M2_C.grey : val > 0 ? M2_C.blue : M2_C.red;
      R.r.setAttribute('x', val >= 0 ? BX : BX - w); R.r.setAttribute('width', Math.max(w, 0)); R.r.setAttribute('fill', col);
      R.w.textContent = word(q, val); R.w.setAttribute('fill', col); R.g.setAttribute('opacity', shown[q] > 0 ? SP.mix(0.3, 1, shown[q]) : 0.3);
      R.w.setAttribute('opacity', shown[q]);
    });
    // the other input's data flies to this grad slot (M26: the local slope of times is the other input); its source stays
    const [q, up, o] = rows[kb - 1];
    if (k) M2_opSet(G.op[up], 1, M2_lit(B(kb, 0, [0, 0.5])));
    fly.textContent = F(v[o]); M2_fly(fly, M2_datAt(G.box[o]), M2_grdAt(G.box[q]), k ? B(kb, 2, [0, 0.8]) : 0);
    f1.set(0, q + '.grad'); f1.set(2, F(v[o])); f1.set(4, F(own && own[up] ? own[up][1] : g[up]));
    SP.fade(f1.t, k ? B(kb, 2, [0.6, 1]) : 0);
    Z.src.textContent = M2_SRC(!!own, Z.dragged, 'grads');
    if (k) { if (B(4, 3) > 0) M2_dim(G, keep(3), null, B(4, 3)); else M2_dim(G, kb > 1 ? keep(kb - 2) : null, keep(kb - 1), B(kb, 0)); }
  };
  return Z.start();
};

// the d1 / d2 probe: a + b, a + a, (a + a) + a with backward(); then one out._backward() call on grads that start at
// 10, so a wrong self line (value or "=") shows in the first number and a wrong other line in the second
const M2_CARDPY = sym => `_a, _b, _c, _d = Value(2.0), Value(-3.0), Value(3.0), Value(3.0)
(_a ${sym} _b).backward()
(_c ${sym} _c).backward()
((_d ${sym} _d) ${sym} _d).backward()
_e, _f = Value(2.0), Value(-3.0)
_g = _e ${sym} _f
_e.grad, _f.grad, _g.grad = 10.0, 10.0, 1.0
_g._backward()
_m2o = [_a.grad, _b.grad, _c.grad, _d.grad, _e.grad, _f.grad]`;
const M2_card = (n, id, sym) => { const o = M2_own(n, id, M2_CARDPY(sym)); return Array.isArray(o) && o.length === 6 ? o : null; };
// which line a failed check belongs to: 1 when the self line is wrong, 2 when the other line is (both: the a + b check to 1)
const M2_cardBlame = (id, sym) => { const o = M2_card(1, id, sym), w = sym === '+' ? [11, 11] : [7, 12];
  const b1 = !!o && !M2_same(o[4], w[0]), b2 = !!o && !M2_same(o[5], w[1]); return b1 && b2 ? [1, 2, 2] : b1 ? [1, 1, 1] : [2, 2, 2]; };

// D1 and D2 share this card: one op node with self, other and out. "a + a" (or "a * a") puts both arrows on one box.
// ab: [self, other] data; aa: the one input's data. eq: true plays "=" instead of "+=".
function M2_opCard(n, id, sym, beats, heads, ctl) {
  const L = {pos: {a: [-3.4, 1.6], b: [-3.4, -0.5], out: [2.3, 0.55]}, ops: {out: [sym, 'a', 'b']}, bw: 2.1};
  // the third example, (a + a) + a, is its own move after the second deposit
  const Z = M2_panel(n, id, beats, ctl.hint, b => b === 2 && Z.mode === 'aa' ? [[900, 300], [1100, 600], [900]] : [[900, 300], [1100]], {layout: L, ids: ['a', 'b', 'out'], heads, fs: 28});
  const {P, G} = Z, O = G.op.out, AA = M2_box(P, Z.root, 'aa', -3.4, 0.55, 'a', 2.1);
  // a + a: two edges from one box, bent apart so both show
  const x1 = -3.4 + 2.1 / 2, ex = O.x - M2_R;
  const aa = [0.7, -0.7].map(dy => { const d = 'M ' + x1 + ' ' + -(0.55 + dy * 0.25) + ' Q ' + ((x1 + ex) / 2) + ' ' + -(0.55 + dy) + ' ' + ex + ' ' + -(0.55 + dy * 0.12);
    return {e: P.el('path', {d, stroke: M2_C.dim, 'stroke-width': 0.035, fill: 'none'}, Z.root), w: P.el('path', {d, stroke: M2_C.yellow, 'stroke-width': 0.05, fill: 'none', pathLength: 1, 'stroke-dasharray': '1 1', 'stroke-dashoffset': 1, opacity: 0}, Z.root)}; });
  const tags = [P.text('self', -4.6, 1.6, 28, M2_C.grey, SP.SERIF, 'end'), P.text('other', -4.6, -0.5, 28, M2_C.grey, SP.SERIF, 'end'), P.text('self, other', -4.6, 0.55, 26, M2_C.grey, SP.SERIF, 'end')];
  const bw = P.text('out._backward()', O.x, O.y - 0.6, 26, M2_C.teal, SP.SERIF, 'middle');
  // a thin yellow box on each number in use: out.grad, and in times the other input's data
  const slot = (B, grad) => [B.x + B.tx - 0.72, (grad ? B.y - 0.22 : B.y + 0.2) + 0.19, 0.8, 0.38];
  const boxG = SP.box(P, slot(G.box.out, true)), boxD = SP.box(P, slot(AA, false));
  const fly = P.text('', 0, 0, 28, M2_C.blue, SP.SERIF, 'end');
  const fm = M2_line(P, -6.66, -2.0, 32, 'start', [['', M2_C.yellow], ['', M2_C.grey], ['', M2_C.yellow], ['', M2_C.grey], ['', M2_C.teal], [' × ', M2_C.grey], ['', M2_C.yellow], [' = ', M2_C.grey], ['', M2_C.yellow]]);
  const three = M2_line(P, -6.66, -2.7, 28, 'start', [['(a ' + sym + ' a) ' + sym + ' a:  a.grad = ', M2_C.grey], ['', M2_C.yellow]]);
  const note = P.text('', -6.66, -3.25, 28, M2_C.red, SP.SERIF, 'start');
  Z.mode = 'ab'; Z.eq = false;
  const D = {ab: [2, -3], aa: [3]};
  let own = null, dep;
  // the two deposits of out._backward(): [target, local slope, grad before, grad after]
  Z.data = () => {
    own = Z.eq ? null : M2_card(n, id, sym);
    // after a run whose a + b is right but a + a is not, show a + a: that is where the bug is
    const key = LOCALCHK[n + ':' + id] && LOCALCHK[n + ':' + id].code;
    if (own && key !== Z.seen) {
      Z.seen = key;
      const okAB = sym === '+' ? own[0] === 1 && own[1] === 1 : own[0] === -3 && own[1] === 2, okAA = own[2] === (sym === '+' ? 2 : 6) && own[3] === (sym === '+' ? 3 : 27);
      if (okAB && !okAA && Z.mode !== 'aa') { Z.mode = 'aa'; Z.cases.forEach((c, i) => c.setAttribute('aria-pressed', String(i === 1))); }
    }
    const [p, q] = Z.mode === 'ab' ? D.ab : [D.aa[0], D.aa[0]], loc = sym === '+' ? [1, 1] : [q, p];
    if (Z.mode === 'ab') dep = [['a', loc[0], 0, loc[0]], ['b', loc[1], 0, loc[1]]];
    else dep = [['a', loc[0], 0, loc[0]], ['a', loc[1], loc[0], Z.eq ? loc[1] : loc[0] + loc[1]]];
  };
  Z.frame = (k, mv, t) => {
    const B = M2_B(k, mv, t), F = M2_fmt, ab = Z.mode === 'ab', kb = Math.min(2, Math.max(1, k)), rest = k === 2 && mv === M2_REST;
    const [p, q] = ab ? D.ab : [D.aa[0], D.aa[0]], outD = sym === '+' ? p + q : p * q;
    M2_headK(Z.heads, k, mv, t);
    const mine = own ? (ab ? {a: own[0], b: own[1]} : {a: own[2]}) : null;
    const want = ab ? (sym === '+' ? {a: 1, b: 1} : {a: q, b: p}) : {a: sym === '+' ? 2 : 2 * p};
    // what each box shows after beat b
    const shown = b => { const s = {a: 0, b: 0}; dep.forEach((d, i) => { if (b >= i + 1) s[d[0]] = d[3]; }); if (mine && b >= 2) Object.assign(s, mine); return s; };
    const land = b => B(b, 1, [0.65, 0.85]), now = land(2) > 0 ? shown(2) : land(1) > 0 ? shown(1) : shown(0);
    const bad = w => (Z.eq || mine) && rest && !M2_same(now[w], want[w]);
    [G.box.a, G.box.b].forEach(X => X.g.setAttribute('opacity', ab ? 1 : 0));
    AA.g.setAttribute('opacity', ab ? 0 : 1);
    G.edge['a>out'].setAttribute('opacity', ab ? 1 : 0); G.edge['b>out'].setAttribute('opacity', ab ? 1 : 0);
    aa.forEach(z => z.e.setAttribute('opacity', ab ? 0 : 1));
    tags[0].setAttribute('opacity', ab ? 1 : 0); tags[1].setAttribute('opacity', ab ? 1 : 0); tags[2].setAttribute('opacity', ab ? 0 : 1);
    const boxA = ab ? G.box.a : AA, boxOf = w => w === 'b' ? G.box.b : boxA;
    if (ab) { M2_set(G.box.a, {d: F(p)}); M2_set(G.box.b, {d: F(q)}); } else M2_set(AA, {d: F(p)});
    ['a', 'b'].forEach(w => { if (w === 'b' && !ab) return; const X = boxOf(w), on = now[w] !== 0 || dep.some((d, i) => d[0] === w && land(i + 1) > 0);
      M2_set(X, {op: 1, g: F(now[w]), gc: bad(w) ? M2_C.red : on ? M2_C.yellow : M2_C.dark, flash: Math.max(...dep.map((d, i) => d[0] === w && k === i + 1 ? land(i + 1) : 0))}); });
    M2_set(G.box.out, {op: 1, d: F(outD), g: '1.0', gc: M2_C.yellow});
    O.t.textContent = sym; M2_opSet(O, 1, k ? M2_lit(B(kb, 0, [0, 0.5])) : M2_C.dim);
    SP.fade(bw, k ? SP.mix(0.35, 1, B(kb, 0, [0, 0.5])) : 0.35);
    // beat b: the wave runs back along the edge of its deposit, and a number flies into the grad slot
    [1, 2].forEach(b => {
      M2_wave(ab ? G.wave[(b === 1 ? 'a' : 'b') + '>out'] : aa[b - 1].w, B(b, 0), B(b, 1, [0.2, 0.8]), true);
      if (!ab) { M2_wave(G.wave['a>out'], 0, 0); M2_wave(G.wave['b>out'], 0, 0); } else M2_wave(aa[b - 1].w, 0, 0);
    });
    const d = dep[kb - 1], tgt = boxOf(d[0]), srcB = kb === 1 ? (ab ? G.box.b : AA) : (ab ? G.box.a : AA), src = sym === '+' ? M2_grdAt(G.box.out) : M2_datAt(srcB);
    fly.textContent = F(sym === '+' ? 1 : d[1]); fly.setAttribute('fill', sym === '+' ? M2_C.yellow : M2_C.blue);
    M2_fly(fly, src, M2_grdAt(tgt), k ? B(kb, 1, [0, 0.75]) : 0);
    const inUse = k ? B(kb, 0, [0, 0.5]) : 0;
    SP.fade(boxG, inUse); SP.fade(boxD, sym === '*' ? inUse : 0);
    if (sym === '*') { const r = slot(srcB, false); boxD.setAttribute('x', r[0]); boxD.setAttribute('y', -r[1]); }
    // the deposit in numbers: a.grad = 0.0 + 1.0 × 1.0 = 1.0, or with "=", a.grad = 1.0 × 1.0
    const plusEq = !(Z.eq && kb === 2), res = mine && kb === 2 ? now[d[0]] : d[3], mineBad = !!mine && kb === 2 && !M2_same(res, want[d[0]]);
    fm.set(0, d[0] + '.grad'); fm.set(1, ' = '); fm.set(2, plusEq && !mineBad ? F(d[2]) : ''); fm.set(3, plusEq && !mineBad ? ' + ' : '');
    fm.set(4, mineBad ? '' : F(d[1])); fm.set(5, mineBad ? '' : ' × '); fm.set(6, mineBad ? '' : '1.0'); fm.set(7, mineBad ? '' : ' = ');
    fm.set(8, F(res), bad(d[0]) ? M2_C.red : M2_C.yellow);
    SP.fade(fm.t, k ? B(kb, 1, [0.5, 1]) : 0);
    const runBad = !!mine && !ab && !M2_same(now.a, want.a);
    // a run that failed anywhere says where: a + b, a + a or (a + a) + a
    const EXP = sym === '+' ? [1, 1, 2, 3] : [-3, 2, 6, 27], badI = own && !Z.eq ? [0, 1, 2, 3].filter(i => !M2_same(own[i], EXP[i])) : [];
    const elsewhere = !badI.length ? '' : !ab && badI.includes(3) ? 'your run gives ' + F(own[3]) + ' for (a ' + sym + ' a) ' + sym + ' a, not ' + F(EXP[3])
      : 'your run fails in ' + (ab ? (badI.some(i => i < 2) ? 'a ' + sym + ' b' : 'a ' + sym + ' a') : (badI.includes(2) ? 'a ' + sym + ' a' : 'a ' + sym + ' b'));
    note.textContent = mineBad || runBad ? 'your run gives ' + F(mineBad ? res : now.a) + ', not ' + F(want[d[0]]) : elsewhere ? elsewhere : !ab && kb === 2 && Z.eq ? '"=" threw away the first ' + F(d[2]) : '';
    SP.fade(note, k === 2 ? B(2, 1, [0.7, 1]) : 0);
    // a node used three times: the deposits add up again
    const w3 = sym === '+' ? 3 : 27, v3 = Z.eq ? (sym === '+' ? 1 : 9) : own ? own[3] : w3;
    three.set(1, F(v3), M2_same(v3, w3) ? M2_C.yellow : M2_C.red); SP.fade(three.t, !ab && k === 2 ? B(2, 2) : 0);
    Z.src.textContent = Z.eq ? 'what "=" would give' : own ? 'your _backward, from your run' : 'reference numbers';
  };
  // the case buttons: a + b, a + a (and in d1 the "=" switch)
  const cases = Z.cases = [['ab', 'a ' + sym + ' b'], ['aa', 'a ' + sym + ' a']].map(([m, label]) => {
    const b = M2_button(P, label, () => { Z.mode = m; cases.forEach(c => c.setAttribute('aria-pressed', String(c === b))); Z.replay(); P.say(own && !Z.eq ? 'Your run: ' + (m === 'ab' ? 'a.grad = <em>' + M2_fmt(own[0]) + '</em>, b.grad = <em>' + M2_fmt(own[1]) + '</em>' : 'a.grad = <em>' + M2_fmt(own[2]) + '</em>') + '.' : ctl.say(m, Z)); });
    b.setAttribute('aria-pressed', String(m === 'ab')); return b;
  });
  if (ctl.eq) {
    const e = M2_button(P, '"=" instead of "+="', () => { Z.eq = !Z.eq; e.setAttribute('aria-pressed', String(Z.eq)); if (Z.eq) { Z.mode = 'aa'; cases.forEach((c, i) => c.setAttribute('aria-pressed', String(i === 1))); } Z.replay(); P.say(ctl.say(Z.mode, Z)); });
    e.setAttribute('aria-pressed', 'false');
  }
  return Z.start();
}

// D1 · Karpathy: the chain-rule piece for plus moves into the op: local slope 1 times out.grad, added in with +=.
// "local derivative times the sort of global derivative" (1:11:08). M32 (play "=" and "+=" on a + a), M24.
STEPVIS['1:d1'] = n => M2_opCard(n, 'd1', '+', ['self.grad += 1.0 * out.grad', 'other.grad += 1.0 * out.grad'],
  [[['out = Value(self.data + other.data, (self, other), \'+\')', M2_C.blue]], [['self.grad += ', M2_C.grey], ['1.0', M2_C.teal], [' * ', M2_C.grey], ['out.grad', M2_C.yellow]],
    [['other.grad += ', M2_C.grey], ['1.0', M2_C.teal], [' * ', M2_C.grey], ['out.grad', M2_C.yellow]]],
  {hint: 'Click a + a: both arrows land on one box.', eq: true,
    say: (m, Z) => m === 'ab' ? 'a + b: each input gets 1.0 × out.grad.' : Z.eq ? 'With "=", a.grad ends at <em>1.0</em>: the first deposit is lost.' : 'a + a: two deposits of 1.0 add up to <em>2.0</em>.'});

// D2 · Karpathy: the same for times: self gets other.data times out.grad, and other gets self.data times out.grad.
// "so what is the local derivative here" (1:12:28). M26 (the other input's data flies to the grad), M32 (a * a).
STEPVIS['1:d2'] = n => M2_opCard(n, 'd2', '*', ['self.grad += other.data * out.grad', 'other.grad += self.data * out.grad'],
  [[['out = Value(self.data * other.data, (self, other), \'*\')', M2_C.blue]], [['self.grad += ', M2_C.grey], ['other.data', M2_C.blue], [' * ', M2_C.grey], ['out.grad', M2_C.yellow]],
    [['other.grad += ', M2_C.grey], ['self.data', M2_C.blue], [' * ', M2_C.grey], ['out.grad', M2_C.yellow]]],
  {hint: 'Click a * a: two deposits of 3 land on one box.',
    say: m => m === 'ab' ? 'a * b: a gets b.data, b gets a.data.' : 'a * a: two deposits of 3.0 add up to <em>6.0</em>.'});

// D3 · Karpathy: the tanh piece: 1 - t² (t is the output, kept in the closure) times out.grad, added in.
// "so 1 minus t squared is the local derivative" (1:13:25). M17 (the tangent again), M26.
// Step 0: the pair with o.grad = 1 (backward() sets it). A _backward card on the tanh node holds t.
STEPVIS['1:d3'] = n => {
  let card, cardR, tT, f1, f2;
  const Z = M2_tanhPanel(n, 'd3', ['(1 - t**2)', '* out.grad'], 'One line unlocks both steps. Drag n along the curve: t in the card changes.', {1: [[800, 350], [1000, 350], [800]], 2: [[900, 300], [900]]},
    [[['o.backward()', M2_C.grey], ['   sets o.grad = 1.0', M2_C.dim]], [['self.grad += ', M2_C.grey], ['(1 - t**2)', M2_C.teal], [' * out.grad', M2_C.dark]],
      [['self.grad += ', M2_C.grey], ['(1 - t**2)', M2_C.dark], [' * ', M2_C.grey], ['out.grad', M2_C.yellow]]], {
      labels: {n: 'self', o: 'out'}, oname: 't', lead: 1,
      build: Z => {
        const P = Z.P, X = M2_SIDE.pos.o[0] - M2_SIDE.bw / 2 - 0.46;
        card = P.group();
        cardR = P.el('rect', {x: X - 1.15, y: -1.35, width: 2.3, height: 0.85, rx: 0.08, fill: '#000000', stroke: M2_C.teal, 'stroke-width': 0.037}, card);
        P.el('line', {x1: X, x2: X, y1: -(2.05 - 0.22), y2: -1.35, stroke: M2_C.teal, 'stroke-width': 0.03, 'stroke-dasharray': '0.06 0.06'}, card);
        P.text('_backward', X, 1.13, 24, M2_C.teal, SP.SERIF, 'middle', card);
        tT = P.text('', X, 0.73, 28, M2_C.blue, SP.SERIF, 'middle', card);
        f1 = M2_line(P, 0.45, -0.25, 30, 'start', [['1 − ', M2_C.teal], ['', M2_C.blue], ['2', M2_C.teal, 1], [' = ', M2_C.teal], ['', M2_C.teal]]);
        f2 = M2_line(P, 0.45, -0.95, 30, 'start', [['self.grad = 0 + ', M2_C.grey], ['', M2_C.teal], [' × ', M2_C.grey], ['1.0', M2_C.yellow], [' = ', M2_C.grey], ['', M2_C.yellow]]);
      },
      own: () => { const o = M2_own(n, 'd3', '_v = Value(0.8813735870195432)\n_v.tanh().backward()\n_m2o = _v.grad'); return typeof o === 'number' ? {ng: o} : null; },
      frame: (k, B) => {
        const {Q, G} = Z, F = M2_fmt, ng = Z.own ? Z.own.ng : Z.slope, okN = M2_same(ng, Z.slope), pg = B(2, 1, [0, 0.5]);
        Q.set(Z.nv, Z.ov, {c: 1, d: 1, h: 1, s: B(1, 1), oname: 't'});
        SP.fade(Q.g, Z.hands ? 1 : SP.mix(1, 0.4, B(2, 0, [0, 0.5])));   // in beat 2 the wave and the grad are the point
        M2_set(G.box.n, {op: 1, d: F(Z.nv), g: pg > 0 ? F(ng) : '0.0', gc: pg > 0 ? (okN ? M2_C.yellow : M2_C.red) : M2_C.dark, flash: k === 2 ? pg : 0});
        M2_set(G.box.o, {op: 1, d: F(Z.ov), g: '1.0', gc: M2_C.yellow});
        G.edge['n>o'].setAttribute('opacity', 1); M2_opSet(G.op.o, 1, M2_C.dim);
        M2_wave(G.wave['n>o'], B(2, 0), B(2, 1, [0, 0.5]), true);
        tT.textContent = 't = ' + F(Z.ov);
        cardR.setAttribute('stroke', k ? M2_lit(B(1, 0)) : M2_C.teal); SP.fade(card, k ? SP.mix(0.45, 1, B(1, 0)) : 0.45);
        f1.set(1, F(Z.ov)); f1.set(4, F(Z.slope)); SP.fade(f1.t, B(1, 2));
        f2.set(5, F(ng), okN ? M2_C.yellow : M2_C.red); SP.fade(f2.t, B(2, 1, [0.3, 1]));
        Z.wrong(f2, [[0, 'self.grad = 0 + '], [1, F(Z.slope)], [2, ' × '], [3, '1.0'], [4, ' = ']], ng, Z.slope, B(2, 1, [0.3, 1]));
        if (Z.own && !okN) f2.set(0, 'self.grad = ');
        Z.src.textContent = M2_SRC(!!Z.own, Z.dragged, '_backward');
      }});
  return Z.start();
};

// ---------- the topological line of d4 and d5: ten slots, left to right ----------
const M2_SX = i => -6.2 + i * 1.378;
// the walk of build_topo(o): ['visit', k] and ['append', k], children in the order kids gives; pre: append before the loop
function M2_walk(kids, pre) {
  const ev = [], seen = new Set();
  const go = v => { if (seen.has(v)) return; seen.add(v); ev.push(['visit', v]); if (pre) ev.push(['append', v]); (kids[v] || []).forEach(go); if (!pre) ev.push(['append', v]); };
  go('o'); return ev;
}
const M2_kids = order => { const K = {}; for (const k in M2_OPS) K[k] = M2_OPS[k].slice(1).sort((a, b) => order.indexOf(a) - order.indexOf(b)); return K; };
const M2_valid = t => Array.isArray(t) && t.length === 10 && new Set(t).size === 10 && t.every((k, i) => M2_ALL.includes(k) && (M2_OPS[k] ? M2_OPS[k].slice(1).every(c => t.indexOf(c) < i) : true));

// D4 · Karpathy: lay the nodes in a line so every edge points one way: a node goes in after all its children.
// "all the edges go only from left to right" (1:18:23). M24 (the walk), M35, M32 (append first: the arrows turn back).
// Step 0: the neuron as a tree above an empty line. Line 4 walks down, line 5 drops each node once its children are in.
STEPVIS['1:d4'] = n => {
  const TP = {}; M2_ALL.forEach(k => { TP[k] = [M2_POS[k][0], 1.6 + (M2_POS[k][1] - 0.75) * 0.55]; });
  const LY = -1.0, RX = 0.62, RY = 0.24;
  const P = stepPanel(['if v not in visited:', 'visited.add(v)', 'for child in v._prev:', 'build_topo(child)', 'topo.append(v)'], 'Click "append before the loop" to see the wrong order.', k => Z.pl.go(k));
  P.zero = true;
  const Z = {pre: false};
  const heads = M2_heads(P, [[['build_topo(o)', M2_C.blue]], [['if ', M2_C.grey], ['v', M2_C.yellow], [' not in visited:', M2_C.grey]], [['visited.add(', M2_C.grey], ['v', M2_C.yellow], [')', M2_C.grey]],
    [['for child in ', M2_C.grey], ['v', M2_C.yellow], ['._prev:', M2_C.grey]], [['build_topo(child)', M2_C.yellow]], [['topo.append(', M2_C.grey], ['v', M2_C.yellow], [')', M2_C.grey]]], 28);
  // the tree: an edge per input, an oval per node
  const edges = {};
  for (const k in M2_OPS) M2_OPS[k].slice(1).forEach(c => {
    edges[c + '>' + k] = P.el('path', {d: 'M ' + (TP[c][0] + RX) + ' ' + -TP[c][1] + ' L ' + (TP[k][0] - RX) + ' ' + -TP[k][1], stroke: M2_C.dark, 'stroke-width': 0.035, fill: 'none'});
  });
  const oval = (x, y, k, g) => { const e = P.el('ellipse', {cx: x, cy: -y, rx: RX, ry: RY, fill: '#000000', stroke: M2_C.dim, 'stroke-width': 0.035}, g); const t = P.text(k, x, y, k.length > 5 ? 20 : 26, M2_C.grey, SP.SERIF, 'middle', g); return {e, t}; };
  const tree = {}; M2_ALL.forEach(k => { const g = P.group(); tree[k] = Object.assign(oval(TP[k][0], TP[k][1], k, g), {g}); });
  const ring = P.el('ellipse', {rx: RX + 0.08, ry: RY + 0.08, fill: 'none', stroke: M2_C.yellow, 'stroke-width': 0.037});
  // the line: empty slots, then a copy of each node that flies down
  for (let i = 0; i < 10; i++) P.el('ellipse', {cx: M2_SX(i), cy: -LY, rx: RX, ry: RY, fill: 'none', stroke: '#333333', 'stroke-width': 0.03, 'stroke-dasharray': '0.06 0.06'});
  P.text('topo', -6.66, LY + 0.55, 26, M2_C.grey, SP.SERIF, 'start');
  const arcs = P.group();
  const copy = {}; M2_ALL.forEach(k => { const g = P.group(); copy[k] = Object.assign(oval(0, 0, k, g), {g}); copy[k].e.setAttribute('stroke', M2_C.blue); copy[k].t.setAttribute('fill', M2_C.white); });
  const vis = M2_line(P, -6.66, -3.05, 26, 'start', [['visited = ', M2_C.grey], ['', M2_C.blue]]);
  const say = P.text('', -6.66, -2.6, 28, M2_C.grey, SP.SERIF, 'start');
  const src = P.text('', 6.81, -3.72, 24, M2_C.grey, SP.SERIF, 'end');
  let own = null, order, ev, evV, ownBad = false;
  Z.data = () => {
    const o = M2_own(n, 'd4', M2_RUN);
    own = o && Array.isArray(o[0]) ? o[0].slice().reverse() : null;   // the _backward calls run in reversed topo
    ownBad = !!own && !M2_valid(own);
    const pre = Z.pre || (ownBad && own[0] === 'o');
    const kids = M2_kids(own && !ownBad ? own : M2_TOPO);
    ev = M2_walk(kids, pre); evV = ev.filter(e => e[0] === 'visit');
    order = ownBad && !Z.pre ? own.filter(k => M2_ALL.includes(k)).slice(0, 10) : ev.filter(e => e[0] === 'append').map(e => e[1]);
    if (ownBad && !Z.pre) { ev = []; order.forEach(k => { ev.push(['visit', k], ['append', k]); }); }
  };
  // the state after f events of list E: visited set, appended list, the node in focus
  const state = (E, f) => { const s = {vis: [], app: [], cur: null, curF: 0}; E.forEach((e, i) => { if (i < f) { if (e[0] === 'visit') s.vis.push(e[1]); else s.app.push(e[1]); } }); const j = Math.min(E.length - 1, Math.floor(f)); if (E.length && f > 0) { s.cur = E[Math.max(0, Math.ceil(f) - 1)][1]; s.curF = f - j; } return s; };
  // beat 5: the walk down to the first append, the first two appends at 1 s each, the rest as one batch, then the arcs
  const apps = () => { const A = []; ev.forEach((e, i) => { if (e[0] === 'append') A.push(i); }); const L = ev.length - 1; return [A.length ? A[0] : L, A.length > 1 ? A[1] : L]; };
  const plan = k => { if (k < 4) return [[k === 3 ? 1000 : 900]]; if (k === 4) return [[1000, 450], [1000, 450], [2400]]; const [a1, a2] = apps(); return [[Math.max(300, 300 * a1), 300], [1000, 450], [1000, 450], [Math.max(300, 220 * (ev.length - a2 - 1)), 500], [900]]; };
  Z.frame = (k, mv, t) => {
    const B = M2_B(k, mv, t);
    M2_headK(heads, k, mv, t);
    let S = {vis: [], app: [], cur: null}, flyF = {};
    if (k <= 3) { S.cur = k ? 'o' : null; if (B(2, 0, [0, 0.6]) > 0) S.vis = ['o']; }
    else if (k === 4) { const N = evV.length; S = state(evV, mv === 0 ? t : mv === 1 ? 1 + t : mv === 2 ? 2 + (N - 2) * t : N); }
    else { const N = ev.length, [a1, a2] = apps(), f = mv === 0 ? a1 * t : mv === 1 ? a1 + t : mv === 2 ? a1 + 1 + (a2 - a1) * t : mv === 3 ? a2 + 1 + (N - a2 - 1) * t : N; S = state(ev, f); ev.forEach((e, i) => { if (e[0] === 'append') flyF[e[1]] = Math.min(1, Math.max(0, f - i)); }); }
    // the tree
    M2_ALL.forEach(q => {
      const T = tree[q], v = S.vis.includes(q), a = S.app.includes(q);
      T.e.setAttribute('stroke', v ? M2_C.blue : M2_C.dim); T.e.setAttribute('fill', a ? '#12313a' : '#000000');
      T.t.setAttribute('fill', v ? M2_C.white : M2_C.grey);
    });
    for (const e in edges) edges[e].setAttribute('stroke', M2_C.dark);
    if (k === 3) edges['n>o'].setAttribute('stroke', M2_lit(B(3, 0, [0.1, 0.6])));
    if (S.cur) { ring.setAttribute('cx', TP[S.cur][0]); ring.setAttribute('cy', -TP[S.cur][1]); ring.setAttribute('opacity', 1); } else ring.setAttribute('opacity', 0);
    // the line: each appended node flies from the tree to its slot
    M2_ALL.forEach(q => {
      const C = copy[q], i = order.indexOf(q), f = k >= 5 && q in flyF ? SP.smooth(flyF[q]) : 0;
      if (i < 0 || f <= 0) { C.g.setAttribute('opacity', 0); return; }
      const cx = SP.mix(TP[q][0], M2_SX(i), f), cy = SP.mix(TP[q][1], LY, f);
      C.g.setAttribute('opacity', 1); C.e.setAttribute('cx', cx); C.e.setAttribute('cy', -cy); C.t.setAttribute('x', cx); C.t.setAttribute('y', -cy);
    });
    // after the walk: an arc per edge under the line, from child to parent; all point right when the order is right
    while (arcs.firstChild) arcs.firstChild.remove();
    const pa = B(5, 4);
    let back = 0;
    if (pa > 0) for (const p in M2_OPS) M2_OPS[p].slice(1).forEach(c => {
      const i = order.indexOf(c), j = order.indexOf(p); if (i < 0 || j < 0) return;
      const ok = i < j, x1 = M2_SX(i), x2 = M2_SX(j), dep = Math.min(1.05, 0.3 + 0.12 * Math.abs(j - i)), y0 = LY - RY - 0.02, col = ok ? M2_C.blue : M2_C.red;
      if (!ok) back++;
      P.el('path', {d: 'M ' + x1 + ' ' + -y0 + ' Q ' + (x1 + x2) / 2 + ' ' + -(y0 - dep * 2) + ' ' + x2 + ' ' + -y0, stroke: col, 'stroke-width': 0.035, fill: 'none', opacity: pa}, arcs);
      const s = Math.sign(x2 - x1);
      P.el('path', {d: 'M ' + (x2 - s * 0.2) + ' ' + -(y0 - 0.2) + ' L ' + x2 + ' ' + -y0 + ' L ' + (x2 - s * 0.03) + ' ' + -(y0 - 0.26), stroke: col, 'stroke-width': 0.035, fill: 'none', opacity: pa}, arcs);
    });
    vis.set(1, '{' + S.vis.join(', ') + '}');
    say.textContent = k === 1 ? 'o in visited? no' : pa > 0 ? (back ? back + ' arrows point back: wrong order' : 'every arrow points right') : '';
    say.setAttribute('fill', back ? M2_C.red : M2_C.grey);
    say.setAttribute('opacity', k === 1 ? B(1, 0, [0.3, 0.8]) : pa);
    src.textContent = Z.pre && k >= 5 ? 'what "append first" gives' : own ? 'your topo order, from your run' + (ownBad ? ': a node comes before its children' : '') : 'one valid order';
    src.setAttribute('fill', ownBad && !Z.pre ? M2_C.red : M2_C.grey);
  };
  Z.pl = M2_moves(P, plan, Z.frame);
  const wrong = M2_button(P, 'append before the loop', () => {
    Z.pre = !Z.pre; wrong.setAttribute('aria-pressed', String(Z.pre)); Z.data();
    if (P.bar.querySelector('button[data-k="5"]').dataset.state === 'lock') { Z.pl.still(); P.say('Type <code>topo.append(v)</code> to see the line.'); return; }   // the line shows only after line 5 is typed
    P.press(5); Z.pl.S.played = Math.max(Z.pl.S.played, 4); Z.pl.go(5);
    P.say(Z.pre ? 'Append first: <em>o</em> lands first, before the nodes it needs.' : 'Children first: <em>o</em> lands last.');
  });
  wrong.setAttribute('aria-pressed', 'false');
  Z.data(); Z.pl.go(0);
  LIVE_UPD.push(() => { Z.data(); Z.pl.still(); });
  return P.box;
};

// D5 · Karpathy: o.grad = 1, then walk the line from the end back to the start and call each _backward.
// "then we went for node in reversed of topo" (1:20:38). M24 (a gold wave from each node to its inputs), M32.
// Step 0: the neuron graph above its topo line, every grad 0. Step 2 numbers the line back to front; step 3 runs each
// _backward and the gold wave runs on the graph. "forward order" runs the loop the wrong way.
STEPVIS['1:d5'] = n => {
  const LY = -1.05, W = 1.24, H = 0.56, TS = 0.85;
  const P = stepPanel(['self.grad = 1.0', 'for node in reversed(topo):', 'node._backward()'], 'Click "forward order" to run the loop the wrong way.', k => Z.pl.go(k));
  P.zero = true;
  const Z = {fwd: false};
  const heads = M2_heads(P, [[['topo = [x1, w1, ..., n, o]', M2_C.blue]], [['self.grad = ', M2_C.grey], ['1.0', M2_C.yellow]], [['for ', M2_C.grey], ['node', M2_C.yellow], [' in reversed(topo):', M2_C.grey]],
    [['for node in reversed(topo):', M2_C.dark], ['  ', M2_C.grey], ['node._backward()', M2_C.teal]]], 28);
  // the neuron graph, a bit smaller, above the line: its text stays above the floor, so the small boxes have no "grad" word
  const gRoot = P.group(), G = M2_graph(P, gRoot, Object.assign({ts: TS, noword: true}, M2_NEURON), M2_ALL);
  M2_zoom(gRoot, TS, 0, 0.75, 0, 1.19);
  for (const k in G.op) M2_opSet(G.op[k], 1);
  const boxG = P.group();
  P.text('topo', -6.82, LY + H / 2 + 0.17, 24, M2_C.grey, SP.SERIF, 'start');
  const ptr = P.el('path', {d: 'M -0.17 0.18 L 0 0 L 0.17 0.18 Z', fill: M2_C.yellow});
  const f1 = M2_line(P, -6.66, -2.2, 30, 'start', [['', M2_C.teal]]);
  const f2 = M2_line(P, -6.66, -2.7, 28, 'start', [['', M2_C.yellow]]);
  const note = P.text('', -6.66, -3.2, 28, M2_C.grey, SP.SERIF, 'start');
  const src = P.text('', 6.81, -3.72, 24, M2_C.grey, SP.SERIF, 'end');
  let topo, calls, own = null, v = M2_fwd(M2_REF), want = M2_back(v), boxes = {};
  // the line in topo order: a box per node; a number under it once the loop has reached it
  function layout() {
    while (boxG.firstChild) boxG.firstChild.remove();
    boxes = {};
    topo.forEach((k, i) => {
      const x = M2_SX(i), g = P.el('g', {}, boxG);
      const r = P.el('rect', {x: x - W / 2, y: -(LY + H / 2), width: W, height: H, rx: 0.07, fill: '#000000', stroke: M2_C.dim, 'stroke-width': 0.035}, g);
      const t = P.text(k, x, LY - 0.02, k.length > 5 ? 20 : 26, M2_C.grey, SP.SERIF, 'middle', g);
      const no = P.text('', x, LY - H / 2 - 0.47, 26, M2_C.yellow, SP.SERIF, 'middle', g);
      boxes[k] = {g, r, t, no, x};
    });
  }
  Z.data = () => {
    const o = Z.fwd ? null : M2_own(n, 'd5', M2_RUN);
    own = o && Array.isArray(o[0]) && o[1] && o[1].o ? o : null;
    const c = own ? own[0] : null;
    // the line: reversed calls when the loop ran backwards, the calls when it ran forwards, else one valid order
    const t = c && c[0] === 'o' ? c.slice().reverse() : c && c[c.length - 1] === 'o' ? c.slice() : null;
    const nt = t && M2_valid(t) ? t : M2_TOPO.slice();
    if (!topo || nt.join() !== topo.join()) { topo = nt; layout(); }
    calls = Z.fwd ? topo.slice() : c ? c.filter(k => M2_ALL.includes(k)) : topo.slice().reverse();
    const d = {}, r = M2_fwd(M2_REF); M2_ALL.forEach(q => { d[q] = own && own[1][q] ? own[1][q][0] : r[q]; });
    v = d; want = M2_back(v);
  };
  Z.frame = (k, mv, t) => {
    const B = M2_B(k, mv, t), F = M2_fmt, N = calls.length || 1, rest = mv === M2_REST;
    M2_headK(heads, k, mv, t);
    // the first two nodes get a full move each, the rest run as one batch. idx: the node in focus, cf: how far its call is.
    const f = k < 2 ? 0 : Math.min(N, mv === 0 ? t : mv === 1 ? 1 + t : mv === 2 ? 2 + (N - 2) * t : N), idx = f > 0 ? Math.ceil(f - 1e-9) - 1 : -1, cf = idx >= 0 ? f - idx : 0;
    // the grads after the first done calls of _backward
    const g = {}; M2_ALL.forEach(q => { g[q] = 0; }); if (B(1, 0, [0, 0.5]) > 0) g.o = 1;
    const done = k === 3 && idx >= 0 ? idx + (cf >= 0.6 ? 1 : 0) : 0;
    if (k === 3) calls.slice(0, done).forEach(q => { if (M2_OPS[q]) M2_OPS[q].slice(1).forEach(c => { g[c] += M2_local(q, c, v) * g[q]; }); });
    const end = k === 3 && rest, fin = end && own ? Object.fromEntries(M2_ALL.map(q => [q, own[1][q] ? own[1][q][1] : NaN])) : g;
    const cur = k >= 2 && !rest && idx >= 0 ? calls[idx] : null;
    // how far the pointer has walked: step 2 numbers each node it passes, and the numbers stay
    const seen = k === 3 || (k === 2 && rest) ? N : k === 2 ? Math.min(N, idx + 1) : 0;
    // the graph: data, the grads so far, the node in focus lit, the gold wave to its inputs
    M2_ALL.forEach(q => {
      const val = fin[q], set = val !== 0 || (q === 'o' && B(1, 0, [0, 0.5]) > 0), bad = end && !M2_same(val, want[q]);
      M2_set(G.box[q], {op: 1, d: F(v[q]), dc: M2_C.blue, g: F(val), gc: bad ? M2_C.red : set ? M2_C.yellow : M2_C.dark, flash: q === cur ? 1 : q === 'o' && k === 1 ? B(1, 0) : 0});
    });
    for (const a in G.wave) M2_wave(G.wave[a], 0, 0);
    if (cur && k === 3 && M2_OPS[cur]) M2_OPS[cur].slice(1).forEach(c => M2_wave(G.wave[c + '>' + cur], SP.part([0, 0.6], cf), SP.part([0.85, 1], cf), true));
    // the line: the pointer, the box in focus, the visit numbers
    const seq = calls.slice(0, seen);
    topo.forEach(q => {
      const X = boxes[q], on = q === cur, i = seq.indexOf(q);
      X.r.setAttribute('stroke', on ? M2_C.yellow : i >= 0 ? M2_C.blue : M2_C.dim);
      X.t.setAttribute('fill', i >= 0 ? M2_C.white : M2_C.grey);
      X.no.textContent = i >= 0 ? String(i + 1) : '';
    });
    if (cur) { const X = boxes[cur].x; ptr.setAttribute('transform', 'translate(' + X + ' ' + -(LY - H / 2 - 0.06) + ')'); ptr.setAttribute('opacity', 1); } else ptr.setAttribute('opacity', 0);
    // the call in focus and what it passed on
    if (cur && k === 3) {
      f1.set(0, cur + '._backward()');
      f2.set(0, M2_OPS[cur] ? M2_OPS[cur].slice(1).map(c => c + '.grad += ' + F(M2_local(cur, c, v) * g[cur])).join('\u00a0\u00a0\u00a0') : 'a leaf: no inputs', M2_OPS[cur] ? M2_C.yellow : M2_C.grey);
    } else if (cur) { f1.set(0, 'node = ' + cur); f2.set(0, ''); }
    else { f1.set(0, k === 1 ? 'o.grad = 1.0' : ''); f2.set(0, k === 2 && rest ? 'visit order: ' + (Z.fwd ? 'front to back' : 'back to front') : '', M2_C.grey); }
    SP.fade(f1.t, k ? 1 : 0); SP.fade(f2.t, k ? 1 : 0);
    const wrong = end && M2_ALL.some(q => !M2_same(fin[q], want[q]));
    note.textContent = end ? (wrong ? 'wrong grads' : 'same grads as c3 to c5') : '';
    note.setAttribute('fill', wrong ? M2_C.red : M2_C.grey);
    src.textContent = Z.fwd ? 'what the forward order gives' : own ? 'your backward(), from your run' : 'reference numbers';
  };
  Z.pl = M2_moves(P, {1: [[900]], 2: [[1000, 450], [1000, 450], [1800]], 3: [[1000, 450], [1000, 450], [3600]]}, Z.frame);
  const fw = M2_button(P, 'forward order', () => {
    Z.fwd = !Z.fwd; fw.setAttribute('aria-pressed', String(Z.fwd)); Z.data();
    if (P.bar.querySelector('button[data-k="3"]').dataset.state === 'lock') { Z.pl.still(); P.say('Type <code>node._backward()</code> to run the loop.'); return; }   // the loop plays only after line 3 is typed
    P.press(3); Z.pl.S.played = Math.max(Z.pl.S.played, 2); Z.pl.go(3);
    P.say(Z.fwd ? 'Forward: the leaves run first, while every grad is still 0.' : 'Reversed: each node runs after its grad is full.');
  });
  fw.setAttribute('aria-pressed', 'false');
  Z.data(); Z.pl.go(0);
  LIVE_UPD.push(() => { Z.data(); Z.pl.still(); });
  return P.box;
};

// ---------- unlock: one panel step per line (comments are stripped; the part D boxes hold the whole class) ----------
UNLOCK['1:c1'] = {beats: [[/(^|;)\s*x1w1\s*=(?!=)/m], [/(^|;)\s*x2w2\s*=(?!=)/m], [/(^|;)\s*x1w1x2w2\s*=(?!=)/m], [/(^|;)\s*n\s*=(?!=)/m]],
  show: ['x1w1 = x1*w1', 'x2w2 = x2*w2', 'x1w1x2w2 = x1w1 + x2w2', 'n = x1w1x2w2 + b'], checks: [1, 2, 3, 4]};
UNLOCK['1:c2'] = {beats: [[/^\s*t\s*=(?!=)/m, /\bmath\.(exp|tanh)\(/], [/\bout\s*=\s*Value\([^\n]*['"]tanh['"]/]],
  show: ['t = (math.exp(2*x) - 1)/(math.exp(2*x) + 1)', "out = Value(t, (self, ), 'tanh')"], checks: [1, 2, 2]};
UNLOCK['1:c3'] = {beats: [[/(^|;)\s*o\.grad\s*\+?=(?!=)/m], [/(^|;)\s*n\.grad\s*\+?=(?!=)/m]], show: ['o.grad = 1.0', 'n.grad = (1 - o.data**2) * o.grad'], checks: [1, 2]};
// a failed check turns red the step whose own grad is wrong (each check covers two lines)
const M2_badGrad = id => { const o = M2_own(1, id, M2_VALS); if (!o || !o.o) return null; const v = {}; M2_ALL.forEach(k => { v[k] = o[k] ? o[k][0] : NaN; }); const g = M2_back(v); return k => !o[k] || !M2_same(o[k][1], g[k]); };
UNLOCK['1:c4'] = {beats: ['x1w1x2w2', 'b', 'x1w1', 'x2w2'].map(q => [new RegExp('(^|;)\\s*' + q + '\\.grad\\s*\\+?=(?!=)', 'm')]),
  show: ['x1w1x2w2.grad = n.grad', 'b.grad = n.grad', 'x1w1.grad = x1w1x2w2.grad', 'x2w2.grad = x1w1x2w2.grad'],
  // each line copies the grad one level up, so blame the line whose copy differs: a wrong line 1 is not blamed on line 3
  get checks() { const o = M2_own(1, 'c4', M2_VALS); if (!o || !o.n) return [2, 4]; const G = k => o[k] ? o[k][1] : NaN, off = (k, up) => !M2_same(G(k), G(up));
    const l1 = off('x1w1x2w2', 'n'), l2 = off('b', 'n'), l3 = off('x1w1', 'x1w1x2w2'), l4 = off('x2w2', 'x1w1x2w2');
    return [l1 ? 1 : l2 ? 2 : 2, l3 ? 3 : l4 ? 4 : l1 ? 1 : 4]; }};
UNLOCK['1:c5'] = {beats: ['x2', 'w2', 'x1', 'w1'].map(q => [new RegExp('(^|;)\\s*' + q + '\\.grad\\s*\\+?=(?!=)', 'm')]),
  show: ['x2.grad = w2.data * x2w2.grad', 'w2.grad = x2.data * x2w2.grad', 'x1.grad = w1.data * x1w1.grad', 'w1.grad = x1.data * x1w1.grad'],
  get checks() { const bad = M2_badGrad('c5'); return [3, 4, bad && bad('x2') ? 1 : 2]; }};
// d1: the box also holds the times and tanh lines, so the plus line must be 1 * out.grad or out.grad alone
const M2_PLUS = q => new RegExp('\\b' + q + '\\.grad\\s*\\+?=\\s*(' + q + '\\.grad\\s*\\+\\s*)?(1(\\.0*)?\\s*\\*\\s*)?out\\.grad(\\s*\\*\\s*1(\\.0*)?)?\\s*$', 'm');
UNLOCK['1:d1'] = {beats: [[M2_PLUS('self')], [M2_PLUS('other')]], show: ['self.grad += 1.0 * out.grad', 'other.grad += 1.0 * out.grad'], get checks() { return M2_cardBlame('d1', '+'); }};
// d2: the box also holds the plus lines (1.0 * out.grad), so the times line must use .data
const M2_TIMES = q => new RegExp('\\b' + q + '\\.grad\\s*\\+?=\\s*(' + q + '\\.grad\\s*\\+\\s*)?(\\w+\\.data\\s*\\*\\s*out\\.grad|out\\.grad\\s*\\*\\s*\\w+\\.data)\\s*$', 'm');
UNLOCK['1:d2'] = {beats: [[M2_TIMES('self')], [M2_TIMES('other')]], show: ['self.grad += other.data * out.grad', 'other.grad += self.data * out.grad'], get checks() { return M2_cardBlame('d2', '*'); }};
const M2_TANH = /\bself\.grad\s*\+?=[^\n]*\(\s*1\s*-/;
UNLOCK['1:d3'] = {beats: [[M2_TANH], [M2_TANH]], show: ['self.grad += (1 - t**2) * out.grad', 'self.grad += (1 - t**2) * out.grad'], checks: [2, 2]};
UNLOCK['1:d4'] = {beats: [[/\bif\s+(not\s+)?\(?\s*\w+\s+(not\s+)?in\s+visited\b/], [/\bvisited\.add\(|\bvisited\s*(\|=|=\s*visited\s*\|)/], [/\bfor\s+\w+\s+in\s+(\w+\.)?_prev\b/],
  [/^(?!def\b).*\bbuild_topo\(\s*(?!self\s*\))\w+\s*\)/m], [/\btopo\s*(\.append\(|\+=)/]],
  show: ['if v not in visited:', 'visited.add(v)', 'for child in v._prev:', 'build_topo(child)', 'topo.append(v)'], checks: [5, 5]};
UNLOCK['1:d5'] = {beats: [[/\bself\.grad\s*=\s*1(\.0*)?\s*$/m], [/\bfor\s+\w+\s+in\s+[^\n]*\btopo\b/], [/\b\w+\._backward\(\s*\)/]],
  show: ['self.grad = 1.0', 'for node in reversed(topo):', 'node._backward()'],
  // the loop line is to blame when the _backward calls did not run in reversed topo order
  get checks() { const o = M2_own(1, 'd5', M2_RUN), c = o && Array.isArray(o[0]) ? o[0] : null, s = c && c.length && !M2_valid(c.slice().reverse()) ? 2 : 3; return [1, s, s]; }};
