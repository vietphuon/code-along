// ---------- group r2: Video 5 part B, steps b9 to b17 (batchnorm, the first linear layer, view, embedding), built 3 Nov, redone to the 3b1b spec 6 Nov ----------
// The look follows the Video 4 redo (panels/v4-q1.js): a mono code head line, all canvas text in CMU Serif at 19 or more,
// a strip of the backward chain above the canvas (this step's tensors filled), the source of the numbers in the strip,
// blue/red cells (brightness = size) for a whole grid, yellow for the part in focus, greys for context, green for a True
// from cmp, gold for a second branch.
// Karpathy's pictures in these steps: the gradient has the shape of its tensor; a copy (broadcast) in the forward pass
// is a sum in the backward pass, and a sum is a copy; two branches into one tensor add up.
// One series: the same batch (v05.py SETUP, seed 2147483647, 32 rows) and the first 16 of the 64 neurons in every grid,
// with dots and a brace "64" after the 16th column.
// Reference numbers: panels/v5-r2.json (PANELDATA['r2']), made by scratchpad redo-r2/r2_data.py under the torch lock
// with v05.py's own given code and answers. It keeps dhpreact, bnraw (32 x 16), bngain and bnvar_inv (16); the page
// computes the rest of the batchnorm backward from them (R2_M), within 1e-4 of PyTorch.
// Every step runs on the Mac. Own values: the 1 x 64 rows (dbngain, dbnbias, dbnvar_inv, dbnvar, dbnmeani, db1) come
// back as numbers; for the big tensors the shapes and the checks (allclose against autograd) come back.
const R2_C = {B: '#58C4DD', Y: '#FFFF00', R: '#FC6255', N: '#83C167', O: '#F0AC5F', W: SP.WHITE, G: '#BBBBBB', D: '#888888', K: '#444444'};   // N: a True from cmp, as in v5-r1; O (Manim GOLD): a second branch
const R2_D = PANELDATA['r2'] || {};
const R2_K = R2_D.K || 16, R2_N = R2_D.n || 32;
const R2_ITOS = ['.', ...'abcdefghijklmnopqrstuvwxyz'];
// a gradient number for the info line: 4 decimals, or 3 digits with an exponent when it is small
const R2_g = v => { if (v === null || v === undefined || isNaN(v)) return '?'; const a = Math.abs(v); return (v < 0 ? '−' : '') + (a === 0 ? '0' : a >= 0.001 ? a.toFixed(a >= 0.1 ? 3 : 4) : a.toExponential(2).replace('e-', 'e−')); };
// a gradient number on the canvas: 2 digits. plus: an explicit + for a positive number. Never −0.0.
const R2_e = (v, plus) => { if (v === null || v === undefined || isNaN(v)) return '?'; const a = Math.abs(v); if (a === 0) return '0'; return (v < 0 ? '−' : plus ? '+' : '') + (a >= 1 ? a.toFixed(1) : a >= 0.1 ? a.toFixed(2) : a.toExponential(1).replace('e-', 'e−')); };
const R2_T = P => (s, x, y, fs, c, a, par) => { const t = P.text(s, x, y, Math.max(fs, 19), c, SP.SERIF, a || 'start', par); t.style.pointerEvents = 'none'; return t; };
// head lines: mono, size 30 as in Video 4, smaller when a long line would not fit the width
function R2_line(P, parts, x, y, fs, parent, anchor) {
  const t = P.text('', x, y, fs, R2_C.W, SP.MONO, anchor || 'start', parent);
  parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; });
  return t;
}
// one canvas line in serif, each part in its own colour
function R2_lineS(P, parts, x, y, fs, parent, anchor) {
  const t = R2_T(P)('', x, y, fs, R2_C.W, anchor, parent);
  parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; });
  return t;
}
const R2_set = (t, parts) => { t.textContent = ''; parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; }); };
const R2_heads = (P, list) => list.map(parts => { const g = P.group(), len = parts.reduce((a, p) => a + p[0].length, 0); R2_line(P, parts, -6.66, 3.45, Math.min(30, Math.floor(13.4 / (len * 0.0069))), g); return g; });
const R2_head = (list, k, mv, t) => list.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
const R2_rect = (P, x, top, w, h, a, parent) => P.el('rect', Object.assign({x, y: -top, width: Math.max(w, 0), height: Math.max(h, 0)}, a || {}), parent);
const R2_button = (P, label, f) => { const b = el('button', null, label); b.type = 'button'; b.addEventListener('click', f); P.bar.appendChild(b); return b; };
const R2_fill = (r, v, m) => { r.setAttribute('fill', v >= 0 ? R2_C.B : R2_C.R); r.setAttribute('fill-opacity', 0.08 + 0.92 * Math.min(1, Math.abs(v || 0) / (m || 1))); };
const R2_lineEl = (P, a, parent) => P.el('line', Object.assign({stroke: R2_C.K, 'stroke-width': 0.02}, a), parent);
const R2_seg = (l, x1, y1, x2, y2) => { l.setAttribute('x1', x1); l.setAttribute('x2', x2); l.setAttribute('y1', -y1); l.setAttribute('y2', -y2); };
const R2_max = G => Math.max(1e-12, ...G.flat().map(Math.abs));
// an arrow, as his: a thin line and a small head
function R2_arrow(P, x1, y1, x2, y2, c, par, sw) {
  const g = P.el('g', {stroke: c, 'stroke-width': sw || 0.03, fill: 'none'}, par), a = Math.atan2(y2 - y1, x2 - x1), h = 0.14, q = 0.45;
  P.el('line', {x1, y1: -y1, x2, y2: -y2}, g);
  P.el('path', {d: 'M' + (x2 - h * Math.cos(a - q)) + ' ' + -(y2 - h * Math.sin(a - q)) + 'L' + x2 + ' ' + -y2 + 'L' + (x2 - h * Math.cos(a + q)) + ' ' + -(y2 - h * Math.sin(a + q))}, g);
  return g;
}
// opacity for a piece that catches the pointer: at 0 it must not catch it
const R2_op = (g, o) => { g.setAttribute('opacity', o); g.style.pointerEvents = o > 0.01 ? '' : 'none'; };
// ---------- the 3b1b method, as panels/v4-q1.js: frame(k, mv, t), a plan of moves, SP.moves with holds ----------
// a piece that moves in beat b, move m, window w of that move: done, waiting, or at time t. mv = R2_REST is the end of the beat.
const R2_REST = 9, R2_A = (k, mv, t) => (b, m, w) => k > b ? 1 : k < b ? 0 : mv > m ? 1 : mv < m ? 0 : SP.part(w || [0, 1], t);
// plan: {beat: [[ms, move, hold?], ...]}. One line can unlock several beats, and the framework plays only the last: the first play starts at the first open beat not played yet.
function R2_plays(P, frame, plan, done) {
  let played = 0;
  const rest = () => { clearTimeout(P.timer); frame(P.at, R2_REST, 1); };
  const go = k => {
    if (!k) { played = 0; rest(); return; }
    let f = k;
    for (;;) { const b = P.bar.querySelector('button[data-k="' + (f - 1) + '"]'); if (f - 1 <= played || !b || b.dataset.state === 'lock') break; f--; }
    const list = [];
    for (let b = f; b <= k; b++) {
      list.push([1, () => P.press(b), 0], ...plan[b].map(([ms, m, hold]) => [ms, t => frame(b, m, t), hold]));
      if (b < k) list.push([1, () => frame(b, R2_REST, 1)]);
    }
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => { frame(k, R2_REST, 1); if (done) done(k); }]], 450);
  };
  return {rest, go};
}
// the strip above the canvas, and the source note in it. R2_own sets src.textContent and src fill as before.
function R2_map(P, parts, now) {
  const role = s => s === 'C' ? 'data' : s === 'loss' ? 'target' : /bngain|bnbias|W1|\bb1\b/.test(s) ? 'learned' : 'recipe';
  const s = SP.strip(P, parts.map(x => [x, role(x)]), now), e = s.el.querySelector('.note');
  return {set textContent(x) { s.note(x); }, setAttribute(a, v) { if (a === 'fill') e.style.color = v === R2_C.G || v === R2_C.W ? '' : v; }};
}
// a cycling control; to(i) moves it without a press
function R2_cycle(P, labels, start, f) {
  let i = start;
  const show = () => { b.textContent = labels[i]; b.setAttribute('aria-pressed', String(i !== start)); };
  const b = R2_button(P, labels[start], () => { i = (i + 1) % labels.length; show(); f(i); });
  return {b, get: () => i, to: j => { i = j; show(); }};
}
// the Mac run of this step when it ran without an error; the values, the shape and the check of one name
const R2_run = (n, id) => { const r = typeof RES !== 'undefined' && RES[n] && RES[n].steps && RES[n].steps[id]; return r && !r.error ? r : null; };
const R2_vals = (n, id, name) => R2_run(n, id) ? SP.vals(ownName(n, id, name)) : null;
const R2_one = (n, id, name) => { const v = R2_vals(n, id, name); return v && v.length === 1 ? v[0] : null; };
const R2_shape = (n, id, name) => { if (!R2_run(n, id)) return null; const x = ownName(n, id, name), m = x && String(x[1]).match(/^tensor \(([\d, ]*)\)/); return m ? '(' + m[1] + ')' : x ? '?' : 'missing'; };
const R2_chk = (n, id, i) => { const r = R2_run(n, id); return r && r.checks && r.checks[i] ? !!r.checks[i][1] : null; };
// a label for a result: its name and shape, then the owner's shape and check when there is a run (red when wrong)
// shape: the right shape, or a list of the shapes that are right
// soft: shapes that pass the check but are not the tensor's shape; they get no tick and white, and the panel draws why
function R2_tag(t, n, id, name, shape, i, color, soft) {
  const s = R2_shape(n, id, name), ok = i === null ? null : R2_chk(n, id, i), good = [].concat(shape), meh = s && (soft || []).includes(s) && ok !== false;
  t.textContent = name + ' ' + (s || good[0]) + (ok === null || meh ? '' : ok ? ' ✓' : ' ✗');
  t.setAttribute('fill', meh ? R2_C.W : ok === false || (s && !good.includes(s)) ? R2_C.R : color || R2_C.Y);
  return meh;
}
// the note in the strip, worded as in v5-r1: the reference, or the cmp of each checked name against autograd
const R2_REF = 'reference: seed 2147483647';
function R2_own(src, n, id, names, whatif) {
  const r = R2_run(n, id), ch = r && r.checks;
  if (whatif) { src.textContent = 'what-if: not your code'; src.setAttribute('fill', R2_C.G); return; }
  if (!ch || !ch.length) { src.textContent = R2_REF; src.setAttribute('fill', R2_C.G); return; }
  const bad = names.filter((_, i) => ch[i] && !ch[i][1]);
  src.textContent = bad.length ? 'your run: ' + bad.join(', ') + ' ≠ autograd' : 'your run: ' + (names.length > 1 ? 'all' : names[0]) + ' = autograd';
  src.setAttribute('fill', bad.length ? R2_C.R : R2_C.N);
}
// a grid of rows x cols cells with its top-left corner at (x0, top); key names it for the pointer readout
function R2_grid(P, x0, top, rows, cols, cw, rh, key, parent) {
  const g = P.el('g', {}, parent), gap = rh > 0.2 ? 0.02 : 0.008;
  const cells = [...Array(rows)].map((_, r) => [...Array(cols)].map((_, c) => { const x = R2_rect(P, x0 + c * cw + 0.008, top - r * rh, cw - 0.016, rh - gap, {}, g); if (key) x.dataset.c = key + ':' + r + ':' + c; return x; }));
  return {g, cells, x0, top, cw, rh, rows, cols, w: cols * cw, h: rows * rh,
    set(vals, m) { cells.forEach((row, r) => row.forEach((x, c) => R2_fill(x, vals(r, c), m))); }};
}
// the columns not drawn: dots after the 16th column, then a brace "64" under the grid, a brace "32" at its right
const R2_dots = (P, G, parent, color) => SP.hdots(P, G.x0 + G.w + 0.19, G.top - G.h / 2, parent, color);
const R2_br64 = (P, G, parent) => SP.brace(P, G.x0, G.top - G.h - 0.07, G.x0 + G.w + 0.36, G.top - G.h - 0.07, '64', {parent, fs: 26, gap: 0.16, depth: 0.16});
const R2_br32 = (P, G, parent) => SP.brace(P, G.x0 + G.w + 0.42, G.top - G.h, G.x0 + G.w + 0.42, G.top, '32', {parent, fs: 26, gap: 0.24, depth: 0.16});
// a row of short numbers, each in its value's colour, then dots. N.set(vals)
function R2_nums(P, x, y, cnt, pitch, parent) {
  const T = R2_T(P), g = P.el('g', {}, parent), t = [...Array(cnt)].map((_, i) => T('', x + i * pitch, y, 22, R2_C.W, 'start', g));
  SP.hdots(P, x + cnt * pitch + 0.13, y, g);
  return {g, set: vals => { const m = Math.max(1e-12, ...vals.map(Math.abs)); t.forEach((e, i) => { e.textContent = R2_e(vals[i], true); e.setAttribute('fill', SP.vc(vals[i], m)); }); }};
}
// a key of 2 or 3 words, each with its swatch: [[word, colour, dashed?], ...]
function R2_key(P, x, y, list, parent) {
  const g = P.el('g', {}, parent), T = R2_T(P);
  list.forEach(([s, c, dash]) => {
    R2_rect(P, x, y + 0.09, 0.18, 0.18, dash ? {fill: 'none', stroke: c, 'stroke-width': 0.018, 'stroke-dasharray': '0.05 0.035'} : {fill: c}, g);
    T(s, x + 0.26, y, 22, c, 'start', g); x += 0.26 + s.length * 0.125 + 0.4;
  });
  return g;
}
// a yellow outline on column j of a grid
function R2_colBox(P, G, parent) {
  const b = R2_rect(P, 0, G.top + 0.03, G.cw + 0.02, G.h + 0.06, {fill: 'none', stroke: R2_C.Y, 'stroke-width': 0.03}, parent);
  return (j, op) => { b.setAttribute('x', G.x0 + j * G.cw - 0.01); b.setAttribute('opacity', op === undefined ? 1 : op); };
}
// one bar per column that moves from box a to box b ({x0, top, cw, h}) as e goes from 0 to 1:
// a grid squashing into a row is the sum backward of a copy; a row stretching into a grid is the copy backward of a sum
function R2_bars(P, cols, parent) {
  const bars = [...Array(cols)].map(() => R2_rect(P, 0, 0, 0, 0, {opacity: 0}, parent));
  return (a, b, e, vals, m, op) => bars.forEach((x, c) => {
    const top = SP.mix(a.top, b.top, e), h = SP.mix(a.h, b.h, e), cw = SP.mix(a.cw, b.cw, e), x0 = SP.mix(a.x0, b.x0, e);
    x.setAttribute('x', x0 + c * cw + 0.008); x.setAttribute('y', -top); x.setAttribute('width', Math.max(cw - 0.016, 0)); x.setAttribute('height', Math.max(h, 0));
    R2_fill(x, vals[c], m); R2_op(x, op); x.style.pointerEvents = 'none';
  });
}
// the pointer readout: a cell with data-c 'key:r:c' reads its number from table[key] = [label(r, c), value(r, c)]
function R2_read(P, table, pick) {
  const read = ev => {
    const d = ev.target.dataset && ev.target.dataset.c; if (!d) return;
    const [key, a, b] = d.split(':'), T = table[key]; if (!T) return;
    let o = ev.target; while (o && o !== P.svg) { if (o.getAttribute('opacity') === '0') return; o = o.parentNode; }
    if (ev.type === 'click' && pick) pick(+b, key);
    P.say(T[0](+a, +b) + ' = <em>' + R2_g(T[1](+a, +b)) + '</em>');
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
}
// the owner's code: f(lines, comments stripped) now and after each change of this card's code box
function R2_watch(P, f) {
  let ta = null;
  const read = () => {
    if (!ta) { const c = P.box.closest('[id^="card-"]'); ta = c && c.querySelector('textarea.code'); if (ta) ta.addEventListener('code', read); }
    if (ta) f((typeof plain === 'function' ? plain(ta.value) : ta.value).split('\n').map(l => l.replace(/#.*$/, '').trim()).filter(Boolean));
  };
  setTimeout(read, 0); setTimeout(read, 600);
  return read;
}
// a pointer position in the panel's units
const R2_xy = (P, e) => { const r = P.svg.getBoundingClientRect(); return [-7.111 + (e.clientX - r.left) / r.width * 14.222, 4 - (e.clientY - r.top) / r.height * 8]; };

// The batchnorm backward of the reference batch, for the first K neurons: every number of b9 to b14 comes from
// dhpreact, bnraw, bngain and bnvar_inv. bndiff = bnraw / bnvar_inv, and (bnvar + 1e-5)**-1.5 = bnvar_inv**3.
const R2_M = (() => {
  const D = R2_D, K = R2_K, n = R2_N;
  if (!D.dhpreact || !D.bnraw) return null;
  const grid = a => [...Array(n)].map((_, r) => a.slice(r * K, r * K + K));
  const dh = grid(D.dhpreact), br = grid(D.bnraw), g = D.bngain, vi = D.bnvar_inv;
  const col = f => [...Array(K)].map((_, c) => f(c)), map = f => dh.map((row, r) => row.map((_, c) => f(r, c)));
  const sum0 = G => col(c => G.reduce((a, row) => a + row[c], 0));
  const M = {dh, br, g, vi, sum0, map};
  M.prod = map((r, c) => br[r][c] * dh[r][c]);
  M.dbngain = sum0(M.prod); M.dbnbias = sum0(dh);
  M.dbnraw = map((r, c) => g[c] * dh[r][c]);
  M.bndiff = map((r, c) => br[r][c] / vi[c]);
  M.bndiff2 = map((r, c) => M.bndiff[r][c] ** 2);
  M.bnvar = col(c => vi[c] ** -2 - 1e-5);
  M.br1 = map((r, c) => vi[c] * M.dbnraw[r][c]);
  M.pvi = map((r, c) => M.bndiff[r][c] * M.dbnraw[r][c]);
  M.dbnvar_inv = sum0(M.pvi);
  M.dbnvar = col(c => -0.5 * vi[c] ** 3 * M.dbnvar_inv[c]);
  M.dbndiff2 = col(c => M.dbnvar[c] / (n - 1));
  M.br2 = map((r, c) => 2 * M.bndiff[r][c] * M.dbndiff2[c]);
  M.dbndiff = map((r, c) => M.br1[r][c] + M.br2[r][c]);
  M.dbnmeani = col(c => -M.dbndiff.reduce((a, row) => a + row[c], 0));
  M.dhprebn = map((r, c) => M.dbndiff[r][c] + M.dbnmeani[c] / n);
  return M;
})();
const R2_none = () => { const b = el('div', 'sp'); b.textContent = 'The reference data (panels/v5-r2.json) did not load.'; return b; };

// ---------- b9 · dbngain, dbnraw, dbnbias: scale and shift (0:55:09) ----------
// Idea: bngain and bnbias are 1 x 64 rows, copied down the 32 rows of the batch. A copied row gets the sum of the
// gradients of its copies: sum down dimension 0, and keep the dimension. bnraw has the full shape, so no sum.
// Quote: "the correct thing to do is to sum because it's being replicated" (0:56:58).
// Picture: the forward line as shapes: bngain (1 row) * bnraw (grid) + bnbias (1 row) = hpreact (grid), with dhpreact
// on the hpreact grid. Line 1: the product grid appears, hold, it squashes into the dbngain row. Line 2: the bngain row
// stretches down the rows, hold, the grid becomes dbnraw. Line 3: dhpreact is copied under bnbias and squashes into the row.
// Results stay, dimmed. Grids are whole: 16 of the 64 columns, dots, a brace 64.
// Moves: M31 (a copy, then its sum), M29 (the ghost of the forward copy), M35 (the other parts dim), M26 (each result
// yellow in the code and the picture). Control: click a cell to pick a neuron; the readout gives its numbers.
STEPVIS['5:b9'] = n => {
  if (!R2_M) return R2_none();
  const C_ = R2_C, M = R2_M, K = R2_K, N = R2_N;
  const P = stepPanel(['dbngain', 'dbnraw', 'dbnbias'], 'Click a cell to pick a neuron.', k => pl.go(k));
  P.zero = true;
  const T = R2_T(P), src = R2_map(P, ['C', '…', 'bnvar_inv', 'bngain · bnraw · bnbias', 'hpreact', '…', 'loss'], 'bngain · bnraw · bnbias');
  let j = 0;
  const heads = R2_heads(P, [
    [['hpreact = bngain * bnraw + bnbias', C_.W], ['  # 1×64, 32×64, 1×64', C_.D]],
    [['dbngain', C_.Y], [' = (bnraw * dhpreact)', C_.W], ['.sum(0', C_.Y], [', keepdim=True)', C_.W]],
    [['dbnraw', C_.Y], [' = bngain * dhpreact', C_.W], ['  # same shape: no sum', C_.D]],
    [['dbnbias', C_.Y], [' = dhpreact', C_.W], ['.sum(0', C_.Y], [', keepdim=True)', C_.W]]]);
  const W = 2.5, CW = W / K, XA = -6.75, XB = -3.3, XC = 0.15, XD = 3.6, TOP = 2.4, RH = 0.115, ROWH = 0.3, RT = -2.0;
  // forward names and operators
  const nA = T('bngain', XA, 2.76, 28, C_.G), nB = T('bnraw', XB, 2.76, 28, C_.G), nC = T('bnbias', XC, 2.76, 28, C_.G), nD = T('dhpreact', XD, 2.76, 28, C_.B);
  [['*', XB - 0.32], ['+', XC - 0.2], ['=', XD - 0.32]].forEach(([s, x]) => T(s, x, TOP - N * RH / 2, 36, C_.D, 'middle'));
  const gA = R2_grid(P, XA, TOP, 1, K, CW, ROWH, 'g'); gA.set((r, c) => M.g[c], 1.2);
  const gC = R2_grid(P, XC, TOP, 1, K, CW, ROWH, null); gC.cells[0].forEach(x => { x.setAttribute('fill', 'none'); x.setAttribute('stroke', C_.D); x.setAttribute('stroke-width', 0.012); });
  const mDh = R2_max(M.dh), mBr = R2_max(M.br), mPr = R2_max(M.prod), mDr = R2_max(M.dbnraw);
  const gB = R2_grid(P, XB, TOP, N, K, CW, RH, 'br'); gB.set((r, c) => M.br[r][c], mBr);
  const gB2 = R2_grid(P, XB, TOP, N, K, CW, RH, 'dr'); gB2.set((r, c) => M.dbnraw[r][c], mDr);
  const gD = R2_grid(P, XD, TOP, N, K, CW, RH, 'dh'); gD.set((r, c) => M.dh[r][c], mDh);
  // the columns not drawn
  const dotsG = P.group();
  [gA, gB, gC, gD].forEach(G => R2_dots(P, G, dotsG));
  R2_br64(P, gD, dotsG); R2_br32(P, gD, dotsG);
  const rawBox = R2_rect(P, XB - 0.05, TOP + 0.05, W + 0.1, N * RH + 0.1, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.035});
  // the product grid of line 1 and the copy of line 3 appear under their rows, then squash
  const PT = TOP - 0.42, PRH = 0.095;
  const gP = R2_grid(P, XA, PT, N, K, CW, PRH, 'pr'); gP.set((r, c) => M.prod[r][c], mPr);
  const gQ = R2_grid(P, XC, PT, N, K, CW, PRH, 'dh'); gQ.set((r, c) => M.dh[r][c], mDh);
  const squash = R2_bars(P, K), stretch = R2_bars(P, K);
  // the results
  const rA = R2_grid(P, XA, RT, 1, K, CW, ROWH, 'dg'), rC = R2_grid(P, XC, RT, 1, K, CW, ROWH, 'db');
  const tA = T('', XA, RT - 0.58, 28, C_.Y), tC = T('', XC, RT - 0.58, 28, C_.Y), tB = T('', XB, TOP - N * RH - 0.32, 28, C_.Y);
  const numA = R2_nums(P, XA, RT - 1.05, 3, 1.02), numC = R2_nums(P, XC, RT - 1.05, 3, 1.02);
  // keepdim: a (1, 64) result is a row in a box (its row axis); a (64,) result has no row axis, so a flat list
  const frm = x => R2_rect(P, x - 0.03, RT + 0.05, W + 0.06, ROWH + 0.1, {fill: 'none', stroke: C_.W, 'stroke-width': 0.02}), fA = frm(XA), fC = frm(XC);
  const noteA = T('', XA, RT - 1.45, 22, C_.W), noteC = T('', XC, RT - 1.45, 22, C_.W);
  const flat = (G, f, note, meh, op) => { const cy = -RT + ROWH / 2; G.g.setAttribute('transform', meh ? 'translate(0 ' + cy + ') scale(1 0.3) translate(0 ' + (-cy) + ')' : ''); f.setAttribute('opacity', meh ? 0 : op); note.textContent = meh ? 'keepdim=False: no row axis' : ''; note.setAttribute('opacity', op); };
  const sumA = T('Σ 32 rows', XA + W / 2, RT + 0.4, 26, C_.Y, 'middle'), sumC = T('Σ 32 rows', XC + W / 2, RT + 0.4, 26, C_.Y, 'middle');
  const boxes = [gA, gB, gC, gD, rA, rC].map(G => R2_colBox(P, G));
  let own = {};
  const vA = () => own.dbngain || M.dbngain, vC = () => own.dbnbias || M.dbnbias;
  const BOX = (G, top, h) => ({x0: G.x0, top: top === undefined ? G.top : top, cw: G.cw, h: h === undefined ? G.h : h});
  function frame(k, mv, t) {
    const at = R2_A(k, mv, t);
    R2_head(heads, k, mv, t);
    // beat 1: the product appears, hold, it squashes down into the dbngain row
    const p1 = at(1, 0), s1 = at(1, 1), l1 = at(1, 2);
    R2_op(gP.g, k === 1 ? p1 * (1 - s1) : 0);
    // beat 3: the copy of dhpreact appears under bnbias, hold, it squashes
    const p3 = at(3, 0), s3 = at(3, 1), l3 = at(3, 2);
    R2_op(gQ.g, k === 3 ? p3 * (1 - s3) : 0);
    const mA = R2_max(vA()), mC = R2_max(vC());
    if (k === 1 && mv === 1 && s1 < 1) squash(BOX(gP), BOX(rA), s1, vA(), mA, 1);
    else if (k === 3 && mv === 1 && s3 < 1) squash(BOX(gQ), BOX(rC), s3, vC(), mC, 1);
    else squash(BOX(rA), BOX(rA), 1, vA(), mA, 0);
    rA.set((r, c) => vA()[c], mA); rC.set((r, c) => vC()[c], mC);
    const ra = at(1, 1, [0.9, 1]), rc = at(3, 1, [0.9, 1]);
    R2_op(rA.g, ra * (k > 1 ? 0.5 : 1)); R2_op(rC.g, rc);
    SP.fade(sumA, at(1, 1, [0, 0.2]) * (k > 1 ? 0.4 : 1)); SP.fade(sumC, at(3, 1, [0, 0.2]));
    // beat 2: the bngain row stretches down over bnraw (the copy), hold, the grid becomes dbnraw
    const c2 = at(2, 0), x2 = at(2, 1);
    if (k === 2 && mv === 0) stretch(BOX(gA), BOX(gB), c2, M.g, 1.2, 0.7); else stretch(BOX(gA), BOX(gA), 1, M.g, 1.2, 0);
    // M35: the factors of the current line stay bright, the rest dim
    const lowA = k >= 2 ? 0.35 : 1, lowC = k === 1 || k === 2 ? 0.35 : 1, lowB = k === 3 ? 0.35 : 1;
    R2_op(gB.g, k < 2 ? 1 : k === 2 ? 1 - x2 : 0); R2_op(gB2.g, x2 * lowB);
    R2_op(gA.g, lowA); SP.fade(nA, lowA); R2_op(gC.g, lowC); SP.fade(nC, lowC); SP.fade(nB, k === 3 ? 0.35 : k === 2 ? SP.mix(1, 0.35, x2) : 1);
    SP.fade(rawBox, k === 2 ? x2 : k === 3 ? 0.3 : 0);
    flat(rA, fA, noteA, R2_tag(tA, n, 'b9', 'dbngain', '(1, 64)', 0, null, ['(64,)']), l1 * (k > 1 ? 0.5 : 1)); SP.fade(tA, l1 * (k > 1 ? 0.5 : 1));
    R2_tag(tB, n, 'b9', 'dbnraw', '(32, 64)', 1); SP.fade(tB, x2 * lowB);
    flat(rC, fC, noteC, R2_tag(tC, n, 'b9', 'dbnbias', '(1, 64)', 2, null, ['(64,)']), l3); SP.fade(tC, l3);
    numA.set(vA()); SP.fade(numA.g, l1 * (k > 1 ? 0.5 : 1)); numC.set(vC()); SP.fade(numC.g, l3);
    boxes.forEach((f, i) => f(j, i === 4 ? ra : i === 5 ? rc : i === 0 ? lowA : i === 2 ? lowC : i === 1 ? lowB : 1));
    R2_own(src, n, 'b9', ['dbngain', 'dbnraw', 'dbnbias']);
  }
  const pl = R2_plays(P, frame, {1: [[800, 0], [1100, 1], [600, 2]], 2: [[1100, 0], [800, 1]], 3: [[800, 0], [1100, 1], [600, 2]]});
  R2_read(P, {
    g: [(r, c) => 'bngain[0, ' + c + ']', (r, c) => M.g[c]],
    br: [(r, c) => 'bnraw[' + r + ', ' + c + ']', (r, c) => M.br[r][c]],
    dr: [(r, c) => 'dbnraw[' + r + ', ' + c + ']', (r, c) => M.dbnraw[r][c]],
    dh: [(r, c) => 'dhpreact[' + r + ', ' + c + ']', (r, c) => M.dh[r][c]],
    pr: [(r, c) => 'bnraw * dhpreact [' + r + ', ' + c + ']', (r, c) => M.prod[r][c]],
    dg: [(r, c) => 'dbngain[0, ' + c + '] = Σ of 32' + (own.dbngain ? ', yours' : ''), (r, c) => vA()[c]],
    db: [(r, c) => 'dbnbias[0, ' + c + '] = Σ of 32' + (own.dbnbias ? ', yours' : ''), (r, c) => vC()[c]]},
    c => { j = c; pl.rest(); });
  function read() {
    own = {};
    ['dbngain', 'dbnbias'].forEach(s => { const v = R2_vals(n, 'b9', s); if (v && v.length === 64) own[s] = v.slice(0, K); });
  }
  read(); P.press(0); pl.rest();
  LIVE_UPD.push(() => { read(); pl.rest(); });
  return P.box;
};
UNLOCK['5:b9'] = {beats: [
  [/\bdbngain\s*=.*\b(bnraw|dhpreact)\b/],
  [/\bdbnraw\s*=.*\b(bngain|dhpreact)\b/],
  [/\bdbnbias\s*=.*\bdhpreact\b/]],
  show: ['dbngain = (bnraw * dhpreact).sum(0, keepdim=True)', 'dbnraw = bngain * dhpreact', 'dbnbias = dhpreact.sum(0, keepdim=True)'],
  checks: [1, 2, 3]};


// The graph of b10 and b13: bndiff reaches bnraw twice, directly and through the variance (bndiff2, bnvar, bnvar_inv).
// Each gradient runs back along an edge as a yellow line (set(name, e): 0 = not started, 1 = arrived).
function R2_graph(P) {
  const g = P.group(), T = R2_T(P), FS = 28, cw = 0.145;
  const at = {bndiff: [-5.3, 1.0], bndiff2: [-3.0, 2.3], bnvar: [-0.6, 2.3], bnvar_inv: [2.0, 2.3], bnraw: [4.9, 1.0]};
  const hw = s => s.length * cw / 2 + 0.12;
  const N = {}, S = {}, U = {};
  Object.entries(at).forEach(([s, [x, y]]) => {
    N[s] = T(s, x, y, FS, R2_C.G, 'middle', g);
    U[s] = s === 'bndiff' ? T('', -6.66, y + 0.38, 24, R2_C.Y, 'start', g) : T('', x, y + 0.38, 24, R2_C.Y, 'middle', g);   // bndiff's tag stays clear of its edge
    S[s] = T(s === 'bnvar' || s === 'bnvar_inv' ? '(1, 64)' : '(32, 64)', x, y - 0.33, 19, R2_C.D, 'middle', g);
  });
  const end = (a, b) => [[at[a][0] + hw(a), at[a][1] - (at[b][1] > at[a][1] ? -0.12 : 0)], [at[b][0] - hw(b), at[b][1] + (at[b][1] < at[a][1] ? 0.12 : 0)]];
  const E = {short: [end('bndiff', 'bnraw')], d2: [end('bndiff', 'bndiff2')], v: [end('bndiff2', 'bnvar')], vi: [end('bnvar', 'bnvar_inv')], raw: [end('bnvar_inv', 'bnraw')]};
  const grad = {};
  Object.entries(E).forEach(([k, [[a, b]]]) => {
    R2_lineEl(P, {x1: a[0], y1: -a[1], x2: b[0], y2: -b[1], stroke: R2_C.D, 'stroke-width': 0.025}, g);
    P.el('circle', {cx: b[0], cy: -b[1], r: 0.045, fill: R2_C.D}, g);   // the forward direction: a dot where the edge ends
    grad[k] = R2_lineEl(P, {stroke: R2_C.Y, 'stroke-width': 0.06, 'stroke-linecap': 'round', opacity: 0}, g);
  });
  // e: how far the gradient has run back along edge k, from its end to its start
  const set = (k, e, c) => { const [[a, b]] = E[k]; R2_seg(grad[k], b[0], b[1], SP.mix(b[0], a[0], e), SP.mix(b[1], a[1], e)); grad[k].setAttribute('opacity', e > 0 ? 1 : 0); grad[k].setAttribute('stroke', c || R2_C.Y); };
  // a node's colour: grey (no gradient yet), yellow (its gradient is this line's result), blue (known from a step before)
  // tag: the gradient's name over the node, in the node's colour
  const node = (s, c, tag) => { N[s].setAttribute('fill', c); U[s].setAttribute('fill', c); U[s].textContent = tag || ''; };
  return {g, set, node, T: N, at};
}
// 32 bars, one per row of one neuron's column: branch a, then branch b stacked on a's tip (or on 0), and the dashed
// outline of autograd's number. The bars use the branch colours, so the sign is the direction, up or down.
function R2_stack(P, x0, x1, base, half, key) {
  const g = P.group(), w = (x1 - x0) / 32;
  R2_lineEl(P, {x1: x0, x2: x1, y1: -base, y2: -base, stroke: R2_C.D}, g);
  const mk = a => [...Array(32)].map((_, r) => { const x = R2_rect(P, x0 + r * w + 0.02, base, w - 0.04, 0, a, g); x.dataset.c = key + ':' + r + ':0'; return x; });
  const A = mk({fill: R2_C.B}), B = mk({fill: R2_C.O}), O = mk({fill: 'none', stroke: R2_C.W, 'stroke-width': 0.018, 'stroke-dasharray': '0.05 0.035'});
  const y = (v, m) => base + v / m * half;
  const put = (x, v0, v1, m) => { x.setAttribute('y', -Math.max(y(v0, m), y(v1, m))); x.setAttribute('height', Math.abs(y(v1, m) - y(v0, m))); };
  // a, b, t: 32 numbers each; ea, eb: how far each branch has grown; onA: b starts at a's tip; ot: the outline's opacity
  function set(a, b, t, ea, eb, onA, ot, colA) {
    const m = Math.max(1e-12, ...a.map(Math.abs), ...t.map(Math.abs), ...a.map((v, r) => Math.abs(v + b[r])), ...b.map(Math.abs));
    a.forEach((v, r) => { put(A[r], 0, v * ea, m); A[r].setAttribute('opacity', ea > 0 ? 1 : 0); A[r].setAttribute('fill', colA || R2_C.B); });
    b.forEach((v, r) => { const s = onA ? a[r] * ea : 0; put(B[r], s, s + v * eb, m); B[r].setAttribute('opacity', eb > 0 ? 1 : 0); });
    t.forEach((v, r) => { put(O[r], 0, v, m); O[r].setAttribute('opacity', ot); });
    return half / m;   // panel units per gradient unit
  }
  return {g, set, x0, x1, w};
}
// the second branch alone, zoomed: 32 gold bars under the stack, and by how much they are drawn larger
function R2_inset(P, x0, x1, base, half, key, name) {
  const g = P.group(), w = (x1 - x0) / 32, Tt = R2_T(P);
  R2_lineEl(P, {x1: x0, x2: x1, y1: -base, y2: -base, stroke: R2_C.D}, g);
  const B = [...Array(32)].map((_, r) => { const x = R2_rect(P, x0 + r * w + 0.02, base, w - 0.04, 0, {fill: R2_C.O}, g); x.dataset.c = key + ':' + r + ':0'; return x; });
  const T = Tt('', x0, base + half + 0.24, 22, R2_C.O, 'start', g);
  // b: 32 numbers; e: how far they have grown; u: the stack's panel units per gradient unit
  function set(b, e, u) {
    const m = Math.max(1e-12, ...b.map(Math.abs)), z = half / m / u;
    b.forEach((v, r) => { const h = v / m * half * e; B[r].setAttribute('y', -(base + Math.max(h, 0))); B[r].setAttribute('height', Math.abs(h)); });
    T.textContent = name + ', ×' + (z >= 10 ? Math.round(z) : z.toFixed(1));
  }
  return {g, set};
}
const R2_col = (G, j) => G.map(row => row[j]);
// the neuron control of b10 to b14: neuron 0 to 15 of the 16 drawn
const R2_neuron = (P, f) => R2_cycle(P, [...Array(R2_K)].map((_, i) => 'neuron ' + i), 0, f);


// ---------- b10 · dbndiff (first branch) and dbnvar_inv (1:01:43) ----------
// Idea: bnraw = bndiff * bnvar_inv is one more product with a copied row. bndiff also feeds the variance, so the
// gradient that arrives on the short edge is only the first of its two branches: cmp says False, as expected.
// Quote: "this is actually expected because we're not done with b and diff" (1:03:27; "b and diff" is bndiff).
// Picture: the forward graph (bndiff reaches bnraw directly and through bndiff2, bnvar, bnvar_inv). Line 1: the
// gradient runs back along the short edge; hold; one neuron's 32 rows grow as bars under autograd's dashed outline, short
// of it; hold; cmp False. Line 2: the gradient runs back to bnvar_inv; the grid bndiff * dbnraw enters; it squashes into the 1 x 64 row.
// Moves: M25 (arrows that add: here the first one), M31 (the squash), M35. Control: the neuron.
STEPVIS['5:b10'] = n => {
  if (!R2_M) return R2_none();
  const C_ = R2_C, M = R2_M, K = R2_K, N = R2_N, CMP = (R2_D.cmp || {}).b10 || [false, 0];
  const P = stepPanel(['dbndiff, branch 1', 'dbnvar_inv'], 'Point at a bar to read it.', k => pl.go(k));
  P.zero = true;
  const T = R2_T(P), src = R2_map(P, ['C', '…', 'bndiff · bnvar_inv', 'bnraw', 'hpreact', '…', 'loss'], 'bndiff · bnvar_inv');
  let j = 0, ownVI = null;
  const heads = R2_heads(P, [
    [['bnraw = bndiff * bnvar_inv', C_.W], ['  # 32×64, 1×64', C_.D]],
    [['dbndiff', C_.Y], [' = bnvar_inv * ', C_.W], ['dbnraw', C_.B], ['  # branch 1 of 2', C_.D]],
    [['dbnvar_inv', C_.Y], [' = (bndiff * dbnraw)', C_.W], ['.sum(0', C_.Y], [', keepdim=True)', C_.W]]]);
  const G = R2_graph(P);
  const SX0 = -6.6, SX1 = 1.0, BASE = -1.75, HALF = 1.2;
  const st = R2_stack(P, SX0, SX1, BASE, HALF, 's');
  const colT = T('', SX0, 0.2, 24, C_.G, 'start');
  const keyG = R2_key(P, SX0, -3.35, [['branch 1', C_.Y], ['autograd', C_.W, 1]]), keyB = keyG.querySelector('rect'), keyW = keyG.querySelector('text');
  const cmpT = T('', SX1, 0.2, 24, C_.R, 'end');
  // right: bndiff * dbnraw enters at line 2 and squashes into the dbnvar_inv row
  const GX = 1.75, GW = 4.3, GT = 0.05, GRH = 0.066;
  const rightG = P.group();
  const gP = R2_grid(P, GX, GT, N, K, GW / K, GRH, 'pv', rightG); gP.set((r, c) => M.pvi[r][c], R2_max(M.pvi));
  const pT = T('bndiff * dbnraw', GX, GT + 0.6, 26, C_.G, 'start', rightG);
  R2_dots(P, gP, rightG); R2_br32(P, gP, rightG);
  SP.brace(P, GX + GW + 0.36, GT + 0.06, GX, GT + 0.06, '64', {parent: rightG, fs: 26, gap: 0.1, depth: 0.16});
  const RT = -2.6, row = R2_grid(P, GX, RT, 1, K, GW / K, 0.28, 'vi'), rowT = T('', GX, RT - 0.55, 28, C_.Y);
  const numR = R2_nums(P, GX, RT - 1.0, 4, 1.02), rowN = T('', GX, RT - 1.0, 22, C_.R);
  const rowD = R2_dots(P, row);
  let rhs1 = null;   // the owner's line 1 when it is not bnvar_inv * dbnraw: no check tests line 1, so the panel reads the line
  const sumT = T('Σ 32 rows', GX + GW / 2, RT + 0.2 + 0.42 - 0.18, 26, C_.Y, 'middle');
  const squash = R2_bars(P, K), boxP = R2_colBox(P, gP), boxR = R2_colBox(P, row);
  const vVI = () => ownVI || M.dbnvar_inv;
  function frame(k, mv, t) {
    const at = R2_A(k, mv, t);
    R2_head(heads, k, mv, t);
    // the graph: dbnraw is known from b9; line 1 runs the short edge, line 2 the last edge of the long path
    const e1 = at(1, 0), e2 = at(2, 0);
    G.set('short', e1, k === 2 ? C_.B : C_.Y); G.set('raw', e2);
    G.node('bnraw', C_.B, 'dbnraw'); G.node('bndiff', e1 >= 1 ? (k === 2 ? C_.B : C_.Y) : C_.G, e1 >= 1 ? 'dbndiff 1 of 2' : ''); G.node('bnvar_inv', e2 >= 1 ? C_.Y : C_.G, e2 >= 1 ? 'dbnvar_inv' : '');
    // the bars of neuron j: step 0 dbnraw (blue, from b9); line 1 scales it by bnvar_inv into branch 1 (yellow);
    // autograd's outline shows what is still missing
    const dr = R2_col(M.dbnraw, j), b1 = R2_col(M.br1, j), tr = R2_col(M.dbndiff, j), e = at(1, 1);
    st.set(dr.map((v, r) => SP.mix(v, b1[r], e)), b1.map(() => 0), tr, 1, 0, true, at(1, 1, [0, 0.5]), k === 1 ? (rhs1 ? C_.R : C_.Y) : C_.B);
    const dimL = k === 2 ? SP.mix(1, 0.4, at(2, 1)) : 1;
    SP.fade(st.g, dimL);
    const sh = R2_shape(n, 'b10', 'dbndiff');
    colT.textContent = !k ? 'dbnraw[:, ' + j + '], from b9' : rhs1 ? 'yours: ' + rhs1 + ' ≠ bnvar_inv * dbnraw' : 'dbndiff[:, ' + j + ']' + (sh ? '  yours ' + sh : '');
    colT.setAttribute('fill', k && (rhs1 || (sh && sh !== '(32, 64)')) ? C_.R : k ? C_.G : C_.B); SP.fade(colT, dimL);
    SP.fade(keyG, at(1, 2) * dimL);
    // the step's checks test only dbnvar_inv, so this is the reference run's cmp of branch 1, as in the video
    cmpT.textContent = 'cmp: ' + (CMP[0] ? 'True' : 'False') + ', maxdiff ' + R2_e(CMP[1]); SP.fade(cmpT, at(1, 2) * dimL);
    // line 2: the product grid enters, hold, it squashes into the row
    const p2 = at(2, 1), s2 = at(2, 2), m = R2_max(vVI());
    SP.fade(rightG, k === 2 ? p2 * (1 - 0.8 * s2) : 0); gP.g.style.pointerEvents = k === 2 && p2 > 0 ? '' : 'none';
    squash({x0: GX, top: GT, cw: GW / K, h: N * GRH}, {x0: GX, top: RT, cw: GW / K, h: 0.28}, s2, vVI(), m, k === 2 && mv === 2 && s2 < 1 ? 1 : 0);
    const sh2 = R2_shape(n, 'b10', 'dbnvar_inv'), off = sh2 && sh2 !== '(1, 64)', rr = at(2, 2, [0.9, 1]), l2 = at(2, 3);
    row.set((r, c) => vVI()[c], m); R2_op(row.g, rr * (off ? 0.2 : 1)); SP.fade(rowD, rr);
    rowN.textContent = off ? 'yours ' + sh2 + ': the row drawn is the reference' : ''; SP.fade(rowN, l2);
    SP.fade(sumT, at(2, 2, [0, 0.2]) * (1 - 0.0 * s2));
    R2_tag(rowT, n, 'b10', 'dbnvar_inv', '(1, 64)', 0); SP.fade(rowT, l2);
    numR.set(vVI()); SP.fade(numR.g, off ? 0 : l2);
    boxP(j, k === 2 ? p2 * (1 - s2) : 0); boxR(j, rr);
    R2_own(src, n, 'b10', ['dbnvar_inv']);
    if (rhs1 && R2_chk(n, 'b10', 0)) { src.textContent = 'your run: line 1 not checked'; src.setAttribute('fill', C_.W); }
    keyB.setAttribute('fill', rhs1 ? C_.R : C_.Y); keyW.setAttribute('fill', rhs1 ? C_.R : C_.Y);
  }
  const pl = R2_plays(P, frame, {1: [[900, 0], [1000, 1], [500, 2]], 2: [[800, 0], [700, 1], [1100, 2], [500, 3]]});
  const nb = R2_neuron(P, i => { j = i; pl.rest(); P.say('Neuron ' + j + ': branch 1 ends short of autograd in most rows.'); });
  R2_read(P, {
    s: [r => 'row ' + r + ': branch 1 ' + R2_g(M.br1[r][j]) + ', autograd', r => M.dbndiff[r][j]],
    pv: [(r, c) => 'bndiff * dbnraw [' + r + ', ' + c + ']', (r, c) => M.pvi[r][c]],
    vi: [(r, c) => 'dbnvar_inv[0, ' + c + ']' + (ownVI ? ', yours' : ''), (r, c) => vVI()[c]]},
    (c, key) => { if (key === 'pv' || key === 'vi') { j = c; nb.to(c); pl.rest(); } });
  function read() { const v = R2_vals(n, 'b10', 'dbnvar_inv'); ownVI = v && v.length === 64 ? v.slice(0, K) : null; }
  R2_watch(P, lines => {
    const l = lines.find(x => /\bdbndiff\s*=(?!=)/.test(x)), r = l ? l.split('=').slice(1).join('=').trim() : '', c = r.replace(/[\s()]/g, '');
    const w = l && c !== 'bnvar_inv*dbnraw' && c !== 'dbnraw*bnvar_inv' ? (r.length > 24 ? r.slice(0, 23) + '…' : r) : null;
    if (w !== rhs1) {
      rhs1 = w;
      R2_set(heads[1].firstChild, w ? [['dbndiff', C_.Y], [' = ', C_.W], [w, C_.R], ['  # branch 1 of 2', C_.D]] : [['dbndiff', C_.Y], [' = bnvar_inv * ', C_.W], ['dbnraw', C_.B], ['  # branch 1 of 2', C_.D]]);
      pl.rest();
    }
  });
  read(); P.press(0); pl.rest();
  LIVE_UPD.push(() => { read(); pl.rest(); });
  return P.box;
};
UNLOCK['5:b10'] = {beats: [
  [/\bdbndiff\s*=.*\b(bnvar_inv|dbnraw)\b/],
  [/\bdbnvar_inv\s*=.*\b(bndiff|dbnraw)\b/]],
  show: ['dbndiff = bnvar_inv * dbnraw', 'dbnvar_inv = (bndiff * dbnraw).sum(0, keepdim=True)'],
  checks: [2]};


// ---------- b11 · dbnvar: the power rule (1:04:11) ----------
// Idea: for x to the power -0.5, bring the exponent down and lower it by one: -0.5 * x**-1.5. The 1e-5 has slope 1.
// The step is cell by cell, so no sum: dbnvar has the shape of bnvar, 1 x 64.
// Quote: "we bring down the exponent so negative 0.5 times" (1:04:25).
// Picture: the curve bnvar_inv = (bnvar + 1e-5)**-0.5 with the 64 neurons as dots on it. The line draws the tangent
// at one neuron: its slope, times dbnvar_inv, is dbnvar. A small variance gives a steep slope. Right: all 64 dbnvar.
// Moves: axis and curve, then point, then readout. Tangent, hold, the 3 numbers, hold, the bars turn into dbnvar.
// Control: drag along the curve to pick a neuron.
STEPVIS['5:b11'] = n => {
  if (!R2_M) return R2_none();
  const C_ = R2_C, D = R2_D, V = D.bnvar || [], VI = D.dbnvar_inv || [], DV = D.dbnvar || [];
  const P = stepPanel(['dbnvar'], 'Drag along the curve to pick a neuron.', k => pl.go(k));
  P.zero = true;
  const T = R2_T(P), src = R2_map(P, ['C', '…', 'bndiff2', 'bnvar', 'bnvar_inv', '…', 'loss'], 'bnvar');
  let j = V.indexOf(Math.min(...V)), own = null;
  const heads = R2_heads(P, [
    [['bnvar_inv = (bnvar + 1e-5)**-0.5', C_.W], ['  # 1×64', C_.D]],
    [['dbnvar', C_.Y], [' = (', C_.W], ['-0.5', C_.Y], ['*(bnvar + 1e-5)**', C_.W], ['-1.5', C_.Y], [') * ', C_.W], ['dbnvar_inv', C_.B]]]);
  const X0 = -6.0, X1 = 0.6, Y0 = -3.0, Y1 = 2.6, XM = 5.6, YM = 1.8;
  const px = v => X0 + v / XM * (X1 - X0), py = v => Y0 + v / YM * (Y1 - Y0), f = x => (x + 1e-5) ** -0.5, df = x => -0.5 * (x + 1e-5) ** -1.5;
  R2_lineEl(P, {x1: X0, x2: X1, y1: -Y0, y2: -Y0, stroke: C_.D});
  R2_lineEl(P, {x1: X0, x2: X0, y1: -Y0, y2: -Y1, stroke: C_.D});
  [0, 1, 2, 3, 4, 5].forEach(v => T(String(v), px(v), Y0 - 0.27, 22, C_.D, 'middle'));
  [0.5, 1, 1.5].forEach(v => T(String(v), X0 - 0.12, py(v), 22, C_.D, 'end'));
  T('bnvar', X1, Y0 + 0.28, 26, C_.G, 'end');
  T('bnvar_inv', X0 + 3.1, Y1 - 0.05, 26, C_.G, 'start');   // right of the steep end, clear of its tangent and its slope tag
  let d = ''; for (let x = 0.31; x <= XM + 1e-9; x += 0.02) d += (d ? 'L' : 'M') + px(x).toFixed(3) + ' ' + (-py(f(x))).toFixed(3);
  P.el('path', {d, fill: 'none', stroke: C_.W, 'stroke-width': 0.03});
  const dots = V.map(v => P.el('circle', {cx: px(v), cy: -py(f(v)), r: 0.055, fill: C_.B, 'fill-opacity': 0.6}));
  const tan = R2_lineEl(P, {stroke: C_.Y, 'stroke-width': 0.04}), tanR = R2_lineEl(P, {stroke: C_.R, 'stroke-width': 0.035, 'stroke-dasharray': '0.08 0.05'});
  // a tangent of fixed length in panel units, through (x, y) with slope s in data units
  const tline = (l, x, y, s, len) => { const a = Math.atan(s * ((Y1 - Y0) / YM) / ((X1 - X0) / XM)), dx = Math.cos(a) * len, dy = Math.sin(a) * len; R2_seg(l, px(x) - dx, py(y) - dy, px(x) + dx, py(y) + dy); };
  const dot = P.el('circle', {r: 0.1, fill: C_.Y});
  const slT = T('', 0, 0, 26, C_.Y, 'start');
  // right: the numbers of the picked neuron, then all 64 dbnvar
  const RX = 1.5, nT = T('', RX, 2.5, 26, C_.G, 'start');
  const L = [R2_lineS(P, [], RX, 1.85, 32), R2_lineS(P, [], RX, 1.2, 32), R2_lineS(P, [], RX, 0.55, 32)];
  const BX0 = 1.5, BX1 = 6.7, BB = -1.75, BH = 0.95, bw = (BX1 - BX0) / 64;
  R2_lineEl(P, {x1: BX0, x2: BX1, y1: -BB, y2: -BB, stroke: C_.D});
  const bars = V.map((_, c) => { const x = R2_rect(P, BX0 + c * bw + 0.008, BB, bw - 0.016, 0, {}); x.dataset.c = 'dv:0:' + c; return x; });
  const barT = T('', BX0, BB - BH - 0.4, 26, C_.Y, 'start'), barN = T('', 0, 0, 24, C_.W, 'middle');
  const vDV = () => own || DV;
  function frame(k, mv, t) {
    const at = R2_A(k, mv, t), x = V[j], y = f(x), s = df(x), e1 = at(1, 0);
    R2_head(heads, k, mv, t);
    dots.forEach((c, i) => c.setAttribute('fill-opacity', i === j ? 0 : 0.6));
    dot.setAttribute('cx', px(x)); dot.setAttribute('cy', -py(y));
    tline(tan, x, y, s, 0.85 * e1); tan.setAttribute('opacity', e1 > 0 ? 1 : 0);
    // a run whose dbnvar is not slope × dbnvar_inv: the slope it implies, as a red dashed tangent
    const dv0 = vDV()[j], off = own && Math.abs(dv0 - DV[j]) > 1e-6 + 1e-3 * Math.abs(DV[j]), sy = dv0 / VI[j];
    if (off) tline(tanR, x, y, sy, 0.85 * e1); tanR.setAttribute('opacity', off && e1 > 0 ? 1 : 0);
    slT.setAttribute('x', px(x) + 0.22); slT.setAttribute('y', -(py(y) + 0.3)); slT.textContent = 'slope ' + R2_e(s); slT.setAttribute('opacity', at(1, 0, [0.6, 1]));
    nT.textContent = 'neuron ' + j + ', bnvar ' + x.toFixed(2);
    const dv = vDV()[j];
    R2_set(L[0], off ? [[R2_e(sy), C_.R], ['  yours, curve ' + R2_e(s), C_.D]] : [[R2_e(s), C_.Y], ['  slope', C_.D]]); L[0].setAttribute('opacity', at(1, 1, [0, 0.4]));
    R2_set(L[1], [['× ' + R2_e(VI[j]), C_.B], ['  dbnvar_inv', C_.D]]);
    R2_set(L[2], [['= ' + R2_e(dv), C_.Y], ['  dbnvar' + (own ? ', yours' : ''), C_.D]]); L[2].setAttribute('opacity', at(1, 1, [0.6, 1]));
    // step 0: the 64 dbnvar_inv (blue, from b10); the line turns them into the 64 dbnvar (yellow)
    const e3 = at(1, 2), vals = VI.map((v, c) => SP.mix(v, vDV()[c], e3)), m = Math.max(1e-12, ...vals.map(Math.abs));
    bars.forEach((r, c) => { const v = vals[c]; r.setAttribute('y', -Math.max(BB, BB + v / m * BH)); r.setAttribute('height', Math.abs(v / m * BH)); r.setAttribute('fill', e3 > 0.5 ? C_.Y : C_.B); r.setAttribute('stroke', c === j ? C_.W : 'none'); r.setAttribute('stroke-width', 0.03); });
    // the picked neuron's number, at its bar
    const bx = Math.min(BX1 - 0.45, Math.max(BX0 + 0.45, BX0 + (j + 0.5) * bw));
    barN.setAttribute('x', bx); barN.setAttribute('y', -(BB + BH + 0.3)); barN.textContent = R2_e(vals[j], true);
    if (e3 > 0.5) R2_tag(barT, n, 'b11', 'dbnvar', '(1, 64)', 0); else { barT.textContent = 'dbnvar_inv (1, 64), from b10'; barT.setAttribute('fill', C_.B); }
    R2_own(src, n, 'b11', ['dbnvar']);
  }
  const pl = R2_plays(P, frame, {1: [[1000, 0], [1000, 1], [1000, 2]]});
  const pick = ev => { const [x] = R2_xy(P, ev); if (x > X1 + 0.3) return; const v = (x - X0) / (X1 - X0) * XM; let b = 0; V.forEach((u, i) => { if (Math.abs(u - v) < Math.abs(V[b] - v)) b = i; }); j = b; pl.rest(); P.say('Neuron ' + j + ': bnvar <em>' + V[j].toFixed(3) + '</em>, slope <em>' + R2_g(df(V[j])) + '</em>'); };
  let drag = false;
  P.svg.addEventListener('pointerdown', ev => { drag = true; pick(ev); });
  P.svg.addEventListener('pointermove', ev => { if (drag) pick(ev); });
  addEventListener('pointerup', () => { drag = false; });
  R2_read(P, {dv: [(r, c) => 'dbnvar[0, ' + c + ']' + (own ? ', yours' : ''), (r, c) => vDV()[c]]});
  function read() { const v = R2_vals(n, 'b11', 'dbnvar'); own = v && v.length === 64 ? v : null; }
  read(); P.press(0); pl.rest();
  LIVE_UPD.push(() => { read(); pl.rest(); });
  return P.box;
};
UNLOCK['5:b11'] = {beats: [[/\bdbnvar\s*=.*\b(bnvar|dbnvar_inv)\b/]], show: ['dbnvar = (-0.5*(bnvar + 1e-5)**-1.5) * dbnvar_inv'], checks: [1]};


// ---------- b12 · dbndiff2: the sum with 1/(n-1) (1:09:03) ----------
// Idea: a sum in the forward pass is a copy in the backward pass. bnvar summed bndiff2 down the 32 rows, so the 1 x 64
// row dbnvar is copied down all 32 rows, each copy times 1/(n-1). Every row of dbndiff2 is the same row.
// Quote: "anytime you have a sum in the forward pass that turns into a replication" (1:09:40).
// Picture: the dbnvar row on top of the 32 x 64 grid. The line stretches the row down the rows, hold, the stripes stay
// (every row the same), hold, cmp. "forward" plays the other direction: bndiff2 squashes up into bnvar. 1/(n-1) is
// Bessel's correction: the 1/n button shows what cmp says then.
// Moves: M29 (the forward ghost), M31 (sum one way, copy the other), M26 (the row blue, the result yellow).
// Controls: forward / backward, 1/(n−1) / 1/n, the neuron.
STEPVIS['5:b12'] = n => {
  if (!R2_M) return R2_none();
  const C_ = R2_C, M = R2_M, K = R2_K, N = R2_N, CMP = (R2_D.cmp || {}).b12n || [false, 0];
  const P = stepPanel(['dbndiff2'], 'Click a cell to pick a neuron.', k => pl.go(k));
  P.zero = true;
  const T = R2_T(P), src = R2_map(P, ['C', '…', 'bndiff', 'bndiff2', 'bnvar', '…', 'loss'], 'bndiff2');
  let j = 0, fwd = 0, bes = 0, typed = 0;   // fwd: 1 while the forward squash shows; bes: 1 for 1/n; typed: 1 when the owner's line has 1/n
  const heads = R2_heads(P, [
    [['bnvar = 1/(n-1)*(bndiff2).sum(0, keepdim=True)', C_.W]],
    [['dbndiff2', C_.Y], [' = ', C_.W], ['(1.0/(n-1))', C_.Y], ['*torch.ones_like(bndiff2) * ', C_.W], ['dbnvar', C_.B]],
    [['dbndiff2', C_.Y], [' = ', C_.W], ['(1.0/n)', C_.R], ['*torch.ones_like(bndiff2) * ', C_.W], ['dbnvar', C_.B]]]);
  const X0 = -6.6, W = 5.2, CW = W / K, RT = 2.42, GT = 1.75, RH = 0.125;
  const row = R2_grid(P, X0, RT, 1, K, CW, 0.3, 'dv'), grid = R2_grid(P, X0, GT, N, K, CW, RH, 'd2');
  const ghost = R2_grid(P, X0, GT, N, K, CW, RH, 'b2'); ghost.set((r, c) => M.bndiff2[r][c], R2_max(M.bndiff2));
  R2_dots(P, row); R2_dots(P, grid); R2_br64(P, grid); R2_br32(P, grid);
  const rowT = T('', X0 + W + 0.45, RT - 0.15, 28, C_.B, 'start'), gridT = T('', X0, GT - N * RH - 0.9, 28, C_.Y, 'start');
  const ghT = T('', X0 + W / 2, GT - N * RH / 2, 28, C_.G, 'middle');
  const bars = R2_bars(P, K), boxR = R2_colBox(P, row), boxG = R2_colBox(P, grid);
  const RX = 0.75, nT = T('', RX, 1.45, 26, C_.G, 'start');
  const L = [R2_lineS(P, [], RX, 0.8, 34), R2_lineS(P, [], RX, 0.1, 34), R2_lineS(P, [], RX, -0.6, 34)];
  const cmpT = T('', RX, -1.45, 30, C_.N, 'start');
  const div = () => bes ? N : N - 1;
  function frame(k, mv, t) {
    const at = R2_A(k, mv, t), dv = M.dbnvar, s = 1 / div(), mD = R2_max(dv), mB = R2_max(M.bnvar);
    R2_head(heads, fwd ? 0 : k && bes ? 2 : k, fwd ? R2_REST : mv, t);
    if (fwd) {   // the forward pass: bndiff2 squashes up into bnvar (t runs the squash)
      R2_op(ghost.g, 1 - 0.8 * SP.part([0.3, 0.9], t)); R2_op(grid.g, 0);
      bars({x0: X0, top: GT, cw: CW, h: N * RH}, {x0: X0, top: RT, cw: CW, h: 0.3}, SP.part([0.3, 0.9], t), M.bnvar, mB, t > 0.3 && t < 0.9 ? 1 : 0);
      row.set((r, c) => M.bnvar[c], mB); R2_op(row.g, SP.part([0.85, 1], t));
      rowT.textContent = 'bnvar (1, 64)'; rowT.setAttribute('fill', C_.G);
      gridT.textContent = 'bndiff2 (32, 64)'; gridT.setAttribute('fill', C_.G); SP.fade(gridT, 1);
      ghT.textContent = 'Σ 32 rows, × 1/' + div();
      L.concat([cmpT]).forEach(x => SP.fade(x, 0)); nT.textContent = 'forward';
      boxR(j, 0); boxG(j, 0); R2_own(src, n, 'b12', ['dbndiff2'], bes !== typed);
      return;
    }
    // the backward pass: the forward ghost fades; the dbnvar row (blue, from b11) stretches down the rows, hold, each copy is times 1/(n-1)
    const e = at(1, 0), f = at(1, 1);
    R2_op(ghost.g, k ? 0.28 * (1 - e) : 0.28);
    row.set((r, c) => dv[c], mD); R2_op(row.g, 1);
    rowT.textContent = 'dbnvar (1, 64)'; rowT.setAttribute('fill', C_.B);
    ghT.textContent = k ? '' : 'forward: Σ 32 rows';
    bars({x0: X0, top: RT, cw: CW, h: 0.3}, {x0: X0, top: GT, cw: CW, h: N * RH}, e, dv, mD, k === 1 && (mv === 0 || mv === 1) ? 1 - f : 0);
    grid.set((r, c) => dv[c] * s, mD / (N - 1)); R2_op(grid.g, f);
    R2_tag(gridT, n, 'b12', 'dbndiff2', '(32, 64)', bes !== typed ? null : 0, bes ? C_.R : C_.Y); SP.fade(gridT, 1);
    if (!k) { gridT.textContent = 'bndiff2 (32, 64)'; gridT.setAttribute('fill', C_.D); }
    nT.textContent = 'neuron ' + j;
    R2_set(L[0], [[R2_e(dv[j]), C_.B], ['  dbnvar', C_.D]]); SP.fade(L[0], 1);
    R2_set(L[1], [['× 1/' + div(), C_.Y], [bes ? '  1/n' : '  1/(n−1)', C_.D]]); SP.fade(L[1], at(1, 1, [0, 0.5]));
    R2_set(L[2], [['= ' + R2_e(dv[j] * s), C_.Y], ['  in all 32 rows', C_.D]]); SP.fade(L[2], at(1, 1, [0.5, 1]));
    const ok = bes ? false : bes !== typed ? null : R2_chk(n, 'b12', 0);
    cmpT.textContent = bes ? 'cmp: False, maxdiff ' + R2_e(CMP[1]) : 'cmp: ' + (ok === false ? 'False' : 'True');
    cmpT.setAttribute('fill', bes || ok === false ? C_.R : C_.N); SP.fade(cmpT, at(1, 2));
    boxR(j, 1); boxG(j, f);
    R2_own(src, n, 'b12', ['dbndiff2'], bes !== typed);
  }
  const pl = R2_plays(P, frame, {1: [[1200, 0], [900, 1], [500, 2]]});
  const go = pl.go; pl.go = k => { fwd = 0; fb.to(0); go(k); };
  const fb = R2_cycle(P, ['backward', 'forward'], 0, i => { fwd = i; if (i) P.tween(2000, t => frame(P.at, R2_REST, t)); else go(P.at); });
  const bb = R2_cycle(P, ['1/(n−1)', '1/n'], 0, i => { bes = i; if (!fwd) pl.rest(); P.say(i ? 'With 1/n the numbers are 3% too small: cmp says False.' : 'Bessel’s correction: the forward pass divides by n−1.'); });
  const nb = R2_neuron(P, i => { j = i; pl.rest(); });
  R2_read(P, {
    dv: [(r, c) => (fwd ? 'bnvar' : 'dbnvar') + '[0, ' + c + ']', (r, c) => fwd ? M.bnvar[c] : M.dbnvar[c]],
    d2: [(r, c) => 'dbndiff2[' + r + ', ' + c + ']', (r, c) => M.dbnvar[c] / div()],
    b2: [(r, c) => 'bndiff2[' + r + ', ' + c + ']', (r, c) => M.bndiff2[r][c]]},
    c => { j = c; nb.to(c); pl.rest(); });
  // a typed 1/n draws the 1/n picture, as the button does
  R2_watch(P, lines => {
    const l = lines.find(x => /\bdbndiff2\s*=/.test(x)), rhs = l ? l.split('=').slice(1).join('=') : '';
    const t = l && !/\bn\s*-\s*1\b|\b31\b/.test(rhs) && /\bn\b|\b32\b|\bbatch_size\b/.test(rhs) ? 1 : 0;
    if (t !== typed) { typed = bes = t; bb.to(t); if (!fwd) pl.rest(); }
  });
  P.press(0); pl.rest();
  LIVE_UPD.push(() => { pl.rest(); });
  return P.box;
};
UNLOCK['5:b12'] = {beats: [[/\bdbndiff2\s*=.*\bdbnvar\b/]], show: ['dbndiff2 = (1.0/(n-1))*torch.ones_like(bndiff2) * dbnvar'], checks: [1]};


// ---------- b13 · dbndiff: the second branch, through the square (1:12:52) ----------
// Idea: the slope of x squared is 2x. That gives the second branch of dbndiff. Both branches arrive at the same tensor,
// so they add: +=. Now cmp says True.
// Quote: "if this is x squared then the derivative of this is 2x" (1:12:59).
// Picture: the graph of b10. The line runs the gradient back from bndiff2 to bndiff; hold; branch 2 (gold) stacks on
// the tips of branch 1 (blue) until each bar fills autograd's dashed outline; hold; cmp turns True. "=" in place of "+=" drops branch 1.
// Moves: M25 (two arrows add, tip to tail), M26 (blue branch 1 and gold branch 2 in the code and the bars).
// Controls: += / =, the neuron.
STEPVIS['5:b13'] = n => {
  if (!R2_M) return R2_none();
  const C_ = R2_C, M = R2_M, D = R2_D.cmp || {}, B10 = D.b10 || [false, 0], EQ = D.b13eq || [false, 0];
  const P = stepPanel(['dbndiff +='], 'Point at a bar to read it.', k => pl.go(k));
  P.zero = true;
  const T = R2_T(P), src = R2_map(P, ['C', '…', 'bnmeani', 'bndiff', 'bndiff2', '…', 'loss'], 'bndiff');
  let j = 0, eq = 0, typed = 0;   // eq: the "=" picture; typed: the owner's line uses =
  const heads = R2_heads(P, [
    [['bndiff2 = bndiff**2', C_.W], ['  # dbndiff holds branch 1', C_.D]],
    [['dbndiff', C_.Y], [' += ', C_.Y], ['(2*bndiff) * dbndiff2', C_.O]],
    [['dbndiff', C_.Y], [' = ', C_.R], ['(2*bndiff) * dbndiff2', C_.O]]]);
  const G = R2_graph(P);
  const SX0 = -6.5, SX1 = 6.6, BASE = -0.95, HALF = 0.72;
  const st = R2_stack(P, SX0, SX1, BASE, HALF, 's');
  const ins = R2_inset(P, SX0, SX1, -2.75, 0.42, 's', 'branch 2');
  const colT = T('', SX0, 0.2, 24, C_.G, 'start');
  R2_key(P, SX0, -3.55, [['branch 1', C_.B], ['branch 2', C_.O], ['autograd', C_.W, 1]]);
  const cmpT = T('', SX1, 0.2, 26, C_.R, 'end');
  function frame(k, mv, t) {
    const at = R2_A(k, mv, t), e = at(1, 0), g = at(1, 1);
    R2_head(heads, k && eq ? 2 : k, mv, t);
    // known gradients: blue; this line's: yellow
    G.set('short', 1, C_.B); G.set('raw', 1, C_.B); G.set('vi', 1, C_.B); G.set('v', 1, C_.B); G.set('d2', e);
    G.node('bnraw', C_.B, 'dbnraw'); G.node('bnvar_inv', C_.B, 'dbnvar_inv'); G.node('bnvar', C_.B, 'dbnvar'); G.node('bndiff2', C_.B, 'dbndiff2');
    G.node('bndiff', e >= 1 ? C_.Y : C_.B, e >= 1 ? (eq ? 'dbndiff 1 of 2' : 'dbndiff 2 of 2') : 'dbndiff 1 of 2');
    const b1 = R2_col(M.br1, j), b2 = R2_col(M.br2, j), tr = R2_col(M.dbndiff, j);
    const u = st.set(b1, b2, tr, eq ? 1 - g : 1, g, !eq, 1);
    ins.set(b2, g, u); R2_op(ins.g, k ? at(1, 1, [0, 0.3]) : 0);   // branch 2 is a few % of branch 1: drawn alone, zoomed
    colT.textContent = 'dbndiff[:, ' + j + '], 32 rows';
    const own = eq !== typed ? null : R2_chk(n, 'b13', 0), done = k && at(1, 2) > 0;
    cmpT.textContent = !done ? 'cmp: ' + (B10[0] ? 'True' : 'False') + ', maxdiff ' + R2_e(B10[1]) : eq ? 'cmp: False, maxdiff ' + R2_e(EQ[1]) : 'cmp: ' + (own === false ? 'False' : 'True');
    cmpT.setAttribute('fill', !done || eq || own === false ? C_.R : C_.N);
    R2_own(src, n, 'b13', ['dbndiff'], eq !== typed);
  }
  const pl = R2_plays(P, frame, {1: [[800, 0], [1200, 1], [400, 2]]});
  // a typed = draws the = picture, as the button does
  R2_watch(P, lines => {
    const t = lines.some(l => /\bdbndiff\s*=(?!=)/.test(l) && /\bdbndiff2\b/.test(l) && !/=\s*dbndiff\s*\+/.test(l)) ? 1 : 0;
    if (t !== typed) { typed = eq = t; eb.to(t); pl.rest(); }
  });
  const eb = R2_cycle(P, ['+=', '='], 0, i => { eq = i; if (P.at === 1) pl.go(1); else pl.rest(); P.say(i ? 'With = branch 1 is gone.' : 'With += the two branches add.'); });
  R2_neuron(P, i => { j = i; pl.rest(); });
  R2_read(P, {s: [r => 'row ' + r + ': ' + R2_g(M.br1[r][j]) + ' + ' + R2_g(M.br2[r][j]) + ', autograd', r => M.dbndiff[r][j]]});
  P.press(0); pl.rest();
  LIVE_UPD.push(() => { pl.rest(); });
  return P.box;
};
UNLOCK['5:b13'] = {beats: [[/\bdbndiff\s*\+?=.*\bdbndiff2\b/]], show: ['dbndiff += (2*bndiff) * dbndiff2'], checks: [1]};


// ---------- b14 · dhprebn and dbnmeani: through the mean (1:13:55) ----------
// Idea: bndiff = hprebn - bnmeani. The first input gets the gradient as it is (a copy). The copied row bnmeani gets
// minus the gradient, summed down the rows. bnmeani was itself a sum times 1/n, so its gradient is copied back down,
// times 1/n, and adds onto hprebn: the second branch.
// Quote: "the gradient just simply copies it's just a variable assignment" (1:14:45).
// Picture: dbndiff (left) slides over to become dhprebn (line 1). dhprebn dims and the negative of dbndiff squashes into
// the dbnmeani row (line 2). A gold fan runs from the row to all 32 rows; the row stretches back down, times 1/32, onto
// dhprebn; then on the right one neuron's 32 rows, branch 1 (blue) and branch 2 (gold) stacked under autograd's dashed outline (line 3).
// Moves: M31 (copy, sum, copy), M25 (two branches add), M29 (the ghost). Controls: += / =, the neuron.
STEPVIS['5:b14'] = n => {
  if (!R2_M) return R2_none();
  const C_ = R2_C, M = R2_M, K = R2_K, N = R2_N, EQ = (R2_D.cmp || {}).b14eq || [false, 0];
  const P = stepPanel(['clone', 'dbnmeani', 'dhprebn +='], 'Click a cell to pick a neuron.', k => pl.go(k));
  P.zero = true;
  const T = R2_T(P), src = R2_map(P, ['C', '…', 'embcat', 'hprebn · bnmeani', 'bndiff', '…', 'loss'], 'hprebn · bnmeani');
  let j = 0, eq = 0, own = null, typed = 0;   // typed: the owner's line 3 uses =
  const heads = R2_heads(P, [
    [['bndiff = hprebn - bnmeani', C_.W], ['  # 32×64, 1×64', C_.D]],
    [['dhprebn', C_.Y], [' = ', C_.W], ['dbndiff.clone()', C_.B]],
    [['dbnmeani', C_.Y], [' = (-dbndiff)', C_.W], ['.sum(0)', C_.Y]],
    [['dhprebn', C_.Y], [' += ', C_.Y], ['1.0/n * (torch.ones_like(hprebn) * dbnmeani)', C_.O]],
    [['dhprebn', C_.Y], [' = ', C_.R], ['1.0/n * (torch.ones_like(hprebn) * dbnmeani)', C_.O]]]);
  const W = 3.0, CW = W / K, LX = -6.7, MX = -2.95, TOP = 2.35, RH = 0.1, RT = -1.95;
  const vM = () => own || M.dbnmeani, mG = Math.max(R2_max(M.dbndiff), R2_max(M.dhprebn));
  const left = R2_grid(P, LX, TOP, N, K, CW, RH, 'dd'); left.set((r, c) => M.dbndiff[r][c], mG);
  const neg = R2_grid(P, LX, TOP, N, K, CW, RH, 'nd'); neg.set((r, c) => -M.dbndiff[r][c], mG);
  const copy = R2_grid(P, LX, TOP, N, K, CW, RH, null); copy.set((r, c) => M.dbndiff[r][c], mG); copy.g.style.pointerEvents = 'none';
  const mid1 = R2_grid(P, MX, TOP, N, K, CW, RH, 'dd'); mid1.set((r, c) => M.dbndiff[r][c], mG);
  const mid2 = R2_grid(P, MX, TOP, N, K, CW, RH, 'hp'); mid2.set((r, c) => M.dhprebn[r][c], mG);
  const mid3 = R2_grid(P, MX, TOP, N, K, CW, RH, 'eqg');   // with =: only the mean's branch, the same in every row
  const row = R2_grid(P, LX, RT, 1, K, CW, 0.3, 'mi');
  R2_dots(P, left); const rowD = R2_dots(P, row), midC = P.group(); R2_dots(P, mid1, midC); R2_br64(P, mid1, midC); R2_br32(P, mid1, midC);
  const nameL = T('dbndiff', LX, 2.72, 28, C_.B, 'start');
  const midT = T('', MX, 2.72, 28, C_.Y, 'start'), rowT = T('', LX, RT - 0.55, 28, C_.Y, 'start');
  const numR = R2_nums(P, LX, RT - 1.0, 3, 1.02);
  const sumT = T('Σ 32 rows', LX + W / 2, RT + 0.4, 26, C_.Y, 'middle'), backT = T('× 1/32, to all 32 rows', MX - 0.0, RT - 0.15, 26, C_.O, 'start');
  const bars = R2_bars(P, K), boxes = [left, mid2, row].map(G => R2_colBox(P, G));
  // right, line 3 only: neuron j's 32 rows
  const stG = P.group();
  const st = R2_stack(P, 1.75, 6.75, 0.8, 1.05, 's'), ins = R2_inset(P, 1.75, 6.75, -1.55, 0.45, 's', 'mean × 1/32');
  stG.append(st.g); stG.append(ins.g);
  const colT = T('', 1.75, 2.3, 24, C_.G, 'start', stG);
  R2_key(P, 1.75, -2.45, [['copy', C_.B], ['mean × 1/n', C_.O], ['autograd', C_.W, 1]], stG);
  // step 0: where dhprebn will be, an empty frame; line 3: gold lines fan from the dbnmeani cell to every row
  const frame0 = R2_rect(P, MX, TOP + 0.02, W, N * RH + 0.04, {fill: 'none', stroke: C_.D, 'stroke-width': 0.02, 'stroke-dasharray': '0.08 0.06'});
  const fans = [...Array(N)].map(() => R2_lineEl(P, {stroke: C_.O, 'stroke-width': 0.018}));
  const goldBox = R2_rect(P, 0, TOP + 0.03, CW + 0.02, N * RH + 0.06, {fill: 'none', stroke: C_.O, 'stroke-width': 0.04});
  const cmpT = T('', 6.75, 2.72, 26, C_.N, 'end');
  const BOX = (G, h) => ({x0: G.x0, top: G.top, cw: G.cw, h: h || G.h});
  function frame(k, mv, t) {
    const at = R2_A(k, mv, t);
    R2_head(heads, k === 3 && eq ? 4 : k, mv, t);
    // line 1: a copy of dbndiff slides over to dhprebn (the ghost stays)
    const c1 = at(1, 0);
    copy.g.setAttribute('transform', 'translate(' + (MX - LX) * c1 + ',0)'); SP.fade(copy.g, k === 1 && mv === 0 && c1 < 1 ? 1 : 0);
    // line 2: dhprebn dims; the negative of dbndiff enters, hold, it squashes into the dbnmeani row
    const n2 = at(2, 0), s2 = at(2, 1), m = R2_max(vM()), lowL = k >= 2 ? SP.mix(1, 0.45, s2) : 1;
    R2_op(neg.g, k === 2 ? n2 * (1 - s2) : 0);
    R2_op(left.g, (k === 2 ? 1 - n2 * (1 - s2) : 1) * lowL); SP.fade(nameL, lowL);
    // line 3: the fan, hold, the row stretches down onto dhprebn, times 1/n, hold, the stack enters
    const fe = at(3, 0), s3 = at(3, 1), f3 = at(3, 1, [0.5, 1]), g3 = at(3, 2);
    if (k === 2 && mv === 1 && s2 < 1) bars(BOX(neg), BOX(row), s2, vM(), m, 1);
    else if (k === 3 && mv === 1 && f3 < 1) bars(BOX(row), BOX(mid2), s3, vM(), m, 1 - f3);
    else bars(BOX(row), BOX(row), 1, vM(), m, 0);
    const rr = at(2, 1, [0.9, 1]);
    row.set((r, c) => vM()[c], m); R2_op(row.g, rr); SP.fade(rowD, rr);
    SP.fade(sumT, at(2, 1, [0, 0.2])); SP.fade(backT, at(3, 0, [0, 0.4]));
    const x0 = LX + (j + 0.5) * CW, x1 = MX + (j + 0.5) * CW;
    fans.forEach((l, r) => { const y1 = TOP - r * RH - RH / 2; R2_seg(l, x0, RT, SP.mix(x0, x1, fe), SP.mix(RT, y1, fe)); SP.fade(l, k === 3 && fe > 0 ? 1 - 0.6 * g3 : 0); });
    goldBox.setAttribute('x', MX + j * CW - 0.01); SP.fade(goldBox, k === 3 && !eq ? at(3, 1, [0.4, 0.7]) : 0);
    SP.fade(frame0, k ? 0 : 1);
    const lowM = k === 2 ? SP.mix(1, 0.3, n2) : 1, m1 = at(1, 0, [0.8, 1]);
    R2_op(mid1.g, (k === 3 ? 1 - f3 : m1) * lowM); R2_op(mid2.g, eq ? 0 : f3);
    mid3.set((r, c) => vM()[c] / N, R2_max(vM()) / N); R2_op(mid3.g, eq && k === 3 ? f3 : 0);
    SP.fade(midC, lowM);
    R2_tag(midT, n, 'b14', 'dhprebn', '(32, 64)', k >= 3 && eq === typed ? 1 : null, eq && k >= 3 ? C_.R : C_.Y); SP.fade(midT, k === 1 ? at(1, 1) : k ? lowM : 1);
    if (!k) { midT.textContent = 'dhprebn (32, 64)'; midT.setAttribute('fill', C_.D); }
    const l2 = at(2, 2);
    R2_tag(rowT, n, 'b14', 'dbnmeani', ['(64,)', '(1, 64)'], 0); SP.fade(rowT, l2);
    numR.set(vM()); SP.fade(numR.g, l2);
    // right: neuron j's 32 rows; branch 1 is the copy, branch 2 the mean's gradient over n
    const b1 = R2_col(M.dbndiff, j), b2 = b1.map(() => vM()[j] / N), tr = R2_col(M.dhprebn, j);
    const u = st.set(b1, b2, tr, eq && k === 3 ? 1 - g3 : 1, g3, !eq, 1);
    ins.set(b2, g3, u); SP.fade(stG, k === 3 ? at(3, 2, [0, 0.4]) : 0); stG.style.pointerEvents = k === 3 && g3 > 0 ? '' : 'none';   // 1/32 of the mean: drawn alone, zoomed
    colT.textContent = 'dhprebn[:, ' + j + ']';
    const ok = eq !== typed ? null : R2_chk(n, 'b14', 1), done = k === 3 && at(3, 3) > 0;
    cmpT.textContent = !done ? '' : eq ? 'cmp: False, maxdiff ' + R2_e(EQ[1]) : 'cmp: ' + (ok === false ? 'False' : 'True');
    cmpT.setAttribute('fill', eq || ok === false ? C_.R : C_.N);
    boxes[0](j, lowL); boxes[1](j, (k ? at(1, 1) : 0) * lowM); boxes[2](j, rr);
    R2_own(src, n, 'b14', ['dbnmeani', 'dhprebn'], eq !== typed);
  }
  const pl = R2_plays(P, frame, {1: [[1000, 0], [500, 1]], 2: [[700, 0], [1100, 1], [500, 2]], 3: [[1000, 0], [1200, 1], [1100, 2], [400, 3]]});
  // a typed = in line 3 draws the = picture, as the button does
  R2_watch(P, lines => {
    const t = lines.some(l => /\bdhprebn\s*=(?!=)/.test(l) && /\bdbnmeani\b/.test(l) && !/=\s*dhprebn\s*\+/.test(l)) ? 1 : 0;
    if (t !== typed) { typed = eq = t; eb.to(t); pl.rest(); }
  });
  const eb = R2_cycle(P, ['+=', '='], 0, i => { eq = i; if (P.at === 3) pl.go(3); else pl.rest(); P.say(i ? 'With = the copy of line 1 is gone.' : 'With += the two branches add.'); });
  const nb = R2_neuron(P, i => { j = i; pl.rest(); });
  R2_read(P, {
    dd: [(r, c) => 'dbndiff[' + r + ', ' + c + ']', (r, c) => M.dbndiff[r][c]],
    nd: [(r, c) => '-dbndiff[' + r + ', ' + c + ']', (r, c) => -M.dbndiff[r][c]],
    hp: [(r, c) => 'dhprebn[' + r + ', ' + c + ']', (r, c) => M.dhprebn[r][c]],
    mi: [(r, c) => 'dbnmeani[' + c + ']' + (own ? ', yours' : ''), (r, c) => vM()[c]],
    eqg: [(r, c) => 'with =: dhprebn[' + r + ', ' + c + ']', (r, c) => vM()[c] / N],
    s: [r => 'row ' + r + ': ' + R2_g(M.dbndiff[r][j]) + ' + ' + R2_g(vM()[j] / N) + ', autograd', r => M.dhprebn[r][j]]},
    (c, key) => { if (key !== 's') { j = c; nb.to(c); pl.rest(); } });
  function read() { const v = R2_vals(n, 'b14', 'dbnmeani'); own = v && v.length === 64 ? v.slice(0, K) : null; }
  read(); P.press(0); pl.rest();
  LIVE_UPD.push(() => { read(); pl.rest(); });
  return P.box;
};
UNLOCK['5:b14'] = {beats: [
  [/\bdhprebn\s*=\s*(?!dhprebn\b).*\bdbndiff\b/],
  [/\bdbnmeani\s*=.*\bdbndiff\b/],
  [/\bdhprebn\s*(\+=|=\s*dhprebn\s*\+)/, /\bdhprebn\s*=(?!=).*\bdbnmeani\b/]],
  show: ['dhprebn = dbndiff.clone()', 'dbnmeani = (-dbndiff).sum(0)', 'dhprebn += 1.0/n * (torch.ones_like(hprebn) * dbnmeani)'],
  checks: [2, 3]};


// ---------- b15 · dembcat, dW1, db1: the first linear layer (1:18:48) ----------
// Idea: the b7 pattern with new shapes. The gradient has the shape of its tensor; put the other two tensors in the one
// order (and transpose) that gives that shape. The bias was copied down the rows, so it sums.
// Quote: "back propagating through linear layers is fairly easy just by matching the shapes" (1:19:04).
// Picture: each matrix a rectangle drawn to scale, its sizes on its sides. Line 1: 32×64 @ 64×30 = 32×30. Line 2:
// 30×32 @ 32×64 = 30×64. Line 3: the 32×64 box squashes into the row of 64. The inner sizes that must match light up.
// Each finished result shrinks to a small box on a shelf under the picture and stays.
// Moves: M34 (predict the shape, then check), M03 (a box on the matching sides). Control: "drop the .T" shows the
// sides that do not match.
STEPVIS['5:b15'] = n => {
  const C_ = R2_C, DB1 = R2_D.db1 || [];
  const P = stepPanel(['dembcat', 'dW1', 'db1'], 'The sizes on the sides must match.', k => pl.go(k));
  P.zero = true;
  const T = R2_T(P), src = R2_map(P, ['C', 'emb', 'embcat · W1 · b1', 'hprebn', '…', 'loss'], 'embcat · W1 · b1');
  let noT = 0;
  const heads = R2_heads(P, [
    [['hprebn = embcat @ W1 + b1', C_.W], ['  # gradient: ', C_.D], ['dhprebn', C_.B]],
    [['dembcat', C_.Y], [' = ', C_.W], ['dhprebn', C_.B], [' @ W1.T', C_.W]],
    [['dW1', C_.Y], [' = embcat.T @ ', C_.W], ['dhprebn', C_.B]],
    [['db1', C_.Y], [' = ', C_.W], ['dhprebn', C_.B], ['.sum(0)', C_.Y]]]);
  const YC = 0.42;
  // an equation: items are matrices [name, rows, cols, colour] or operators; mark: the sizes that must match, [i, side]
  function eqn(items, bad, U) {
    const g = P.group(), parts = [], ow = it => Math.max(0.6, it.length * 0.17), PAD = 0.5;
    let w = 0; items.forEach(it => { w += typeof it === 'string' ? ow(it) : it[1] ? PAD + it[2] * U + 0.12 : 0.6; });
    let x = -w / 2;
    items.forEach(it => {
      if (typeof it === 'string') { T(it, x + ow(it) / 2, YC, it.length > 2 ? 30 : 38, C_.D, 'middle', g); x += ow(it); return; }
      const [name, r, c, col] = it;
      if (!r) { T(name, x + 0.3, YC, 44, col, 'middle', g); x += 0.6; return; }   // no result: a red ?
      const h = Math.max(r * U, 0.1), top = YC + h / 2, x0 = x + PAD;
      const rc = R2_rect(P, x0, top, c * U, h, {fill: col, 'fill-opacity': 0.18, stroke: col, 'stroke-width': 0.03}, g);
      const nT = T(name, x0 + c * U / 2, h < 0.3 ? YC - 0.38 : YC, 28, col, 'middle', g);
      const rT = T(String(r), x0 - 0.1, YC, 26, C_.G, 'end', g), cT = T(String(c), x0 + c * U / 2, top + 0.24, 26, C_.G, 'middle', g);
      parts.push({rc, rT, cT, nT, x: x0, top, w: c * U, h, col});
      x = x0 + c * U + 0.12;
    });
    // the inner sizes of the matmul: the columns of the first factor and the rows of the second
    if (parts.length >= 2 && items[1] === '@') [parts[0].cT, parts[1].rT].forEach(t => { t.setAttribute('fill', bad ? C_.R : C_.Y); t.setAttribute('font-size', 32 * 0.0115); });
    const note = bad ? T(bad, 0, -1.95, 32, C_.R, 'middle', g) : null;
    return {g, parts, note};
  }
  const U0 = 0.042, U1 = 0.06;
  const S = [
    eqn([['embcat', 32, 30, C_.G], '@', ['W1', 30, 64, C_.G], '+', ['b1', 1, 64, C_.G], '=', ['hprebn', 32, 64, C_.W]], null, U0),
    eqn([['dhprebn', 32, 64, C_.B], '@', ['W1.T', 64, 30, C_.G], '=', ['dembcat', 32, 30, C_.Y]], null, U1),
    eqn([['embcat.T', 30, 32, C_.G], '@', ['dhprebn', 32, 64, C_.B], '=', ['dW1', 30, 64, C_.Y]], null, U1),
    eqn([['dhprebn', 32, 64, C_.B], '.sum(0)', ['db1', 1, 64, C_.Y]], null, U1)];
  const X = [null,
    eqn([['dhprebn', 32, 64, C_.B], '@', ['W1', 30, 64, C_.R], '=', ['?', 0, 0, C_.R]], '64 ≠ 30: no matmul', U1),
    eqn([['embcat', 32, 30, C_.R], '@', ['dhprebn', 32, 64, C_.B], '=', ['?', 0, 0, C_.R]], '30 ≠ 32: no matmul', U1)];
  // the shelf: a finished result, small and dim. Its box shrinks from the equation to the slot.
  const US = 0.018, SY = -2.95, slots = [null, ['dembcat', 32, 30, -6.2], ['dW1', 30, 64, -2.6]];
  const shelf = slots.map((s, i) => {
    if (!s) return null;
    const [name, r, c, x] = s, rc = R2_rect(P, 0, 0, 0, 0, {fill: C_.Y, 'fill-opacity': 0.18, stroke: C_.Y, 'stroke-width': 0.025}), to = {x, top: SY + r * US / 2, w: c * US, h: r * US};
    return {rc, to, t: T(name, x + c * US + 0.14, SY, 28, C_.Y), d: S[i].parts[S[i].parts.length - 1]};
  });
  // the squash of line 3: the box moves onto the row
  const sq = R2_rect(P, 0, 0, 0, 0, {fill: C_.B, 'fill-opacity': 0.5});
  const resT = T('', 0, -1.95, 28, C_.Y, 'middle'), db1T = T('', 0, -2.45, 26, C_.G, 'middle');
  const zeroT = T('≈ 0', 0, 0, 36, C_.Y, 'start');
  const G3 = S[3].parts;
  zeroT.setAttribute('x', G3[1].x + G3[1].w + 0.12); zeroT.setAttribute('y', -YC);
  function frame(k, mv, t) {
    const at = R2_A(k, mv, t);
    R2_head(heads, k, mv, t);
    // the equation before fades (or shrinks to the shelf) in move 0; this beat's equation enters in move 1
    S.forEach((s, i) => { const cur = i === k && !(noT && X[k]), e = !k ? (i ? 0 : 1) : cur ? at(k, 1) : i === k - 1 && mv <= 1 && !(noT && X[i]) ? (i ? 1 - at(k, 0) : 1 - at(k, 1)) : 0; SP.fade(s.g, e); });
    X.forEach((s, i) => s && SP.fade(s.g, i === k && noT ? 1 : 0));
    // the result grows out of its corner once the sides match
    if (k && k < 3 && !(noT && X[k])) { const p = S[k].parts[S[k].parts.length - 1], e = at(k, 2); SP.put(p.rc, [p.x, p.top - p.h * e, p.w * e, p.h * e]); SP.fade(p.nT, at(k, 2, [0.6, 1])); }
    // the shelf: a finished result moves down in move 0 of the next beat, and stays small
    shelf.forEach((s, i) => { if (!s) return; const e = at(i + 1, 0), a = s.d, b = s.to;
      SP.put(s.rc, [SP.mix(a.x, b.x, e), SP.mix(a.top - a.h, b.top - b.h, e), SP.mix(a.w, b.w, e), SP.mix(a.h, b.h, e)]);
      SP.fade(s.rc, k > i && e > 0 ? 1 : 0); SP.fade(s.t, e); });
    // line 3: the box squashes onto the row
    const p0 = G3[0], p1 = G3[1], e3 = at(3, 2);
    SP.put(sq, [SP.mix(p0.x, p1.x, e3), SP.mix(p0.top - p0.h, p1.top - p1.h, e3), SP.mix(p0.w, p1.w, e3), SP.mix(p0.h, p1.h, e3)]); SP.fade(sq, k === 3 && mv === 2 && e3 < 1 ? 1 : 0);
    SP.fade(zeroT, at(3, 3));
    const names = [null, ['dembcat', '(32, 30)', 0], ['dW1', '(30, 64)', 1], ['db1', '(64,)', 2]][k];
    if (names && !(noT && X[k])) { R2_tag(resT, n, 'b15', names[0], names[1], names[2]); SP.fade(resT, at(k, 3)); } else SP.fade(resT, 0);
    // db1: the batchnorm takes the mean out, so b1 gets no gradient
    const own = R2_vals(n, 'b15', 'db1'), v = own && own.length === 64 ? own : DB1, mx = Math.max(0, ...v.map(Math.abs));
    db1T.textContent = 'largest |db1|' + (own ? ', yours: ' + (mx ? R2_e(mx) : '< 1e−5') : ': ' + R2_e(mx));
    SP.fade(db1T, k === 3 ? at(3, 3) : 0);
    R2_own(src, n, 'b15', ['dembcat', 'dW1', 'db1']);
    const chT = (R2_run(n, 'b15') || {}).checks;
    if (chT && chT[3] && !chT[3][1]) { src.textContent = 'your run: db1 wrong, see the checks'; src.setAttribute('fill', R2_C.R); }
  }
  const pl = R2_plays(P, frame, {1: [[600, 1], [900, 2], [400, 3]], 2: [[800, 0], [600, 1], [900, 2], [400, 3]], 3: [[800, 0], [600, 1], [1100, 2], [400, 3]]},
    k => { if (k === 3) P.say('Batchnorm takes the mean out, so db1 is about 0.'); });
  R2_cycle(P, ['with .T', 'drop the .T'], 0, i => { noT = i; pl.rest(); P.say(X[P.at] ? (i ? 'Without the transpose the inner sizes differ.' : 'With the transpose the inner sizes match.') : 'Lines 1 and 2 have a .T to drop.'); });
  P.press(0); pl.rest();
  LIVE_UPD.push(() => { pl.rest(); });
  return P.box;
};
UNLOCK['5:b15'] = {beats: [
  [/\bdembcat\s*=.*\b(dhprebn|W1)\b/],
  [/\bdW1\s*=.*\b(embcat|dhprebn)\b/],
  [/\bdb1\s*=.*\bdhprebn\b/]],
  show: ['dembcat = dhprebn @ W1.T', 'dW1 = embcat.T @ dhprebn', 'db1 = dhprebn.sum(0)'],
  checks: [1, 2, 3, 3]};


// ---------- b16 · demb: back through the view (1:21:11) ----------
// Idea: a view moves no number; it only changes how the same numbers are read. So the backward pass views the
// gradient back in the old shape: one row of 30 is read as 3 rows of 10, one per character.
// Quote: "it's just a logical form of how you interpret the array" (1:21:15).
// Picture: dembcat[r], 30 cells in three runs of 10 (the three characters of Xb[r], each with its own outline colour).
// The line moves each run down into its own row of demb[r], 3 × 10, larger; no cell changes its colour. The ghost of the row
// stays (M29). "cat" plays the forward direction.
// Moves: M29, M37 (one row of the batch; a button picks another). Controls: view / cat, the row.
STEPVIS['5:b16'] = n => {
  const C_ = R2_C, D = R2_D, E = D.dembcat || [], XB = D.Xb || [], NR = Math.floor(E.length / 30) || 1;
  const P = stepPanel(['demb = view'], 'Point at a cell to read it.', k => pl.go(k));
  P.zero = true;
  const T = R2_T(P), src = R2_map(P, ['C', 'emb', 'embcat', 'hprebn', '…', 'loss'], 'emb');
  let r = 0, cat = 0;
  const heads = R2_heads(P, [
    [['embcat = emb.view(emb.shape[0], -1)', C_.W], ['  # 32×3×10 → 32×30', C_.D]],
    [['demb', C_.Y], [' = dembcat.', C_.W], ['view(emb.shape)', C_.Y], ['  # 32×30 → 32×3×10', C_.D]]]);
  const SC = [C_.W, C_.G, C_.D], CA = 0.43, RX = -30 * CA / 2, RY = 2.1, CB = 0.72, BX = -3.0, BY = 0.55, BH = 0.78;
  const ghost = [...Array(30)].map((_, i) => R2_rect(P, RX + i * CA + 0.02, RY, CA - 0.04, CA - 0.04, {fill: 'none', stroke: C_.K, 'stroke-width': 0.015, 'stroke-dasharray': '0.04 0.03'}));
  const cells = [...Array(30)].map((_, i) => { const x = R2_rect(P, 0, 0, CA - 0.04, CA - 0.04, {stroke: SC[Math.floor(i / 10)], 'stroke-width': 0.03}); x.dataset.c = 'e:0:' + i; return x; });
  const chT = [0, 1, 2].map(s => T('', RX + (s * 10 + 5) * CA, RY + 0.26, 28, SC[s], 'middle'));
  const rowT = T('', RX, RY + 0.5, 28, C_.G, 'start');
  SP.brace(P, RX, RY - CA - 0.03, RX + 30 * CA, RY - CA - 0.03, '30', {fs: 26, gap: 0.16, depth: 0.16});
  const blkG = P.group();
  // each row of the block: its letter as a chip, its first number, dots
  const chB = [0, 1, 2].map(s => T('', BX - 0.3, BY - s * BH - CB / 2, 36, SC[s], 'end', blkG));
  const numB = [0, 1, 2].map(s => { const y = BY - s * BH - CB / 2; const t = T('', BX + 10 * CB + 0.18, y, 24, C_.W, 'start', blkG); SP.hdots(P, BX + 10 * CB + 1.52, y, blkG); return t; });
  const blkH = T('', BX - 0.95, BY - BH - CB / 2, 30, C_.Y, 'end', blkG);
  SP.brace(P, BX, BY - 2 * BH - CB - 0.05, BX + 10 * CB, BY - 2 * BH - CB - 0.05, '10', {parent: blkG, fs: 26, gap: 0.16, depth: 0.16});
  const blkT = T('', BX, BY - 2 * BH - CB - 0.8, 28, C_.Y, 'start', blkG);
  const val = i => E[r * 30 + i] || 0;
  const m = () => Math.max(1e-12, ...E.slice(r * 30, r * 30 + 30).map(Math.abs));
  function frame(k, mv, t) {
    const at = R2_A(k, mv, t), e = cat ? 1 - SP.part([0, 0.8], t) : at(1, 0), x = XB[r] || [0, 0, 0];
    R2_head(heads, k, mv, t);
    cells.forEach((c, i) => {
      const s = Math.floor(i / 10), q = i % 10;
      const a = [RX + i * CA + 0.02, RY], b = [BX + q * CB + 0.02, BY - s * BH];
      const w = SP.smooth(Math.min(1, Math.max(0, e * 1.3 - s * 0.15)));   // the three runs leave one after another
      c.setAttribute('x', SP.mix(a[0], b[0], w)); c.setAttribute('y', -SP.mix(a[1], b[1], w));
      const sz = SP.mix(CA, CB, w) - 0.04; c.setAttribute('width', sz); c.setAttribute('height', sz);
      R2_fill(c, val(i), m());
    });
    chT.forEach((c, s) => { c.textContent = R2_ITOS[x[s]]; });
    chB.forEach((c, s) => { c.textContent = R2_ITOS[x[s]]; });
    numB.forEach((c, s) => { const v = val(s * 10); c.textContent = R2_e(v, true); c.setAttribute('fill', SP.vc(v, m())); });
    rowT.textContent = 'dembcat[' + r + ']';
    blkH.textContent = 'demb[' + r + ']'; R2_tag(blkT, n, 'b16', 'demb', '(32, 3, 10)', k ? 0 : null);
    SP.fade(blkG, cat ? (e > 0.95 ? 1 : 0) : at(1, 1));
    R2_own(src, n, 'b16', ['demb']);
  }
  const pl = R2_plays(P, frame, {1: [[1800, 0], [500, 1]]});
  const go = pl.go; pl.go = k => { cat = 0; cb.to(0); go(k); };
  const cb = R2_cycle(P, ['view', 'cat'], 0, i => { cat = i; if (i) P.tween(1800, t => frame(P.at, R2_REST, t)); else go(P.at || 1); });
  R2_cycle(P, [...Array(NR)].map((_, i) => 'row ' + i + ' of 32'), 0, i => { r = i; pl.rest(); });
  R2_read(P, {e: (() => { const f = (a, i) => 'dembcat[' + r + ', ' + i + '] = demb[' + r + ', ' + Math.floor(i / 10) + ', ' + (i % 10) + ']'; return [f, (a, i) => val(i)]; })()});
  P.press(0); pl.rest();
  LIVE_UPD.push(() => { pl.rest(); });
  return P.box;
};
UNLOCK['5:b16'] = {beats: [[/\bdemb\s*=.*\bdembcat\b/]], show: ['demb = dembcat.view(emb.shape)'], checks: [1]};


// ---------- b17 · dC: back through the embedding lookup (1:24:19) ----------
// Idea: in the forward pass each of the 32 × 3 places in Xb plucked one row out of C. Backward, each place sends its
// gradient back into the row it came from. A row plucked many times gets many gradients, and they add.
// Quote: "the gradients that arrive there have to add" (1:24:13).
// Picture: Xb on the left, shortened to rows 0 to 5, dots, row 31 and a brace 32. dC on the right, the whole 27 × 10 with
// row letters, and a tally of arrivals. Line by line: dC starts at zeros; the loops visit every place; ix picks the row;
// += sends all 96 gradients back in 3 groups: the 3 places of row 0 ('a' arrives twice), then every '.' (29), then the rest.
// "=" keeps only the last arrival. Boxes and arrows stay, dimmed. All 96 blocks are drawn; arrows only from the rows shown.
// Moves: M01 (the pluck, reversed), M25 (arrivals add), M35. Controls: += / =; click a row of dC to see its places.
STEPVIS['5:b17'] = n => {
  const C_ = R2_C, D = R2_D, XB = D.Xb || [], DC = D.dC || [], EQ = (D.cmp || {}).b17eq || [false, 0];
  const P = stepPanel(['zeros', 'for k', 'for j', 'ix = Xb[k, j]', 'dC[ix] +='], 'Click a row of dC.', k => pl.go(k));
  P.zero = true;
  const T = R2_T(P), src = R2_map(P, ['C', 'emb', 'embcat', '…', 'loss'], 'C');
  let eq = 0, pick = -1, typed = 0;   // typed: the owner's line uses =
  const heads = R2_heads(P, [
    [['emb = C[Xb]', C_.W], ['  # each place plucks a row of C', C_.D]],
    [['dC = torch.zeros_like(C)', C_.Y], ['  # 27×10', C_.D]],
    [['for k in range(Xb.shape[0]):', C_.Y], ['  # 32 rows', C_.D]],
    [['  for j in range(Xb.shape[1]):', C_.Y], ['  # 3 places', C_.D]],
    [['    ix = Xb[k, j]', C_.Y], ['  # which row of C', C_.D]],
    [['    dC[ix] ', C_.Y], ['+=', C_.Y], [' demb[k, j]', C_.W]],
    [['    dC[ix] ', C_.Y], ['=', C_.R], [' demb[k, j]', C_.W]]]);
  const NP = XB.length * 3, PL = [];   // the places in loop order: [k, j, ix]
  XB.forEach((row, k) => row.forEach((ix, j) => PL.push([k, j, ix])));
  const CNT = [...Array(27)].map((_, c) => PL.filter(p => p[2] === c).length);
  // left: Xb, rows 0 to 5, dots, the last row. A click works on what is drawn.
  const SHOWN = [0, 1, 2, 3, 4, 5, null, 31], XX = -5.75, SW = 0.55, XT = 2.5, XH = 0.52, XR = XX + 3 * SW;
  const sy = k => k <= 5 ? 0 + k : k === 31 ? 7 : 6;   // the line a row k is on, dots for rows 6 to 30
  const ry = i => XT - i * XH;
  const slots = {};
  SHOWN.forEach((k, i) => {
    if (k === null) { [0, 1, 2].forEach(j => SP.vdots(P, XX + (j + 0.5) * SW, ry(i) - XH / 2)); return; }
    XB[k].forEach((ix, j) => {
      const x = R2_rect(P, XX + j * SW + 0.02, ry(i) - 0.02, SW - 0.04, XH - 0.04, {fill: '#171b22', 'stroke-width': 0.03}); x.dataset.c = 'x:' + k + ':' + j; slots[k * 3 + j] = x;
      T(R2_ITOS[ix], XX + j * SW + SW / 2, ry(i) - XH / 2, 28, C_.G, 'middle');
    });
  });
  T('Xb', XX, XT + 0.28, 28, C_.G, 'start');
  SP.brace(P, XX - 0.1, XT, XX - 0.1, ry(8), '32', {fs: 26, gap: 0.24, depth: 0.16});
  const rowBox = R2_rect(P, XX - 0.02, 0, 3 * SW + 0.04, XH, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.035});
  const slotBox = R2_rect(P, 0, 0, SW, XH, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.045});
  // the live value of the loop, then the last k, j and ix after it (the owner's when there is a run)
  const loopT = T('', -6.66, -2.3, 26, C_.G, 'start'), cntT9 = T('', -6.66, -2.95, 34, C_.Y, 'start');
  // right: dC, 27 rows of 10, and the tally of arrivals per row
  const DX = -0.95, DT = 3.02, DH = 0.24, CW = 0.24, TX = 1.6, TW = 0.155;
  const m = Math.max(1e-12, ...DC.map(Math.abs));
  const dcells = [...Array(27)].map((_, c) => [...Array(10)].map((_, q) => { const x = R2_rect(P, DX + q * CW + 0.01, DT - c * DH - 0.01, CW - 0.02, DH - 0.02, {}); x.dataset.c = 'c:' + c + ':' + q; return x; }));
  const dlab = [...Array(27)].map((_, c) => { const x = T(R2_ITOS[c], DX - 0.12, DT - c * DH - DH / 2, 19, C_.G, 'end'); x.style.pointerEvents = ''; x.dataset.c = 'r:' + c + ':0'; return x; });
  const ixBox = R2_rect(P, DX - 0.03, 0, 10 * CW + 0.06, DH + 0.01, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.035});
  const tally = PL.map(([k, j, ix]) => R2_rect(P, 0, DT - ix * DH - 0.045, TW - 0.03, DH - 0.09, {fill: C_.Y, opacity: 0}));
  const order = [...Array(27)].map(() => 0), slotIn = PL.map(p => order[p[2]]++);   // each place's block number on its row
  const cntT = [...Array(27)].map((_, c) => T('', 0, DT - c * DH - DH / 2, 19, C_.G, 'start'));
  const dcT = T('', DX, DT - 27 * DH - 0.27, 26, C_.Y, 'start');
  const numL = T('', 0.95, DT - 27 * DH - 0.27, 22, C_.G, 'start'), nums = R2_nums(P, 1.3, DT - 27 * DH - 0.27, 4, 1.16);
  const cmpT = T('', 6.85, 3.3, 22, C_.R, 'end');
  // the three groups of beat 5: row 0, then every '.', then the rest. Each place: its move, and its turn in the move.
  const GR = PL.map(p => p[0] === 0 ? 0 : p[2] === 0 ? 1 : 2), GN = [0, 1, 2].map(g => GR.filter(x => x === g).length);
  const seen = [0, 0, 0], TURN = GR.map(g => seen[g]++);
  // an arrow from each place of a row shown back to its row of dC
  const AX0 = XR + 0.05, AX1 = DX - 0.34;
  const arrows = PL.map(([k, j, ix]) => SHOWN.includes(k) ? R2_arrow(P, AX0, ry(sy(k)) - XH / 2 + (1 - j) * 0.13, AX1, DT - ix * DH - DH / 2, C_.Y, null, 0.018) : null);
  arrows.forEach(a => { if (a) { a.setAttribute('opacity', 0); a.style.pointerEvents = 'none'; } });
  function frame(k, mv, t) {
    const at = R2_A(k, mv, t);
    R2_head(heads, k === 5 && eq ? 6 : k, mv, t);
    // line 1: dC appears as zeros (outlines); step 0: C itself, dim
    const z = at(1, 0);
    dcells.forEach(row => row.forEach(x => { x.setAttribute('fill', '#171b22'); x.setAttribute('fill-opacity', 1); x.setAttribute('stroke', C_.D); x.setAttribute('stroke-width', 0.01); x.setAttribute('opacity', k ? z : 0.3); }));
    dlab.forEach((x, c) => x.setAttribute('fill', c === pick ? C_.Y : C_.G));
    // line 2: a box runs down all 32 rows (the rows not drawn are the dots); line 3: across the 3 places of row 0
    const kk = k === 2 ? Math.min(31, Math.floor(at(2, 0) * 32)) : 0, jj = k === 3 ? Math.min(2, Math.floor(at(3, 0) * 3)) : 0;
    rowBox.setAttribute('y', -ry(sy(kk))); slotBox.setAttribute('x', XX + jj * SW); slotBox.setAttribute('y', -ry(sy(kk)));
    // beat 5: how many arrivals so far; each place's block lands at its turn in its group
    const on = i => k === 5 && at(5, GR[i], [0, 0.95]) > (TURN[i] + 0.5) / GN[GR[i]];
    const g0 = PL.filter((_, i) => GR[i] === 0 && on(i)).length, hot = k === 5 && mv <= 2;
    // lines 2 to 4 keep their marks at beat 5, dimmed
    rowBox.setAttribute('opacity', k >= 2 ? (k === 5 && mv > 0 ? 0.3 : 1) : 0);
    if (k === 5) slotBox.setAttribute('x', XX + Math.min(2, g0) * SW);
    slotBox.setAttribute('opacity', k >= 3 ? (k === 5 && mv > 0 ? 0.3 : 1) : 0);
    const ix0 = k === 5 ? PL[Math.min(2, g0)][2] : PL[0][2];
    ixBox.setAttribute('y', -(DT - ix0 * DH + 0.005)); ixBox.setAttribute('opacity', k === 4 ? at(4, 0, [0.4, 1]) : k === 5 ? (mv > 0 ? 0.3 : 1) : 0);
    arrows.forEach((a, i) => {
      if (!a) return;
      if (pick >= 0 && (k < 5 || mv === R2_REST)) { a.setAttribute('opacity', PL[i][2] === pick ? 0.9 : 0.06); return; }
      if (k === 4) { a.setAttribute('opacity', i === 0 ? at(4, 0, [0, 0.4]) : 0); return; }
      a.setAttribute('opacity', on(i) ? (hot && GR[i] === mv ? 1 : 0.3) : 0);
    });
    // the blocks: all 96, stacked on their rows. With = only each row's last arrival stays.
    const got = [...Array(27)].map(() => 0);
    tally.forEach((b, i) => { const o = on(i), last = slotIn[i] === CNT[PL[i][2]] - 1; if (o) got[PL[i][2]]++; b.setAttribute('opacity', o && (!eq || last) ? (pick < 0 || PL[i][2] === pick ? 1 : 0.25) : 0); b.setAttribute('fill', eq ? C_.R : C_.Y); b.setAttribute('x', TX + (eq ? 0 : slotIn[i]) * TW); });
    const all = got.reduce((a, b) => a + b, 0);
    if (k >= 5) dcells.forEach((row, c) => row.forEach((x, q) => { if (!got[c]) return; R2_fill(x, DC[c * 10 + q], m); x.setAttribute('fill-opacity', (0.08 + 0.92 * Math.min(1, Math.abs(DC[c * 10 + q]) / m)) * got[c] / CNT[c] * (eq ? 0.3 : 1)); x.setAttribute('stroke', 'none'); }));
    cntT.forEach((x, c) => { x.textContent = k >= 5 && got[c] ? (eq ? '1' : '× ' + got[c]) : ''; x.setAttribute('fill', c === pick ? C_.Y : C_.G); x.setAttribute('x', TX + (eq ? 1 : got[c]) * TW + 0.06); });
    PL.forEach((p, i) => { const x = slots[i]; if (x) x.setAttribute('stroke', pick >= 0 && p[2] === pick ? C_.Y : 'none'); });
    R2_tag(dcT, n, 'b17', 'dC', '(27, 10)', k >= 5 && eq === typed ? 0 : null, eq && k >= 5 ? C_.R : C_.Y);
    if (!k) { dcT.textContent = 'C (27, 10)'; dcT.setAttribute('fill', C_.G); }
    // the numbers of one row of dC, after the loop
    const nr = pick >= 0 ? pick : 0, no = k === 5 ? at(5, 3) * (eq ? 0.4 : 1) : 0;
    numL.textContent = R2_ITOS[nr]; numL.setAttribute('opacity', no); nums.set(DC.slice(nr * 10, nr * 10 + 4)); nums.g.setAttribute('opacity', no);
    // after the loop: the owner's k, j and ix, or the reference's
    const int = s => { const x = R2_run(n, 'b17') && ownName(n, 'b17', s), v = x && (SP.vals(x) || (/^-?\d+$/.test(x[1]) ? [+x[1]] : null)); return v && v.length === 1 ? v[0] : null; };   // k and j are plain ints, ix a 0-d tensor
    const ok = int('k'), oj = int('j'), oi = int('ix'), L = PL[NP - 1] || [31, 2, 0];
    const kk2 = ok === null ? L[0] : ok, jj2 = oj === null ? L[1] : oj, ii2 = oi === null ? L[2] : oi;
    loopT.textContent = k === 2 ? 'k = ' + kk : k === 3 ? 'k = 0, j = ' + jj : k === 4 ? "ix = " + PL[0][2] + " '" + R2_ITOS[PL[0][2]] + "'" : k === 5 && mv > 2 ? 'last: k ' + kk2 + ', j ' + jj2 + ', ix ' + ii2 + " '" + (R2_ITOS[ii2] || '?') + "'" + (ok === null ? '' : ', yours') : '';
    cntT9.textContent = k === 5 && all ? '× ' + all : '';
    cmpT.textContent = eq && k >= 5 ? 'cmp: False, maxdiff ' + R2_e(EQ[1]) : ''; cmpT.setAttribute('opacity', k === 5 ? at(5, 3) : 0);
    R2_own(src, n, 'b17', ['dC'], eq !== typed);
  }
  const pl = R2_plays(P, frame, {1: [[1000, 0]], 2: [[1800, 0]], 3: [[1300, 0]], 4: [[900, 0]], 5: [[1500, 0], [1300, 1], [1600, 2], [500, 3]]});
  // a typed = draws the = picture, as the button does
  R2_watch(P, lines => {
    const t = lines.some(l => /\bdC\s*\[.*\]\s*=(?!=)/.test(l) && /\bdemb\b/.test(l) && !/=\s*dC\s*\[/.test(l)) ? 1 : 0;
    if (t !== typed) { typed = eq = t; eb.to(t); pl.rest(); }
  });
  const eb = R2_cycle(P, ['+=', '='], 0, i => { eq = i; if (P.at === 5) pl.go(5); else pl.rest(); P.say(i ? 'With = each row keeps only its last gradient.' : 'With += the gradients add up.'); });
  const table = {
    x: [(k, j) => 'Xb[' + k + ', ' + j + '] = ' + XB[k][j] + " '" + R2_ITOS[XB[k][j]] + "', row", (k, j) => XB[k][j]],
    c: [(c, q) => "dC['" + R2_ITOS[c] + "', " + q + ']', (c, q) => DC[c * 10 + q]],
    r: [c => "'" + R2_ITOS[c] + "': places in Xb", c => CNT[c]]};
  P.svg.addEventListener('click', ev => {
    const d = ev.target.dataset && ev.target.dataset.c; if (!d) return;
    const [key, a] = d.split(':'); if (key !== 'c' && key !== 'r') return;
    pick = pick === +a ? -1 : +a; pl.rest();
    if (pick >= 0) P.say("'" + R2_ITOS[pick] + "' is in <em>" + CNT[pick] + '</em> places of Xb, so ' + CNT[pick] + ' gradients add into its row.');
  });
  P.svg.addEventListener('pointermove', ev => {
    const d = ev.target.dataset && ev.target.dataset.c; if (!d) return;
    const [key, a, b] = d.split(':'), T9 = table[key]; if (!T9) return;
    P.say(T9[0](+a, +b) + ' <em>' + (key === 'c' ? R2_g(T9[1](+a, +b)) : T9[1](+a, +b)) + '</em>');
  });
  P.press(0); pl.rest();
  LIVE_UPD.push(() => { pl.rest(); });
  return P.box;
};
const R2_INDEXADD = /\bdC\s*(\.\s*index_(add|put)_?\(|=\s*.*\.\s*index_add_?\()/;
UNLOCK['5:b17'] = {beats: [
  [/\bdC\s*=\s*(torch\s*\.\s*zeros|C\s*\.\s*new_zeros\(|0\s*\*\s*C\b|C\s*\*\s*0\b)/],
  [/^for\s+\w+\s+in\s+range\(\s*(Xb\s*\.\s*(shape\s*\[\s*0|size\(\s*0)|n\b|batch_size\b|32\b|len\(\s*Xb\s*\))/m, /^for\s+\w+\s*,\s*\w+\s+in\s+enumerate\(\s*Xb\s*\)/m, R2_INDEXADD],
  [/^for\s+\w+\s+in\s+range\(\s*(Xb\s*\.\s*(shape\s*\[\s*1|size\(\s*1)|block_size\b|3\b)/m, /^for\s+\w+\s*,\s*\w+\s+in\s+enumerate\(\s*(Xb\s*\[|row\b)/m, R2_INDEXADD],
  [/\bix\s*=\s*Xb\s*\[/, /\bdC\s*\[\s*Xb\s*\[/, R2_INDEXADD],
  [/\bdC\s*\[.*=.*\bdemb\b/, R2_INDEXADD]],
  show: ['dC = torch.zeros_like(C)', 'for k in range(Xb.shape[0]):', 'for j in range(Xb.shape[1]):', 'ix = Xb[k, j]', 'dC[ix] += demb[k, j]'],
  checks: [5]};
