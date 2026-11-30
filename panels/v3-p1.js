// ---------- group p1: Video 3 parts A, B and C (a1 to c3), built 2 Nov after the 3b1b harvest ----------
// One series (M37): the running example is X[2], the context '.em' and its label 'm', from emma.
// A thin map of the Bengio et al. 2003 net sits under the code line in every panel:
// X -> C[X] -> view -> tanh -> logits -> loss. This panel's part is yellow, earlier parts blue, later parts dim.
// Blue is data and positive weights, red is negative and loss, yellow is the part in focus, greys are context.
// Reference numbers: panels/v3-p1.json (PANELDATA['p1']), made with PyTorch from the seed 2147483647.
// The global seed of part B and the generator g of part C give the same numbers, so b1 to c3 share one net.
const P1_C = {B: '#58C4DD', Y: '#FFFF00', R: '#FC6255', G: '#BBBBBB', D: '#888888', W: '#FFFFFF', K: '#555555'};
const P1_D = PANELDATA['p1'] || {};
const P1_ITOS = ['.', ...'abcdefghijklmnopqrstuvwxyz'];
const P1_WORDS = P1_D.words5 || ['emma', 'olivia', 'ava', 'isabella', 'sophia'];
const P1_RI = 2;   // the running example
// X and Y of the 5 names for a block size
const P1_XY = bs => { const X = [], Y = []; P1_WORDS.forEach(w => { let c = Array(bs).fill(0); for (const ch of w + '.') { const ix = P1_ITOS.indexOf(ch); X.push(c); Y.push(ix); c = [...c.slice(1), ix]; } }); return {X, Y}; };
const P1_X = P1_XY(3).X, P1_Y = P1_XY(3).Y;
const P1_Cref = P1_D.C || Array(54).fill(0);
const P1_row = (C, i) => [C[2 * i], C[2 * i + 1]];
const P1_f = (v, d) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d === undefined ? 2 : d);
const P1_q = s => "'" + s + "'";
function P1_line(P, segs, x, y, fs, parent, anchor) {
  const t = P.text('', x, y, fs, P1_C.B, SP.MONO, anchor || 'start', parent);
  segs.forEach(([s, c]) => { P.el('tspan', {fill: c}, t).textContent = s; });
  return t;
}
const P1_head = (P, segs) => { const g = P.group(); P1_line(P, segs, -6.66, 3.45, 32, g); return g; };
const P1_show = (heads, k, t) => heads.forEach((g, i) => g.setAttribute('opacity', i === k ? (k ? SP.part([0, 0.3], t) : 1) : 0));
const P1_src = P => P.text('', 6.81, -3.7, 24, P1_C.G, SP.SANS, 'end');
const P1_at = (g, x, y, o) => { g.setAttribute('transform', 'translate(' + x + ' ' + (-y) + ')'); if (o !== undefined) g.setAttribute('opacity', o); };
const P1_hit = e => (e.target.closest && e.target.closest('[data-h]')) || null;
const P1_rect = (P, x, top, w, h, a, parent) => P.el('rect', Object.assign({x, y: -top, width: w, height: h}, a || {}), parent);
// a value as a cell: blue for positive, red for negative, brighter for bigger
const P1_fill = (r, v, m) => { r.setAttribute('fill', v >= 0 ? P1_C.B : P1_C.R); r.setAttribute('fill-opacity', 0.12 + 0.88 * Math.min(1, Math.abs(v) / (m || 2))); };
function P1_chip(P, s, parent, stroke, z) {
  const g = P.el('g', {}, parent), q = z || 1;
  P.el('rect', {x: -0.31 * q, y: -0.34 * q, width: 0.62 * q, height: 0.68 * q, rx: 0.06, fill: '#000', stroke: stroke || P1_C.D, 'stroke-width': 0.035}, g);
  P.text(s, 0, 0, 34 * q, s === '.' ? P1_C.Y : P1_C.W, SP.MONO, 'middle', g);
  return g;
}
// a control that would show beat k says what to type while that beat is locked
const P1_locked = (P, k) => { const b = P.bar.querySelector('button[data-k="' + k + '"]'); if (b && b.dataset.state === 'lock') { P.say(P.lockMsg ? P.lockMsg(k) : 'Type the line of step ' + k + ' first.'); return true; } return false; };
const P1_gauss = () => { let u = 0, v = 0; while (!u) u = Math.random(); v = Math.random(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };   // a draw like torch.randn without a seed
const P1_button = (P, label, f) => { const b = el('button', null, label); b.type = 'button'; b.addEventListener('click', f); P.bar.appendChild(b); return b; };
const P1_tag = (P, x, y, fs, parent, anchor) => P1_line(P, [], x, y, fs || 28, parent, anchor);
const P1_set = (t, segs) => { t.textContent = ''; segs.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; }); };
// the shape text of a Mac name: 'tensor (32, 3, 2) float32' -> [32, 3, 2]
const P1_shape = x => { const m = x && String(x[1]).match(/^tensor \(([\d, ]*)\)/); return m ? m[1].split(',').filter(s => s.trim()).map(Number) : null; };
// the first items of a list description: 'list of 32: [0, 0, 0], [0, 0, 5], ...' -> ['[0, 0, 0]', '[0, 0, 5]']
const P1_items = d => { const b = String(d).replace(/^list of \d+:\s*/, '').replace(/,?\s*\.\.\.\s*$/, ''), out = []; let depth = 0, cur = ''; for (const ch of b) { if (ch === '[') depth++; if (ch === ']') depth--; if (ch === ',' && !depth) { out.push(cur.trim()); cur = ''; } else cur += ch; } if (cur.trim()) out.push(cur.trim()); return out; };
const P1_same = (a, b) => !!a && !!b && a.length === b.length && a.every((v, i) => v === b[i]);
const P1_loss1 = x => { const v = SP.vals(x); if (v && v.length === 1) return v[0]; const m = x && String(x[1]).match(/^-?\d+(\.\d+)?(e-?\d+)?$/); return m ? +x[1] : null; };

// the first play of a line that unlocks several beats: beats from .. k in order, each pressed as it starts (see `lead` in 3:b1)
const P1_chain = (P, plan, rest, from, k) => { const list = []; for (let b = from; b <= k; b++) { list.push([1, () => P.press(b), 0], ...plan(b)); if (b < k) list.push([1, () => rest(b)]); } return list; };

// a bracket pair round the local box x 0..w, y top..bot (y up)
const P1_brk = (P, w, top, bot, parent, color) => { const g = P.el('g', {fill: 'none', stroke: color || SP.WHITE, 'stroke-width': 0.03}, parent); [[0.1, 0], [w - 0.1, w]].forEach(([a, b]) => P.el('path', {d: 'M' + a + ' ' + -top + 'H' + b + 'V' + -bot + 'H' + a}, g)); return g; };

// the first beat to show when a line unlocks beat k: back over the open beats not played yet
const P1_from = (P, played, k) => { let f = k; for (;;) { const b = P.bar.querySelector('button[data-k="' + (f - 1) + '"]'); if (f - 1 <= played || !b || b.dataset.state === 'lock') return f; f--; } };

// a long list shortened by value: top nTop without keep, keep, and the lowest, high to low. Dots go at the first row left out. Never used on a first frame: show the original order, sort, then shorten.
const P1_short = (vals, keep, nTop) => { const order = vals.map((_, i) => i).sort((a, b) => vals[b] - vals[a]), rest = order.filter(i => i !== keep), rank = []; order.forEach((v, r) => { rank[v] = r; }); const named = [...rest.slice(0, nTop), keep, rest[rest.length - 1]].sort((a, b) => vals[b] - vals[a]); let gap = named.findIndex((v, j) => j && rank[v] !== rank[named[j - 1]] + 1); if (gap < 0) gap = named.length - 1; return {order, rank, named, gap, slot: j => j < gap ? j : j + 1}; };
// the 27 logits as bars: letter order with all 27 letters (staggered, to keep font size 19), then sorted, then shortened. set(l, e1, e2, grow) paints them; e1 = sort, e2 = shorten.
function P1_logitList(P, o) {
  const g = P.el('g', {}, o.parent), LT = o.top, PA = 0.172, rows = P1_ITOS.map((c, i) => { const R = P.el('g', {}, g); R.dataset.h = 'b' + i; R.style.cursor = 'pointer'; return {R, hit: SP.rect(P, o.lx - 0.2, 0, o.zx + 4.2 - o.lx, PA, {fill: 'transparent'}, R), bar: P.el('rect', {}, R), t: P.text(c, o.lx, 0, 19, i === 13 ? P1_C.Y : P1_C.G, SP.SERIF, 'middle', R)}; });
  const zero = P.el('line', {x1: o.zx, x2: o.zx, stroke: '#888888', 'stroke-width': 0.018}, g), dots = SP.vdots(P, o.lx, 0, g, P1_C.G);
  const set = (l, e1, e2, grow) => {
    const S = P1_short(l, 13, 5), nm = S.named, pos = v => { const j = nm.indexOf(v); return j < 0 ? -1 : S.slot(j); };
    rows.forEach((r, i) => {
      const a = LT - i * PA, b = LT - S.rank[i] * PA, s = pos(i), z = s < 0 ? b : o.y0 - s * o.pitch, y = SP.mix(SP.mix(a, b, e1), z, e2), h = SP.mix(0.13, 0.28, e2), v = l[i] * o.bu * grow;
      r.hit.setAttribute('y', -(y + (e2 > 0.5 ? o.pitch : PA) / 2)); r.hit.setAttribute('height', e2 > 0.5 ? o.pitch : PA);
      r.bar.setAttribute('x', v >= 0 ? o.zx : o.zx + v); r.bar.setAttribute('width', Math.abs(v)); r.bar.setAttribute('y', -(y + h / 2)); r.bar.setAttribute('height', h); r.bar.setAttribute('fill', l[i] >= 0 ? P1_C.B : P1_C.R);
      const st = SP.mix(i % 2, S.rank[i] % 2, e1) * (1 - e2);
      r.t.setAttribute('x', o.lx + st * 0.34); r.t.setAttribute('y', -y); r.t.setAttribute('font-size', SP.mix(19, 30, e2) * 0.0115);
      SP.fade(r.R, s < 0 ? 1 - e2 : 1); r.R.style.pointerEvents = s < 0 && e2 > 0.5 ? 'none' : 'auto';
    });
    zero.setAttribute('y1', -SP.mix(LT + 0.15, o.y0 + 0.28, e2)); zero.setAttribute('y2', -SP.mix(LT - 26 * PA - 0.15, o.y0 - 7 * o.pitch - 0.28, e2));
    SP.to(dots, 0, o.y0 - S.gap * o.pitch); SP.fade(dots, e2);
    return S;
  };
  return {g, rows, set};
}

// The map: the Bengio et al. net in one row, under the code line. now = this panel's parts.
// set(k) draws them: dashed before the first line is typed, solid after.
function P1_map(P, now, done) {
  const g = P.group(), Y = 2.72, parts = [], L = P1_D.logits || [];
  g.setAttribute('transform', 'translate(-6.66 -2.72) scale(1.45) translate(6.66 2.72)');   // drawn small, shown 1.45 times bigger
  const stage = (i, label, x0, x1) => { const s = P.el('g', {}, g); parts[i] = s; P.text(label, (x0 + x1) / 2, 2.38, 19, P1_C.G, SP.MONO, 'middle', s); return s; };
  const box = (s, x, w, h, a) => P1_rect(P, x, Y + h / 2, w, h, Object.assign({fill: 'currentColor', 'fill-opacity': 0.35, stroke: 'currentColor', 'stroke-width': 0.022}, a || {}), s);
  const arrow = x => P.text('→', x, Y, 22, P1_C.K, SP.SANS, 'middle', g);
  let s = stage(0, 'X[2]', -6.66, -5.66);
  ['.', 'e', 'm'].forEach((c, j) => { box(s, -6.62 + j * 0.33, 0.28, 0.32, {'fill-opacity': 0}); P.text(c, -6.48 + j * 0.33, Y, 19, 'currentColor', SP.MONO, 'middle', s); });
  arrow(-5.5);
  s = stage(1, 'C[X]', -5.3, -4.2);
  for (let j = 0; j < 3; j++) for (let c = 0; c < 2; c++) box(s, -5.3 + j * 0.38 + c * 0.15, 0.13, 0.13);
  arrow(-4.0);
  s = stage(2, 'view', -3.85, -2.9);
  for (let c = 0; c < 6; c++) box(s, -3.85 + c * 0.16, 0.14, 0.14);
  arrow(-2.7);
  s = stage(3, 'tanh', -2.5, -1.55);
  for (let c = 0; c < 5; c++) P.el('circle', {cx: -2.42 + c * 0.2, cy: -Y, r: 0.075, fill: 'currentColor', 'fill-opacity': 0.35, stroke: 'currentColor', 'stroke-width': 0.022}, s);
  arrow(-1.35);
  s = stage(4, 'logits', -1.2, -0.2);
  for (let c = 0; c < 9; c++) { const v = (L[c * 3] || 0) / 26 * 0.2; P1_rect(P, -1.18 + c * 0.11, Y + Math.max(v, 0), 0.07, Math.max(Math.abs(v), 0.02), {fill: 'currentColor'}, s); }
  arrow(0.0);
  s = stage(5, 'loss', 0.2, 1.2);
  for (let c = 0; c < 9; c++) { const v = c === 4 ? 0.3 : 0.05 + 0.03 * (c % 3); P1_rect(P, 0.2 + c * 0.11, Y - 0.15 + v, 0.07, v, {fill: c === 4 ? P1_C.Y : 'currentColor'}, s); }
  function set(on) {
    parts.forEach((p, i) => {
      const me = now.includes(i), was = done !== undefined ? done.includes(i) : i < Math.min(...now);
      p.setAttribute('color', me ? P1_C.Y : was ? P1_C.B : P1_C.K);
      p.setAttribute('opacity', me ? (on ? 1 : 0.6) : was ? 0.85 : 0.5);
      p.querySelectorAll('rect,circle').forEach(r => { if (me && !on) r.setAttribute('stroke-dasharray', '0.04 0.03'); else r.removeAttribute('stroke-dasharray'); });
    });
  }
  set(0);
  return {g, set};
}

// Video 3 a1. Karpathy idea: one name gives many examples; a window of 3 characters slides along, the next character is the label.
// Quotes: "a rolling window of context" (0:11:19); "we have a block size of three" (0:09:59).
STEPVIS['3:a1'] = n => {
  const P = stepPanel(['X.append(context)', 'Y.append(ix)', 'context[1:] + [ix]', 'all 5 names'], 'Point at a row to read it.', k => go(k));
  P.zero = true;
  let bs = 3, ownX = null, ownY = null, ownN = null, ownBad = false;
  const strip = SP.strip(P, [['X', 'data'], ['C', 'learned'], ['W1 b1', 'learned'], ['W2 b2', 'learned'], ['Y', 'target']], 'X');
  const WH = SP.WHITE, Yl = P1_C.Y, G = P1_C.G, BL = P1_C.B, F = SP.SERIF, REST = 99;
  const heads = [
    [['for ch in w + ', BL], ["'.'", Yl], [':   ', BL], ["w = 'emma'", P1_C.W]],
    [['X.append(', BL], ['context', BL], [')', BL], ['   # the input', P1_C.D]],
    [['Y.append(', BL], ['ix', Yl], [')', BL], ['   # the label', P1_C.D]],
    [['context = context[1:] + [', BL], ['ix', Yl], [']', BL]],
    [['X, Y', BL], ['   # after the 5 names', P1_C.D]],
  ].map(s => P1_head(P, s));
  const body = P.group(), all = P.group();
  let D = null;   // the drawing of this block size
  function build() {
    body.textContent = '';
    const PC = [...Array(bs).fill('.'), ...'emma', '.'], DX = Math.min(0.72, 6.6 / (bs + 5)), CX = i => -6.3 + i * DX, Y1 = 2.2, TX = 0.75, YX = 0.75 + 0.5 * bs + 0.4, PI = 0.46, RY = r => 2.1 - r * PI, RL = RY(6);
    const chips = PC.map(c => P1_chip(P, c, body, null, 0.9));
    const win = P1_rect(P, 0, Y1 + 0.42, DX * bs - 0.1, 0.84, {rx: 0.08, fill: 'none', stroke: BL, 'stroke-width': 0.04}, body);
    const lab = P1_rect(P, 0, Y1 + 0.42, 0.62, 0.84, {rx: 0.08, fill: 'none', stroke: Yl, 'stroke-width': 0.04}, body);
    const ctxT = P.text('context', 0, Y1 - 0.68, 28, BL, F, 'middle', body), ixT = P.text('ix', 0, Y1 - 0.68, 28, Yl, F, 'middle', body);
    const XH = P.text('X', TX + 0.5, 2.72, 32, BL, F, 'start', body), YH = P.text('Y', YX, 2.72, 32, Yl, F, 'start', body);
    const rows = [0, 1, 2, 3, 4].map(r => {
      const g = P.el('g', {}, body);
      const x = P.text('', 0, 0, 28, BL, F, 'start', g), y = P.text('', 0, 0, 28, Yl, F, 'start', g), c = P.text('', 0, 0, 26, '#999999', F, 'start', g);
      g.dataset.h = 'r' + r; return {g, x, y, c};
    });
    const band = P1_rect(P, TX - 0.12, RY(P1_RI) + 0.22, 6.5 - TX, 0.44, {rx: 0.05, fill: Yl, 'fill-opacity': 0.13}, body);
    body.insertBefore(band, body.firstChild);
    const fly = [P.text('', 0, 0, 28, BL, F, 'start', body), P.text('', 0, 0, 28, Yl, F, 'start', body)];
    // after the 5 names: a dots row, the last row, and the shapes in braces
    const tail = P.el('g', {}, body), last = P1_XY(bs).X[31];
    SP.vdots(P, TX + 0.5, RY(5), tail, BL); SP.vdots(P, YX + 0.1, RY(5), tail, Yl);
    P.text('[' + last.join(', ') + ']', TX, RL, 28, BL, F, 'start', tail); P.text(String(P1_Y[31]), YX, RL, 28, Yl, F, 'start', tail);
    const Wx = YX - TX - 0.4;
    const brkX = P1_brk(P, Wx + 0.1, RY(0) + PI / 2, RL - PI / 2, body), brkY = P1_brk(P, 0.62, RY(0) + PI / 2, RL - PI / 2, body); SP.to(brkX, TX - 0.14, 0); SP.to(brkY, YX - 0.14, 0);
    const brX = SP.brace(P, TX - 0.14, RL - PI / 2 - 0.06, TX - 0.04 + Wx, RL - PI / 2 - 0.06, '32 × ' + bs, {parent: tail, fs: 30, gap: 0.2, depth: 0.16}), brY = SP.brace(P, YX - 0.14, RL - PI / 2 - 0.06, YX + 0.48, RL - PI / 2 - 0.06, '32', {parent: tail, fs: 30, gap: 0.2, depth: 0.16});
    D = {band, PC, DX, CX, Y1, TX, YX, RY, chips, win, lab, ctxT, ixT, XH, YH, rows, fly, tail, brkX, brkY, brX, brY};
    [brkX, brkY, tail].forEach(g => { g.style.pointerEvents = 'none'; });
  }
  // beat 4: one row per name, one square per example
  const RY4 = r => 0.75 - r * 0.42;
  P1_WORDS.forEach((w, r) => {
    const g = P.el('g', {}, all);
    P.text(w, -6.66, RY4(r), 28, WH, F, 'start', g);
    for (let j = 0; j <= w.length; j++) { const q = P1_rect(P, -4.9 + j * 0.36, RY4(r) + 0.14, 0.28, 0.28, {rx: 0.04, fill: j === 0 ? Yl : BL, 'fill-opacity': 0.85}, g); q.dataset.h = 'q' + r + ',' + j; }
  });
  const cntL = P.text('len(X) =', -3.6, -1.75, 32, G, F, 'end', all), cnt = P.text('', -3.4, -1.75, 90, Yl, F, 'start', all);
  const ctx = (j, b) => D.PC.slice(j, j + (b || bs)).map(c => P1_ITOS.indexOf(c));
  function frame(k, mv, t) {
    const at = SP.at(mv, t), A = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]), isRest = mv === REST;
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    // where the window is: 0 until beat 3 slides it to 1; beat 4 walks it to 4, one step per move
    const walkDone = k === 4 ? (isRest ? 3 : Math.min(3, mv + at(mv, [0, 1]))) : 0;
    const wj = k < 3 ? 0 : k === 3 ? A(3, 0) : 1 + walkDone, wf = Math.min(D.PC.length - bs - 1, Math.floor(wj + 1e-9)), wu = wj - wf;
    const wr = Math.round(wj), clr = A(4, 3);
    const chipO = SP.mix(1, 0.25, clr);
    D.chips.forEach((g, i) => P1_at(g, D.CX(i), D.Y1, (i >= wr && i <= wr + bs ? 1 : 0.35) * chipO));
    const wx = SP.mix(D.CX(wf), D.CX(wf + 1), wu) - 0.31;
    D.win.setAttribute('x', wx); D.lab.setAttribute('x', wx + D.DX * bs); SP.fade(D.win, chipO);
    D.ctxT.setAttribute('x', wx + (D.DX * bs - 0.1) / 2); D.ixT.setAttribute('x', wx + D.DX * bs + 0.31);
    SP.fade(D.lab, (k === 0 ? 0.5 : 1) * chipO);
    SP.fade(D.ctxT, 1 - clr); SP.fade(D.ixT, (k === 1 && mv === 0 ? 0 : 1) * (1 - clr));
    // rows of X and Y: row r is shown once its window has been copied. On the walk, older rows dim so the new row reads
    const seenX = k === 0 ? 0 : k < 4 ? 1 : 2 + Math.min(3, isRest ? 3 : mv >= 3 ? 3 : mv + (at(mv, [0, 1]) >= 1 ? 1 : 0)), seenY = k < 2 ? 0 : k < 4 ? 1 : seenX;
    const walking = k === 4 && !isRest && mv < 3;
    D.rows.forEach((r, i) => {
      // your run: its first 3 items of X and Y (the page sends no more); a run that differs dims the reference rows
      const refX = '[' + ctx(i).join(', ') + ']', refY = String(P1_ITOS.indexOf(D.PC[i + bs])), mine = bs === 3 && ownX;
      const ox = mine && ownX[i] !== undefined ? ownX[i] : null, oy = mine && ownY && ownY[i] !== undefined ? ownY[i] : null;
      const badX = ox !== null && ox !== refX, badY = oy !== null && oy !== refY, refRow = mine && ownBad && ox === null;
      r.x.textContent = ox !== null ? ox : refX; r.x.setAttribute('fill', badX ? P1_C.R : BL);
      r.y.textContent = oy !== null ? oy : refY; r.y.setAttribute('fill', badY ? P1_C.R : Yl);
      const ci = SP.ints(r.x.textContent), li = +r.y.textContent;
      r.c.textContent = refRow ? 'reference' : /^\[/.test(r.x.textContent) ? ci.map(v => P1_ITOS[v] || '?').join('') + ' → ' + (P1_ITOS[li] || '?') : 'not a context';
      r.c.setAttribute('fill', badX && !/^\[/.test(r.x.textContent) ? P1_C.R : '#999999');
      [r.x, r.y].forEach(x => x.setAttribute('fill-opacity', refRow ? 0.35 : 1));
      r.x.setAttribute('x', D.TX); r.y.setAttribute('x', D.YX); r.c.setAttribute('x', D.YX + 0.65);
      [r.x, r.y, r.c].forEach(x => x.setAttribute('y', -D.RY(i)));
      SP.fade(r.x, +(i < seenX)); SP.fade(r.y, +(i < seenY)); SP.fade(r.c, +(i < seenY));
      SP.fade(r.g, walking && i < seenX - 1 ? 0.3 : 1);
    });
    SP.fade(D.band, +(P1_RI < seenY));   // X[2], the example of the running series
    // the copies that fly: the window into X (beat 1), the label into Y (beat 2). Names come after: X and Y fade in once the first copy has landed
    const f1 = k === 1 && mv === 0 ? at(0, [0, 1]) : 0, f2 = k === 2 && mv === 0 ? at(0, [0, 1]) : 0;
    D.fly[0].textContent = '[' + ctx(0).join(', ') + ']'; D.fly[1].textContent = String(P1_ITOS.indexOf(D.PC[bs]));
    D.fly[0].setAttribute('x', SP.mix(D.CX(0) - 0.3, D.TX, f1)); D.fly[0].setAttribute('y', -SP.mix(D.Y1 - 0.68, D.RY(0), f1)); SP.fade(D.fly[0], +(f1 > 0 && f1 < 1));
    D.fly[1].setAttribute('x', SP.mix(D.CX(bs), D.YX, f2)); D.fly[1].setAttribute('y', -SP.mix(D.Y1 - 0.68, D.RY(0), f2)); SP.fade(D.fly[1], +(f2 > 0 && f2 < 1));
    if (k === 1 && mv === 0) SP.fade(D.rows[0].x, 0);
    if (k === 2 && mv === 0) { SP.fade(D.rows[0].y, 0); SP.fade(D.rows[0].c, 0); }
    const xn = A(1, 1), yn = A(2, 1);
    SP.fade(D.XH, xn); SP.fade(D.brkX, xn); SP.fade(D.YH, yn); SP.fade(D.brkY, yn);
    // beat 4, after the walk: the 5 names as squares, and the count ticks up; the table gets its last row and braces
    [...all.children].slice(0, 5).forEach((g, r) => SP.fade(g, A(4, 4, [r * 0.12, 0.5 + r * 0.12])));
    all.style.pointerEvents = k === 4 ? 'auto' : 'none';
    const fin = ownN === null ? 32 : ownN, tick = A(4, 5);
    [cntL, cnt].forEach(x => SP.fade(x, A(4, 5, [0, 0.3])));
    cnt.textContent = String(Math.round(tick * fin)); cnt.setAttribute('fill', fin === 32 ? Yl : P1_C.R);
    SP.fade(D.tail, A(4, 5, [0, 0.5]));
    [D.brX, D.brY].forEach(b => b.words.setAttribute('fill', fin === 32 ? WH : P1_C.R));
    D.brX.words.textContent = fin + ' × ' + bs; D.brY.words.textContent = String(fin);
  }
  function own() {   // a page run sends "list of 32: [0, 0, 0], [0, 0, 5], [0, 5, 13], ..." for X, "list of 32: 5, 13, 13, ..." for Y
    const x = ownLocal(n, 'a1', 'X'), y = ownLocal(n, 'a1', 'Y');
    if (!x) { ownX = ownY = ownN = null; ownBad = false; strip.note('reference: the first 5 names'); return; }
    const d = String(x[1]), q = d.match(/^list of (\d+)/);
    ownN = q ? +q[1] : null;
    ownX = P1_items(d); ownY = y ? P1_items(String(y[1])) : null;
    const refX = ['[0, 0, 0]', '[0, 0, 5]', '[0, 5, 13]'], refY = ['5', '13', '13'];
    ownBad = ownN !== 32 || ownX.some((v, i) => v !== refX[i]) || !!(ownY && ownY.some((v, i) => v !== refY[i]));
    strip.note('your X: ' + d.replace(/^list of /, ''));
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[900, m(1, 0), 300], [500, m(1, 1)]],
    2: [[900, m(2, 0), 300], [500, m(2, 1)]],
    3: [[1000, m(3, 0)]],
    4: [[1000, m(4, 0), 500], [1000, m(4, 1), 500], [1000, m(4, 2), 500], [600, m(4, 3), 300], [900, m(4, 4), 300], [800, m(4, 5)]],
  })[k];
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  let played = 0;
  function go(k) {
    if (!k) { played = 0; rest(); return; }
    const f = P1_from(P, played, k), list = f < k ? P1_chain(P, plan, b => frame(b, REST, 1), f, k) : plan(k);   // the context line unlocks beats 3 and 4 together: the first play shows beat 3 first
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => frame(k, REST, 1)]], 450);
  }
  const bsB = P1_button(P, 'block_size = 3', () => {
    bs = bs >= 5 ? 2 : bs + 1; bsB.textContent = 'block_size = ' + bs; bsB.setAttribute('aria-pressed', String(bs !== 3));
    build(); rest();
    P.say(bs === 3 ? 'block_size = <em>3</em>, as in the code.' : 'block_size = <em>' + bs + '</em>: ' + bs + ' dots, a window of ' + bs + '. The code keeps 3.');
  });
  const read = e => {
    const h = P1_hit(e), d = h ? h.dataset.h : '';
    if (d[0] === 'r') { const i = +d.slice(1), c = ctx(i); P.say('X[' + i + '] = <em>' + esc('[' + c.join(', ') + ']') + '</em>   Y[' + i + '] = <em>' + P1_ITOS.indexOf(D.PC[i + bs]) + '</em>'); }
    else if (d[0] === 'q') { const [r, j] = d.slice(1).split(',').map(Number), w = P1_WORDS[r], pc = [...Array(bs).fill('.'), ...w, '.']; P.say(w + ': <em>' + esc(pc.slice(j, j + bs).join('')) + '</em> → <em>' + esc(pc[j + bs]) + '</em>'); }
    else P.say(null);
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  build(); own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own(); rest(); });
  return P.box;
};
const P1_A1S = /\bcontext\s*=\s*(context\s*\[\s*1\s*:|\[\s*\*\s*context\s*\[)|\bcontext\s*\.\s*(pop|append)\(|\bdel\s+context\s*\[/;
UNLOCK['3:a1'] = {beats: [[/\bX\s*(\.append\(|\+=|\.extend\(|=\s*X\s*\+)/], [/\bY\s*(\.append\(|\+=|\.extend\(|=\s*Y\s*\+)/], [P1_A1S], [P1_A1S]],
  show: ['X.append(context)', 'Y.append(ix)', 'context = context[1:] + [ix]', 'context = context[1:] + [ix]'], checks: [1, 1, 2]};

// Video 3 b1. Karpathy idea: C is a table, one row of 2 numbers per character; an index plucks out its row,
// the same row as one-hot times C; a tensor of indices plucks many rows at once.
// Quotes: "masking out everything in C except for the fifth row" (0:15:22); "you can actually index using lists" (0:16:44).
STEPVIS['3:b1'] = n => {
  const P = stepPanel(['C = torch.randn((27, 2))', 'C[5] = one_hot @ C', 'emb = C[X]'], 'Click a row or a block to read it.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, [['X', 'data'], ['C', 'learned'], ['W1 b1', 'learned'], ['W2 b2', 'learned'], ['Y', 'target']], 'C');
  const W = SP.WHITE, Y = P1_C.Y, G = P1_C.G, F = SP.SERIF, REST = 9;
  let ex = P1_RI, C = P1_Cref, ownC = false, embS = null, sel = null, open = false, list = [], M, L, oh, rowBoxes = [];
  const heads = [
    [['X', P1_C.B], ['   # (32, 3): X[2] = [0, 5, 13]', P1_C.D]],
    [['C = torch.randn(', P1_C.B], ['(27, 2)', Y], [')', P1_C.B]],
    [['C[5]', Y], ['  ==  ', G], ['F.one_hot(torch.tensor(5), 27).float() @ C', P1_C.B]],
    [['emb = C[', P1_C.B], ['X', Y], [']', P1_C.B], ['   # (32, 3, 2)', P1_C.D]],
  ].map(s => P1_head(P, s));
  const head2 = [...heads[2].querySelectorAll('tspan')];
  const CX = -0.9, CL = -6.1, Y0 = 1.95;   // the matrix C sits here for steps 1 and 2, and at CL for step 3
  const layC = P.group(), lay = P.group(), layTop = P.group();
  lay.style.pointerEvents = layTop.style.pointerEvents = 'none';   // hidden pieces must not catch a click meant for C
  // step 2: the operators and the result bracket, on the line of row 5
  const R5 = Y0 - 5 * 0.46, opAt = P.text('@', -1.98, R5, 40, W, F, 'middle', lay), opEq = P.text('=', 2.1, R5, 40, W, F, 'middle', lay);
  const RX = 2.5, res = SP.matrix(P, [''], ['', ''], {parent: lay, pitch: 0.56, fs: 36}); SP.to(res.g, RX, R5);
  const resBox = SP.drawBox(P, [RX - 0.1, R5 + 0.38, res.W + 0.2, 0.76], lay);
  const resName = P.text('C[5]', RX + res.W / 2, R5 + 0.72, 34, Y, F, 'middle', lay);
  const same = P.text('the same row', RX + res.W / 2, R5 - 0.72, 34, W, F, 'middle', lay);
  const ohName = P.text('one_hot(5)', -4.15, Y0 + 0.9, 32, W, F, 'middle', lay);
  // step 3: X[ex] as chips, a short straight arrow per chip, the pulled rows in brackets
  const UY = 2.35, UP = 0.55, chipX = -1.9, up = P.el('g', {}, layTop);
  const upFrame = SP.rect(P, -3.3, 3.04, 8.1, 2.1, {fill: '#000', stroke: Y, 'stroke-width': 0.022}, up);
  const chipG = P.el('g', {}, up), xName = P.text('', chipX, UY + 0.5, 26, G, F, 'middle', up);
  const arrows = [0, 1, 2].map(j => { const g = P.el('g', {stroke: Y, 'stroke-width': 0.03, fill: 'none'}, up), y = -(UY - j * UP); P.el('path', {d: 'M-1.45 ' + y + 'H-0.6M-0.74 ' + (y - 0.08) + 'L-0.6 ' + y + 'L-0.74 ' + (y + 0.08)}, g); return g; });
  const pulled = SP.matrix(P, ['', '', ''], ['', ''], {parent: up, pitch: UP, fs: 36}), pullFly = SP.matrix(P, ['', '', ''], ['', ''], {parent: up, pitch: UP, fs: 36});
  const emName = P.text('', 2.75, UY - UP, 36, Y, F, 'start', up);
  // the 8 blocks, the dots, the last block, the brace
  const SLOT = [0, 1, 2, 3, 4, 5, 6, 7, 31], BW = 0.8, BH = 0.96, BY = 0.3, slotX = s => -3.2 + s * 1.0;   // s = 8 is the dots, 9 is the last block
  const blocks = P.el('g', {}, lay), blockG = SLOT.map(i => {
    const g = P.el('g', {}, blocks), s = i === 31 ? 9 : i, x0 = slotX(s), cs = [];
    g.dataset.h = 'e' + i; g.style.cursor = 'pointer';
    SP.rect(P, x0, BY + BH / 2, BW, BH, {fill: 'transparent', stroke: P1_C.B, 'stroke-width': 0.02}, g);
    for (let j = 0; j < 3; j++) for (let c = 0; c < 2; c++) cs.push(SP.rect(P, x0 + 0.11 + c * 0.31, BY + 0.38 - j * 0.28, 0.27, 0.22, {}, g));
    const ring = SP.rect(P, x0 - 0.05, BY + BH / 2 + 0.05, BW + 0.1, BH + 0.1, {fill: 'none', stroke: Y, 'stroke-width': 0.04}, g);
    return {g, cs, ring, i};
  });
  const bDots = SP.hdots(P, slotX(8) + BW / 2, BY, blocks);
  const bBrace = SP.brace(P, slotX(0), BY - BH / 2 - 0.14, slotX(9) + BW, BY - BH / 2 - 0.14, '32 examples', {parent: blocks, fs: 36});
  const shT = P.text('', slotX(0) + 5.4, -1.75, 32, G, F, 'middle', blocks);
  // click to read: a thin yellow frame beside the row
  const det = P.el('g', {}, layTop), detF = SP.rect(P, 0, 0, 1, 1, {fill: '#000', stroke: Y, 'stroke-width': 0.022}, det), det1 = P.text('', 0, 0, 30, Y, F, 'start', det), det2 = P.text('', 0, 0, 30, W, F, 'start', det);

  const rowsFor = i => { const on = new Set([0, 1, 2, 3, 4, 5, 26, ...P1_X[i]]), r = []; [...on].sort((a, b) => a - b).forEach((v, j, a) => { if (j && v !== a[j - 1] + 1) r.push(null); r.push(v); }); return r; };
  function buildC() {   // C and the one-hot list share the same rows
    const next = rowsFor(ex);
    const same = next.join() === list.join() && M;
    if (same) { rowBoxes.forEach(b => b.remove()); rowBoxes = boxes(); return; }   // the next example can use other rows of the same list
    list = next; layC.textContent = ''; lay.querySelectorAll('.b1oh').forEach(e => e.remove());
    const pitch = Math.min(0.46, 4.15 / (list.length - 1)), fs = list.length > 10 ? 32 : 36;
    const labels = list.map(v => v === null ? null : P1_ITOS[v]);
    M = SP.matrix(P, labels, ['0', '1'], {parent: layC, pitch, fs, hit: 'c', ids: list});
    M.name = P.text('C', M.W / 2, 0.9, 36, W, F, 'middle', M.g);
    M.brace = SP.brace(P, 0, M.bot - 0.1, M.W, M.bot - 0.1, '27 × 2', {parent: M.g, fs: 36});
    L = SP.onehot(P, labels, 5, {parent: lay, pitch, fs}); L.g.classList.add('b1oh'); SP.to(L.g, -5.7, Y0);
    oh = SP.box(P, L.hotBox, L.g);
    M.five = SP.box(P, [0.08, M.rowY(5) + pitch / 2 - 0.01, M.W - 0.16, pitch - 0.02], M.g);
    M.selBox = SP.box(P, [0.08, 0, M.W - 0.16, pitch - 0.02], M.g);
    rowBoxes = boxes();
  }
  function boxes() { return [...new Set(P1_X[ex])].map(v => { const r = list.indexOf(v); return SP.box(P, [0.08, M.rowY(r) + M.pitch / 2 - 0.01, M.W - 0.16, M.pitch - 0.02], M.g); }); }
  function values() {
    buildC();
    M.set((r, c) => P1_row(C, list[r])[c]);
    const r5 = P1_row(C, 5), x3 = P1_X[ex];
    res.set((r, c) => r5[c]);
    pulled.set((r, c) => P1_row(C, x3[r])[c]); pullFly.set((r, c) => P1_row(C, x3[r])[c]);
    blockG.forEach(b => b.cs.forEach((r, q) => r.setAttribute('fill', SP.vc(P1_row(C, P1_X[b.i][q >> 1])[q & 1], 2))));
    chipG.textContent = '';
    x3.forEach((v, j) => { SP.to(P1_chip(P, P1_ITOS[v], chipG, Y, 0.72), chipX, UY - j * UP); P.text(String(v), chipX - 0.42, UY - j * UP, 26, G, F, 'end', chipG); });
    xName.textContent = 'X[' + ex + ']'; emName.textContent = 'emb[' + ex + ']';
    const sh = embS || [32, 3, 2];
    P1_set(shT, [['emb.shape = (', G], [sh.join(', '), P1_same(sh, [32, 3, 2]) ? Y : P1_C.R], [')', G]]);
  }
  // the whole picture at beat k, move mv, time t of that move. mv = REST is the end of the beat.
  function frame(k, mv, t) {
    const at = SP.at(mv, t), rest = mv === REST, x3 = P1_X[ex];
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    // beat 2: the headline's left side comes after both sides exist
    const eq = k === 2 ? at(5, [0, 0.4]) : 0; head2.slice(0, 2).forEach(s => s.setAttribute('fill-opacity', eq));
    // C
    const left = k === 3 ? at(0, [0, 0.35]) : 0;
    SP.to(M.g, SP.mix(CX, CL, left), Y0); M.dash(k === 0);
    SP.fade(M.colG, k === 0 ? 0 : k === 1 ? at(0, [0, 0.3]) : 1);
    SP.fade(M.name, k === 1 ? 1 : k === 0 ? 0.6 : 1);
    SP.fade(M.brace.g, k === 0 ? 0 : k === 1 ? at(1, [0, 1]) : 0.3);
    const dim2 = k === 2 ? at(4, [0, 0.6]) : 0, dim3 = k === 3 ? at(0, [0.1, 0.4]) : 0;
    M.rowG.forEach((g, r) => {
      const v = list[r], base = k === 0 ? 0 : k === 1 ? at(0, [r * 0.055, r * 0.055 + 0.4]) : k === 2 ? (r === 5 ? 1 : SP.mix(1, 0.3, dim2)) : (x3.includes(v) ? 1 : SP.mix(1, 0.3, dim3));
      SP.fade(g, sel === null ? base : v === sel ? 1 : Math.min(base, 0.33));
    });
    M.five.setAttribute('width', (M.W - 0.16) * (k === 2 ? (mv < 3 ? 0 : mv === 3 ? t : 1) : 0));
    SP.fade(M.five, k === 2 && mv >= 3 && (sel === null || sel === 5) ? 1 : 0);
    rowBoxes.forEach(b => SP.fade(b, k === 3 && sel === null ? at(0, [0.3, 0.6]) : 0));
    // beat 2
    const two = k === 2;
    SP.fade(L.g, two ? at(0, [0, 0.7]) : 0); SP.fade(ohName, two ? at(1, [0, 1]) : 0);
    L.rowG.forEach((g, r) => SP.fade(g, r === 5 ? 1 : SP.mix(1, 0.3, dim2)));
    SP.fade(L.frame, 1); SP.fade(oh, two ? at(3, [0, 0.15]) : 0);
    const ops = two ? at(2, [0, 1]) : 0, clear = sel === null ? 1 : 0;   // the detail frame opens where the result is
    SP.fade(opAt, ops); SP.fade(opEq, ops * clear); SP.fade(res.g, ops * clear);
    // the two numbers leave a copy behind and slide along the row into the empty bracket
    const fly = two ? at(4, [0, 1]) : 0;
    res.cell[0].forEach((x, c) => { x.setAttribute('x', SP.mix(CX + M.colX(c) - RX, res.colX(c), fly)); SP.fade(x, two ? at(4, [0, 0.15]) : 0); });
    resBox.set(two && clear ? at(5, [0, 0.72]) : 0);
    SP.fade(resName, two ? at(5, [0, 0.3]) * clear : 0); SP.fade(same, two ? at(5, [0.75, 1]) * clear : 0);
    // chips: on the first frame as the inputs, then beat 3
    const three = k === 3, keep = three && rest && open;
    SP.fade(up, sel === null ? 1 : 0.33);
    SP.fade(chipG, k === 0 ? 1 : three ? at(0, [0.3, 0.55]) : 0); SP.fade(xName, k === 0 ? 1 : three ? at(1, [0, 1]) : 0);
    const zx = k === 0 ? -2.8 : 0, zy = k === 0 ? -1.8 : 0;   // on the first frame the chips stand left of the empty C
    SP.to(chipG, zx, zy); SP.to(xName, zx, zy);
    arrows.forEach((a, j) => SP.fade(a, three ? at(0, [0.42 + j * 0.05, 0.62 + j * 0.05]) : 0));
    SP.fade(upFrame, keep ? 1 : 0);
    SP.fade(emName, three ? at(1, [0, 1]) : 0);
    // the lookup stays on screen; a copy of the pulled rows shrinks into its block
    const shrink = three ? at(2, [0, 1]) : 0, s = SP.mix(1, 0.28, shrink);
    const bx = slotX(ex === 31 ? 9 : ex) + BW / 2, X0 = -0.3, cxL = pulled.W / 2;
    SP.to(pulled.g, X0, UY);
    SP.fade(pulled.g, three ? at(0, [0.6, 1]) : 0);
    SP.to(pullFly.g, SP.mix(X0 + cxL, bx, shrink) - s * cxL, SP.mix(UY - UP, BY, shrink) + s * UP, s);
    SP.fade(pullFly.g, three ? at(2, [0, 0.05]) * (1 - at(2, [0.85, 1])) : 0);
    // the blocks
    SP.fade(blocks, three ? (sel === null ? 1 : 0.33) : 0);
    blocks.style.pointerEvents = three ? 'auto' : 'none';
    blockG.forEach(b => {
      const sl = b.i === 31 ? 9 : b.i, me = b.i === ex, o = me ? at(2, [0.85, 1]) : at(3, [sl * 0.05, sl * 0.05 + 0.45]);
      SP.fade(b.g, three ? (keep && !me ? 0.33 : o) : 0); SP.fade(b.ring, me ? 1 : 0);
    });
    SP.fade(bDots, three ? (keep ? 0.33 : at(3, [0.4, 0.8])) : 0);
    SP.fade(bBrace.path, three ? at(3, [0.5, 1]) : 0); SP.fade(bBrace.words, three ? at(4, [0, 1]) : 0);
    SP.fade(shT, three ? at(4, [0, 1]) : 0);
    // click to read
    SP.fade(M.selBox, sel === null ? 0 : 1);
    if (sel === null) SP.fade(det, 0); else {
      const r = list.indexOf(sel); M.selBox.setAttribute('y', -(M.rowY(r) + M.pitch / 2 - 0.01));
      const v = P1_row(C, sel), x = (k === 3 ? CL : CX) + M.W + 0.25;
      const yc = Math.max(-2.4, Math.min(2.4, Y0 + M.rowY(r)));
      det1.textContent = 'C[' + sel + '], ' + P1_q(P1_ITOS[sel]); det2.textContent = '[' + SP.sgn(v[0], 4) + ', ' + SP.sgn(v[1], 4) + ']';
      [det1, det2].forEach((d, j) => { d.setAttribute('x', x + 0.18); d.setAttribute('y', -(yc + 0.22 - j * 0.46)); });
      const w = Math.max(det1.getComputedTextLength(), det2.getComputedTextLength()) + 0.36;
      detF.setAttribute('x', x); detF.setAttribute('y', -(yc + 0.54)); detF.setAttribute('width', w); detF.setAttribute('height', 1.08);
      SP.fade(det, 1);
    }
  }
  function own() {   // a Mac run sends C with its 54 values, and emb as 'tensor (32, 3, 2) float32'
    const c = ownName(n, 'b1', 'C'), v = SP.vals(c), e = ownName(n, 'b1', 'emb');
    ownC = !!(v && v.length === 54); C = ownC ? v : P1_Cref; embS = P1_shape(e);
    strip.note(ownC ? 'your C: its 54 values' + (e ? '; emb: ' + e[1] : '') : c ? 'your C: ' + c[1] + '. Reference C.' : 'reference C (seed 2147483647)');
    values();
  }
  const m = (k, i) => t => frame(k, i, t);
  const PLAN = {
    1: [[1100, m(1, 0), 500], [500, m(1, 1)]],
    2: [[900, m(2, 0), 500], [500, m(2, 1), 400], [700, m(2, 2), 450], [1000, m(2, 3), 450], [1000, m(2, 4), 450], [1100, m(2, 5)]],
    3: [[1000, m(3, 0), 500], [500, m(3, 1), 1000], [1100, m(3, 2), 200], [900, m(3, 3), 300], [500, m(3, 4)]],
  };
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  let played = 0;
  function go(k) {
    sel = null; open = false;
    if (k < 3 && ex !== P1_RI) { ex = P1_RI; values(); }   // steps 1 and 2 use the rows of the running example
    if (!k) { played = 0; rest(); return; }
    const lead = k === 2 && played < 1 ? [[1, () => P.press(1)], ...PLAN[1], [1, () => { frame(1, REST, 1); P.press(2); }]] : [];   // the C line unlocks steps 1 and 2 together: the first play shows step 1 first
    played = Math.max(played, k);
    SP.moves(P, [...lead, ...PLAN[k], [1, () => frame(k, REST, 1)]], 450);
  }
  const pick = i => {
    if (i === ex && open && P.at === 3) { open = false; sel = null; rest(); P.say(null); return; }   // a second click clears
    ex = i; open = true; sel = null; values();
    if (P.at !== 3) P.press(3);
    rest(); const x3 = P1_X[ex];
    P.say('emb[' + ex + '] = C[' + esc('[' + x3.join(', ') + ']') + ']: <em>' + esc(x3.map(v => P1_ITOS[v]).join('')) + '</em> → ' + esc(P1_ITOS[P1_Y[ex]]));
  };
  P1_button(P, 'next example', () => { if (!P1_locked(P, 3)) pick(SLOT[(SLOT.indexOf(ex) + 1) % SLOT.length]); });
  const read = e => {
    const h = P1_hit(e), d = h ? h.dataset.h : '';
    if (d[0] === 'c' && P.at >= 1) { const i = +d.slice(1), v = P1_row(C, i); P.say('C[' + i + '] (' + esc(P1_q(P1_ITOS[i])) + ') = <em>[' + SP.sgn(v[0], 4) + ', ' + SP.sgn(v[1], 4) + ']</em>'); return d; }
    if (d[0] === 'e' && P.at === 3) return d;
    P.say(null); return '';
  };
  P.svg.addEventListener('pointermove', read);
  P.svg.addEventListener('click', e => {
    const d = read(e);
    if (d[0] === 'e') pick(+d.slice(1));
    else if (d[0] === 'c') { const i = +d.slice(1); sel = sel === i ? null : i; if (sel !== null) open = false; rest(); }
  });
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own(); rest(); });
  return P.box;
};
const P1_B1C = /\bC\s*=\s*torch\.(randn|rand|normal|empty)\(/;
UNLOCK['3:b1'] = {beats: [[P1_B1C], [P1_B1C], [/\bemb\s*=\s*(C\s*\[|F\.embedding\(|torch\.nn\.functional\.embedding\(|torch\.stack\()/]],
  show: ['C = torch.randn((27, 2))', 'C = torch.randn((27, 2))', 'emb = C[X]'], checks: [1, 3, 3]};

// Video 3 b2. Karpathy idea: the hidden layer wants 6 numbers per example; take character 0, 1 and 2 of every example
// and join them side by side along dimension 1: (32, 3, 2) becomes (32, 6).
// Quotes: "this concatenates a given sequence of tensors in a given dimension" (0:20:40); "removes a tensor dimension" (0:22:31).
STEPVIS['3:b2'] = n => {
  const P = stepPanel(['emb[:, 0, :] ...', 'torch.cat([...], 1)'], 'Point at a cell to read it.', k => go(k));
  P.zero = true;
  let bs = 3, xS = null;
  const strip = SP.strip(P, [['X', 'data'], ['C', 'learned'], ['cat', 'recipe'], ['W1 b1', 'learned'], ['W2 b2', 'learned'], ['Y', 'target']], 'cat');
  const WH = SP.WHITE, Y = P1_C.Y, G = P1_C.G, F = SP.SERIF, REST = 99, FS = 32, CW = 0.8, GAP = 0.5, PITCH = 0.53, Y0 = 1.72, CM = 0.35;
  const heads = [0, 1, 2].map(() => P1_head(P, []));
  const setHeads = () => {
    const sl = bs === 3 ? [['x = torch.cat([', P1_C.B], ['emb[:, 0, :], emb[:, 1, :], emb[:, 2, :]', Y], ['], 1)', P1_C.B]] : [['x = torch.cat(', P1_C.B], ['torch.unbind(emb, 1)', Y], [', 1)', P1_C.B]];
    const ct = bs === 3 ? [['x = torch.cat([emb[:, 0, :], emb[:, 1, :], emb[:, 2, :]], ', P1_C.B], ['1', Y], [')', P1_C.B]] : [['x = torch.cat(torch.unbind(emb, 1), ', P1_C.B], ['1', Y], [')', P1_C.B]];
    [[['emb', P1_C.B], ['   # (32, ' + bs + ', 2): ' + bs + ' rows of C per example', P1_C.D]], sl, ct].forEach((s, i) => P1_set(heads[i].firstChild, s));
  };
  const body = P.group(), ROWS = [0, 1, 2, 3, 4, null, 31], yr = r => Y0 - r * PITCH, TOP = Y0 + PITCH / 2 + 0.02, BOT = yr(6) - PITCH / 2 - 0.02;
  // pair j: apart, then joined. e = 0: three slices, e = 1: one row
  const total = e => bs * 2 * CW + (bs - 1) * GAP * (1 - e), PX = (j, e) => CM - total(e) / 2 + j * (2 * CW + GAP * (1 - e));
  let D = null;
  function build() {
    body.textContent = ''; setHeads();
    const {X} = P1_XY(bs), cells = [], labs = [], rowG = [];
    ROWS.forEach((ex, r) => {
      const g = P.el('g', {}, body); rowG.push(g);
      const lab = P.el('g', {}, g); labs.push(lab);
      if (ex === null) SP.vdots(P, 0, yr(r), lab, G);
      else P.text(X[ex].map(v => P1_ITOS[v]).join(''), 0, yr(r), FS, ex === P1_RI ? Y : G, F, 'end', lab);
      for (let j = 0; j < bs; j++) [0, 1].forEach(c => {
        const q = P.el('g', {}, g);
        if (ex === null) SP.vdots(P, 0, yr(r), q);
        else {
          const v = P1_row(P1_Cref, X[ex][j])[c];
          P1_fill(SP.rect(P, -CW / 2 + 0.04, yr(r) + PITCH / 2 - 0.04, CW - 0.08, PITCH - 0.08, {}, q), v, 2);
          q.dataset.h = ex + ',' + j + ',' + c;
        }
        cells.push({q, j, c});
      });
    });
    const bracket = sg => P.el('path', {d: 'M' + sg * 0.1 + ' ' + -TOP + 'H0V' + -BOT + 'H' + sg * 0.1, fill: 'none', stroke: WH, 'stroke-width': 0.03}, body);
    const slices = [...Array(bs)].map((_, j) => ({L: bracket(1), R: bracket(-1), fr: SP.box(P, [0, TOP - 0.03, 2 * CW - 0.08, TOP - BOT - 0.06], body), t: P.text('emb[:, ' + j + ', :]', 0, Y0 + 0.62, 30, Y, F, 'middle', body)}));
    const embN = P.text('emb', CM, Y0 + 0.66, 34, WH, F, 'middle', body), xN = P.text('x', CM, Y0 + 0.66, 34, WH, F, 'middle', body);
    const by = BOT - 0.1;
    const bE = SP.brace(P, PX(0, 0), by, PX(0, 0) + total(0), by, '32 × ' + bs + ' × 2', {parent: body, fs: 34, gap: 0.26});
    const bX = SP.brace(P, PX(0, 1), by, PX(0, 1) + total(1), by, '', {parent: body, fs: 34, gap: 0.26});
    const mul = P.text(bs + ' × 2 = ' + 2 * bs, CM, by - 1.02, 30, G, F, 'middle', body);
    D = {cells, labs, rowG, slices, embN, xN, bE, bX, mul};
  }
  function frame(k, mv, t) {
    const at = SP.at(mv, t), A = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    const join = A(2, 0), all = k === 1 ? at(2 * bs, [0, 1]) : 0, cur = Math.min(bs - 1, mv >> 1);
    // beat 1: one slice at a time, then all of them. Beat 2: they close up into one row
    const lit = j => { const e = at(2 * cur, [0, 0.6]); return k !== 1 ? 1 : SP.mix(j === cur ? (cur ? SP.mix(0.3, 1, e) : 1) : j === cur - 1 || !cur ? SP.mix(1, 0.3, e) : 0.3, 1, all); };
    const wide = bs === 3 && xS && xS.length === 2 ? xS[1] : 2 * bs;   // your x is narrower: its missing cells fade in beat 2
    D.cells.forEach(({q, j, c}) => { SP.to(q, PX(j, join) + (c + 0.5) * CW, 0); SP.fade(q, k === 1 ? lit(j) : k === 2 && 2 * j + c >= wide ? SP.mix(1, 0.15, join) : 1); });
    D.labs.forEach(g => SP.to(g, PX(0, join) - 0.2, 0));
    D.slices.forEach((s, j) => {
      const x = PX(j, join), on = k === 1 ? at(2 * j, [0, 0.6]) * SP.mix(j === cur ? 1 : 0.4, 1, all) : k === 2 ? 1 - join : 0;
      SP.to(s.L, x, 0); SP.to(s.R, x + 2 * CW, 0);
      SP.fade(s.L, j ? 1 - join : 1); SP.fade(s.R, j < bs - 1 ? 1 - join : 1);
      s.fr.setAttribute('x', x + 0.04); SP.fade(s.fr, on);
      s.t.setAttribute('x', x + CW); SP.fade(s.t, k === 1 ? at(2 * j + 1, [0, 1]) * SP.mix(j === cur ? 1 : 0.4, 1, all) : k === 2 ? 1 - join : 0);
    });
    SP.fade(D.embN, k === 0 ? 1 : k === 1 ? 1 - at(0, [0, 0.4]) : 0);
    SP.fade(D.bE.g, k < 2 ? 1 : 1 - join);
    const want = [32, 2 * bs], sh = bs === 3 && xS ? xS : want, ok = P1_same(sh, want);
    D.bX.words.textContent = ok ? sh.join(' × ') : 'your x: (' + sh.join(', ') + ')';
    [D.bX.words, D.bX.path].forEach(g => g.setAttribute(g === D.bX.path ? 'stroke' : 'fill', ok ? WH : P1_C.R));
    SP.fade(D.bX.g, A(2, 1)); SP.fade(D.xN, A(2, 2));
    D.mul.textContent = ok ? bs + ' × 2 = ' + 2 * bs : 'numbers above: reference'; SP.fade(D.mul, A(2, 2));
    D.rowG.forEach(g => SP.fade(g, ok || k < 2 ? 1 : 0.45));
  }
  function own() {   // a Mac run sends x as 'tensor (32, 6) float32': 192 values, too many to bring back
    const x = ownName(n, 'b2', 'x'); xS = P1_shape(x);
    strip.note(x ? 'your x: ' + x[1] + '. Its numbers: the given C.' : 'reference: the given C (seed 2147483647)');
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => k === 1 ? [...[...Array(bs)].flatMap((_, j) => [[900, m(1, 2 * j), 350], [400, m(1, 2 * j + 1), 500]]), [600, m(1, 2 * bs)]] : [[1000, m(2, 0), 500], [600, m(2, 1), 400], [500, m(2, 2)]];
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  let played = 0;
  function go(k) {
    if (!k) { played = 0; rest(); return; }
    const list = k === 2 && played < 1 ? P1_chain(P, plan, b => frame(b, REST, 1), 1, 2) : plan(k);   // the one line unlocks both beats: the first play shows beat 1 first
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => frame(k, REST, 1)]], 450);
  }
  const bsB = P1_button(P, 'block_size = 3', () => {
    bs = bs >= 5 ? 2 : bs + 1; bsB.textContent = 'block_size = ' + bs; bsB.setAttribute('aria-pressed', String(bs !== 3));
    build(); rest();
    P.say(bs === 3 ? 'block_size = <em>3</em>: three slices by hand.' : 'block_size = <em>' + bs + '</em>: <em>torch.unbind(emb, 1)</em> gives the ' + bs + ' slices.');
  });
  const read = e => {
    const h = P1_hit(e), d = h ? h.dataset.h : '';
    if (!d) { P.say(null); return; }
    const [r, j, c] = d.split(',').map(Number), v = P1_row(P1_Cref, P1_XY(bs).X[r][j])[c];
    P.say('emb[' + r + ', ' + j + ', ' + c + '] = <em>' + P1_f(v, 4) + '</em>' + (P.at === 2 ? ' = x[' + r + ', ' + (2 * j + c) + ']' : ''));
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  build(); own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own(); rest(); });
  return P.box;
};
UNLOCK['3:b2'] = {beats: [[/\bemb\s*\[\s*:\s*,\s*(\d|i|j|k)\b|torch\.unbind\(\s*emb|\bemb\.(view|reshape)\(/],
  [/torch\.cat\(.*\]\s*,\s*(dim\s*=\s*)?-?\d\s*\)|torch\.cat\(\s*torch\.unbind\(.*\)\s*,\s*(dim\s*=\s*)?-?\d\s*\)|\bx\s*=\s*emb\.(view|reshape)\(/]],
  show: ['x = torch.cat([emb[:, 0, :], emb[:, 1, :], emb[:, 2, :]], 1)', 'x = torch.cat([emb[:, 0, :], emb[:, 1, :], emb[:, 2, :]], 1)'], checks: [2, 2]};

// Video 3 b3. Karpathy idea: view gives the same numbers in a new shape and copies nothing (the storage is one row);
// then each hidden neuron weighs the 6 inputs, adds its bias, and tanh squashes the result into -1 to 1.
// Quotes: "no memory is being changed, copied, moved, or created" (0:24:53); "numbers between -1 and 1 because of the tanh" (0:28:07).
STEPVIS['3:b3'] = n => {
  const P = stepPanel(['emb.view(-1, 6)', '@ W1', '+ b1', 'torch.tanh'], 'Use the view buttons. Point at a cell, a number or a dot.', k => go(k));
  P.zero = true;
  let hS = null, view = [3, 6], from = [3, 3, 2], brFor = '';
  const strip = SP.strip(P, [['X', 'data'], ['C', 'learned'], ['W1 b1', 'learned'], ['W2 b2', 'learned'], ['Y', 'target']], 'W1 b1');
  const WH = SP.WHITE, Y = P1_C.Y, G = P1_C.G, D = '#999999', F = SP.SERIF, REST = 99;
  const heads = [
    [['emb', P1_C.B], ['   # (32, 3, 2); the first 3 examples: 18 numbers', P1_C.D]],
    [['h = torch.tanh(', P1_C.D], ['emb.view(-1, 6)', Y], [' @ W1 + b1)', P1_C.D]],
    [['h = torch.tanh(', P1_C.D], ['emb.view(-1, 6)', P1_C.B], [' @ W1', Y], [' + b1)', P1_C.D]],
    [['h = torch.tanh(', P1_C.D], ['emb.view(-1, 6) @ W1', P1_C.B], [' + b1', Y], [')', P1_C.D]],
    [['h = ', P1_C.B], ['torch.tanh(', Y], ['emb.view(-1, 6) @ W1 + b1', P1_C.B], [')', Y]],
  ].map(s => P1_head(P, s));
  // the 18 numbers of emb[:3], in storage order: the strip that never moves (M29)
  const S = []; for (let i = 0; i < 3; i++) P1_X[i].forEach(ix => S.push(...P1_row(P1_Cref, ix)));
  const SW = 0.74, SX = q => (q - 8.5) * SW, SY = 2.56, VP = 0.78, VY = 0.98;
  const top = P.group(), live = P.group();
  for (let q = 0; q < 18; q++) {
    const g = P.el('g', {}, top); g.dataset.h = 's' + q;
    SP.rect(P, SX(q) - SW / 2, SY + 0.6, SW, 0.8, {fill: 'transparent'}, g);
    P.text(SP.sgn(S[q]), SX(q), SY, 24, SP.vc(S[q], 2), F, 'middle', g);
    P.text(String(q), SX(q), SY + 0.34, 19, D, F, 'middle', g);
  }
  SP.brace(P, SX(0) - 0.3, SY - 0.24, SX(17) + 0.3, SY - 0.24, '18 numbers', {parent: top, fs: 28, gap: 0.2, depth: 0.16});
  const lc = S.map((v, q) => { const g = P.el('g', {}, live); g.dataset.h = 's' + q; const cell = P.el('g', {}, g); P1_fill(SP.rect(P, -VP / 2 + 0.03, 0.165, VP - 0.06, 0.33, {}, cell), v, 2); P.text(String(q), 0, 0, 19, WH, F, 'middle', cell); const val = P.text(SP.sgn(v), 0, 0, 20, SP.vc(v, 2), F, 'middle', g); return {g, cell, val}; });
  const vBr = P.el('g', {}, top), vT = P.text('', 0, -2.75, 30, G, F, 'middle', top);
  const where = (sh, q) => {   // the place of storage cell q in a view of shape sh, under the strip
    if (sh.length === 3) { const b = Math.floor(q / (sh[1] * sh[2])), r = Math.floor(q / sh[2]) % sh[1], c = q % sh[2], w = sh[2] * VP, all = sh[0] * w + (sh[0] - 1) * 0.5; return [-all / 2 + b * (w + 0.5) + (c + 0.5) * VP, VY - r * 0.46]; }
    const cols = sh[1], r = Math.floor(q / cols), c = q % cols; return [-cols * VP / 2 + (c + 0.5) * VP, VY - r * (sh[0] > 3 ? 0.385 : 0.46)];
  };
  const setBr = sh => {   // the brackets of a view, drawn again when the view changes
    if (brFor === sh.join()) return; brFor = sh.join(); vBr.textContent = '';
    const py = sh[0] > 3 && sh.length === 2 ? 0.385 : 0.46, rows = sh.length === 3 ? sh[1] : sh[0], cols = sh[sh.length - 1], tp = VY + py / 2 + 0.02, bt = VY - (rows - 1) * py - py / 2 - 0.02;
    if (sh.length === 3) for (let b = 0; b < sh[0]; b++) SP.to(P1_brk(P, cols * VP, tp, bt, vBr), where(sh, b * rows * cols)[0] - VP / 2, 0);
    else SP.to(P1_brk(P, cols * VP, tp, bt, vBr), -cols * VP / 2, 0);
  };
  // beats 2 to 4: x[2] @ W1, plus b1, then tanh, for the first 6 of the 100 neurons
  const xin = P1_X[P1_RI].flatMap(ix => P1_row(P1_Cref, ix)), W1c = P1_D.W1f || P1_D.W1c || Array(36).fill(0), B1 = P1_D.b1f || P1_D.b1 || Array(6).fill(0), PRE = P1_D.pre || Array(100).fill(0);
  const dotTo = (j, i) => { let a = 0; for (let r = 0; r <= i; r++) a += xin[r] * W1c[j * 6 + r]; return a; };
  const PI = 0.5, MY0 = 1.6, MY = r => MY0 - r * PI, XX = -5.05, XW = 3.3, WX = -2.8, CWD = 0.55;
  const mm = P.group(), nmz = P.group(); nmz.style.pointerEvents = 'none';
  const xBr = P1_brk(P, XW, MY0 + PI / 2 + 0.02, MY(3) - PI / 2 - 0.02, mm); SP.to(xBr, XX - XW / 2, 0);
  const M = {g: P.el('g', {}, mm), bot: -5 * PI - PI / 2 - 0.02}, MW = 5 * CWD;
  P1_brk(P, MW, PI / 2 + 0.02, M.bot, M.g); SP.to(M.g, WX, MY0);
  // W1 as numbers, one column per neuron
  for (let c = 0; c < 4; c++) { P.text(String(c), (c + 0.5) * CWD, PI / 2 + 0.24, 26, D, F, 'middle', M.g); for (let r = 0; r < 6; r++) { const w = W1c[c * 6 + r], q = SP.rect(P, c * CWD + 0.05, -r * PI + PI / 2 - 0.04, CWD - 0.1, PI - 0.08, {fill: 'transparent'}, M.g); P.text(SP.sgn(w), (c + 0.5) * CWD, -r * PI, 20, SP.vc(w, 2), F, 'middle', M.g).style.pointerEvents = 'none'; q.dataset.h = 'w' + r + ',' + c; } }
  for (let r = 0; r < 6; r++) SP.hdots(P, 4.5 * CWD, -r * PI, M.g);
  for (let c = 0; c < 6; c++) SP.vdots(P, XX - XW / 2 + (c + 0.5) * CWD, MY(3), mm);
  // the whole W1 (6 x 100) as a picture, before it shortens to 6 columns and dots
  const FW = 0.06, fullG = P.el('g', {}, mm), fullC = [];
  fullG.style.pointerEvents = 'none';
  for (let c = 0; c < 100; c++) for (let r = 0; r < 6; r++) { const q = SP.rect(P, WX + c * FW, MY(r) + PI / 2 - 0.04, FW - 0.01, PI - 0.08, {}, fullG); P1_fill(q, W1c[c * 6 + r] || 0, 2); fullC.push([q, c]); }
  let fullAt = -1;
  const squeeze = u => { if (u === fullAt) return; fullAt = u; fullC.forEach(([q, c]) => { q.setAttribute('x', c < 4 ? SP.mix(WX + c * FW, WX + c * CWD + 0.05, u) : SP.mix(WX + c * FW, WX + 4.5 * CWD, u)); q.setAttribute('width', c < 4 ? SP.mix(FW - 0.01, CWD - 0.1, u) : (FW - 0.01) * (1 - u)); }); };
  const opAt = P.text('@', WX - 0.3, MY(2.5), 30, WH, F, 'middle', nmz), opEq = P.text('=', WX + MW + 0.26, MY(2.5), 36, WH, F, 'middle', nmz);
  const xName = P.text('emb.view(-1, 6)', XX, MY0 + 0.52, 28, WH, F, 'middle', nmz), wName = P.text('W1', WX + MW / 2, MY0 + 0.86, 30, WH, F, 'middle', nmz);
  const wBrace = SP.brace(P, WX, M.bot + MY0 - 0.08, WX + MW, M.bot + MY0 - 0.08, '6 × 100', {parent: nmz, fs: 30, gap: 0.22, depth: 0.16});
  const wFull = SP.brace(P, WX, M.bot + MY0 - 0.08, WX + 100 * FW, M.bot + MY0 - 0.08, '6 × 100', {parent: nmz, fs: 30, gap: 0.22, depth: 0.16});
  // while the boxes walk: the pair of numbers now in the boxes, and the sum so far
  const term = P.text('', -6.4, -2.2, 30, Y, F, 'start'); term.style.pointerEvents = 'none';
  const xBox = SP.rect(P, XX - XW / 2 + 0.05, 0, XW - 0.1, 0, {fill: 'none', stroke: Y, 'stroke-width': 0.035}), wBox = SP.rect(P, 0, 0, CWD - 0.04, 0, {fill: 'none', stroke: Y, 'stroke-width': 0.035});
  // row-column style: h is a matrix too. Row i of emb and column j of W1 give h[i, j]
  const rc = (() => {
    const HX = 0.45, g = P.group(), cells = [0, 1, 2].map(r => [0, 1, 2, 3].map(c => { const q = P.el('g', {}, g); q.dataset.h = 'q' + r + ',' + c; SP.rect(P, HX + c * CWD, MY(r) + PI / 2, CWD, PI, {fill: 'transparent'}, q); return P.text('', HX + (c + 0.5) * CWD, MY(r), 20, WH, F, 'middle', q); }));
    SP.to(P1_brk(P, 5 * CWD, MY0 + PI / 2 + 0.02, MY(3) - PI / 2 - 0.02, g), HX, 0);
    [0, 1, 2].forEach(r => SP.hdots(P, HX + 4.5 * CWD, MY(r), g)); [0, 1, 2, 3].forEach(c => SP.vdots(P, HX + (c + 0.5) * CWD, MY(3), g));
    P.text('h', HX + 2.5 * CWD, MY0 + 0.52, 28, WH, F, 'middle', g);
    const b = P.group(); [0, 1, 2, 3].forEach(c => P.text(SP.sgn(B1[c]), HX + (c + 0.5) * CWD, -0.55, 20, SP.vc(B1[c], 2), F, 'middle', b)); SP.hdots(P, HX + 4.5 * CWD, -0.55, b); P.text('+ b1', HX - 0.08, -0.55, 26, Y, F, 'end', b);
    const hB = SP.brace(P, HX, -1.22, HX + 5 * CWD, -1.22, '32 × 100', {parent: g, fs: 30, gap: 0.22, depth: 0.16}), eB = SP.brace(P, XX - XW / 2, -0.32, XX + XW / 2, -0.32, '32 × 6', {parent: nmz, fs: 30, gap: 0.22, depth: 0.16});
    return {g, cells, b, hB, eB};
  })();
  // beat 4: the tanh curve and the 100 pre-activations of x[2]
  const TX0 = 5.2, TU = 0.175, TV = 1.25, TY0 = 0.35, tc = P.group();
  SP.rect(P, TX0 - 1.6, TY0 + TV, 3.2, 2 * TV, {fill: Y, 'fill-opacity': 0.06}, tc);
  P.el('line', {x1: TX0 - 1.7, y1: -TY0, x2: TX0 + 1.7, y2: -TY0, stroke: '#888888', 'stroke-width': 0.02}, tc);
  P.el('line', {x1: TX0, y1: -(TY0 + TV + 0.2), x2: TX0, y2: -(TY0 - TV - 0.2), stroke: '#888888', 'stroke-width': 0.02}, tc);
  let d = ''; for (let u = -9; u <= 9.01; u += 0.25) d += (d ? ' L ' : 'M ') + (TX0 + u * TU) + ' ' + -(TY0 + Math.tanh(u) * TV);
  P.el('path', {d, fill: 'none', stroke: Y, 'stroke-width': 0.035}, tc);
  [[1, '1'], [-1, '−1']].forEach(([v, s]) => P.text(s, TX0 - 1.72, TY0 + v * TV, 26, G, F, 'end', tc));
  P.text('tanh', TX0 + 1.3, TY0 - 0.95, 30, Y, F, 'middle', tc);
  const dots = PRE.map((v, j) => { const c = P.el('circle', {r: j < 6 ? 0.07 : 0.045, fill: j === 0 ? Y : P1_C.B, 'fill-opacity': j < 6 ? 1 : 0.6}, tc); c.dataset.h = 'd' + j; return c; });
  function frame(k, mv, t) {
    const at = SP.at(mv, t), A = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    // beats 0 and 1: the strip, and the same 18 numbers read as a view
    const sh = k === 0 ? [3, 3, 2] : view, slide = k === 1 ? at(0, [0, 1]) : 1, a = k === 1 ? from : sh;
    const clr = A(2, 0, [0, 0.5]), fly = A(2, 0, [0.2, 1]), mat = A(2, 0, [0.4, 1]), nm = A(2, 1), dimE = A(4, 0), low = SP.mix(1, 0.2, dimE);
    lc.forEach((c, q) => {
      const g = c.g, p = where(a, q), r = where(sh, q), x = SP.mix(p[0], r[0], slide), y = SP.mix(p[1], r[1], slide), tx = XX - XW / 2 + (q % 6 + 0.5) * CWD, ty = MY(Math.floor(q / 6));
      SP.to(g, SP.mix(x, tx, fly), SP.mix(y, ty, fly)); SP.fade(g, low); g.style.pointerEvents = 'auto';
      SP.fade(c.cell, 1 - fly); SP.fade(c.val, fly);   // in a view: a cell with its place in the strip. x[2] is one row, so it reads as numbers
    });
    SP.fade(top, 1 - clr); top.style.pointerEvents = k < 2 ? 'auto' : 'none';
    setBr(k === 1 && mv === 0 ? from : sh); SP.fade(vBr, k === 1 ? (mv === 0 ? 1 - at(0, [0, 0.25]) : at(1, [0, 1])) : 1);
    vT.textContent = 'emb[:3].view(' + sh.join(', ') + '): same 18 numbers, no copy'; SP.fade(vT, k === 1 ? at(1, [0, 1]) : k === 0 ? 0 : 1);
    SP.fade(mm, mat * low); SP.fade(xBr, 1); SP.fade(nmz, nm * low);
    // beat 2: the empty column first, then the boxes walk down x[2] and down column j of W1, and the sum counts up in place
    let cur = -1, ci = 0, u = 0;
    if (k === 2 && mv === 3) { cur = 0; ci = Math.min(5, Math.floor(t * 6)); } else if (k === 2 && mv === 4) { u = Math.min(4.999, t * 5); cur = 1 + Math.floor(u); ci = Math.floor((u % 1) * 6); }
    const allDone = k > 2 || (k === 2 && mv > 4), sq = A(2, 2);
    const tall = (ci + 1) * PI;
    [xBox, wBox].forEach(b => { b.setAttribute('y', -(MY0 + PI / 2)); b.setAttribute('height', tall); SP.fade(b, cur >= 0 ? 1 : 0); });
    if (cur >= 0) wBox.setAttribute('x', WX + cur * CWD + 0.02);
    squeeze(sq); SP.fade(fullG, 1 - A(2, 2, [0.85, 1])); SP.fade(M.g, A(2, 2, [0.85, 1])); M.g.style.pointerEvents = sq === 1 ? 'auto' : 'none';
    wName.setAttribute('x', SP.mix(WX + 50 * FW, WX + 3.5 * CWD, sq));
    SP.fade(wFull.path, 1 - A(2, 2, [0, 0.5])); SP.fade(wFull.words, 1 - A(2, 2, [0, 0.5])); SP.fade(wBrace.path, A(2, 2, [0.5, 1])); SP.fade(wBrace.words, A(2, 2, [0.5, 1])); SP.fade(opEq, A(2, 2, [0.85, 1]));
    SP.fade(term, cur === 0 ? 1 : 0);
    if (cur >= 0) { const w = W1c[cur * 6 + ci]; term.textContent = 'neuron ' + cur + ':  ' + SP.sgn(xin[ci], 2) + ' × ' + SP.sgn(w, 2) + ' = ' + SP.sgn(xin[ci] * w, 2) + ',  sum ' + SP.sgn(dotTo(cur, ci), 2); }
    mm.style.pointerEvents = k >= 2 ? 'auto' : 'none';
    const addE = A(3, 1), th = A(4, 2);
    {
      let e = -1, cp = 0;
      if (k === 2 && mv === 3) { e = 0; cp = Math.min(5, Math.floor(t * 6)); } else if (k === 2 && mv === 4) { const u = Math.min(5.399, t * 5.4); if (u < 3) { e = 1 + Math.floor(u); cp = Math.floor((u % 1) * 6); } else { const v = (u - 3) / 0.3; e = 4 + Math.floor(v); cp = Math.floor((v % 1) * 6); } }
      const rr = e < 0 ? -1 : Math.floor(e / 4), cc = e < 0 ? -1 : e % 4, sumTo = (r, c, n) => { let a = 0; for (let i = 0; i <= n; i++) a += S[r * 6 + i] * W1c[c * 6 + i]; return a; };
      [xBox, wBox].forEach(b => SP.fade(b, e >= 0 ? 1 : 0));
      if (e >= 0) { SP.put(xBox, [XX - XW / 2 + 0.02, MY(rr) - PI / 2, (cp + 1) * CWD - 0.04, PI]); SP.put(wBox, [WX + cc * CWD + 0.02, MY0 + PI / 2 - (cp + 1) * PI, CWD - 0.04, (cp + 1) * PI]); }
      SP.fade(term, e === 0 ? 1 : 0);
      if (e === 0) { const x0 = S[cp], w = W1c[cp]; term.textContent = 'h[0, 0]:  ' + SP.sgn(x0, 2) + ' × ' + SP.sgn(w, 2) + ' = ' + SP.sgn(x0 * w, 2) + ',  sum ' + SP.sgn(sumTo(0, 0, cp), 2); }
      SP.fade(rc.g, k >= 2 ? A(2, 2, [0.7, 1]) : 0); rc.g.style.pointerEvents = k >= 2 && sq === 1 ? 'auto' : 'none';
      rc.cells.forEach((row, r) => row.forEach((c, j) => { const q = r * 4 + j, on = allDone || (e >= 0 && q <= e), raw = !on ? 0 : q === e ? sumTo(r, j, cp) : sumTo(r, j, 5) + B1[j] * addE, val = SP.mix(raw, Math.tanh(raw), th); c.textContent = on ? (th > 0.5 ? SP.sgn(val, 2) : SP.sgn(val)) : ''; c.setAttribute('fill', SP.vc(val, th > 0.5 ? 1 : 4)); }));
      const drop = A(3, 0); SP.to(rc.b, 0, 0); SP.fade(rc.b, drop * SP.mix(1, 0.45, addE));
      const hs2 = hS || [32, 100], ok2 = P1_same(hs2, [32, 100]); rc.hB.words.textContent = ok2 ? '32 × 100' : 'your h: (' + hs2.join(', ') + ')'; rc.hB.words.setAttribute('fill', ok2 ? WH : P1_C.R);
      SP.fade(rc.eB.path, 1); SP.fade(rc.eB.words, 1);
    }
    // beat 4
    SP.fade(tc, A(4, 0, [0.3, 1])); tc.style.pointerEvents = k === 4 ? 'auto' : 'none';
    dots.forEach((c, i) => { const x = Math.max(-9, Math.min(9, PRE[i])), y = Math.tanh(PRE[i]) * A(4, 1, [(i % 20) * 0.025, 0.5 + (i % 20) * 0.025]); c.setAttribute('cx', TX0 + x * TU); c.setAttribute('cy', -(TY0 + y * TV)); });
  }
  function own() {   // a Mac run sends h as 'tensor (32, 100) float32': 3200 values, too many to bring back
    const x = ownName(n, 'b3', 'h'); hS = P1_shape(x);
    strip.note(x ? 'your h: ' + x[1] + '. Its numbers: the given C, W1, b1.' : 'reference: the given C, W1, b1 (seed 2147483647)');
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[1000, m(1, 0), 450], [500, m(1, 1)]],
    2: [[1000, m(2, 0), 450], [500, m(2, 1), 500], [900, m(2, 2), 400], [1600, m(2, 3), 400], [5400, m(2, 4), 300], [1, m(2, 5)]],
    3: [[900, m(3, 0), 400], [800, m(3, 1)]],
    4: [[800, m(4, 0), 300], [1100, m(4, 1), 400], [800, m(4, 2), 300], [500, m(4, 3)]],
  })[k];
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  let played = 0, busy = false;   // played: the last beat that finished, so typing with pauses still plays each beat. busy: a chain runs, so a Run result must not cut it
  const reset = () => { from = [3, 3, 2]; view = [3, 6]; viewB.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.v === '3,6'))); };
  function go(k) {
    if (!k) { played = 0; busy = false; reset(); rest(); return; }
    if (k === 1 || !played) reset();
    const f = P1_from(P, played, k), end = b => { frame(b, REST, 1); played = Math.max(played, b); };
    const list = f < k ? P1_chain(P, plan, end, f, k) : plan(k);   // the one line unlocks all 4 beats: the first play shows each one that has not finished
    busy = true;
    SP.moves(P, [...list, [1, () => { end(k); busy = false; }]], 450);
  }
  // the view buttons: Karpathy's own views of 18 numbers
  const viewB = [[2, 9], [9, 2], [3, 3, 2], [3, 6]].map(sh => {
    const b = P1_button(P, 'view(' + (sh.join(',') === '3,6' ? '-1, 6' : sh.join(', ')) + ')', () => {
      if (P1_locked(P, 1)) return;
      busy = false; from = P.at === 0 ? [3, 3, 2] : view; view = sh;
      if (P.at !== 1) P.press(1);
      viewB.forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      SP.moves(P, [[1100, m(1, 0), 250], [400, m(1, 1)], [1, () => frame(1, REST, 1)]], 450);
      P.say('view(<em>' + sh.join(', ') + '</em>): the strip is the same. Only the way it is read changes.');
    });
    b.dataset.v = sh.join(','); b.setAttribute('aria-pressed', String(sh.join(',') === '3,6'));
    return b;
  });
  const read = e => {
    const h = P1_hit(e), d = h ? h.dataset.h : '';
    if (d[0] === 's') { const q = +d.slice(1); P.say('storage[' + q + '] = <em>' + P1_f(S[q], 4) + '</em>'); }
    else if (d[0] === 'w') { const [r, c] = d.slice(1).split(',').map(Number); P.say('W1[' + r + ', ' + c + '] = <em>' + P1_f(W1c[c * 6 + r], 4) + '</em>'); }
    else if (d[0] === 'q') { const [r, c] = d.slice(1).split(',').map(Number); let a = B1[c]; for (let i = 0; i < 6; i++) a += S[r * 6 + i] * W1c[c * 6 + i]; P.say('h[' + r + ', ' + c + '] = emb row ' + r + ' · W1[:, ' + c + '] + b1[' + c + '] = ' + P1_f(a, 4) + ', tanh → <em>' + P1_f(Math.tanh(a), 4) + '</em>'); }
    else if (d[0] === 'd') { const j = +d.slice(1); P.say('neuron ' + j + ': ' + P1_f(PRE[j], 4) + ' → tanh = <em>' + P1_f(Math.tanh(PRE[j]), 4) + '</em>'); }
    else P.say(null);
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own(); if (!busy) rest(); });
  return P.box;
};
UNLOCK['3:b3'] = {beats: [[/\bemb\.(view|reshape)\(|torch\.reshape\(\s*emb|torch\.cat\(\s*torch\.unbind\(\s*emb/], [/@\s*W1\b|torch\.matmul\([^)]*\bW1\b|\.(mm|matmul)\(\s*W1\b/],
  [/\bW1\s*\)?\s*\+\s*b1\b|\bb1\s*\+/], [/\bh\s*=\s*(torch|F)\.tanh\(.*\bb1\b|\bh\s*=\s*\(.*\bb1\s*\)\s*\.tanh\(/]],
  show: ['h = torch.tanh(emb.view(-1, 6) @ W1 + b1)', 'h = torch.tanh(emb.view(-1, 6) @ W1 + b1)', 'h = torch.tanh(emb.view(-1, 6) @ W1 + b1)', 'h = torch.tanh(emb.view(-1, 6) @ W1 + b1)'], checks: [1, 3]};

// Video 3 b4. Karpathy idea: the output layer is the hidden layer again without tanh: 100 hidden numbers in,
// 27 logits out, one for each possible next character.
// Quotes: "27 because we have 27 possible characters" (0:29:27); "this is the expensive layer" (0:07:58).
STEPVIS['3:b4'] = n => {
  const P = stepPanel(['W2 = torch.randn((100, 27))', 'b2 = torch.randn(27)', 'logits = h @ W2 + b2', 'logits[2]'], 'Point at a bar to read it.', k => go(k));
  P.zero = true;
  let ownB2 = null, lS = null;
  const strip = SP.strip(P, [['X', 'data'], ['C', 'learned'], ['W1 b1', 'learned'], ['W2 b2', 'learned'], ['Y', 'target']], 'W2 b2');
  const WH = SP.WHITE, Y = P1_C.Y, G = P1_C.G, F = SP.SERIF, REST = 99;
  const heads = [
    [['h', P1_C.B], ['   # (32, 100): 100 hidden numbers per example', P1_C.D]],
    [['W2 = torch.randn(', P1_C.B], ['(100, 27)', Y], [')', P1_C.B]],
    [['b2 = torch.randn(', P1_C.B], ['27', Y], [')', P1_C.B]],
    [['logits = ', P1_C.B], ['h @ W2', Y], [' + b2', P1_C.B]],
    [['logits[2]', Y], ["   # '.em' → ?", P1_C.D]],
  ].map(s => P1_head(P, s));
  const PRE = P1_D.pre || Array(100).fill(0), L = P1_D.logits || Array(27).fill(0), B2 = P1_D.b2 || Array(27).fill(0), TOP = L.indexOf(Math.max(...L));
  // 7 of the 27 rows: the first three, the top logit, the label m and its neighbour, the last. Dots mark the rows left out
  const ids = [...new Set([0, 1, 2, TOP, 13, 14, 26])].sort((a, b) => a - b), ROWS = [];
  ids.forEach((v, j) => { if (j && v !== ids[j - 1] + 1) ROWS.push(null); ROWS.push(v); });
  const HX = -5.45, HY = j => 2.05 - j * 0.36, OP = 0.46, OY = r => 2.28 - r * OP, OX = -2.1, BX = -1.32, LX = -0.5, QX = 0.72, ZX = 2.45, BU = 0.095, QY = 2.28, QP = 0.46;
  const edges = P.group(), wave = P.group(), hid = P.group(), out = P.group();
  [edges, wave, hid].forEach(g => { g.style.pointerEvents = 'none'; });
  ROWS.forEach((v, r) => { if (v !== null) for (let j = 0; j < 12; j++) {
    P.el('line', {x1: HX + 0.15, y1: -HY(j), x2: OX - 0.11, y2: -OY(r), stroke: P1_C.K, 'stroke-width': 0.01}, edges);
    if ((r + j) % 3 === 0) P.el('line', {x1: HX + 0.15, y1: -HY(j), x2: OX - 0.11, y2: -OY(r), stroke: Y, 'stroke-width': 0.014, 'stroke-dasharray': '6 6', pathLength: 6}, wave);
  } });
  for (let j = 0; j < 12; j++) { const v = Math.tanh(PRE[j]); P.el('circle', {cx: HX, cy: -HY(j), r: 0.14, fill: v >= 0 ? P1_C.B : P1_C.R, 'fill-opacity': Math.abs(v), stroke: G, 'stroke-width': 0.02}, hid); }
  SP.vdots(P, HX, HY(12) + 0.02, hid, G);
  P.text('h[2]', HX, 2.5, 30, WH, F, 'middle', hid);
  SP.brace(P, HX - 0.28, 2.2, HX - 0.28, -2.3, '100', {parent: hid, fs: 30, gap: 0.14, depth: 0.16, anchor: 'end'});
  const rows = ROWS.map((v, r) => {
    const g = P.el('g', {}, out), y = OY(r);
    if (v === null) { [OX, BX, LX].forEach(x => SP.vdots(P, x, y, g, G)); return {v, g}; }
    const node = P.el('circle', {cx: OX, cy: -y, r: 0.1, fill: '#000', stroke: G, 'stroke-width': 0.018}, g);
    const bbox = SP.rect(P, BX - 0.36, y + 0.2, 0.72, 0.4, {fill: 'none', stroke: P1_C.R, 'stroke-width': 0.026}, g), bv = P.text('', BX, y, 28, WH, F, 'middle', g);
    P.text(P1_ITOS[v], LX, y, 30, v === 13 ? Y : G, F, 'middle', g);
    return {v, g, node, bbox, bv};
  });
  const list = P1_logitList(P, {top: 2.3, lx: QX, zx: ZX, bu: BU, y0: QY, pitch: QP}), S0 = P1_short(L, 13, 5), yq = v => QY - S0.slot(S0.named.indexOf(v)) * QP;
  const tgt = SP.drawBox(P, [ZX - 0.06, yq(13) + 0.2, L[13] * BU + 0.12, 0.4]); tgt.el.style.pointerEvents = 'none';
  const topT = P.text(P1_ITOS[TOP] + ' ' + SP.sgn(L[TOP]), ZX + L[TOP] * BU + 0.12, yq(TOP), 30, WH, F, 'start'), mT = P.text("label 'm' " + SP.sgn(L[13]), ZX + L[13] * BU + 0.18, yq(13), 30, Y, F, 'start');
  const qBrace = SP.brace(P, QX - 0.25, QY - 7 * QP - 0.3, ZX + TOP * 0 + 2.6, QY - 7 * QP - 0.3, '27', {fs: 30, gap: 0.2, depth: 0.16});
  const wN = P.text('W2  100 × 27', -3.75, 2.62, 30, WH, F, 'middle'); wN.dataset.h = 'w';
  const bN = P.text('b2', BX, 2.72, 28, P1_C.B, F, 'middle', out), lN = P.text('logits[2]', ZX + 1, 2.72, 30, WH, F, 'middle');
  const oBrace = SP.brace(P, OX - 0.18, OY(ROWS.length - 1) - 0.27, LX + 0.2, OY(ROWS.length - 1) - 0.27, '27', {parent: out, fs: 30, gap: 0.2, depth: 0.16});
  const shT = P.text('', ZX + 1, QY - 7 * QP - 1.05, 30, Y, F, 'middle');
  [topT, mT, qBrace.g, shT, lN].forEach(g => { g.style.pointerEvents = 'none'; });
  function frame(k, mv, t) {
    const at = SP.at(mv, t), A = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    const e1 = A(1, 0), g3 = A(3, 1), srt = A(3, 2), sh2 = A(3, 3), f = A(4, 0), bb = ownB2 || B2;
    // beat 1: the edges, then their name. Beat 3: the wave, then the bars grow while the edges dim
    SP.fade(edges, e1 * SP.mix(1, 0.3, g3)); SP.fade(out, SP.mix(0.4, 1, e1) * SP.mix(1, 0.35, g3)); SP.fade(wN, A(1, 1) * SP.mix(1, 0.5, g3));
    SP.fade(oBrace.g, A(1, 1));
    SP.fade(wave, k === 3 && mv === 0 ? 1 : 0); if (k === 3 && mv === 0) wave.querySelectorAll('line').forEach(p => p.setAttribute('stroke-dashoffset', 6 - 12 * t));
    rows.forEach((R, r) => {
      if (R.v === null) return;
      const i = R.v, v = L[i], d = ownB2 && Math.abs(ownB2[i] - B2[i]) > 1e-3;
      R.bv.textContent = SP.sgn(bb[i]); R.bv.setAttribute('fill', d ? P1_C.R : SP.vc(bb[i], 2)); SP.fade(R.bv, A(2, 0, [r * 0.05, 0.5 + r * 0.05]));
      SP.fade(R.bbox, d ? A(2, 0, [r * 0.05, 0.5 + r * 0.05]) : 0);
      R.node.setAttribute('fill', v >= 0 ? P1_C.B : P1_C.R); R.node.setAttribute('fill-opacity', g3 * Math.min(1, Math.abs(v) / 15));
    });
    SP.fade(bN, A(2, 1)); SP.fade(lN, A(3, 1, [0.4, 1]));
    SP.fade(list.g, g3 > 0 ? 1 : 0); list.g.style.pointerEvents = k >= 3 ? 'auto' : 'none'; list.set(L, srt, sh2, g3);
    list.rows.forEach((r, i) => { if (f > 0 && i !== 13 && i !== TOP) r.bar.setAttribute('fill-opacity', SP.mix(0.85, 0.35, f)); else r.bar.setAttribute('fill-opacity', 0.85); });
    SP.fade(qBrace.g, sh2);
    const want = [32, 27], ls = lS || want, ok = P1_same(ls, want);
    shT.textContent = '(' + ls.join(', ') + ')'; shT.setAttribute('fill', ok ? Y : P1_C.R); SP.fade(shT, A(3, 4));
    // beat 4: read the row: the biggest logit, and the label m
    tgt.set(f); SP.fade(topT, A(4, 1)); SP.fade(mT, A(4, 1));
  }
  function own() {   // a Mac run sends b2 with its 27 values; logits as 'tensor (32, 27) float32' (864 values: too many)
    const b = ownName(n, 'b4', 'b2'), v = SP.vals(b), l = ownName(n, 'b4', 'logits');
    ownB2 = v && v.length === 27 ? v : null; lS = P1_shape(l);
    const same = ownB2 && ownB2.every((x, i) => Math.abs(x - B2[i]) < 1e-3);
    strip.note(ownB2 ? 'your b2: 27 values, ' + (same ? 'as the seed gives' : 'not as the seed gives') : 'reference: seed 2147483647');
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[1000, m(1, 0), 450], [500, m(1, 1)]],
    2: [[900, m(2, 0), 300], [400, m(2, 1)]],
    3: [[1000, m(3, 0), 450], [1000, m(3, 1), 800], [1100, m(3, 2), 800], [1000, m(3, 3), 300], [500, m(3, 4)]],
    4: [[800, m(4, 0), 300], [500, m(4, 1)]],
  })[k];
  const WS = 'W2: 100 × 27 = <em>2,700</em> weights';
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  let played = 0;
  function go(k) {
    if (!k) { played = 0; rest(); return; }
    const f = P1_from(P, played, k), list = f < k ? P1_chain(P, plan, b => frame(b, REST, 1), f, k) : plan(k);   // the logits line unlocks beats 3 and 4 together: the first play shows beat 3 first
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => { frame(k, REST, 1); if (k === 1) P.say(WS); }]], 450);
  }
  const read = e => {
    const h = P1_hit(e), d = h ? h.dataset.h : '';
    if (d[0] === 'b' && P.at >= 3) { const i = +d.slice(1); P.say('logits[2, ' + i + '] (' + esc(P1_q(P1_ITOS[i])) + ') = <em>' + P1_f(L[i], 4) + '</em>' + (i === 13 ? ': the label' : '')); }
    else if (d === 'w' && P.at >= 1) P.say(WS);
    else P.say(null);
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own(); rest(); });
  return P.box;
};
const P1_B4L = /\blogits\s*=\s*(.*@\s*W2\b|torch\.matmul\(\s*h\b|h\.(mm|matmul)\()/;
UNLOCK['3:b4'] = {beats: [[/\bW2\s*=\s*torch\.(randn|rand)\(/], [/\bb2\s*=\s*torch\.(randn|rand)\(/], [P1_B4L], [P1_B4L]],
  show: ['W2 = torch.randn((100, 27))', 'b2 = torch.randn(27)', 'logits = h @ W2 + b2', 'logits = h @ W2 + b2'], checks: [1, 3]};

// Video 3 b5. Karpathy idea: exp turns logits into fake counts, dividing by the row sum makes probabilities;
// pluck the probability of the right next character in every row; the loss is the mean of minus their log.
// Quotes: "every row of prob sums to one" (0:30:20); "pluck out the probability assigned to the correct character" (0:30:50).
STEPVIS['3:b5'] = n => {
  const P = stepPanel(['logits.exp()', '/ counts.sum(1)', 'prob[arange(32), Y]', '-log().mean()'], 'Use the logit buttons. Point at a row or a bar.', k => go(k));
  P.zero = true;
  let dm = 0, ownL = null;
  const strip = SP.strip(P, [['X', 'data'], ['C', 'learned'], ['W1 b1', 'learned'], ['W2 b2', 'learned'], ['exp, normalise', 'recipe'], ['Y', 'target']], 'exp, normalise', {plainRecipe: true});
  const WH = SP.WHITE, Y = P1_C.Y, G = P1_C.G, F = SP.SERIF, RED = P1_C.R, BL = P1_C.B, TEAL = '#52B6A4', REST = 99;
  const heads = [
    [['logits[2]', BL], ["   # '.em' → 'm'", P1_C.D]],
    [['counts = ', BL], ['logits.exp()', Y]],
    [['prob = counts ', BL], ['/ counts.sum(1, keepdims=True)', Y]],
    [['prob[', BL], ['torch.arange(32), Y', Y], [']', BL]],
    [['loss = ', BL], ['-', RED], ['prob[torch.arange(32), Y]', BL], ['.log().mean()', RED]],
  ].map(s => P1_head(P, s));
  const L0 = P1_D.logits || Array(27).fill(0), LP0 = P1_D.logp || Array(32).fill(0), REF = P1_D.loss || 0;
  const row = () => { const l = L0.map((v, i) => i === 13 ? v + dm : v), m = Math.max(...l), e = l.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return {l, m, p: e.map(v => v / s), s}; };
  const lp = () => LP0.map((v, i) => i === P1_RI ? Math.log(Math.max(row().p[13], 1e-45)) : v);
  const mix3 = (a, b, e) => { const A = SP_HEX(a), B = SP_HEX(b); return 'rgb(' + A.map((c, j) => Math.round(SP.mix(c, B[j], e))).join(',') + ')'; };
  const num = v => (v >= 1000 || (v > 0 && v < 0.005) ? v.toExponential(v >= 1000 ? 1 : 0).replace('e+', 'e').replace('-', '−') : v.toFixed(2));
  const PITCH = 0.45, Y0 = 2.22, FS = 30, ry = s => Y0 - s * PITCH, top = PITCH / 2 + 0.02, bot = -7 * PITCH - PITCH / 2 - 0.02, YC = ry(3.5);
  // the chain: bracket of logits, arrow, teal box, "=", bracket of numbers with bars. 7 of the 27 rows and dots, sorted by logit, as gpt 005639
  const IX = -5.75, OX = 0.3, CW = 1.25, BX = OX + CW + 0.14, BARL = 3.6, BBX = -3.72, BBW = 2.9;
  const chart = P.group(), inB = P.el('g', {}, chart), outB = P.el('g', {}, chart), sBox = P.el('g', {}, chart);
  SP.to(P1_brk(P, CW, top, bot, inB), IX, Y0); SP.to(P1_brk(P, CW, top, bot, outB), OX, Y0);
  const slotCol = s => { const A = SP_HEX('#3A8EA8'), B = SP_HEX('#C4B600'); return '#' + A.map((c, j) => Math.round(SP.mix(c, B[j], s / 7)).toString(16).padStart(2, '0')).join(''); };
  const inR = [0, 1, 2, 3, 4, 5, 6].map(() => { const g = P.el('g', {}, chart); g.style.pointerEvents = 'none'; return {g, l: P.text('', IX - 0.3, 0, FS, G, F, 'middle', g), v: P.text('', IX + CW / 2, 0, FS, WH, F, 'middle', g)}; });
  const outR = [0, 1, 2, 3, 4, 5, 6].map(() => {
    const g = P.el('g', {}, chart); g.style.cursor = 'pointer';
    SP.rect(P, OX - 0.5, PITCH / 2, 6.9 - OX + 0.5, PITCH, {fill: 'transparent'}, g);
    return {g, bar: P.el('rect', {y: -0.15, height: 0.3, x: BX}, g), l: P.text('', OX - 0.3, 0, FS, G, F, 'middle', g), v: P.text('', OX + CW / 2, 0, FS, WH, F, 'middle', g)};
  });
  const dotI = P.el('g', {}, chart), dotO = P.el('g', {}, chart);
  SP.vdots(P, IX - 0.3, 0, dotI, G); SP.vdots(P, IX + CW / 2, 0, dotI); SP.vdots(P, OX - 0.3, 0, dotO, G); SP.vdots(P, OX + CW / 2, 0, dotO);
  const list = P1_logitList(P, {top: 2.3, lx: -6.55, zx: -4.2, bu: 0.09, y0: Y0, pitch: PITCH});
  const iName = P.text('logits[2]', IX + CW / 2, Y0 + 0.56, 30, TEAL, F, 'middle', chart);
  const cName = P.text('counts[2]', OX + CW / 2, Y0 + 0.56, 30, BL, F, 'middle', chart), pName = P.text('prob[2]', OX + CW / 2, Y0 + 0.56, 30, Y, F, 'middle', chart);
  const arrow = P.el('g', {stroke: WH, 'stroke-width': 0.03, fill: 'none'}, chart); P.el('path', {d: 'M' + (IX + CW + 0.15) + ' ' + -YC + 'H-3.87M-4.03 ' + (-YC - 0.09) + 'L-3.87 ' + -YC + 'L-4.03 ' + (-YC + 0.09)}, arrow);
  SP.rect(P, BBX, YC + 1, BBW, 2, {fill: '#083440', stroke: '#6AB6CE', 'stroke-width': 0.03}, sBox);
  const frac = (y, parts, parent) => { const t = P.text('', BBX + BBW / 2, y, 40, WH, F, 'middle', parent); parts.forEach(([s, sub]) => { P.el('tspan', sub ? {dy: 0.09, 'font-size': 0.31} : {dy: s.startsWith(')') ? -0.09 : 0}, t).textContent = s; }); return t; };
  const fTop = P.el('g', {}, sBox), fBot = P.el('g', {}, sBox); frac(0, [['exp(x'], ['i', 1], [')']], fTop);
  frac(YC - 0.42, [['Σ exp(x'], ['n', 1], [')']], fBot); P.el('line', {x1: BBX + 0.4, x2: BBX + BBW - 0.4, y1: -YC, y2: -YC, stroke: WH, 'stroke-width': 0.03}, fBot);
  const eq = P.text('=', OX - 0.68, YC, 36, WH, F, 'middle', chart);
  const divT = P.text('', BBX + BBW / 2, YC - 1.34, 28, G, F, 'middle', chart);
  const ob = SP.brace(P, OX - 0.5, Y0 + bot - 0.08, OX + CW, Y0 + bot - 0.08, '27', {parent: chart, fs: 30, gap: 0.16, depth: 0.16});
  const sumT = P.text('', BX + 0.1, Y0 + bot - 0.34, 32, BL, F, 'start', chart);
  const mBox = SP.drawBox(P, [0, 0, 0, 0], chart); mBox.el.style.pointerEvents = 'none';
  // beat 3: a copy of p[13] goes to its example, then the others. Beat 4: each grows a red bar of -log p
  const SLOT = [0, 1, 2, 3, 4, 5, 6, 7, 31], SX = i => -5.3 + (i === 31 ? 9 : i) * 1.05, CY = -2.15, NU = 0.075, NB = -2.1, BA = i => -5.75 + i * 0.355;
  const low = P.group(), cells = SLOT.map(i => {
    const g = P.el('g', {}, low); g.dataset.h = 'p' + i; g.style.cursor = 'pointer';
    SP.rect(P, SX(i) - 0.5, CY + 0.27, 1, 0.54, {fill: 'transparent'}, g);
    return {i, g, t: P.text('', SX(i), CY, 28, WH, F, 'middle', g)};
  });
  const nl = P.group(), nb = [...Array(32)].map((_, i) => { const g = P.el('g', {}, nl); g.dataset.h = 'p' + i; g.style.cursor = 'pointer'; return {g, hit: SP.rect(P, 0, NB + 2.6, 0.35, 2.6, {fill: 'transparent'}, g), bar: SP.rect(P, 0, NB, 0.26, 0, {fill: RED, 'fill-opacity': 0.8}, g), v: P.text('', 0, 0, 26, RED, F, 'middle', g)}; });
  const nDots = SP.hdots(P, 0, NB + 0.3, nl), nb2 = SP.brace(P, SX(0) - 0.45, NB - 0.1, SX(31) + 0.45, NB - 0.1, '32 examples', {parent: nl, fs: 30, gap: 0.2, depth: 0.16});
  const cDots = SP.hdots(P, SX(0) + 8 * 1.05, CY, low), cBox = SP.box(P, [SX(2) - 0.46, CY + 0.25, 0.92, 0.5], low);
  const lowN = P.text('prob[torch.arange(32), Y]', SX(0) - 0.4, CY + 0.72, 30, G, F, 'start', low), logN = P.text('−log p', -5.95, NB + 0.3, 26, RED, F, 'end');
  const cb = SP.brace(P, SX(0) - 0.45, CY - 0.33, SX(31) + 0.45, CY - 0.33, '32 examples', {parent: low, fs: 30, gap: 0.2, depth: 0.16});
  const mean = P.el('line', {x1: SX(0) - 0.5, x2: SX(31) + 0.5, stroke: RED, 'stroke-width': 0.03, 'stroke-dasharray': '0.1 0.07'}), meanT = P.text('mean', SX(31) + 0.6, 0, 26, RED, F, 'start');
  [cBox, cDots, lowN, logN, mean, meanT, cb.g, nDots, nb2.g].forEach(g => { g.style.pointerEvents = 'none'; });
  const fly = P.text('', 0, 0, 30, Y, F, 'middle');
  const lossL = P.text('loss =', -0.25, 2.25, 44, G, F, 'end'), lossT = P.text('', 0, 2.25, 76, RED, F, 'start'), youT = P.text('', 0, 1.42, 28, G, F, 'middle');
  [fly, lossL, lossT, youT].forEach(g => { g.style.pointerEvents = 'none'; });
  function frame(k, mv, t) {
    const at = SP.at(mv, t), A = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    const {l, m, p, s} = row(), {named, slot, gap} = P1_short(l, 13, 5);
    const srt = A(1, 0), shE = A(1, 1), inE = A(1, 2), boxE = A(1, 3), brk = A(1, 4), sumE = A(1, 6), den = A(2, 0), div = A(2, 1), pN = A(2, 2), mb = A(2, 3), dim = A(3, 0), out = A(4, 0, [0, 0.5]), sumAll = Math.exp(m) * s;
    SP.fade(chart, 1 - out); chart.style.pointerEvents = k < 4 ? 'auto' : 'none';
    const dl = SP.mix(1, 0.2, dim);
    list.set(l, srt, shE, 1); SP.fade(list.g, 1 - inE); list.g.style.pointerEvents = k === 0 ? 'auto' : 'none';
    SP.fade(inB, inE * dl); SP.fade(arrow, boxE * dl); SP.fade(sBox, boxE * dl); SP.fade(eq, boxE * dl); SP.fade(outB, brk * dl); SP.fade(iName, dl);
    SP.fade(cName, brk * (1 - pN) * dl); SP.fade(pName, pN * dl); SP.fade(ob.g, brk * dl);
    fTop.setAttribute('transform', 'translate(0 ' + -SP.mix(YC, YC + 0.42, den) + ')'); SP.fade(fBot, den);
    divT.textContent = 'every count ÷ ' + num(sumAll); SP.fade(divT, A(2, 1, [0, 0.3]) * dl);
    SP.to(dotI, 0, ry(gap)); SP.to(dotO, 0, ry(gap)); SP.fade(dotI, inE * dl); SP.fade(dotO, brk * dl);
    named.forEach((v, j) => {
      const y = ry(slot(j)), I = inR[j], O = outR[j], isM = v === 13, rowDim = isM ? 1 : dl, e = A(1, 5, [j * 0.07, 0.5 + j * 0.07]);
      SP.to(I.g, 0, y); I.l.textContent = P1_ITOS[v]; I.l.setAttribute('fill', isM ? Y : G); I.v.textContent = SP.sgn(l[v]); I.v.setAttribute('fill', SP.vc(l[v], 10)); SP.fade(I.g, inE * rowDim);
      SP.to(O.g, 0, y); O.g.dataset.h = 'b' + v; O.l.textContent = P1_ITOS[v]; O.l.setAttribute('fill', isM ? Y : G); SP.fade(O.l, brk);
      const c = Math.exp(l[v]), lg = SP.mix(Math.log(Math.max(c, 1e-45)), Math.log(Math.max(p[v], 1e-45)), div);
      O.v.textContent = div === 1 ? num(p[v]) : num(Math.exp(lg)); O.v.setAttribute('fill', div === 1 ? (p[v] < 0.005 ? '#888888' : WH) : isM ? WH : WH); SP.fade(O.v, e);
      O.bar.setAttribute('width', Math.max(0.015, Math.exp(l[v] - m) * BARL * e)); O.bar.setAttribute('fill', mix3(BL, slotCol(slot(j)), div)); SP.fade(O.bar, e);
      SP.fade(O.g, rowDim); O.g.style.pointerEvents = brk > 0 ? 'auto' : 'none';
    });
    const sumV = div === 0 ? sumAll : Math.exp(SP.mix(Math.log(sumAll), 0, div));
    sumT.textContent = 'sum = ' + (div === 1 ? '1.00' : num(sumV)); sumT.setAttribute('fill', div > 0.5 ? Y : BL); SP.fade(sumT, sumE * dl);
    // the box on m
    const jm = named.indexOf(13), ym = ry(slot(jm));
    mBox.el.setAttribute('x', OX + 0.08); mBox.el.setAttribute('y', -(ym + PITCH / 2 - 0.01)); mBox.el.setAttribute('width', CW - 0.16); mBox.el.setAttribute('height', PITCH - 0.02); mBox.set(mb);
    // beat 3
    const pick = A(3, 1), LP = lp(), mu = -LP.reduce((a, b) => a + b, 0) / 32;
    SP.fade(fly, k === 3 && mv === 1 ? 1 : 0);
    if (k === 3 && mv === 1) { fly.textContent = num(p[13]); fly.setAttribute('x', SP.mix(OX + CW / 2, SX(2), pick)); fly.setAttribute('y', -SP.mix(ym, CY, pick)); }
    low.style.pointerEvents = k >= 3 ? 'auto' : 'none';
    const barIn = A(4, 0), bs = A(4, 1), bh = A(4, 2), nums = A(4, 3), vals = LP.map(v => -v), S = P1_short(vals, P1_RI, 7), nx = j => -5.3 + S.slot(j) * 1.05;
    SP.fade(low, 1 - barIn); low.style.pointerEvents = k === 3 ? 'auto' : 'none'; nl.style.pointerEvents = k === 4 ? 'auto' : 'none';
    cells.forEach((c, q) => { const o = c.i === P1_RI ? (pick >= 1 ? 1 : 0) : A(3, 2, [q * 0.05, 0.5 + q * 0.05]); c.t.textContent = num(Math.exp(LP[c.i])); SP.fade(c.t, o); });
    nb.forEach((c, i) => {
      const j = S.named.indexOf(i), v = vals[i], x0 = SP.mix(BA(i), BA(S.rank[i]), bs), xx = SP.mix(x0, j < 0 ? x0 : nx(j) - 0.13, bh), w = SP.mix(0.26, 0.6, j < 0 ? 0 : bh), h = v * NU * A(4, 0, [i * 0.012, 0.6 + i * 0.012]);
      c.bar.setAttribute('x', xx - (w - 0.26) / 2); c.bar.setAttribute('width', w); c.bar.setAttribute('y', -(NB + h)); c.bar.setAttribute('height', h);
      c.bar.setAttribute('stroke', i === P1_RI ? Y : 'none'); c.bar.setAttribute('stroke-width', 0.03);
      c.hit.setAttribute('x', xx - 0.05); c.hit.setAttribute('width', w + 0.1);
      c.v.textContent = v.toFixed(1); c.v.setAttribute('x', xx + 0.13); c.v.setAttribute('y', -(NB + v * NU + 0.17)); SP.fade(c.v, j < 0 ? 0 : nums);
      SP.fade(c.g, j < 0 ? 1 - bh : 1); c.g.style.pointerEvents = j < 0 && bh > 0.5 ? 'none' : 'auto';
    });
    SP.to(nDots, -5.3 + S.gap * 1.05, 0); SP.fade(nDots, bh); SP.fade(nb2.g, bh);
    SP.fade(cDots, A(3, 2, [0.4, 0.9])); SP.fade(cBox, k === 3 ? pick : 0);
    SP.fade(lowN, A(3, 3)); SP.fade(cb.g, A(3, 3)); SP.fade(logN, barIn);
    const my = NB + mu * NU; mean.setAttribute('y1', -my); mean.setAttribute('y2', -my); meanT.setAttribute('y', -my); SP.fade(mean, A(4, 4)); SP.fade(meanT, A(4, 4));
    const shown = dm === 0 ? (ownL !== null ? ownL : REF) : mu, e4 = A(4, 5), bad = dm === 0 && ownL !== null && Math.abs(ownL - REF) >= 1e-3;
    [lossL, lossT, youT].forEach(x => SP.fade(x, e4));
    lossT.textContent = shown.toFixed(4);
    youT.textContent = dm !== 0 ? "logit of 'm' " + (dm > 0 ? '+' : '−') + Math.abs(dm) + ' in example 2' : ownL === null ? 'reference run' : !bad ? 'your loss' : 'your loss: not ' + REF.toFixed(4);
    youT.setAttribute('fill', bad ? RED : G);
  }
  function own() {   // a Mac run sends loss as one value; counts and prob are 864 values each, too many
    ownL = P1_loss1(ownName(n, 'b5', 'loss'));
    strip.note(ownL !== null ? 'your loss: ' + ownL.toFixed(4) + '. Bars: logits[2] of the given net.' : 'reference: the given net (seed 2147483647)');
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[1100, m(1, 0), 800], [1000, m(1, 1), 400], [600, m(1, 2), 400], [800, m(1, 3), 400], [500, m(1, 4), 300], [1000, m(1, 5), 300], [500, m(1, 6)]],
    2: [[700, m(2, 0), 400], [1100, m(2, 1), 400], [500, m(2, 2), 300], [800, m(2, 3)]],
    3: [[700, m(3, 0), 300], [1000, m(3, 1), 500], [900, m(3, 2), 300], [500, m(3, 3)]],
    4: [[1100, m(4, 0), 800], [1100, m(4, 1), 800], [1000, m(4, 2), 300], [500, m(4, 3), 400], [700, m(4, 4), 400], [600, m(4, 5)]],
  })[k];
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  let played = 0;
  function go(k) {
    if (!k) { played = 0; rest(); return; }
    const f = P1_from(P, played, k), list = f < k ? P1_chain(P, plan, b => frame(b, REST, 1), f, k) : plan(k);   // the loss line unlocks beats 3 and 4 together: the first play shows beat 3 first
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => frame(k, REST, 1)]], 450);
  }
  const nudge = d => { if (P1_locked(P, P.at || 4)) return; dm += d; if (P.at === 0) P.press(4); rest(); const {p} = row(); P.say("logits[2, 13] = <em>" + (L0[13] + dm).toFixed(2) + "</em>: prob of 'm' = <em>" + (p[13] < 1e-4 ? p[13].toExponential(1) : p[13].toFixed(4)) + '</em>, loss = <em>' + (-lp().reduce((a, b) => a + b, 0) / 32).toFixed(4) + '</em>'); };
  P1_button(P, "logit 'm' − 5", () => nudge(-5));
  P1_button(P, "logit 'm' + 5", () => nudge(5));
  const read = e => {
    const h = P1_hit(e), d = h ? h.dataset.h : '';
    if (d[0] === 'b' && P.at < 4) { const i = +d.slice(1), {l, p} = row(); P.say(esc(P1_q(P1_ITOS[i])) + ': logit ' + P1_f(l[i], 2) + (P.at >= 2 ? ', prob <em>' + (p[i] < 1e-4 ? p[i].toExponential(1) : p[i].toFixed(4)) + '</em>' : '')); }
    else if (d[0] === 'p' && P.at >= 3) { const i = +d.slice(1), v = lp()[i]; P.say('example ' + i + ' (' + esc(P1_X[i].map(x => P1_ITOS[x]).join('')) + ' → ' + esc(P1_ITOS[P1_Y[i]]) + '): p = ' + (Math.exp(v) < 1e-4 ? Math.exp(v).toExponential(1) : Math.exp(v).toFixed(4)) + ', −log p = <em>' + (-v).toFixed(2) + '</em>'); }
    else P.say(null);
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own(); rest(); });
  return P.box;
};
const P1_B5L = /\bloss\s*=.*(\.log\(\s*\)|torch\.log\().*\.mean\(|\bloss\s*=\s*(F|torch\.nn\.functional)\.nll_loss\(/;
UNLOCK['3:b5'] = {beats: [[/\bcounts\s*=\s*(logits\.exp\(|torch\.exp\(\s*logits\b)|\bprob\s*=\s*(F|torch)\.softmax\(/], [ROWSUM('prob')],
  [/\bprob\s*\[\s*(torch\.arange\(|range\(|list\(range\()|nll_loss\(/], [P1_B5L]],
  show: ['counts = logits.exp()', 'prob = counts / counts.sum(1, keepdims=True)', 'loss = -prob[torch.arange(32), Y].log().mean()', 'loss = -prob[torch.arange(32), Y].log().mean()'], checks: [2, 4]};

// Video 3 c1. Karpathy idea: all the weights go in one list, made from one seeded generator, so the run repeats;
// the list can be counted: 54 + 600 + 100 + 2,700 + 27 = 3,481 numbers.
// Quotes: "I'm now using a generator to make it reproducible" (0:32:24); "about 3,400 parameters" (0:32:33).
STEPVIS['3:c1'] = n => {
  const NM = ['C', 'W1', 'b1', 'W2', 'b2'], REF = [[27, 2], [6, 100], [100], [100, 27], [27]];
  const P = stepPanel(['C (27, 2)', 'W1 (6, 100)', 'b1 (100)', 'W2 (100, 27)', 'b2 (27)'], 'Use the buttons. Point at a block.', k => go(k));
  P.zero = true;
  let H = 100, own = [null, null, null, null, null], ownC = null, runs = 2, noSeed = [P1_gauss(), P1_gauss()], noSeed0 = [P1_gauss(), P1_gauss()];
  const strip = SP.strip(P, [['X', 'data'], ['C W1 b1 W2 b2', 'learned'], ['Y', 'target']], 'C W1 b1 W2 b2');
  const WH = SP.WHITE, Y = P1_C.Y, G = P1_C.G, BL = P1_C.B, RED = P1_C.R, F = SP.SERIF, REST = 99;
  const heads = [
    [['g = torch.Generator().manual_seed(', BL], ['2147483647', Y], [')', BL]],
    [['C = torch.randn(', BL], ['(27, 2)', Y], [', generator=g)', BL]],
    [['W1 = torch.randn(', BL], ['(6, 100)', Y], [', generator=g)', BL]],
    [['b1 = torch.randn(', BL], ['100', Y], [', generator=g)', BL]],
    [['W2 = torch.randn(', BL], ['(100, 27)', Y], [', generator=g)', BL]],
    [['b2 = torch.randn(', BL], ['27', Y], [', generator=g)', BL]],
  ].map(s => P1_head(P, s));
  const shapes = () => REF.map((d, i) => own[i] && H === 100 ? own[i] : i === 1 ? [6, H] : i === 2 ? [H] : i === 3 ? [H, 27] : d);
  const cnt = sh => sh.reduce((a, b) => a * b, 1);
  // every number is a square of side U (M10: count = area). A hidden size of 200 or 300 adds more 100-wide pieces.
  const U = 0.05, TOP = 2.55, blocks = NM.map((s, i) => { const g = P.group(); g.dataset.h = 'k' + i; return {g, names: P.group()}; });
  const piece = (b, x, top, w, h, dash) => P1_rect(P, x, top, Math.max(w, 0.02), Math.max(h, 0.02), {fill: BL, 'fill-opacity': dash ? 0 : 0.4, stroke: BL, 'stroke-width': 0.02, 'stroke-dasharray': dash ? '0.06 0.05' : 'none'}, b.g);
  const labs = NM.map((s, i) => { const t = P.text('', 0, 0, 28, WH, F, 'start', blocks[i].names); t.style.pointerEvents = 'none'; return t; });
  const tup = s => '(' + s.join(', ') + (s.length === 1 ? ',' : '') + ')';
  let drawn = '', pos = [];
  function layout(sh, dash) {   // draws the 5 blocks and braces for these shapes; returns the label places
    const key = JSON.stringify(sh) + dash; if (key === drawn) return pos; drawn = key;
    blocks.forEach((b, i) => { b.g.textContent = ''; [...b.names.children].forEach(c => { if (c !== labs[i]) c.remove(); }); });
    const br = (i, x0, y0, x1, y1, o) => { const q = SP.brace(P, x0, y0, x1, y1, tup(sh[i]), Object.assign({parent: blocks[i].names, fs: 26, gap: 0.24, depth: 0.14}, o)); q.g.style.pointerEvents = 'none'; };
    pos = [];
    const c = sh[0], cw = c[1] * U, ch = c[0] * U; piece(blocks[0], -6.5, TOP, cw, ch, dash); br(0, -6.5 + cw + 0.05, TOP - ch, -6.5 + cw + 0.05, TOP, {anchor: 'start', gap: 0.1}); pos.push([-6.5, TOP - ch - 0.25]);
    const WX = -4.95, w1 = sh[1], nw = Math.ceil(w1[1] / 100), wH = w1[0] * U;
    for (let s = 0; s < nw; s++) piece(blocks[1], WX, TOP - s * (wH + 0.08), Math.min(100, w1[1] - s * 100) * U, wH, dash);
    const wBot = TOP - nw * (wH + 0.08) + 0.08;
    br(1, WX, wBot - 0.05, WX + 100 * U, wBot - 0.05); pos.push([WX, TOP + 0.24]);
    const bTop = wBot - 0.72, b1 = sh[2], nb = Math.ceil(b1[0] / 100);
    for (let s = 0; s < nb; s++) piece(blocks[2], WX, bTop - s * (U + 0.06), Math.min(100, b1[0] - s * 100) * U, U, dash);
    const bBot = bTop - nb * (U + 0.06) + 0.06 - U;
    br(2, WX, bBot - 0.05, WX + 100 * U, bBot - 0.05); pos.push([WX, bTop + 0.22]);
    const w2 = sh[3], n2 = Math.ceil(w2[0] / 100), RX = 0.85;
    for (let s = 0; s < n2; s++) piece(blocks[3], RX + s * (w2[1] * U + 0.12), TOP, w2[1] * U, Math.min(100, w2[0] - s * 100) * U, dash);
    const right = RX + n2 * (w2[1] * U + 0.12) - 0.12;
    br(3, right + 0.06, TOP - 100 * U, right + 0.06, TOP, {anchor: 'start', gap: 0.1}); pos.push([RX, TOP + 0.24]);
    const yb = TOP - 100 * U - 0.14; piece(blocks[4], RX, yb, sh[4][0] * U, U, dash); pos.push([RX + sh[4][0] * U + 0.16, yb - 0.02]);
    const q = SP.brace(P, RX, yb - U - 0.05, RX + sh[4][0] * U, yb - U - 0.05, tup(sh[4]), {parent: blocks[4].names, fs: 26, gap: 0.24, depth: 0.14}); q.g.style.pointerEvents = 'none';
    return pos;
  }
  const totL = P.text('sum(p.nelement() for p in parameters)', -6.5, -0.42, 26, G, F, 'start'), totT = P.text('', -6.5, -1.12, 72, Y, F, 'start');
  const sumT = P.text('', -6.5, -1.82, 30, G, F, 'start');
  // one seed, the same numbers: C[0] of two runs with generator=g, and of two runs without it. Only on beat 1, the line of the seed.
  const rep = P.group(), RX = -6.5, RYr = r => -2.82 - r * 0.46;
  P.text('C[0]', RX, -2.38, 26, G, F, 'start', rep); P.text('generator=g', RX + 1.25, -2.38, 26, Y, F, 'start', rep); P.text('no generator', RX + 3.75, -2.38, 26, G, F, 'start', rep);
  const repRows = [0, 1].map(r => {
    const lab = P.text('', RX, RYr(r), 26, G, F, 'start', rep);
    const cell = x => { const g = P.el('g', {}, rep), q = P1_rect(P, x - 0.05, RYr(r) + 0.2, 1.06, 0.4, {fill: 'none', 'stroke-width': 0.03}, g), t = P.text('', x + 0.48, RYr(r), 26, WH, F, 'middle', g); return {q, t}; };
    return {lab, a: [cell(RX + 1.25), cell(RX + 2.35)], b: [cell(RX + 3.75), cell(RX + 4.85)]};
  });
  const setCell = (c, v, bad) => { c.t.textContent = SP.sgn(v, 2); c.t.setAttribute('fill', SP.vc(v, 2)); c.q.setAttribute('stroke', bad ? RED : 'none'); };
  const GC0 = P1_D.gC0 || [0, 0];
  function frame(k, mv, t) {
    const at = SP.at(mv, t), A = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]), sh = shapes(), P0 = layout(sh, k === 0);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    blocks.forEach((b, i) => {
      const e = k === 0 ? 0.5 : A(i + 1, 0), cur = k === i + 1, bad = own[i] && !P1_same(own[i], REF[i]), nameE = k === 0 ? 0.4 : A(i + 1, 1);
      SP.fade(b.g, e); b.g.setAttribute('transform', 'translate(0 ' + (-0.5 * (1 - (k === 0 ? 1 : e))) + ')');
      b.g.querySelectorAll('rect').forEach(r => { r.setAttribute('fill', bad ? RED : BL); r.setAttribute('stroke', bad ? RED : cur ? Y : BL); r.setAttribute('stroke-width', cur ? 0.04 : 0.02); });
      labs[i].setAttribute('x', P0[i][0]); labs[i].setAttribute('y', -P0[i][1]);
      P1_set(labs[i], [[NM[i] + ' ', bad ? RED : cur ? Y : WH], [cnt(sh[i]).toLocaleString('en-US'), WH]]);
      SP.fade(b.names, nameE);
    });
    const tick = sh.reduce((a, s, i) => a + cnt(s) * (k > i + 1 ? 1 : k === i + 1 ? at(0, [0.3, 1]) : 0), 0);
    totT.textContent = Math.round(tick).toLocaleString('en-US');
    P1_set(sumT, sh.map((s, i) => [(i ? ' + ' : '') + cnt(s), k > i ? (k === i + 1 ? Y : BL) : P1_C.K]));
    [totL, totT, sumT].forEach(x => SP.fade(x, k ? 1 : 0.4));
    // the same seed gives the same C[0] in every run; without the generator it changes. Your run is the first row.
    const mine = ownC ? ownC[0] : null, okC = mine && Math.abs(mine[0] - GC0[0]) < 1e-3 && Math.abs(mine[1] - GC0[1]) < 1e-3;
    repRows.forEach((r, i) => {
      const isMine = i === 0 && mine;
      r.lab.textContent = isMine ? 'yours' : 'run ' + (runs - 1 + i);
      r.lab.setAttribute('fill', isMine ? (okC ? Y : RED) : G);
      const v = isMine ? mine : GC0; r.a.forEach((c, j) => setCell(c, v[j], isMine && !okC));
      const u = i === 0 ? noSeed0 : noSeed; r.b.forEach((c, j) => setCell(c, u[j], false));
      r.b.forEach(c => SP.fade(c.q.parentNode, isMine ? 0 : 1));
    });
    SP.fade(rep, k === 1 ? at(2, [0, 1]) : k === 2 ? (mv === 0 ? 1 - at(0, [0, 0.5]) : 0) : 0); rep.style.pointerEvents = 'none';
  }
  function own_() {   // a Mac run sends C (54 values) and b2 (27 values); W1, b1, W2 as shape text
    own = NM.map(s => P1_shape(ownName(n, 'c1', s)));
    const c = SP.vals(ownName(n, 'c1', 'C'));
    ownC = c ? [[c[0], c[1]]] : null;
    strip.note(own.some(Boolean) ? 'your run: the shapes of your 5 tensors and your C[0]' : 'reference: the seed 2147483647');
  }
  // the red step of each check: the first line that breaks the seed's order (no generator=g, or out of order),
  // and the first tensor with a wrong shape. Read when the unlock code asks, so the code box is on the page.
  UNLOCK['3:c1'].map = () => {
    const box = P.box.closest('[id^="card-"]'), ta = box && box.querySelector('textarea.code');
    const lines = ta ? codeOnly(plain(ta.value)).split('\n') : [];
    const at = NM.map(s => lines.findIndex(l => new RegExp('^' + s + '\\s*=').test(l)));
    let seedBad = NM.findIndex((s, i) => at[i] >= 0 && !/generator\s*=\s*g\b/.test(lines[at[i]]));
    if (seedBad < 0) seedBad = NM.findIndex((s, i) => i > 0 && at[i] >= 0 && at[i - 1] >= 0 && at[i] < at[i - 1]);
    const shapeBad = own.findIndex((s, i) => s && !P1_same(s, REF[i]));
    return [shapeBad >= 0 ? shapeBad + 1 : 5, seedBad >= 0 ? seedBad + 1 : 1];
  };
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => k === 1 ? [[800, m(1, 0), 300], [500, m(1, 1), 400], [500, m(1, 2)]] : [[800, m(k, 0), 300], [500, m(k, 1)]];
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  let played = 0;
  function go(k) {
    if (!k) { played = 0; rest(); return; }
    const f = P1_from(P, played, k), list = f < k ? P1_chain(P, plan, b => frame(b, REST, 1), f, k) : plan(k);   // a pasted answer unlocks all 5 lines: the first play shows them in order
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => frame(k, REST, 1)]], 450);
  }
  P1_button(P, 'run again', () => {
    if (P1_locked(P, 1)) return;
    runs++; noSeed0 = noSeed; noSeed = [P1_gauss(), P1_gauss()]; if (P.at !== 1) P.press(1); rest();
    P.say('run ' + runs + ': with generator=g, C[0] is <em>the same</em>. Without it, C[0] is new.');
  });
  const hB = P1_button(P, 'hidden = 100', () => {
    if (P1_locked(P, 5)) return;
    H = H >= 300 ? 100 : H + 100; hB.textContent = 'hidden = ' + H; hB.setAttribute('aria-pressed', String(H !== 100));
    if (P.at < 5) P.press(5); rest();
    P.say('hidden = <em>' + H + '</em>: W1 (6, ' + H + '), b1 (' + H + '), W2 (' + H + ', 27). Total <em>' + (81 + 34 * H).toLocaleString('en-US') + '</em>' + (H === 100 ? '' : '. The code keeps 100.'));
  });
  const read = e => { const h = P1_hit(e), d = h ? h.dataset.h : ''; if (d[0] === 'k') { const i = +d.slice(1), s = shapes()[i]; P.say(NM[i] + ': shape (' + s.join(', ') + (s.length === 1 ? ',' : '') + ') = <em>' + cnt(s).toLocaleString('en-US') + '</em> numbers'); } else P.say(null); };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own_(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own_(); rest(); });
  return P.box;
};
UNLOCK['3:c1'] = {beats: ['C', 'W1', 'b1', 'W2', 'b2'].map(s => [new RegExp('\\b' + s + '\\s*=\\s*torch\\.(randn|rand|normal)\\(')]),
  show: ['C = torch.randn((27, 2), generator=g)', 'W1 = torch.randn((6, 100), generator=g)', 'b1 = torch.randn(100, generator=g)', 'W2 = torch.randn((100, 27), generator=g)', 'b2 = torch.randn(27, generator=g)']};
Object.defineProperty(UNLOCK['3:c1'], 'checks', {get() { return this.map ? this.map() : [5, 1]; }});   // the panel sets map

// Video 3 c2. Karpathy idea: F.cross_entropy does the softmax and the loss in one call. It does not overflow:
// adding a constant to every logit changes nothing, so PyTorch first subtracts the biggest logit.
// Quotes: "you'd never use this in practice" (0:33:36); "you can actually offset logits by any arbitrary constant value" (0:36:54).
STEPVIS['3:c2'] = n => {
  const P = stepPanel(['F.cross_entropy(logits, Y)', 'logits[4] = 100', '+ 3 to all'], 'Use the buttons. Point at a number.', k => go(k));
  P.zero = true;
  let big = 0, sh = 0, shNow = null, ownL = null;
  const strip = SP.strip(P, [['X', 'data'], ['C', 'learned'], ['W1 b1', 'learned'], ['W2 b2', 'learned'], ['cross_entropy', 'recipe'], ['Y', 'target']], 'cross_entropy', {plainRecipe: true});
  const WH = SP.WHITE, Y = P1_C.Y, G = P1_C.G, BL = P1_C.B, RED = P1_C.R, CY = '#24C6F8', F = SP.SERIF, REST = 99;
  const heads = [
    [['logits = torch.tensor([-2, 3, -3, 0, 5])', BL], ['   # his toy', P1_C.D]],
    [['loss = ', BL], ['F.cross_entropy(', Y], ['logits, Y', BL], [')', Y]],
    [['logits = torch.tensor([-2, 3, -3, 0, ', BL], ['100', RED], ['])', BL]],
    [['logits + ', BL], ['3', Y], ['   # every logit', P1_C.D]],
  ].map(s => P1_head(P, s));
  const T0 = [-2, 3, -3, 0, 5], F32 = 88.7228, PI = 0.4;   // exp of more than about 88.7 is inf in float32
  const IX = -5.85, IW = 1.25, OX = 0.15, OW = 1.0, BX = 1.32, BARL = 3.4, BB = -3.55, BW = 3.2;
  const slotC = s => { const A = SP_HEX('#3A8EA8'), B = SP_HEX('#C4B600'); return '#' + A.map((c, j) => Math.round(SP.mix(c, B[j], s / 4)).toString(16).padStart(2, '0')).join(''); };
  const lanes = [['by hand', 2.15, ['exp(x)', 'Σ exp(x)']], ['PyTorch', -0.72, ['exp(x − max)', 'Σ exp(x − max)']]].map(([s, y0, fx], li) => {
    const g = P.group(), input = P.el('g', {}, g), rest = P.el('g', {}, g), ry = i => y0 - i * PI, yc = ry(2), a = li ? 'b' : 'a', tp = y0 + PI / 2 + 0.02, bt = ry(4) - PI / 2 - 0.02;
    SP.to(P1_brk(P, IW, tp, bt, input), IX, 0); SP.to(P1_brk(P, OW, tp, bt, rest), OX, 0);
    const name = P.text(s, -6.66, y0 + 0.5, 28, li ? Y : G, F, 'start', rest);
    const zIn = [0, 1, 2, 3, 4].map(i => { const q = P.el('g', {}, input); q.dataset.h = a + '0,' + i; SP.rect(P, IX - 0.45, ry(i) + PI / 2, IW + 0.45, PI, {fill: 'transparent'}, q); P.text(String(i), IX - 0.25, ry(i), 26, '#999999', F, 'middle', q); return P.text('', IX + IW / 2, ry(i), 28, WH, F, 'middle', q); });
    P.el('path', {d: 'M' + (IX + IW + 0.14) + ' ' + -yc + 'H-3.68M-3.82 ' + (-yc - 0.08) + 'L-3.68 ' + -yc + 'L-3.82 ' + (-yc + 0.08), stroke: WH, 'stroke-width': 0.03, fill: 'none'}, rest);
    SP.rect(P, BB, yc + 0.85, BW, 1.7, {fill: '#083440', stroke: '#6AB6CE', 'stroke-width': 0.03}, rest);
    P.text(fx[0], BB + BW / 2, yc + 0.38, 32, WH, F, 'middle', rest); P.text(fx[1], BB + BW / 2, yc - 0.38, 32, WH, F, 'middle', rest);
    P.el('line', {x1: BB + 0.35, x2: BB + BW - 0.35, y1: -yc, y2: -yc, stroke: WH, 'stroke-width': 0.026}, rest);
    P.text('=', OX - 0.27, yc, 34, WH, F, 'middle', rest);
    const outR = [0, 1, 2, 3, 4].map(i => { const q = P.el('g', {}, rest); q.dataset.h = a + '2,' + i; SP.rect(P, OX, ry(i) + PI / 2, BX + BARL - OX, PI, {fill: 'transparent'}, q); return {bar: P.el('rect', {x: BX, y: -(ry(i) + 0.13), height: 0.26, fill: slotC(i)}, q), t: P.text('', OX + OW / 2, ry(i), 28, WH, F, 'middle', q)}; });
    return {g, input, rest, ry, zIn, outR, yc, tp, bt, name};
  });
  const redBox = SP.rect(P, OX - 0.1, lanes[0].tp + 0.05, BX + BARL - OX + 0.2, lanes[0].tp - lanes[0].bt + 0.1, {fill: 'none', stroke: RED, 'stroke-width': 0.035}), bad = [0, 1, 2, 3, 4].map(i => SP.box(P, [OX + 0.07, lanes[0].ry(i) + PI / 2 - 0.02, OW - 0.14, PI - 0.04], null, CY));
  const badT = P.text('', BX + 0.1, lanes[0].yc, 30, CY, F, 'start');
  const lossL = P.text('loss =', 0, 0, 44, G, F, 'end'), lossT = P.text('', 0, 0, 76, RED, F, 'middle'), youT = P.text('', 0, 0, 28, G, F, 'middle'), lossBox = SP.drawBox(P, [0, 0, 0, 0]);
  [redBox, ...bad, badT, lossL, lossT, youT, lossBox.el].forEach(g => { g.style.pointerEvents = 'none'; });
  const lane = (L, shift) => {   // what each lane computes, in float32 terms
    const z = L.map(v => v + shift), ex = z.map(v => v > F32 ? Infinity : Math.exp(v)), s = ex.reduce((a, b) => a + b, 0);
    const p1 = ex.map(v => s === Infinity ? (v === Infinity ? NaN : 0) : v / s);
    const m = Math.max(...z), z2 = z.map(v => v - m), e2 = z2.map(Math.exp), s2 = e2.reduce((a, b) => a + b, 0);
    return {z, ex, p1, z2, e2, p2: e2.map(v => v / s2)};
  };
  const num = v => v === Infinity ? 'inf' : Number.isNaN(v) ? 'nan' : Math.abs(v) >= 1e4 ? v.toExponential(1).replace('+', '') : v.toFixed(Math.abs(v) < 10 ? 2 : 1);
  const toy = v4 => T0.map((v, i) => i === 4 ? v4 : v);
  function frame(k, mv, t) {
    const at = SP.at(mv, t), A = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]), isRest = mv === REST, base = shNow === null ? sh : shNow;
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    // what the toy logits are at this moment
    let v4 = big ? 100 : 5, shift = base;
    if (k < 2) { v4 = 5; shift = 0; } else if (k === 2 && !isRest) { v4 = SP.mix(5, 100, at(1, [0, 1])); shift = 0; } else if (k === 3 && !isRest) { v4 = SP.mix(100, 5, at(0, [0, 1])); shift = 3 * at(1, [0, 1]); }
    const r = lane(toy(v4), shift), r0 = k === 2 && !isRest && mv < 2 ? lane(toy(5), 0) : r, showEx = k === 2 && mv === 2, [LA, LB] = lanes;
    const inA = k === 0 ? 1 : k === 1 ? 1 - at(0, [0, 0.5]) : A(2, 0), inB = A(2, 4), restA = A(2, 0);
    SP.fade(LA.input, inA); LA.input.style.pointerEvents = k === 1 ? 'none' : 'auto'; SP.fade(LA.rest, restA); LA.rest.style.pointerEvents = k >= 2 ? 'auto' : 'none';
    SP.fade(LB.input, inB); SP.fade(LB.rest, inB); [LB.input, LB.rest].forEach(g => { g.style.pointerEvents = k >= 2 ? 'auto' : 'none'; });
    const paint = (L, zs, outs, scale) => { zs.forEach((z, i) => { L.zIn[i].textContent = SP.sgn(z, 1); L.zIn[i].setAttribute('fill', SP.vc(z, 10)); }); outs.forEach((v, i) => { const R = L.outR[i], ok = Number.isFinite(v); R.t.textContent = num(v); R.t.setAttribute('fill', ok ? WH : CY); R.bar.setAttribute('width', ok ? Math.max(0, v * scale * BARL) : 0); }); };
    const outsA = showEx ? r.ex : r0.p1, emax = Math.max(...r.ex.filter(Number.isFinite), 1e-30);
    paint(LA, r.z, outsA, showEx ? 1 / emax : 1); paint(LB, r.z, r.p2, 1);
    // the failure: cyan boxes on inf or nan, then a red box on the whole wrong result
    const hasBad = outsA.some(v => !Number.isFinite(v)), cy = !hasBad ? 0 : k === 2 && mv === 2 ? at(2, [0, 0.5]) : 1;
    bad.forEach((b, i) => SP.fade(b, !Number.isFinite(outsA[i]) ? cy : 0));
    SP.fade(redBox, r.p1.some(Number.isNaN) && !(k === 2 && !isRest && mv < 3) ? (k === 2 && mv === 3 ? at(3, [0, 1]) : 1) : 0);
    const mx = Math.max(...r.z); badT.textContent = hasBad ? (showEx ? 'e^' + num(mx) + ' = inf' : 'p = nan') : ''; SP.fade(badT, cy);
    // the loss: alone and large on beat 1, small in the corner after it, and it stays
    const sm = A(2, 0), lv = ownL !== null ? ownL : (P1_D.loss || 0), off = ownL !== null && Math.abs(ownL - (P1_D.loss || 0)) >= 1e-3;
    lossT.textContent = lv.toFixed(4); lossT.setAttribute('font-size', SP.mix(76, 36, sm) * 0.0115); lossL.setAttribute('font-size', SP.mix(44, 28, sm) * 0.0115);
    const w = lossT.getComputedTextLength(), lx = SP.mix(0, 6.8 - w / 2, sm), ly = SP.mix(0.45, -3.42, sm);
    lossT.setAttribute('x', lx); lossT.setAttribute('y', -ly); lossL.setAttribute('x', lx - w / 2 - 0.16); lossL.setAttribute('y', -ly);
    youT.textContent = ownL === null ? 'reference: logits of part B, the same as b5 by hand' : !off ? 'your loss: the same as b5 by hand' : 'your loss: not the ' + (P1_D.loss || 0).toFixed(4) + ' of b5';
    youT.setAttribute('fill', off ? RED : G); youT.setAttribute('text-anchor', sm > 0.5 ? 'end' : 'middle');
    const ll = lossL.getComputedTextLength(); youT.setAttribute('x', sm > 0.5 ? lx - w / 2 - ll - 0.4 : 0); youT.setAttribute('y', -SP.mix(-0.45, -3.42, sm));
    const e1 = A(1, 0); [lossL, lossT].forEach(x => SP.fade(x, e1)); SP.fade(youT, A(1, 1));
    const fs = SP.mix(76, 36, sm) * 0.0115, bx = [lx - w / 2 - 0.12, ly + fs * 0.62, w + 0.24, fs * 1.24];
    lossBox.el.setAttribute('x', bx[0]); lossBox.el.setAttribute('y', -bx[1]); lossBox.el.setAttribute('width', bx[2]); lossBox.el.setAttribute('height', bx[3]); lossBox.set(A(1, 1));
  }
  function own() {   // a Mac run sends loss: one value
    ownL = P1_loss1(ownName(n, 'c2', 'loss'));
    strip.note(ownL !== null ? 'your loss: ' + ownL.toFixed(4) + '. Lanes: his toy of 5 logits.' : 'lanes: his toy of 5 logits; loss: the reference net');
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[800, m(1, 0), 300], [800, m(1, 1)]],
    2: [[1000, m(2, 0), 450], [1000, m(2, 1), 500], [600, m(2, 2), 800], [700, m(2, 3), 800], [1000, m(2, 4)]],
    3: [[900, m(3, 0), 450], [1000, m(3, 1)]],
  })[k];
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  const state = k => { big = k === 2 ? 1 : 0; sh = k === 3 ? 3 : 0; shNow = null; };
  let played = 0;
  function go(k) {
    if (!k) { played = 0; state(0); rest(); return; }
    const f = k > 1 && !played ? 1 : k, list = f < k ? P1_chain(P, plan, b => { state(b); frame(b, REST, 1); }, f, k) : plan(k);   // the one line unlocks all 3 beats: the first play shows them in order
    played = Math.max(played, k);
    if (f === k) state(k); else state(0);
    SP.moves(P, [...list, [1, () => { state(k); frame(k, REST, 1); }]], 450);
  }
  P1_button(P, '+ 10 to all', () => {
    if (P1_locked(P, 1)) return;
    const s0 = sh; sh += 10; if (P.at < 2) { big = 0; P.press(3); }
    SP.moves(P, [[900, t => { shNow = SP.mix(s0, sh, SP.smooth(t)); frame(P.at, REST, 1); }], [1, () => { shNow = null; frame(P.at, REST, 1); }]], 0);
    const r = lane(toy(big ? 100 : 5), sh), mx = Math.max(...r.z);
    P.say('every logit + <em>' + sh + '</em>: by hand e^' + num(mx) + ' = <em>' + num(Math.exp(mx) > 3.4e38 ? Infinity : Math.exp(mx)) + '</em>; PyTorch p = <em>' + r.p2.map(v => v.toFixed(3)).join(', ') + '</em>');
  });
  P1_button(P, 'reset', () => { sh = 0; big = 0; shNow = null; rest(); P.say(null); });
  const read = e => {
    const h = P1_hit(e), d = h ? h.dataset.h : '';
    if (!d) { P.say(null); return; }
    const [c, i] = d.slice(1).split(',').map(Number), r = lane(toy(big ? 100 : 5), sh);
    if (d[0] === 'a') P.say('by hand ' + i + ': logit ' + num(r.z[i]) + ', exp ' + num(r.ex[i]) + ', p = <em>' + num(r.p1[i]) + '</em>');
    else P.say('PyTorch ' + i + ': logit − max ' + num(r.z2[i]) + ', exp ' + num(r.e2[i]) + ', p = <em>' + num(r.p2[i]) + '</em>');
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own(); rest(); });
  return P.box;
};
const P1_C2L = /\bloss\s*=\s*((F|torch\.nn\.functional)\.(cross_entropy|nll_loss)\(|(torch\.)?nn\.CrossEntropyLoss\(\s*\)\()/;
UNLOCK['3:c2'] = {beats: [[P1_C2L], [P1_C2L], [P1_C2L]], show: Array(3).fill('loss = F.cross_entropy(logits, Y)'), checks: [1, 1]};

// Video 3 c3. Karpathy idea: turn on gradients, then loop: reset every grad, backward, step each parameter against
// its gradient. 3,481 parameters and 32 examples: the loss falls near 0, but '...' can be e, o, a, i or s, so not to 0.
// Quotes: "overfitting a single batch of the data" (0:39:46); "E, O, A, or S are all possible outcomes" (0:40:53).
STEPVIS['3:c3'] = n => {
  const P = stepPanel(['requires_grad = True', 'p.grad = None', 'loss.backward()', 'p.data += -0.1 * p.grad', '100 steps'], 'Use the steps button. Point at the curve.', k => go(k));
  P.zero = true;
  let si = 10, ownL = null;
  const strip = SP.strip(P, [['X', 'data'], ['C W1 b1 W2 b2', 'learned'], ['Y', 'target']], 'C W1 b1 W2 b2');
  const WH = SP.WHITE, Y = P1_C.Y, G = P1_C.G, BL = P1_C.B, RED = P1_C.R, D = '#999999', F = SP.SERIF, REST = 99;
  const heads = [
    [['loss = F.cross_entropy(logits, Y)', BL], ['   # step 0', P1_C.D]],
    [['p.', BL], ['requires_grad', Y], [' = True', BL]],
    [['p.grad = ', BL], ['None', Y]],
    [['loss', RED], ['.backward()', Y]],
    [['p.data += ', BL], ['-0.1 * p.grad', Y]],
    [['for i in range(', BL], ['100', Y], ['):', BL]],
  ].map(s => P1_head(P, s));
  const NM = ['C', 'W1', 'b1', 'W2', 'b2'], G0 = P1_D.grad0 || [0, 0, 0, 0, 0], CV = P1_D.curve || [0], SN = P1_D.snaps || [{i: 0, loss: 0, guess: [0, 0, 0, 0, 0], start: [0, 0, 0, 0, 0]}];
  const PX = i => -6.45 + i * 1.15, PY = 2.35, GY = 1.35;
  const par = NM.map((s, i) => { const g = P.group(); const r = P1_rect(P, PX(i), PY + 0.24, 1.0, 0.48, {fill: BL, 'fill-opacity': 0.25, stroke: BL, 'stroke-width': 0.025}, g); P.text(s, PX(i) + 0.5, PY, 30, WH, F, 'middle', g); return {g, r}; });
  const grd = NM.map((s, i) => { const g = P.group(); const r = P1_rect(P, PX(i), GY + 0.24, 1.0, 0.48, {fill: RED, 'fill-opacity': 0, stroke: G, 'stroke-width': 0.02, 'stroke-dasharray': '0.06 0.04'}, g); const t = P.text('None', PX(i) + 0.5, GY, 24, '#888888', F, 'middle', g); return {g, r, t}; });
  const arrows = NM.map((s, i) => { const x = PX(i) + 0.5, y0 = -(GY + 0.28), y1 = -(PY - 0.28); return P.el('path', {d: 'M' + x + ' ' + y0 + 'V' + y1 + 'M' + (x - 0.08) + ' ' + (y1 + 0.13) + 'L' + x + ' ' + y1 + 'L' + (x + 0.08) + ' ' + (y1 + 0.13), stroke: Y, 'stroke-width': 0.03, fill: 'none'}); });
  const wave = P.el('path', {fill: 'none', stroke: RED, 'stroke-width': 0.04, 'stroke-dasharray': '0.3 0.2'});
  // the loss curve: axis first, then the curve, a point and its number
  const CX0 = 0.45, CX1 = 6.7, CY0 = -0.3, CU = 0.115, cx = i => CX0 + i / 99 * (CX1 - CX0), cy = v => CY0 + v * CU;
  P.el('line', {x1: CX0, y1: -CY0, x2: CX1, y2: -CY0, stroke: '#888888', 'stroke-width': 0.018});
  P.el('line', {x1: CX0, y1: -CY0, x2: CX0, y2: -(CY0 + 18 * CU), stroke: '#888888', 'stroke-width': 0.018});
  [0, 100].forEach(v => P.text(String(v), cx(Math.min(v, 99)), CY0 - 0.24, 24, D, F, 'middle'));
  [0, 5, 10, 15].forEach(v => { P.text(String(v), CX0 - 0.1, cy(v), 24, D, F, 'end'); P.el('line', {x1: CX0 - 0.05, x2: CX0, y1: -cy(v), y2: -cy(v), stroke: '#888888', 'stroke-width': 0.018}); });
  const curve = P.el('path', {fill: 'none', stroke: RED, 'stroke-width': 0.035}), head = P.el('circle', {r: 0.07, fill: RED});
  const hitR = P1_rect(P, CX0, CY0 + 18 * CU, CX1 - CX0, 18 * CU, {fill: 'transparent'}); hitR.dataset.h = 'c';
  const lossT = P.text('', CX1, 2.42, 60, RED, F, 'end'), stepT = P.text('', CX1, 1.86, 26, G, F, 'end');
  // your run, when it differs: a red dot at step 100 (an arrow at the top when it is off the chart); the reference parts dim
  const youD = P.el('circle', {r: 0.1, fill: RED, stroke: WH, 'stroke-width': 0.02}), youT = P.text('', 0, 0, 26, RED, F, 'end');
  const refT = P.text('reference', cx(30), cy(3), 24, D, F, 'start'), refL = P.text('reference', -6.45, -0.62, 24, D, F, 'start');
  [youD, youT, refT, refL].forEach(g => { g.style.pointerEvents = 'none'; });
  // emma's 5 examples: label and the net's top guess; and the bars of '...'. Only on the last beat.
  const low = P.group(), RY = r => -1.5 - r * 0.42;
  P.text('X → Y', -6.45, -1.06, 26, G, F, 'start', low); P.text('guess', -3.7, -1.06, 26, G, F, 'start', low);
  const rows = [0, 1, 2, 3, 4].map(r => { P.text(P1_X[r].map(v => P1_ITOS[v]).join('') + ' → ' + P1_ITOS[P1_Y[r]], -6.45, RY(r), 28, WH, F, 'start', low); return P.text('', -3.3, RY(r), 28, Y, F, 'start', low); });
  const SL = ['e', 'o', 'a', 'i', 's'], BX = i => 1.5 + i * 0.95, BY = -3.05;
  P.text("'...' →", 0.05, BY + 0.3, 28, G, F, 'start', low);
  const sb = SL.map((s, i) => { P.text(s, BX(i) + 0.3, BY - 0.26, 28, WH, F, 'middle', low); const r = P1_rect(P, BX(i), BY, 0.6, 0, {fill: Y, 'fill-opacity': 0.8}, low); const t = P.text('', BX(i) + 0.3, 0, 24, WH, F, 'middle', low); r.dataset.h = 's' + i; return {r, t}; });
  const draw = upto => {   // the curve to step upto (0..99, may be fractional)
    let d = ''; const q = Math.max(0, Math.min(99, upto));
    for (let i = 0; i <= Math.floor(q); i++) d += (d ? ' L ' : 'M ') + cx(i) + ' ' + -cy(CV[i]);
    curve.setAttribute('d', d || 'M 0 0'); const j = Math.floor(q); head.setAttribute('cx', cx(j)); head.setAttribute('cy', -cy(CV[j]));
    return j;
  };
  const snapAt = j => SN.reduce((b, s) => s.i <= j ? s : b, SN[0]);
  function lower(s, o) {
    SP.fade(low, o); low.style.pointerEvents = o > 0 ? 'auto' : 'none';
    rows.forEach((t, r) => { t.textContent = P1_ITOS[s.guess[r]]; t.setAttribute('fill', s.guess[r] === P1_Y[r] ? Y : RED); });
    sb.forEach((b, i) => { const v = s.start[i], h = v * 3.0; b.r.setAttribute('y', -(BY + h)); b.r.setAttribute('height', h); b.t.setAttribute('y', -(BY + h + 0.2)); b.t.textContent = v.toFixed(2); });
  }
  function frame(k, mv, t) {
    const at = SP.at(mv, t), A = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]), isRest = mv === REST;
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    const dim5 = SP.mix(1, 0.3, A(5, 0)), on1 = k === 1 ? at(0, [0, 1]) : 0;
    par.forEach(p => { p.r.setAttribute('stroke', k === 1 ? Y : BL); p.r.setAttribute('stroke-width', SP.mix(0.025, 0.04, on1)); });
    // grads: hidden at step 0, None at 1 and 2, filled by backward at 3, used at 4
    const fill = A(3, 1), gm = Math.max(...G0);
    grd.forEach((g, i) => {
      SP.fade(g.g, (k === 0 ? 0 : A(1, 1)) * dim5); g.r.setAttribute('fill-opacity', fill * (0.15 + 0.85 * G0[i] / gm));
      g.t.textContent = fill >= 1 ? NM[i] + '.grad' : 'None'; g.t.setAttribute('fill', fill >= 1 ? WH : k === 2 ? Y : '#888888');
      g.r.setAttribute('stroke', k === 2 ? Y : G); if (fill > 0) g.r.removeAttribute('stroke-dasharray'); else g.r.setAttribute('stroke-dasharray', '0.06 0.04');
    });
    // the red wave goes back from the loss to every .grad
    wave.setAttribute('d', 'M ' + (CX1 - 2.5) + ' ' + -2.42 + ' C 2.6 ' + -2.42 + ' 1.6 ' + -GY + ' ' + (PX(4) + 1.05) + ' ' + -GY);
    SP.fade(wave, k === 3 && mv === 0 ? 1 : 0); wave.setAttribute('stroke-dashoffset', k === 3 && mv === 0 ? 2 - 2 * t : 0);
    // the update stays on screen as arrows; the parameters nudge along them
    arrows.forEach(a => SP.fade(a, (k === 4 ? at(0, [0, 0.3]) : k === 5 ? 1 : 0) * dim5));
    par.forEach(p => { P1_at(p.g, 0, k === 4 && mv === 0 ? 0.1 * Math.sin(Math.PI * SP.part([0.25, 1], t)) : 0); SP.fade(p.g, dim5); });
    // the curve: one point after the first update, all 100 in step 5 (or up to the steps button)
    const upto = k < 4 ? 0 : k === 4 ? A(4, 1) : isRest ? SN[si].i : Math.min(SP.mix(1, 99, at(1, [0, 1])), SN[si].i);
    const j = draw(upto), s = snapAt(j);
    SP.fade(curve, k >= 4 ? 1 : 0); SP.fade(head, k ? 1 : 0.3);
    const fin = k === 5 && j >= 99 && ownL !== null;
    lossT.textContent = (fin ? ownL : CV[j]).toFixed(4); stepT.textContent = fin ? (Math.abs(ownL - CV[99]) < 1e-3 ? 'your loss, step 100' : 'your loss: not ' + CV[99].toFixed(4)) : 'loss, step ' + (j + 1);
    stepT.setAttribute('fill', fin && Math.abs(ownL - CV[99]) >= 1e-3 ? RED : G);
    const off = k === 5 && j >= 99 && ownL !== null && Math.abs(ownL - CV[99]) >= 1e-3;
    curve.setAttribute('stroke-opacity', off ? 0.35 : 1); SP.fade(head, off ? 0.35 : k ? 1 : 0.3);
    [youD, youT, refT, refL].forEach(x => SP.fade(x, +off));
    if (off) { const top = ownL > 18, y = top ? CY0 + 18 * CU : cy(Math.max(0, ownL)); youD.setAttribute('cx', cx(99) + (top ? 0.25 : 0)); youD.setAttribute('cy', -y); youT.setAttribute('x', top ? CX1 : cx(99) - 0.18); youT.setAttribute('y', -(top ? 1.4 : y)); youT.textContent = top ? '↑ yours ' + ownL.toFixed(2) + ': above the chart' : 'yours ' + ownL.toFixed(2); }
    lower(s, A(5, 2) * (off ? 0.4 : 1));
  }
  function own() {   // a Mac run sends loss: one value, the loss at step 100
    ownL = P1_loss1(ownName(n, 'c3', 'loss'));
    strip.note(ownL !== null ? 'your loss at step 100: ' + ownL.toFixed(4) + '. Curve: the reference run.' : 'reference run: seed 2147483647');
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[700, m(1, 0), 300], [500, m(1, 1)]],
    2: [[500, m(2, 0)]],
    3: [[1000, m(3, 0), 300], [800, m(3, 1)]],
    4: [[1000, m(4, 0), 500], [600, m(4, 1)]],
    5: [[600, m(5, 0), 300], [3000, m(5, 1), 500], [600, m(5, 2)]],
  })[k];
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  let played = 0;
  function go(k) {
    if (!k) { played = 0; rest(); return; }
    si = 10;
    const f = P1_from(P, played, k), list = f < k ? P1_chain(P, plan, b => frame(b, REST, 1), f, k) : plan(k);   // the update line unlocks beats 4 and 5 together: the first play shows beat 4 first
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => frame(k, REST, 1)]], 450);
  }
  P1_button(P, 'step +10', () => {
    if (P1_locked(P, 5)) return;
    si = P.at === 5 && si < 10 ? si + 1 : 1; P.press(5); rest();
    const s = SN[si]; P.say('step ' + (s.i + 1) + ': loss <em>' + s.loss.toFixed(4) + '</em>, ' + s.hit + ' of 32 top guesses right');
  });
  const read = e => {
    const h = P1_hit(e), d = h ? h.dataset.h : '';
    if (d === 'c' && P.at >= 4) { const r = P.svg.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * 14.222 - 7.111, i = Math.max(0, Math.min(99, Math.round((x - CX0) / (CX1 - CX0) * 99))); P.say('step ' + (i + 1) + ': loss = <em>' + CV[i].toFixed(4) + '</em>'); }
    else if (d[0] === 's' && P.at === 5) { const i = +d.slice(1); P.say("'...' → '" + SL[i] + "': p = <em>" + snapAt(Math.min(99, SN[si].i)).start[i].toFixed(4) + '</em>'); }
    else P.say(null);
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own(); rest(); });
  return P.box;
};
const P1_C3U = /\bp(\.data)?\s*(\+=|-=)|\bp\.data\.(add_|sub_)\(|\bp\.data\s*=\s*p\.data\s*[-+]/;
UNLOCK['3:c3'] = {beats: [[/\brequires_grad\s*=\s*True\b|\.requires_grad_\(/], [/\.grad\s*=\s*(None|torch\.zeros_like\()|\.grad\.zero_\(/], [/\bloss\.backward\(/], [P1_C3U], [P1_C3U]],
  show: ['p.requires_grad = True', 'p.grad = None', 'loss.backward()', 'p.data += -0.1 * p.grad', 'p.data += -0.1 * p.grad'], checks: [1, 4]};
