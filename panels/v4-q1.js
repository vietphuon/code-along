// ---------- group q1: Video 4 parts A to D (a1, b1, b2, b3, c1, d1, d2), built 2 Nov after the 3b1b harvest ----------
// One series: the same net and the same batch in every panel (seed 2147483647). The running example is row 0 of the
// batch, the context "dew" and its label "a" (M37). Redone to the 3b1b spec, 6 Nov. A strip of the net sits above each canvas:
// C[Xb] -> view -> @W1+b1 -> tanh -> @W2+b2 -> loss, this panel's part yellow. Every panel has the same red loss
// numbers (27.88 at init, 3.30 for a uniform guess) and the same hidden-layer widget (c1, d2).
// Colours: blue is data and positive, red is negative, loss and saturated, yellow is the part in focus, greys are context.
// Reference numbers: panels/v4-q1.json (PANELDATA['q1']), made with PyTorch by scratchpad redo-q1/q1_data.py under the
// torch lock. Its checks: a1 loss 27.8817, b3 loss 3.3221, c1 hpreact std 1.0018, d2 hpreact std 1.5237.
// Every step here runs on the Mac. Own values: scalars from the names list (ownName), and printed numbers (Q1_printed).
const Q1_C = {B: '#58C4DD', Y: '#FFFF00', R: '#FC6255', W: '#FFFFFF', G: '#BBBBBB', D: '#888888', K: '#444444'};
const Q1_D = PANELDATA['q1'] || {};
const Q1_ITOS = ['.', ...'abcdefghijklmnopqrstuvwxyz'];
const Q1_f = (v, d) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d === undefined ? 2 : d);
const Q1_pct = v => (100 * v).toFixed(v < 0.1 ? 1 : 0) + '%';
// one text line in code font, each part in its own colour (M26)
function Q1_line(P, parts, x, y, fs, parent, anchor) {
  const t = P.text('', x, y, fs, Q1_C.W, SP.MONO, anchor || 'start', parent);
  parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; });
  return t;
}
const Q1_set = (t, parts) => { t.textContent = ''; parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; }); };
const Q1_heads = (P, list) => list.map(parts => { const g = P.group(); Q1_line(P, parts, -6.66, 3.45, 30, g); return g; });
const Q1_rect = (P, x, top, w, h, a, parent) => P.el('rect', Object.assign({x, y: -top, width: Math.max(w, 0), height: Math.max(h, 0)}, a || {}), parent);
const Q1_bar = (r, x, y0, y1) => { r.setAttribute('y', -Math.max(y0, y1)); r.setAttribute('height', Math.abs(y1 - y0)); if (x !== null) r.setAttribute('x', x); };
const Q1_button = (P, label, f) => { const b = el('button', null, label); b.type = 'button'; b.addEventListener('click', f); P.bar.appendChild(b); return b; };
// the Mac run of this step when it ran without an error; the numbers it printed; one scalar it set
const Q1_run = (n, id) => { const r = typeof RES !== 'undefined' && RES[n] && RES[n].steps && RES[n].steps[id]; return r && !r.error ? r : null; };
const Q1_printed = (n, id) => { const r = Q1_run(n, id); const m = r && String(r.out || '').match(/-?\d+(\.\d+)?(e-?\d+)?/g); return m ? m.map(Number) : null; };
const Q1_one = (n, id, name) => { if (!Q1_run(n, id)) return null; const v = SP.vals(ownName(n, id, name)); return v && v.length === 1 ? v[0] : null; };
const Q1_shape = (n, id, name) => { if (!Q1_run(n, id)) return null; const x = ownName(n, id, name), m = x && String(x[1]).match(/^tensor \(([\d, ]*)\)/); return m ? '(' + m[1].replace(/,\s*$/, '') + ')' : null; };
// a cycling control: values, labels; f(i) after each press
// to(i) moves it without a press (when the owner's run matches one of the values)
function Q1_cycle(P, labels, start, f) {
  let i = start;
  const show = () => { b.textContent = labels[i]; b.setAttribute('aria-pressed', String(i !== start)); };
  const b = Q1_button(P, labels[start], () => { i = (i + 1) % labels.length; show(); f(i); });
  return {b, to: j => { i = j; show(); }};
}
const Q1_bits = s => { const b = atob(s || ''), out = []; for (let i = 0; i < b.length; i++) { const c = b.charCodeAt(i); for (let j = 7; j >= 0; j--) out.push((c >> j) & 1); } return out; };

// ---------- the 3b1b method, as panels/v3-p1.js and v1-m1.js: frame(k, mv, t), a plan of moves, SP.moves with holds ----------
// a piece that moves in beat b, move m, window w of that move: done, waiting, or at time t. mv = Q1_REST is the end of the beat.
const Q1_REST = 9, Q1_A = (k, mv, t) => (b, m, w) => k > b ? 1 : k < b ? 0 : mv > m ? 1 : mv < m ? 0 : SP.part(w || [0, 1], t);
// plan: {beat: [[ms, move, hold?], ...]}. One line can unlock several beats, and the framework plays only the last: the first play starts at the first open beat not played yet.
function Q1_plays(P, frame, plan, done) {
  let played = 0;
  const rest = () => { clearTimeout(P.timer); frame(P.at, Q1_REST, 1); };
  const go = k => {
    if (!k) { played = 0; rest(); return; }
    let f = k;
    for (;;) { const b = P.bar.querySelector('button[data-k="' + (f - 1) + '"]'); if (f - 1 <= played || !b || b.dataset.state === 'lock') break; f--; }
    const list = [];
    for (let b = f; b <= k; b++) {
      list.push([1, () => P.press(b), 0], ...plan[b].map(([ms, m, hold]) => [ms, t => frame(b, m, t), hold]));
      if (b < k) list.push([1, () => frame(b, Q1_REST, 1)]);
    }
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => { frame(k, Q1_REST, 1); if (done) done(k); }]], 450);
  };
  return {rest, go};
}
// the pipeline map above the canvas, and the source note in it: src.textContent and src.setAttribute('fill', red) as before
function Q1_map(P, now) {
  const s = SP.strip(P, [['C[Xb]', 'data'], ['view', 'recipe'], ['@W1+b1', 'learned'], ['tanh', 'recipe'], ['@W2+b2', 'learned'], ['loss', 'recipe']], now), e = s.el.querySelector('.note');
  return {set textContent(x) { s.note(x); }, setAttribute(a, v) { if (a === 'fill') e.style.color = v === Q1_C.R ? v : ''; }};
}
const Q1_head = (list, k, mv, t) => list.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
const Q1_T = P => (s, x, y, fs, c, a, par) => P.text(s, x, y, Math.max(fs, 19), c, SP.SERIF, a || 'start', par);
const Q1_seg = (l, x1, y1, x2, y2) => { l.setAttribute('x1', x1); l.setAttribute('x2', x2); l.setAttribute('y1', -y1); l.setAttribute('y2', -y2); };
// an arrow, as his: a thin line and a small head
function Q1_arrow(P, x1, y1, x2, y2, c, par, dash) {
  const g = P.el('g', {stroke: c, 'stroke-width': 0.03, fill: 'none'}, par), a = Math.atan2(y2 - y1, x2 - x1), h = 0.17, q = 0.45;
  const l = P.el('line', {x1, y1: -y1, x2, y2: -y2}, g); if (dash) l.setAttribute('stroke-dasharray', '0.09 0.07');
  P.el('path', {d: 'M' + (x2 - h * Math.cos(a - q)) + ' ' + -(y2 - h * Math.sin(a - q)) + 'L' + x2 + ' ' + -y2 + 'L' + (x2 - h * Math.cos(a + q)) + ' ' + -(y2 - h * Math.sin(a + q))}, g);
  return g;
}
const Q1_ramp = (i, n) => { const a = [0x3A, 0x8E, 0xA8], b = [0xC4, 0xB6, 0x00], e = n > 1 ? i / (n - 1) : 0; return 'rgb(' + a.map((c, j) => Math.round(SP.mix(c, b[j], e))).join(',') + ')'; };   // bars: TEAL to YELLOW by row (gpt 005639)
// the rows a shortened list of 27 shows: the first ones, the rows it must keep, dots between, the last
const Q1_rows = (keep, first) => { const on = new Set([...Array(first === undefined ? 4 : first).keys(), ...keep, 26]), r = []; [...on].sort((a, b) => a - b).forEach((v, j, a) => { if (j && v !== a[j - 1] + 1) r.push(null); r.push(v); }); return r; };
// logits as his: a bracket column of signed numbers, with a bar per row from a thin axis (right for +, left for -). ids: rows, null = dots.
// o = {parent, pitch, colw, fs, d (decimals), bw (half the bar room), scale (units per 1), hot (the true row id)}. L.set(id => value). Local x = 0 is the left bracket, y = 0 is row 0.
function Q1_list(P, ids, o) {
  const fmt = v => SP.sgn(v, o.d === undefined ? 1 : o.d), M = SP.matrix(P, ids.map(v => v === null ? null : Q1_ITOS[v]), [''], {parent: o.parent, pitch: o.pitch || 0.42, colw: o.colw || 1.1, fs: o.fs || 28, max: o.max || 10, fmt, hit: 'L', ids});
  const bw = o.bw === undefined ? 1.2 : o.bw, ax = M.W + 0.2 + bw, n = ids.length, sc = o.scale || bw / 25;
  const bars = ids.map((v, r) => v === null ? null : SP.rect(P, ax, M.rowY(r) + 0.11, 0, 0.22, {fill: Q1_ramp(r, n)}, M.rowG[r]));
  P.el('line', {x1: ax, x2: ax, y1: M.top, y2: -M.bot, stroke: '#888888', 'stroke-width': 0.018}, M.g);
  const hotR = o.hot === undefined ? -1 : ids.indexOf(o.hot), box = hotR < 0 ? null : SP.box(P, [-0.62, M.rowY(hotR) + M.pitch / 2 - 0.01, ax + bw + 0.72, M.pitch - 0.02], M.g);
  const set = (val, e) => { M.set((r, c) => val(ids[r]));
    ids.forEach((id, r) => { if (id === null) return; const w = Math.max(-bw, Math.min(bw, val(id) * sc)) * (e === undefined ? 1 : e); bars[r].setAttribute('x', ax + Math.min(0, w)); bars[r].setAttribute('width', Math.abs(w)); }); };
  return Object.assign(M, {setV: set, box, ids, right: ax + bw});
}
// the 27 logits at their true size: one cell and one letter each, in the original order. Colour by value on the cell. Each cell is pointable (data-c).
function Q1_cells27(P, parent, x0, w, y, h, key) {
  const g = P.el('g', {}, parent), cells = [...Array(27)].map((_, j) => { const r = SP.rect(P, x0 + j * w + 0.015, y + h / 2, w - 0.03, h, {}, g); r.dataset.c = key + ':' + j; return r; });
  const ls = Q1_ITOS.map((c, j) => P.text(c, x0 + j * w + w / 2, y - h / 2 - 0.17, 19, Q1_C.G, SP.SERIF, 'middle', g));
  return {g, set: (val, hot, max) => cells.forEach((r, j) => { r.setAttribute('fill', SP.vc(val(j), max || 10)); ls[j].setAttribute('fill', j === hot ? Q1_C.Y : Q1_C.D); r.setAttribute('stroke', j === hot ? Q1_C.Y : 'none'); r.setAttribute('stroke-width', 0.03); })};
}

// The hidden-layer widget of c1 and d2: Karpathy's three pictures of the hidden layer at init.
// Middle: the tanh curve, hpreact on its x axis, h on its y axis. Under it: the histogram of hpreact (the tails where
// tanh is flat are red). Left of it, on its side: the histogram of h (the end bins, |h| > 0.99, are red).
// Right: the 32 x 200 map of h.abs() > 0.99, white where a neuron is saturated for an example.
// A state is {hp: 64 bins on -8..8, h: 50 bins on -1..1, map: base64 bits, sat, std}. Bars are scaled per state, as plt.hist does.
function Q1_hidden(P) {
  const g = P.group(), T = Q1_T(P), X0 = -4.15, X1 = 0.35, Y0 = -0.65, Y1 = 1.95, HB = -2.95, HT = -0.95, HL = -6.45;
  const xa = v => X0 + (v + 8) / 16 * (X1 - X0), ya = v => Y0 + (v + 1) / 2 * (Y1 - Y0);
  // hpreact: 64 bars under the curve, on the same x axis. The first picture on the screen.
  const HW = (X1 - X0) / 64, FLAT = 2.65, hpG = P.el('g', {}, g);
  const ghost = [...Array(64)].map((_, i) => Q1_rect(P, X0 + i * HW, HB, HW, 0, {fill: 'none', stroke: Q1_C.D, 'stroke-width': 0.012, opacity: 0}, hpG));
  const hpB = [...Array(64)].map((_, i) => { const c = -8 + (i + 0.5) / 4; return Q1_rect(P, X0 + i * HW + 0.005, HB, HW - 0.01, 0, {fill: Math.abs(c) > FLAT ? Q1_C.R : Q1_C.B, 'fill-opacity': 0.85}, hpG); });
  P.el('line', {x1: X0, x2: X1, y1: -HB, y2: -HB, stroke: Q1_C.D, 'stroke-width': 0.02}, hpG);
  [-8, -4, 0, 4, 8].forEach(v => T(String(v).replace('-', '−'), xa(v), HB - 0.26, 24, Q1_C.G, 'middle', hpG));
  T('hpreact', X1 + 0.12, HB + 0.2, 30, Q1_C.B, 'start', hpG);
  const stdT = T('', X1 + 0.12, HB + 0.68, 30, Q1_C.B, 'start', hpG);
  // the tanh curve and its axes
  const cvG = P.el('g', {}, g);
  P.el('line', {x1: X0, x2: X1, y1: -ya(0), y2: -ya(0), stroke: Q1_C.K, 'stroke-width': 0.02}, cvG);
  P.el('line', {x1: xa(0), x2: xa(0), y1: -Y0, y2: -Y1, stroke: Q1_C.K, 'stroke-width': 0.02}, cvG);
  [-1, 1].forEach(v => P.el('line', {x1: X0, x2: X1, y1: -ya(v * 0.99), y2: -ya(v * 0.99), stroke: Q1_C.R, 'stroke-width': 0.015, 'stroke-dasharray': '0.06 0.05', opacity: 0.6}, cvG));
  let d = ''; for (let v = -8; v <= 8.001; v += 0.1) d += (d ? 'L' : 'M') + xa(v).toFixed(3) + ' ' + (-ya(Math.tanh(v))).toFixed(3);
  P.el('path', {d, fill: 'none', stroke: SP.WHITE, 'stroke-width': 0.035}, cvG);
  T('tanh', xa(3.2), ya(0.55), 28, SP.WHITE, 'start', cvG);
  [1, -1].forEach(v => T(v > 0 ? '1' : '−1', xa(0) - 0.08, ya(v) + (v > 0 ? 0.16 : -0.16), 24, Q1_C.G, 'end', cvG));
  // h: 50 bars on their side, left of the curve, on the same y axis
  const BH = (Y1 - Y0) / 50, hG = P.el('g', {}, g);
  const hB = [...Array(50)].map((_, i) => Q1_rect(P, X0 - 0.12, Y0 + (i + 1) * BH - 0.004, 0, BH - 0.008, {fill: i === 0 || i === 49 ? Q1_C.R : Q1_C.Y, 'fill-opacity': 0.9}, hG));
  P.el('line', {x1: X0 - 0.12, x2: X0 - 0.12, y1: -Y0, y2: -Y1, stroke: Q1_C.D, 'stroke-width': 0.02}, hG);
  T('h', HL, Y1 + 0.28, 32, Q1_C.Y, 'start', hG);
  // the map: 32 rows (examples) x 200 columns (neurons). It keeps cell fills: it is a picture (spec section 14). First empty, then white pixels.
  const MX0 = 1.9, MX1 = 6.75, MY1 = 1.95, MY0 = -0.65, CW = (MX1 - MX0) / 200, CH = (MY1 - MY0) / 32, mfG = P.el('g', {}, g);
  Q1_rect(P, MX0, MY1, MX1 - MX0, MY1 - MY0, {fill: '#111', stroke: Q1_C.D, 'stroke-width': 0.015}, mfG);
  T('h.abs() > 0.99', MX0, MY1 + 0.3, 30, SP.WHITE, 'start', mfG);
  SP.brace(P, MX0 - 0.08, MY1, MX0 - 0.08, MY0, '32', {parent: mfG, fs: 28, depth: 0.14, gap: 0.14, anchor: 'end'});
  T('examples', MX0 - 0.3, (MY0 + MY1) / 2 - 0.3, 24, SP.WHITE, 'end', mfG);
  SP.brace(P, MX0, MY0 - 0.06, MX1, MY0 - 0.06, '200 neurons', {parent: mfG, fs: 28, depth: 0.14, gap: 0.2});
  const mG = P.el('g', {}, g), mapA = P.el('path', {fill: Q1_C.W}, mG), mapB = P.el('path', {fill: Q1_C.W}, mG);
  const satG = P.el('g', {}, g), satT = T('', MX0, MY0 - 1.02, 32, Q1_C.W, 'start', satG), satL = T('', MX1, MY0 - 1.02, 26, Q1_C.G, 'end', satG);
  const paths = new Map();
  const pathOf = st => {
    if (!paths.has(st)) { let s = ''; Q1_bits(st.map).forEach((b, i) => { if (b) { const r = Math.floor(i / 200), c = i % 200; s += 'M' + (MX0 + c * CW).toFixed(3) + ' ' + (-(MY1 - r * CH)).toFixed(3) + 'h' + CW.toFixed(4) + 'v' + CH.toFixed(4) + 'h-' + CW.toFixed(4) + 'z'; } }); paths.set(st, s); }
    return paths.get(st);
  };
  const norm = a => { const m = Math.max(...a, 1); return a.map(v => v / m); };
  // hp and h: [from, to, e]; map: [from, to, e]; ghost: a state drawn as an outline that never moves (M29); vis: {cv, h, mf, px, sat}, the opacity of each later picture
  function set(o) {
    const [a, b, e] = o.hp, na = norm(a.hp), nb = norm(b.hp);
    hpB.forEach((r, i) => Q1_bar(r, null, HB, HB + (HT - HB) * SP.mix(na[i], nb[i], e)));
    const ng = o.ghost ? norm(o.ghost.hp) : null;
    ghost.forEach((r, i) => { r.setAttribute('opacity', ng ? 0.9 : 0); if (ng) Q1_bar(r, null, HB, HB + (HT - HB) * ng[i]); });
    stdT.textContent = 'std ' + SP.mix(a.std, b.std, e).toFixed(2);
    const [c, dd, f] = o.h, mc = norm(c.h), md = norm(dd.h);
    hB.forEach((r, i) => { const L = (X0 - 0.12 - HL) * SP.mix(mc[i], md[i], f); r.setAttribute('x', X0 - 0.12 - L); r.setAttribute('width', L); });
    const [p, q, w] = o.map || [c, dd, f];
    mapA.setAttribute('d', pathOf(p)); mapB.setAttribute('d', pathOf(q));
    mapA.setAttribute('opacity', 1 - w); mapB.setAttribute('opacity', w);
    const sat = SP.mix(p.sat, q.sat, w);
    satT.textContent = 'white: ' + Q1_pct(sat); satT.setAttribute('fill', o.warn && sat >= 0.05 ? Q1_C.R : Q1_C.W);
    const v = o.vis || {};
    SP.fade(cvG, v.cv || 0); SP.fade(hG, v.h || 0); SP.fade(mfG, v.mf || 0); SP.fade(mG, v.px || 0); SP.fade(satG, v.sat || 0);
  }
  return {g, set, satL, map: {x0: MX0, x1: MX1, y0: MY0, y1: MY1}};
}

// ---------- a1 · The forward pass of the part 2 MLP (0:02:05) ----------
// Idea: the same net as part 2, tidied; this video looks inside it. Follow one example through the six lines.
// Quote: "we have the same neural net with 11,000 parameters" (0:02:10).
// Redone 8 Nov in the 3:f2 look (owner pick "Restyle: A"): each tensor is a bracketed matrix of real numbers, shortened
// with dots, with its shape on a brace. One example (a row of the batch) goes through: emb (3 rows of C), embcat (one row
// of 30), embcat @ W1 + b1 with a yellow row and column and the sum for hpreact[2], tanh squeezes the numbers into -1..1,
// all 200 h as a strip (white where |h| > 0.99, the setup for c1), h @ W2 + b2 with the sum for the true letter, the red loss.
// Weights: panels/v4-a1w.json (PANELDATA['a1w']), real slices of W1, b1, W2, b2 at init, from visuals/a1redo/a1_data.py.
STEPVIS['4:a1'] = n => {
  const E = (Q1_D.a1 || {}).ex || [], LOSS = (Q1_D.a1 || {}).loss || 27.8817, C_ = Q1_C, WH = SP.WHITE, F = SP.SERIF, G = '#BBBBBB', D_ = '#888888';
  const A = PANELDATA['a1w'] || {W1: [], W1J: [], b1: [], W2: [], b2: [], W2y: {}, J: 2};
  const P = stepPanel(['emb = C[Xb]', 'embcat', 'hpreact', 'h = tanh', 'logits', 'loss'], 'Point at a number to read it.', k => pl.go(k));
  P.zero = true;
  const src = Q1_map(P, 'loss');
  let ex = 2;   // row 2, "lly" -> ".": a row with a high loss, as the batch has
  const heads = Q1_heads(P, [
    [['Xb[' + ex + ']', C_.W]],
    [['emb = C[Xb]', C_.Y], ['   # (32, 3, 10)', D_]],
    [['embcat = emb.view(emb.shape[0], -1)', C_.Y], ['   # (32, 30)', D_]],
    [['hpreact = embcat @ W1 + b1', C_.Y], ['   # (32, 200)', D_]],
    [['h = torch.tanh(hpreact)', C_.Y], ['   # (32, 200)', D_]],
    [['logits = h @ W2 + b2', C_.Y], ['   # (32, 27)', D_]],
    [['loss = F.cross_entropy(logits, Yb)', C_.R]]]);
  const NAMES = ['emb', 'embcat', 'hpreact', 'h', 'logits', 'loss'], SHAPES = ['(32, 3, 10)', '(32, 30)', '(32, 200)', '(32, 200)', '(32, 27)', '()'];
  const txt = (s, x, y, fs, c, a, g) => P.text(s, x, y, fs, c || WH, F, a || 'middle', g);
  const put = (e, x, y) => { e.setAttribute('x', x); e.setAttribute('y', -y); };
  const brk = (x0, x1, yt, yb, g) => [[x0 + 0.09, x0], [x1 - 0.09, x1]].forEach(([a, b]) => P.el('path', {d: 'M' + a + ' ' + -yt + 'H' + b + 'V' + -yb + 'H' + a, fill: 'none', stroke: WH, 'stroke-width': 0.028}, g));
  const box = g => SP.rect(P, 0, 0, 0, 0, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.035}, g);
  const boxAt = (r, x, top, w, h) => { r.setAttribute('x', x); r.setAttribute('y', -top); r.setAttribute('width', w); r.setAttribute('height', h); };
  const tanhV = v => Math.tanh(v || 0), hcol = v => Math.abs(v) > 0.99 ? WH : SP.vc(v, 1);
  const keyed = (e, k) => { e.dataset.c = k; e.style.cursor = 'pointer'; return e; };
  // the three characters of the example, always on top
  const topG = P.group(), chT = [0, 1, 2].map(j => txt('', -3.65 + j * 3.95, 2.72, 36, C_.W, 'middle', topG)), yT = txt('', 6.2, 2.72, 36, C_.Y, 'start', topG);

  // scene 1: emb[i] is 3 rows of C, 10 numbers each (shown: 0, 1, dots, 9)
  const S1 = {x0: -2.6, cw: 1.3, ry: [1.8, 1.15, 0.5]}, EC = [0, 1, null, 9];
  const g1 = P.group(), s1x = ci => S1.x0 + (ci + 0.5) * S1.cw;
  brk(S1.x0, S1.x0 + 4 * S1.cw, S1.ry[0] + 0.28, S1.ry[2] - 0.28, g1);
  EC.forEach((q, ci) => { if (q !== null) txt(String(q), s1x(ci), 2.22, 20, D_, 'middle', g1); });
  const rowHead = [0, 1, 2].map(r => txt('', S1.x0 - 0.2, S1.ry[r], 24, G, 'end', g1));
  S1.ry.forEach(y => SP.hdots(P, s1x(2), y, g1));
  SP.brace(P, S1.x0, S1.ry[2] - 0.36, S1.x0 + 4 * S1.cw, S1.ry[2] - 0.36, 'emb[' + ex + ']: 3 × 10', {parent: g1, fs: 26, depth: 0.14, gap: 0.2});
  const g1b = g1.lastChild;   // the brace group, for the row number
  // scene 2: embcat[i], one row of 30 (shown: 0, 1, dots, 9 | 10, 11, dots, 19 | 20, 21, dots, 29)
  const S2 = {x0: -6.3, cw: 1.05, y: -0.95}, ES = [0, 1, null, 9, 10, 11, null, 19, 20, 21, null, 29], s2x = si => S2.x0 + (si + 0.5) * S2.cw;
  const g2 = P.group();
  brk(S2.x0, S2.x0 + ES.length * S2.cw, S2.y + 0.28, S2.y - 0.28, g2);
  ES.forEach((q, si) => { if (q === null) SP.hdots(P, s2x(si), S2.y, g2); else txt(String(q), s2x(si), S2.y + 0.48, 20, D_, 'middle', g2); });
  const b2 = SP.brace(P, S2.x0, S2.y - 0.36, S2.x0 + ES.length * S2.cw, S2.y - 0.36, '', {parent: g2, fs: 26, depth: 0.14, gap: 0.2});
  // the 9 emb numbers on screen; they move from scene 1 to scene 2, then three of them to scene 3
  const fly = [];
  [0, 1, 2].forEach(r => [0, 1, 3].forEach(ci => { const i = r * 10 + EC[ci]; fly.push({r, ci, i, si: r * 4 + ci, e: keyed(txt('', 0, 0, 26, WH, 'middle'), 'emb:' + i)}); }));

  // scene 3: embcat @ W1 + b1 = hpreact, with the row and the column of hpreact[J]
  const J = A.J || 2, S3 = {ex0: -6.95, ecw: 0.7, y: 0.9, at: -3.83, wx0: -3.5, wcw: 0.78, rows: [0.9, 0.4, -0.1, -0.6], eq: 1.55, hx0: 1.85, hcw: 0.8, b1y: -0.25, idx: 1.4};
  const E3 = [0, 1, null, 29], RW = [0, 1, null, 3], KC = [0, 1, 2, 3, null, 199], KI = [0, 1, 2, 3, null, 4];   // RW and KI: rows and columns of the stored W1 slice
  const e3x = ci => S3.ex0 + (ci + 0.5) * S3.ecw, w3x = ci => S3.wx0 + (ci + 0.5) * S3.wcw, h3x = ci => S3.hx0 + (ci + 0.5) * S3.hcw;
  const g3 = P.group();
  brk(S3.ex0, S3.ex0 + 4 * S3.ecw, S3.y + 0.26, S3.y - 0.26, g3); SP.hdots(P, e3x(2), S3.y, g3);
  E3.forEach((q, ci) => { if (q !== null) txt(String(q), e3x(ci), S3.idx, 20, D_, 'middle', g3); });
  txt('embcat[' + ex + ']', S3.ex0 + 2 * S3.ecw, 1.82, 26, WH, 'middle', g3);
  SP.brace(P, S3.ex0, S3.y - 0.34, S3.ex0 + 4 * S3.ecw, S3.y - 0.34, '(1, 30)', {parent: g3, fs: 26, depth: 0.14, gap: 0.2});
  txt('@', S3.at, S3.y, 30, WH, 'middle', g3); txt('=', S3.eq, S3.y, 34, WH, 'middle', g3);
  brk(S3.wx0, S3.wx0 + 6 * S3.wcw, 1.16, -0.86, g3); txt('W1', S3.wx0 + 3 * S3.wcw, 1.82, 26, WH, 'middle', g3);
  SP.brace(P, S3.wx0, -0.94, S3.wx0 + 6 * S3.wcw, -0.94, '30 × 200', {parent: g3, fs: 26, depth: 0.14, gap: 0.2});
  KC.forEach((q, ci) => { if (q === null) return; txt(String(q), w3x(ci), S3.idx, 20, D_, 'middle', g3); txt(String(q), h3x(ci), S3.idx, 20, D_, 'middle', g3); });
  RW.forEach((ri, r) => KC.forEach((q, ci) => { const x = w3x(ci), y = S3.rows[r]; if (ri === null) { if (q !== null) SP.vdots(P, x, y, g3); return; } if (q === null) { SP.hdots(P, x, y, g3); return; }
    const v = ((A.W1 || [])[ri] || [])[KI[ci]] || 0; txt(SP.sgn(v, 1), x, y, 22, SP.vc(v, 2), 'middle', g3); }));
  RW.forEach((ri, r) => { if (ri !== null) txt(String([0, 1, 2, 29][ri]), S3.wx0 - 0.22, S3.rows[r], 20, D_, 'end', g3); });
  brk(S3.hx0, S3.hx0 + 6 * S3.hcw, S3.y + 0.26, S3.y - 0.26, g3); txt('hpreact[' + ex + ']', S3.hx0 + 3 * S3.hcw, 1.82, 26, WH, 'middle', g3); SP.hdots(P, h3x(4), S3.y, g3);
  txt('+ b1', S3.hx0 - 0.1, S3.b1y, 22, C_.Y, 'end', g3);
  KC.forEach((q, ci) => { if (q === null) SP.hdots(P, h3x(ci), S3.b1y, g3); else { const v = (A.b1 || [])[KI[ci]] || 0; txt(SP.sgn(v, 1), h3x(ci), S3.b1y, 20, SP.vc(v, 2), 'middle', g3); } });
  SP.brace(P, S3.hx0, -0.6, S3.hx0 + 6 * S3.hcw, -0.6, '(1, 200), b1 already in', {parent: g3, fs: 24, depth: 0.14, gap: 0.2});
  const rBox = box(g3), cBox = box(g3), hBox = box(g3);
  const sum3 = [txt('', -6.9, -1.85, 24, C_.Y, 'start', g3), txt('', -6.9, -2.3, 24, C_.Y, 'start', g3)];
  const hp3 = KC.map((q, ci) => q === null ? null : keyed(txt('', 0, 0, 22, WH, 'middle'), 'hpreact:' + q));

  // scene 4: tanh squeezes hpreact into -1..1; all 200 h as a strip, white where |h| > 0.99
  const S4 = {x0: -3.6, cw: 1.2, y1: 1.65, y2: 0.55, sx: -6.0, sw: 12 / 200, sy: -0.75, sh: 0.36};
  const h4x = ci => S4.x0 + (ci + 0.5) * S4.cw, g4 = P.group();
  [S4.y1, S4.y2].forEach((y, j) => { brk(S4.x0, S4.x0 + 6 * S4.cw, y + 0.26, y - 0.26, g4); SP.hdots(P, h4x(4), y, g4); txt(j ? 'h' : 'hpreact', S4.x0 - 0.2, y, 26, j ? C_.Y : WH, 'end', g4); });
  KC.forEach((q, ci) => { if (q !== null) txt(String(q), h4x(ci), S4.y1 + 0.48, 20, D_, 'middle', g4); });
  const tArr = P.el('g', {}, g4); Q1_arrow(P, S4.x0 + 6 * S4.cw + 0.35, S4.y1, S4.x0 + 6 * S4.cw + 0.35, S4.y2 + 0.05, WH, tArr); txt('tanh', S4.x0 + 6 * S4.cw + 0.55, (S4.y1 + S4.y2) / 2, 26, C_.Y, 'start', tArr);
  const stripG = P.el('g', {}, g4), strip = [...Array(200)].map((_, q) => keyed(SP.rect(P, S4.sx + q * S4.sw + 0.004, S4.sy + S4.sh / 2, S4.sw - 0.008, S4.sh, {}, stripG), 'h:' + q));
  SP.brace(P, S4.sx, S4.sy - S4.sh / 2 - 0.06, S4.sx + 12, S4.sy - S4.sh / 2 - 0.06, 'h[' + ex + '], all 200 numbers', {parent: stripG, fs: 26, depth: 0.14, gap: 0.2});
  const satT = txt('', 6.0, S4.sy - 0.95, 26, G, 'end', stripG);
  const h4 = KC.map((q, ci) => q === null ? null : keyed(txt('', 0, 0, 22, WH, 'middle'), 'h:' + q));

  // scene 5: h @ W2 + b2 = logits, with the column of the true letter. Built per true letter (the columns change).
  const S5 = {hx0: -6.95, hcw: 0.78, y: 0.9, at: -1.98, wx0: -1.7, wcw: 0.66, rows: [0.9, 0.4, -0.1, -0.6, -1.1], eq: 2.0, lx0: 2.3, idx: 1.4, b2y: -0.25};
  const RW2 = [0, 1, 2, null, 3], h5x = ci => S5.hx0 + (ci + 0.5) * S5.hcw;
  const g5 = P.group(), g5s = {};
  brk(S5.hx0, S5.hx0 + 6 * S5.hcw, S5.y + 0.26, S5.y - 0.26, g5); SP.hdots(P, h5x(4), S5.y, g5); txt('h[' + ex + ']', S5.hx0 + 3 * S5.hcw, 1.82, 26, WH, 'middle', g5);
  KC.forEach((q, ci) => { if (q !== null) txt(String(q), h5x(ci), S5.idx, 20, D_, 'middle', g5); });
  SP.brace(P, S5.hx0, S5.y - 0.34, S5.hx0 + 6 * S5.hcw, S5.y - 0.34, '(1, 200)', {parent: g5, fs: 26, depth: 0.14, gap: 0.2});
  txt('@', S5.at, S5.y, 30, WH, 'middle', g5);
  const sum5 = [txt('', -6.9, -2.25, 24, C_.Y, 'start', g5), txt('', -6.9, -2.7, 24, C_.Y, 'start', g5)];
  const cols5 = y => y <= 2 || y === 26 ? [0, 1, 2, null, 26] : [0, 1, null, y, null, 26];
  function scene5(y) {
    if (g5s[y]) return g5s[y];
    const g = P.el('g', {}, g5), C5 = cols5(y), n5 = C5.length, eqx = S5.wx0 + n5 * S5.wcw + 0.3, lx0 = eqx + 0.3, wx = ci => S5.wx0 + (ci + 0.5) * S5.wcw, lx = ci => lx0 + (ci + 0.5) * S5.wcw;
    txt('=', eqx, S5.y, 34, WH, 'middle', g);
    brk(S5.wx0, S5.wx0 + n5 * S5.wcw, 1.16, -1.36, g); txt('W2', S5.wx0 + n5 * S5.wcw / 2, 1.82, 26, WH, 'middle', g);
    SP.brace(P, S5.wx0, -1.44, S5.wx0 + n5 * S5.wcw, -1.44, '200 × 27', {parent: g, fs: 26, depth: 0.14, gap: 0.2});
    C5.forEach((c, ci) => { if (c === null) return; txt(Q1_ITOS[c], wx(ci), S5.idx, 22, c === y ? C_.Y : D_, 'middle', g); txt(Q1_ITOS[c], lx(ci), S5.idx, 22, c === y ? C_.Y : D_, 'middle', g); });
    RW2.forEach((ri, r) => { if (ri !== null) txt(String([0, 1, 2, 199][ri]), S5.wx0 - 0.22, S5.rows[r], 20, D_, 'end', g);
      C5.forEach((c, ci) => { const x = wx(ci), yy = S5.rows[r]; if (ri === null) { if (c !== null) SP.vdots(P, x, yy, g); return; } if (c === null) { SP.hdots(P, x, yy, g); return; }
        const v = ((A.W2 || [])[ri] || [])[c] || 0; txt(SP.sgn(v, 1), x, yy, 22, SP.vc(v, 2), 'middle', g); }); });
    brk(lx0, lx0 + n5 * S5.wcw, S5.y + 0.26, S5.y - 0.26, g); txt('logits[' + ex + ']', lx0 + n5 * S5.wcw / 2, 1.82, 26, WH, 'middle', g);
    txt('+ b2', lx0 - 0.1, S5.b2y, 22, C_.Y, 'end', g);
    const lg = C5.map((c, ci) => { if (c === null) { SP.hdots(P, lx(ci), S5.y, g); SP.hdots(P, lx(ci), S5.b2y, g); return null; } const v = (A.b2 || [])[c] || 0; txt(SP.sgn(v, 1), lx(ci), S5.b2y, 20, SP.vc(v, 2), 'middle', g); return keyed(txt('', lx(ci), S5.y, 22, WH, 'middle', g), 'logits:' + c); });
    SP.brace(P, lx0, -0.6, lx0 + n5 * S5.wcw, -0.6, '(1, 27), b2 already in', {parent: g, fs: 24, depth: 0.14, gap: 0.2});
    const yi = C5.indexOf(y), cB = box(g), lB = box(g), rB = box(g);
    boxAt(cB, wx(yi) - S5.wcw / 2, 1.16, S5.wcw, 2.52); boxAt(lB, lx(yi) - S5.wcw / 2, S5.y + 0.24, S5.wcw, 0.48); boxAt(rB, S5.hx0 - 0.06, S5.y + 0.24, 6 * S5.hcw + 0.12, 0.48);
    return (g5s[y] = {g, C5, lg, boxes: [cB, lB, rB]});
  }

  // scene 6: the 27 logits as his list with bars, the true row boxed, and the loss
  const lgG = P.group(); let LI = null, lgRows = '';
  const lossT = txt('', -5.9, -1.15, 76, C_.R, 'start'), rowT = txt('', -5.9, -2.0, 30, G, 'start');
  function buildList(y) {
    if (lgRows === String(y)) return;
    lgRows = String(y); lgG.textContent = '';
    LI = Q1_list(P, Q1_rows([y], 5), {parent: lgG, pitch: 0.42, colw: 1.2, fs: 28, d: 1, bw: 1.6, scale: 1.6 / 40, hot: y});
    SP.to(LI.g, 1.1, 0.7);
  }
  let ownLoss = null, ownShape = [];
  const val = (key, i) => { const e = E[ex] || {emb: [], hp: [], lg: []}; return key === 'emb' || key === 'embcat' ? e.emb[i] : key === 'hpreact' ? e.hp[i] : key === 'h' ? Math.tanh(e.hp[i]) : e.lg[i]; };
  const sceneOp = (at, s, k) => k < s ? 0 : k === s ? at(s, 0, [0, 0.35]) : k === s + 1 ? 1 - at(s + 1, 0, [0, 0.35]) : 0;
  function frame(k, mv, t) {
    const at = Q1_A(k, mv, t), e = E[ex] || {x: [0, 0, 0], y: 0, emb: [], hp: [], lg: [], l: 0}, y = e.y;
    Q1_head(heads, k, mv, t); buildList(y);
    heads[0].querySelector('text').firstChild.textContent = 'Xb[' + ex + ']';
    e.x.forEach((c, j) => { chT[j].textContent = Q1_ITOS[c]; chT[j].setAttribute('fill', k === 1 ? C_.Y : C_.W); });
    yT.textContent = '→ ' + Q1_ITOS[y]; SP.fade(topG, k <= 2 ? 1 : 1 - at(3, 0, [0, 0.35]) + (k === 6 ? 0 : 0));
    // scene 1 and 2 frames
    SP.fade(g1, sceneOp(at, 1, k)); SP.fade(g2, k < 2 ? 0 : k === 2 ? at(2, 0, [0.3, 0.7]) : 1 - at(3, 0, [0, 0.35]));
    rowHead.forEach((h, r) => { h.textContent = "C['" + Q1_ITOS[e.x[r]] + "']"; });
    g1b.querySelector('text').textContent = 'emb[' + ex + ']: 3 × 10';
    b2.words.textContent = 'embcat[' + ex + ']: 1 × 30, the 3 rows side by side';
    fly.forEach(f => {
      const v = e.emb[f.i] || 0; f.e.textContent = SP.sgn(v, 1); f.e.setAttribute('fill', SP.vc(v, 2));
      const p1 = [s1x(f.ci), S1.ry[f.r]], p2 = [s2x(f.si), S2.y], k3 = f.i === 0 ? 0 : f.i === 1 ? 1 : f.i === 29 ? 3 : -1, p3 = k3 < 0 ? p2 : [e3x(k3), S3.y];
      const m2 = at(2, 0, [0.05 + 0.2 * f.r, 0.45 + 0.2 * f.r]), m3 = at(3, 0, [0.1, 0.6]);
      const p = k < 3 ? SP.mixG(p1, p2, m2) : SP.mixG(p2, p3, m3);
      put(f.e, p[0], p[1]);
      SP.fade(f.e, k < 1 ? 0 : k === 1 ? at(1, 0, [0.1 + 0.25 * f.r, 0.4 + 0.25 * f.r]) : k === 2 ? 1 : k === 3 ? (k3 < 0 ? 1 - m3 : 1) : k === 4 ? (k3 < 0 ? 0 : 1 - at(4, 0, [0, 0.35])) : 0);
    });
    // scene 3: W1 fades in, hpreact fills left to right while the column box walks, then the sum of hpreact[J]
    SP.fade(g3, k < 3 ? 0 : k === 3 ? at(3, 0, [0.35, 0.9]) : 1 - at(4, 0, [0, 0.35]));
    const walk = at(3, 1), ci3 = k > 3 || mv > 1 ? KC.indexOf(J) : Math.min(5, Math.floor(walk * 6)), ciShow = ci3 === 4 ? 5 : ci3;
    boxAt(rBox, S3.ex0 - 0.06, S3.y + 0.24, 4 * S3.ecw + 0.12, 0.48); boxAt(cBox, w3x(ciShow) - S3.wcw / 2, 1.16, S3.wcw, 2.02); boxAt(hBox, h3x(ciShow) - S3.hcw / 2, S3.y + 0.24, S3.hcw, 0.48);
    [rBox, cBox, hBox].forEach(b => SP.fade(b, k === 3 && (mv >= 1) ? 1 : 0));
    const jv = A.W1J || [], term = i => '(' + SP.sgn(e.emb[i] || 0, 2) + ')(' + SP.sgn(jv[i] || 0, 2) + ')';
    sum3[0].textContent = 'hpreact[' + ex + ', ' + J + '] = embcat[0]·W1[0, ' + J + '] + embcat[1]·W1[1, ' + J + '] + … + embcat[29]·W1[29, ' + J + '] + b1[' + J + ']';
    sum3[1].textContent = '= ' + term(0) + ' + ' + term(1) + ' + … + ' + term(29) + ' + (' + SP.sgn((A.b1 || [])[KC.indexOf(J)] || 0, 2) + ') = ' + SP.sgn(e.hp[J] || 0, 2);
    sum3.forEach((s, i) => SP.fade(s, at(3, 2, [0.1 + 0.3 * i, 0.5 + 0.3 * i])));
    // the hpreact numbers: fill in scene 3, move up in scene 4 and stay there, leave in scene 5
    hp3.forEach((h, ci) => { if (!h) return; const q = KC[ci], v = e.hp[q] || 0; h.textContent = SP.sgn(v, 1); h.setAttribute('fill', SP.vc(v, 6));
      const m4 = at(4, 0, [0.1, 0.6]), p = k < 4 ? [h3x(ci), S3.y] : SP.mixG([h3x(ci), S3.y], [h4x(ci), S4.y1], m4); put(h, p[0], p[1]);
      SP.fade(h, k < 3 ? 0 : k === 3 ? at(3, 1, [0.1 + 0.13 * ci, 0.25 + 0.13 * ci]) : k === 4 ? 1 : k === 5 ? 1 - at(5, 0, [0, 0.35]) : 0); });
    // scene 4: the h numbers drop from hpreact and squeeze; then the strip of all 200
    SP.fade(g4, k < 4 ? 0 : k === 4 ? at(4, 0, [0.3, 0.8]) : 1 - at(5, 0, [0, 0.35]));
    const sq = at(4, 1);
    h4.forEach((h, ci) => { if (!h) return; const q = KC[ci], u = e.hp[q] || 0, v = SP.mix(u, Math.tanh(u), sq), d = at(4, 1, [0, 0.4]);
      h.textContent = SP.sgn(v, sq > 0.5 ? 2 : 1); h.setAttribute('fill', sq > 0.95 ? hcol(v) : SP.vc(v, SP.mix(6, 1, sq)));
      const m5 = at(5, 0, [0.1, 0.6]), base = SP.mixG([h4x(ci), S4.y1], [h4x(ci), S4.y2], d), p = k < 5 ? base : SP.mixG([h4x(ci), S4.y2], [h5x(ci), S5.y], m5); put(h, p[0], p[1]);
      SP.fade(h, k < 4 ? 0 : k === 4 ? (mv >= 1 ? 1 : 0) : k === 5 ? 1 : k === 6 ? 1 - at(6, 0, [0, 0.35]) : 0); });
    strip.forEach((r, q) => { const v = Math.tanh(e.hp[q] || 0); r.setAttribute('fill', Math.abs(v) > 0.99 ? WH : SP.vc(v, 1)); SP.fade(r, at(4, 2, [0.05 + 0.5 * q / 200, 0.35 + 0.5 * q / 200])); });
    SP.fade(stripG.querySelector('g'), at(4, 2, [0.5, 0.9]));
    const sat = e.hp.filter(v => Math.abs(Math.tanh(v)) > 0.99).length;
    satT.textContent = 'white: ' + sat + ' of 200 have |h| > 0.99'; SP.fade(satT, at(4, 2, [0.6, 1]));
    // scene 5: W2, the logits fill, the column of the true letter and its sum
    SP.fade(g5, k < 5 ? 0 : k === 5 ? at(5, 0, [0.35, 0.9]) : 1 - at(6, 0, [0, 0.35]));
    const s5 = scene5(y); Object.keys(g5s).forEach(z => SP.fade(g5s[z].g, +z === y ? 1 : 0));
    s5.lg.forEach((c, ci) => { if (!c) return; const v = e.lg[s5.C5[ci]] || 0; c.textContent = SP.sgn(v, 1); c.setAttribute('fill', SP.vc(v, 20)); SP.fade(c, at(5, 1, [0.1 + 0.12 * ci, 0.25 + 0.12 * ci])); });
    s5.boxes.forEach(b => SP.fade(b, at(5, 2, [0, 0.3])));
    const w2y = (A.W2y || {})[y] || [], ht = q => Math.tanh(e.hp[q] || 0), t5 = q => '(' + SP.sgn(ht(q), 2) + ')(' + SP.sgn(w2y[q] || 0, 2) + ')', L = "'" + Q1_ITOS[y] + "'";
    sum5[0].textContent = 'logits[' + ex + ', ' + L + '] = h[0]·W2[0, ' + L + '] + h[1]·W2[1, ' + L + '] + … + h[199]·W2[199, ' + L + '] + b2[' + L + ']';
    sum5[1].textContent = '= ' + t5(0) + ' + ' + t5(1) + ' + … + ' + t5(199) + ' + (' + SP.sgn((A.b2 || [])[y] || 0, 2) + ') = ' + SP.sgn(e.lg[y] || 0, 1);
    sum5.forEach((s, i) => SP.fade(s, at(5, 2, [0.2 + 0.3 * i, 0.6 + 0.3 * i])));
    // scene 6: the list, the loss
    SP.fade(lgG, k < 6 ? 0 : at(6, 0, [0.2, 0.7]));
    LI.setV(id => e.lg[id] || 0);
    const Lo = ownLoss === null ? LOSS : ownLoss;
    lossT.textContent = Lo.toFixed(2); SP.fade(lossT, at(6, 0, [0.4, 1]));
    rowT.textContent = '−log p(' + Q1_ITOS[y] + ') = ' + e.l.toFixed(1); SP.fade(rowT, at(6, 1));
    // shapes from the owner's run, as before: red when one is off
    [b2.words].forEach(w => { const o = ownShape[1]; w.setAttribute('fill', o && o !== SHAPES[1] ? C_.R : WH); });
    src.textContent = ownLoss === null ? 'reference run: the batch of seed 2147483647, 32 rows' : 'your loss: ' + ownLoss.toFixed(4) + (Math.abs(ownLoss - LOSS) < 1e-3 ? ', the same as the reference' : ', the reference is ' + LOSS.toFixed(4));
    src.setAttribute('fill', ownLoss !== null && Math.abs(ownLoss - LOSS) >= 1e-3 ? C_.R : C_.G);
  }
  function own() { ownLoss = Q1_one(n, 'a1', 'loss'); ownShape = NAMES.map(s => Q1_shape(n, 'a1', s)); }
  const pl = Q1_plays(P, frame, {1: [[1300, 0, 300]], 2: [[1600, 0, 300]], 3: [[1300, 0, 300], [1800, 1, 300], [1300, 2]], 4: [[1200, 0, 300], [1300, 1, 300], [1100, 2]], 5: [[1200, 0, 300], [1400, 1, 300], [1300, 2]], 6: [[900, 0, 500], [500, 1]]},
    k => { if (k === 6) P.say('loss <em>' + (ownLoss === null ? LOSS : ownLoss).toFixed(4) + '</em>: the mean of 32 rows'); });
  const exB = Q1_button(P, 'row 2 of 32', () => {
    ex = (ex + 1) % Math.max(E.length, 1); exB.textContent = 'row ' + ex + ' of 32'; exB.setAttribute('aria-pressed', String(ex !== 2));
    P.svg.querySelectorAll('text').forEach(t => { t.textContent = t.textContent.replace(/(emb|embcat|hpreact|h|logits)\[\d+\]/g, '$1[' + ex + ']'); });
    pl.rest();
    const e = E[ex]; if (e) P.say('Row ' + ex + ': <em>' + e.x.map(c => Q1_ITOS[c]).join('') + '</em> → <em>' + Q1_ITOS[e.y] + '</em>');
  });
  const read = ev => {
    const h = ev.target.closest && ev.target.closest('[data-h]'), d = ev.target.dataset && ev.target.dataset.c;
    if (h && h.dataset.h[0] === 'L') { const j = +h.dataset.h.slice(1); P.say("logits[" + ex + ", '" + Q1_ITOS[j] + "'] = <em>" + Q1_f(val('logits', j), 2) + '</em>'); return; }
    if (!d || +ev.target.getAttribute('opacity') === 0) { P.say(null); return; }
    const [key, i] = d.split(':'), v = val(key, +i);
    P.say(key + '[' + ex + ', ' + (key === 'logits' ? "'" + Q1_ITOS[+i] + "'" : i) + '] = <em>' + Q1_f(v, key === 'h' ? 3 : 2) + '</em>' + (key === 'h' && Math.abs(v) > 0.99 ? ': saturated' : ''));
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, Q1_REST, 1);
  LIVE_UPD.push(() => { own(); pl.rest(); });
  return P.box;
};
UNLOCK['4:a1'] = {beats: [
  [/\bemb\s*=\s*(C\s*\[\s*Xb|F\s*\.\s*embedding\(|torch\s*\.\s*nn\s*\.\s*functional\s*\.\s*embedding\(|torch\s*\.\s*index_select\(\s*C)/],
  [/\bembcat\s*=\s*(emb\s*\.\s*(view|reshape|flatten)\(|torch\s*\.\s*(cat|reshape|flatten|hstack)\()/],
  [/\bhpreact\s*=\s*.*(embcat\s*@|torch\s*\.\s*(matmul|mm|addmm)\(|embcat\s*\.\s*(mm|matmul)\()/],
  [/\bh\s*=\s*(torch\s*\.\s*tanh\(|hpreact\s*\.\s*tanh\(|F\s*\.\s*tanh\(|torch\s*\.\s*nn\s*\.\s*functional\s*\.\s*tanh\()/],
  [/\blogits\s*=\s*.*(\bh\s*@|torch\s*\.\s*(matmul|mm|addmm)\(|\bh\s*\.\s*(mm|matmul)\()/],
  [/\bloss\s*=\s*.*(cross_entropy\(|nll_loss\()/]],
  show: ['emb = C[Xb]', 'embcat = emb.view(emb.shape[0], -1)', 'hpreact = embcat @ W1 + b1', 'h = torch.tanh(hpreact)', 'logits = h @ W2 + b2', 'loss = F.cross_entropy(logits, Yb)'],
  get checks() { const b = Q1_a1Blame(); return [b, b]; }};
// the a1 line at fault after a failed run: the first tensor whose shape is off, else the first line that lacks a name
// the reference line uses (hpreact without b1, logits without b2, ...), else the loss line
const Q1_A1SH = ['(32, 3, 10)', '(32, 30)', '(32, 200)', '(32, 200)', '(32, 27)', '()'];
const Q1_A1NEED = [[/\bC\b/, /\bXb\b/], [/\bemb\b/], [/\bembcat\b/, /\bW1\b/, /\bb1\b/], [/\bhpreact\b/, /tanh/], [/\bh\b/, /\bW2\b/, /\bb2\b/], [/\blogits\b/, /\bYb\b/]];
function Q1_a1Blame() {
  const r = Q1_run(4, 'a1'); if (!r) return 6;
  const names = ['emb', 'embcat', 'hpreact', 'h', 'logits', 'loss'];
  for (let i = 0; i < 6; i++) { const s = Q1_shape(4, 'a1', names[i]); if (s && s !== Q1_A1SH[i]) return i + 1; }
  const lines = codeOnly(String(r.code || '')).split('\n');
  for (let i = 0; i < 6; i++) { const l = lines.find(x => UNLOCK['4:a1'].beats[i][0].test(x)); if (l && Q1_A1NEED[i].some(q => !q.test(l))) return i + 1; }
  return 6;
}

// ---------- b1 · The loss we expect at init (0:05:20) ----------
// Idea: a net that knows nothing gives each of the 27 characters the same chance, 1/27. The loss is -log(1/27) = 3.30,
// not the 27.88 of a1.
// Quote: "a uniform distribution assigning about equal probability to all the 27 characters" (0:05:17).
// Picture: he types -torch.tensor(1/27.0).log() and reads 3.29. Drawn: a strip of 27 equal pieces is the p axis; the
// piece of the right character drops onto the -log p curve and reads off the loss.
// Moves: M15 (bars and a pointer, p and -log p live), M16 (the loss is one red number), M28 (the number of characters).
STEPVIS['4:b1'] = n => {
  const C_ = Q1_C, NS = [27, 4, 100], WH = SP.WHITE;
  const P = stepPanel(['1 / 27', '−log → expected'], 'Point at the curve to read it.', k => pl.go(k));
  P.zero = true;
  const T = Q1_T(P), src = Q1_map(P, 'loss');
  let ni = 0, own = null;
  const heads = Q1_heads(P, [
    [['27 characters', C_.B]],
    [['torch.tensor(', C_.W], ['1 / 27.0', C_.Y], [')', C_.W]],
    [['expected = -', C_.R], ['torch.tensor(', C_.W], ['1 / 27.0', C_.Y], [').', C_.W], ['log()', C_.R]]]);
  const PX0 = -5.6, PX1 = 3.6, px = p => PX0 + p * (PX1 - PX0), LY0 = -2.9, LY1 = 1.05, LM = 5, ly = v => LY0 + v / LM * (LY1 - LY0);
  const SY = 2.3, SH = 0.5;
  // frame 0: the strip of n pieces, alone
  const strip = P.group(), pieces = [], lets = P.el('g', {}, strip);
  const stripL = T('', PX1 + 0.25, SY, 28, C_.B);
  // the p axis enters in beat 1; the loss axis and the curve in beat 2
  const axP = P.group(), axL = P.group();
  P.el('line', {x1: PX0, x2: PX1, y1: -LY0, y2: -LY0, stroke: C_.D, 'stroke-width': 0.02}, axP);
  [0, 0.5, 1].forEach(p => T(String(p), px(p), LY0 - 0.3, 24, C_.G, 'middle', axP));
  T('p', PX1 + 0.25, LY0, 30, C_.Y, 'start', axP);
  P.el('line', {x1: PX0, x2: PX0, y1: -LY0, y2: -LY1 - 0.15, stroke: C_.D, 'stroke-width': 0.02}, axL);
  [1, 2, 3, 4, 5].forEach(v => T(String(v), PX0 - 0.14, ly(v), 24, C_.G, 'end', axL));
  let d = ''; for (let p = 0.0068; p <= 1.0001; p += 0.004) d += (d ? 'L' : 'M') + px(p).toFixed(3) + ' ' + (-ly(-Math.log(p))).toFixed(3);
  P.el('path', {d, fill: 'none', stroke: C_.R, 'stroke-width': 0.035}, axL);
  T('−log p', px(0.42), ly(1.3), 30, C_.R, 'start', axL);
  // a1's loss stays small at the top of the loss axis
  const old = P.group();
  P.el('line', {x1: PX0, x2: PX0, y1: -LY1 - 0.15, y2: -LY1 - 0.55, stroke: C_.R, 'stroke-width': 0.025, 'stroke-dasharray': '0.05 0.05'}, old);
  T('27.88', PX0 + 0.12, LY1 + 0.42, 26, C_.R, 'start', old);
  // the piece that falls, the guide up to the curve and across to the loss axis, the marker with its live number
  const fall = SP.rect(P, 0, 0, 0, 0, {fill: C_.Y});
  const up = P.el('line', {stroke: C_.Y, 'stroke-width': 0.03, 'stroke-dasharray': '0.08 0.06'});
  const across = P.el('line', {stroke: C_.R, 'stroke-width': 0.03, 'stroke-dasharray': '0.08 0.06'});
  const dot = P.el('circle', {r: 0.09, fill: C_.R}), live = T('', 0, 0, 28, C_.R);
  const pT = T('', 0, LY0 + 0.4, 34, C_.Y);
  const big = T('', 4.0, -0.2, 64, C_.R), bigL = T('', 4.0, 0.6, 30, C_.G);
  function build() {
    strip.querySelectorAll('rect').forEach(r => r.remove()); lets.textContent = ''; pieces.length = 0;
    const N = NS[ni], w = (PX1 - PX0) / N;
    for (let i = 0; i < N; i++) pieces.push(SP.rect(P, PX0 + i * w + Math.min(0.02, w * 0.1), SY + SH / 2, w - Math.min(0.04, w * 0.2), SH, {}, strip));
    if (N <= 27) Q1_ITOS.slice(0, N).forEach((c, i) => T(N === 27 ? c : String(i), PX0 + (i + 0.5) * w, SY + 0.48, 19, C_.G, 'middle', lets));
    stripL.textContent = N + ' chars';
  }
  function frame(k, mv, t) {
    const at = Q1_A(k, mv, t), N = NS[ni], p = 1 / N, L = Math.log(N), R = N === 27 ? 1 : 0, w = (PX1 - PX0) / N;
    Q1_head(heads, k, mv, t);
    // the strip stays: once its piece has landed it shrinks to 40% of its height and dims
    const sh = at(2, 0, [0, 0.6]), h = SH * SP.mix(1, 0.4, sh);
    pieces.forEach((r, i) => { r.setAttribute('height', h); r.setAttribute('y', -(SY + SH / 2)); r.setAttribute('fill', i === R && k ? C_.Y : C_.B); r.setAttribute('fill-opacity', i === R && k ? 1 : 0.5); });
    SP.dim(strip, sh, 0.3); SP.dim(stripL, sh, 0.3);
    SP.fade(axP, at(1, 0)); SP.fade(axL, at(2, 0)); SP.fade(old, at(2, 4));
    // beat 1: the right piece drops onto the p axis, from 0 to 1/N
    const e1 = at(1, 1);
    SP.put(fall, [SP.mix(PX0 + R * w, PX0, e1), SP.mix(SY - SH / 2, LY0, e1), w, SP.mix(SH, 0.12, e1)]); SP.fade(fall, k ? 1 : 0);
    pT.textContent = '1/' + N; pT.setAttribute('x', px(p) + 0.14); SP.fade(pT, at(1, 2));
    // beat 2: up to the curve; hold; across to the loss axis; hold; the red number
    const e2 = at(2, 1), e3 = at(2, 2), yL = ly(Math.min(L, LM)), yy = SP.mix(LY0, yL, e2);
    Q1_seg(up, px(p), LY0, px(p), yy); SP.fade(up, e2 > 0 ? 1 : 0);
    dot.setAttribute('cx', px(p)); dot.setAttribute('cy', -yy); SP.fade(dot, e2 > 0 ? 1 : 0);
    live.setAttribute('x', px(p) + 0.18); live.setAttribute('y', -yy - 0.02); live.textContent = (L * e2).toFixed(2); SP.fade(live, e2 > 0 ? 1 : 0);
    Q1_seg(across, px(p), yL, SP.mix(px(p), PX0, e3), yL); SP.fade(across, e3 > 0 ? 1 : 0);
    const v = own !== null && N === 27 ? own : L;
    big.textContent = v.toFixed(2); SP.fade(big, at(2, 3)); bigL.textContent = '−log(1/' + N + ')'; SP.fade(bigL, at(2, 3));
    src.textContent = own === null ? 'computed here: −log(1/' + N + ')' : 'your expected: ' + own.toFixed(4) + (Math.abs(own - 3.2958) < 1e-3 ? ', right' : ', the check wants 3.2958');
    src.setAttribute('fill', own !== null && Math.abs(own - 3.2958) >= 1e-3 ? C_.R : C_.G);
  }
  const m = (ms, i, h) => [ms, i, h];
  const pl = Q1_plays(P, frame, {1: [m(700, 0, 300), m(1000, 1, 300), m(500, 2)], 2: [m(1000, 0, 400), m(1000, 1, 700), m(800, 2, 700), m(700, 3, 500), m(500, 4)]},
    k => { if (k === 2) P.say('−log(1/' + NS[ni] + ') = <em>' + Math.log(NS[ni]).toFixed(4) + '</em>'); });
  Q1_cycle(P, NS.map(N => N + ' characters'), 0, i => { ni = i; build(); clearTimeout(P.timer); frame(Math.max(P.at, 2), Q1_REST, 1); P.say(NS[i] + ' characters: <em>−log(1/' + NS[i] + ') = ' + Math.log(NS[i]).toFixed(4) + '</em>' + (i ? '. The code keeps 27.' : '')); });
  const read = e => {
    const r = P.svg.getBoundingClientRect(), x = -7.111 + (e.clientX - r.left) / r.width * 14.222, p = (x - PX0) / (PX1 - PX0);
    if (p > 0.005 && p <= 1) P.say('p = <em>' + p.toFixed(3) + '</em>   −log p = <em>' + (-Math.log(p)).toFixed(3) + '</em>'); else P.say(null);
  };
  P.svg.addEventListener('pointermove', read);
  function ownRead() { own = Q1_one(n, 'b1', 'expected'); }
  build(); ownRead(); P.press(0); frame(0, Q1_REST, 1);
  LIVE_UPD.push(() => { ownRead(); pl.rest(); });
  return P.box;
};
UNLOCK['4:b1'] = {beats: [[/\bexpected\s*=/], [/\bexpected\s*=.*log/]],
  show: ['expected = torch.tensor(1 / 27.0)', 'expected = -torch.tensor(1 / 27.0).log()'], checks: [2]};

// ---------- b2 · A toy example: extreme logits, high loss (0:06:01) ----------
// Idea: big logits make the softmax put almost all the chance on one character. If that one is wrong, the net is
// confidently wrong and the loss is huge. With all logits 0 the loss is log 4 = 1.39 for any label.
// Quote: "you're confidently wrong and recording very high loss" (0:08:05).
// Picture: he prints 4 logits, then the same times 10, and reads the loss; he changes which label is right.
// Moves: M08 (one knob multiplies the logits, like the temperature), M16 (one red number), M28 (drag and all moves).
STEPVIS['4:b2'] = n => {
  const C_ = Q1_C, BASE = ((Q1_D.b2 || {}).base || [-0.98, -1.6578, -0.0572, -0.3409]), SC = [10, 1, 0], WH = SP.WHITE;
  const P = stepPanel(['probs = softmax', 'loss = −log probs[1]'], 'Point at a row to read it.', k => pl.go(k));
  P.zero = true;
  const T = Q1_T(P), src = Q1_map(P, 'loss');
  let si = 0, lab = 1, ownL = null, ownP = null, ownLoss = null;   // lab: the index the loss reads (the code wants 1)
  const heads = Q1_heads(P, [
    [['logits = torch.randn(4) * 10', C_.B]],
    [['probs = torch.softmax(', C_.Y], ['logits', C_.B], [', dim=0)', C_.Y]],
    [['loss = -', C_.R], ['probs[1]', C_.Y], ['.log()', C_.R]]]);
  // the chain: input bracket, arrow, teal box, =, output bracket with a bar per row (gpt 005639)
  const Y0 = 1.95, PIT = 0.85, RY = i => Y0 - i * PIT, CY = Y0 - 1.5 * PIT, idx = ['0', '1', '2', '3'];
  const IN = SP.matrix(P, idx, [''], {pitch: PIT, colw: 1.6, fs: 38, max: 10, head: -0.38, hit: 'l'}); SP.to(IN.g, -5.95, Y0);
  const inL = T('logits', -5.95 + IN.W / 2, RY(3) - 0.72, 34, '#52B6A4', 'middle');
  const ch = P.group();
  Q1_arrow(P, -4.1, CY, -3.1, CY, WH, ch);
  SP.rect(P, -2.95, CY + 0.72, 2.3, 1.44, {fill: '#083440', stroke: '#6AB6CE', 'stroke-width': 0.04}, ch);
  T('softmax', -1.8, CY, 38, WH, 'middle', ch);
  const eq = T('=', -0.2, CY, 44, WH, 'middle');
  const OUT = SP.matrix(P, idx, [''], {pitch: PIT, colw: 1.3, fs: 38, max: 10, head: -0.38, hit: 'p', fmt: v => v.toFixed(2)}); SP.to(OUT.g, 0.75, Y0);
  const BX = 0.75 + OUT.W + 0.2, BM = 3.0;
  const pB = idx.map((_, i) => SP.rect(P, OUT.W + 0.2, -i * PIT + 0.163, 0, 0.326, {fill: Q1_ramp(i, 4)}, OUT.rowG[i]));
  const prL = T('probs', 0.75 + OUT.W / 2, RY(3) - 0.72, 34, C_.Y, 'middle');
  const ring = SP.box(P, [0, 0, 0, 0]), ringT = T('', 6.85, 0, 26, C_.Y, 'end');
  const big = T('', 1.0, -2.85, 64, C_.R, 'start'), bigL = T('', 4.0, -2.85, 32, C_.G, 'start');
  const soft = a => { const m = Math.max(...a), e = a.map(v => Math.exp(v - m)), s = e.reduce((x, y) => x + y, 0); return e.map(v => v / s); };
  const logits = () => SC[si] === 10 && ownL ? ownL : BASE.map(v => v * SC[si]);
  const fp = v => v < 0.005 ? v.toExponential(0).replace('-', '−') : v.toFixed(2);
  function frame(k, mv, t) {
    const at = Q1_A(k, mv, t), L = logits(), pr = soft(L), loss = -Math.log(pr[lab]);
    Q1_head(heads, k, mv, t);
    IN.set((r, c) => L[r]);
    SP.fade(ch, at(1, 0)); SP.fade(eq, at(1, 1)); SP.fade(OUT.g, at(1, 1));
    OUT.dash(k === 1 && mv < 2);
    // the numbers fill the empty bracket, then the bars grow, row by row
    OUT.set((r, c) => pr[r]); OUT.cell.forEach((row, r) => { SP.fade(row[0], at(1, 2, [r * 0.12, r * 0.12 + 0.3])); row[0].setAttribute('fill', WH); });
    pB.forEach((r, i) => { r.setAttribute('width', pr[i] * BM * at(1, 3, [i * 0.1, i * 0.1 + 0.6])); });
    SP.fade(prL, at(1, 4));
    // beat 2: a box on the row the loss reads; red when it is not the label
    const e2 = at(2, 0), good = lab === 1, rc = good ? C_.Y : C_.R;
    SP.fade(ring, e2); ring.setAttribute('stroke', rc); ring.setAttribute('x', 0.2); ring.setAttribute('y', -(RY(lab) + PIT / 2 - 0.02)); ring.setAttribute('width', BX + BM - 0.1); ring.setAttribute('height', PIT - 0.04);
    ringT.textContent = good ? 'right' : 'not the label'; ringT.setAttribute('fill', rc); ringT.setAttribute('y', -RY(lab)); SP.fade(ringT, e2);
    const shown = k >= 2 && ownLoss !== null && SC[si] === 10 && Math.abs(ownLoss - loss) < 1e-3 ? ownLoss : loss;
    big.textContent = shown > 99 ? shown.toFixed(0) : shown.toFixed(2); SP.fade(big, at(2, 1));
    bigL.textContent = '−log ' + fp(pr[lab]); SP.fade(bigL, at(2, 1));
    const mine = ownLoss !== null || ownP;
    src.textContent = !mine ? 'reference logits: seed 2147483647, times 10' : 'your probs and loss' + (ownLoss !== null ? ': ' + ownLoss.toFixed(4) : '');
  }
  function own() {
    const l = SP.vals(Q1_run(n, 'b2') && ownName(n, 'b2', 'logits')), p = SP.vals(Q1_run(n, 'b2') && ownName(n, 'b2', 'probs'));
    ownL = l && l.length === 4 ? l : null; ownP = p && p.length === 4 ? p : null; ownLoss = Q1_one(n, 'b2', 'loss');
    // the index the run's loss read: the probability whose -log is the loss
    const pr = ownP || (ownL && soft(ownL)), j = ownLoss === null || !pr ? -1 : pr.findIndex(q => Math.abs(-Math.log(q) - ownLoss) < 1e-3);
    if (j >= 0 && labC) { lab = j; labC.to(j); }
  }
  const pl = Q1_plays(P, frame, {1: [[800, 0, 500], [600, 1, 400], [800, 2, 300], [900, 3, 400], [500, 4]], 2: [[500, 0, 600], [700, 1]]});
  Q1_cycle(P, SC.map(s => 'logits × ' + s), 0, i => {
    si = i; clearTimeout(P.timer); frame(P.at, Q1_REST, 1);
    P.say(['× 10, as in the code', '× 1: milder logits', '× 0: all logits 0, every p = 0.25'][i] + ': loss <em>' + (-Math.log(soft(logits())[lab])).toFixed(3) + '</em>');
  });
  const labC = Q1_cycle(P, [0, 1, 2, 3].map(i => '−log probs[' + i + ']'), 1, i => {
    lab = i; clearTimeout(P.timer); frame(Math.max(P.at, 2), Q1_REST, 1);
    const pr = soft(logits()); P.say('probs[' + i + '] = <em>' + pr[i].toPrecision(3) + '</em>, loss <em>' + (-Math.log(pr[i])).toFixed(3) + '</em>' + (i === 1 ? ': the right label' : '. The right label is 1.'));
  });
  const read = e => {
    const h = e.target.closest && e.target.closest('[data-h]'), d = h ? h.dataset.h : ''; if (!d) { P.say(null); return; }
    const i = +d[1], L = logits(), pr = soft(L);
    P.say(d[0] === 'l' ? 'logits[' + i + '] = <em>' + Q1_f(L[i], 4) + '</em>' : 'probs[' + i + '] = <em>' + pr[i].toPrecision(4) + '</em>   −log = <em>' + (-Math.log(pr[i])).toFixed(3) + '</em>');
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, Q1_REST, 1);
  LIVE_UPD.push(() => { own(); pl.rest(); });
  return P.box;
};
UNLOCK['4:b2'] = {beats: [
  [/\bprobs\s*=\s*(torch\s*\.\s*softmax\(|F\s*\.\s*softmax\(|torch\s*\.\s*nn\s*\.\s*functional\s*\.\s*softmax\(|logits\s*\.\s*softmax\(|logits\s*\.\s*exp\(\)\s*\/|torch\s*\.\s*exp\(\s*logits\s*\)\s*\/)/],
  [/\bloss\s*=\s*.*(probs\s*\[[^\]]*\]\s*\.\s*log\(|log\(\s*probs|log_softmax\(|cross_entropy\(|nll_loss\()/]],
  show: ['probs = torch.softmax(logits, dim=0)', 'loss = -probs[1].log()'], checks: [1, 2]};

// ---------- b3 · Start the logits near zero (0:09:28) ----------
// Idea: make the output layer start small. W2 times 0.01 and b2 times 0 put the logits near 0, so the first loss is
// about 3.3, not 27.9. The loss curve loses its hockey stick: the first steps no longer only squash big logits.
// Quote: "we don't actually want to be adding a bias of random numbers" (0:09:45).
// Picture: the hockey-stick loss curve, and after the fix a curve that starts low (0:11:37). Drawn: the 27 logits of
// row 0 shrink toward 0, then the new curve plays over a ghost of the old one, with the 3.30 line of b1.
// Moves: M29 (the ghost of the hockey stick stays), M28 (the W2 scale), M16 (red loss numbers).
STEPVIS['4:b3'] = n => {
  const C_ = Q1_C, D = Q1_D.b3 || {scales: [1, 0.1, 0.01, 0], loss: [27.97, 4.23, 3.32, 3.30], hw0: [], b2: [], raw: [], fix: [], steps: 2000, every: 20, raw0: 27.88, y0: 1, lossB2: 3.81}, WH = SP.WHITE;
  const P = stepPanel(['W2 * 0.01', 'b2 * 0', '2000 steps'], 'Point at a row or the curve to read it.', k => pl.go(k));
  P.zero = true;
  const T = Q1_T(P), src = Q1_map(P, '@W2+b2');
  let si = 2, ownB2 = null, ownLoss = null, shown = [];
  const heads = Q1_heads(P, [
    [['logits = h @ ', C_.W], ['W2', C_.B], [' + ', C_.W], ['b2', C_.B]],
    [['W2 = torch.randn((n_hidden, vocab_size)) ', C_.W], ['* 0.01', C_.Y]],
    [['b2 = torch.randn(vocab_size) ', C_.W], ['* 0', C_.Y]],
    [['for i in range(2000): ...', C_.W]]]);
  // the 27 logits of row 0 at their true size, in their order; then a list of 7 rows and dots, the true row boxed
  const allG = P.group(), all = Q1_cells27(P, allG, -6.4, 0.4, 2.35, 0.34, 'lg'), allB = T('27', 4.6, 2.35, 30, WH, 'start', allG);
  const LS = Q1_rows([D.y0], 6), lg1 = P.group(), L = Q1_list(P, LS, {parent: lg1, pitch: 0.45, colw: 1.3, fs: 30, d: 2, bw: 1.5, scale: 1.5 / 20, hot: D.y0});
  const lossG = P.group(), firstT = T('', 0, 0, 72, C_.R, 'start', lossG), firstL = T('', 0, -0.72, 30, C_.G, 'start', lossG);
  // right, in step 3: empty axes, the old curve, then the new one. Each curve has a marker with a live number.
  const CX0 = -0.9, CX1 = 6.3, CY0 = -2.95, CY1 = 2.75, cx = s => CX0 + s / D.steps * (CX1 - CX0), cy = v => CY0 + Math.min(v, 30) / 30 * (CY1 - CY0);
  const ax = P.group();
  P.el('line', {x1: CX0, x2: CX1, y1: -CY0, y2: -CY0, stroke: C_.D, 'stroke-width': 0.02}, ax);
  P.el('line', {x1: CX0, x2: CX0, y1: -CY0, y2: -CY1, stroke: C_.D, 'stroke-width': 0.02}, ax);
  [0, 10, 20, 30].forEach(v => T(String(v), CX0 - 0.12, cy(v), 24, C_.G, 'end', ax));
  [0, 1000, 2000].forEach(s => T(String(s), cx(s), CY0 - 0.3, 24, C_.G, 'middle', ax));
  P.el('line', {x1: CX0, x2: CX1, y1: -cy(3.2958), y2: -cy(3.2958), stroke: C_.R, 'stroke-width': 0.02, 'stroke-dasharray': '0.08 0.08', opacity: 0.8}, ax);
  const pts = (arr, v0) => [[0, v0], ...arr.map((v, i) => [(i + 0.5) * D.every, v])];
  const L0 = (Q1_D.a1 || {}).loss || D.raw0;   // the loss at init, 27.8817, the same number as a1 and the learner's run
  const RAW = pts(D.raw, L0), FIX = pts(D.fix, D.loss[2]);
  const pathOf = (a, upto) => a.filter(p => p[0] <= upto).map((p, i) => (i ? 'L' : 'M') + cx(p[0]).toFixed(3) + ' ' + (-cy(p[1])).toFixed(3)).join('');
  const valAt = (a, s) => { let v = a[0][1]; a.forEach(p => { if (p[0] <= s) v = p[1]; }); return v; };
  const rawP = P.el('path', {fill: 'none', stroke: C_.D, 'stroke-width': 0.03}), fixP = P.el('path', {fill: 'none', stroke: C_.R, 'stroke-width': 0.04});
  const rawD = P.el('circle', {r: 0.08, fill: C_.D}), fixD = P.el('circle', {r: 0.09, fill: C_.R});
  const rawT = T('', 0, 0, 28, C_.G), fixT = T('', 0, 0, 28, C_.R);
  const raw0T = T(L0.toFixed(2), CX0 + 0.14, cy(L0) + 0.02, 28, C_.G), fix0T = T('', CX0 + 0.14, cy(3.32) + 0.34, 28, C_.R);
  const lg = (k, s) => (D.hw0 || []).map((v, j) => v * s + (k < 2 ? (D.b2[j] || 0) : 0));   // b2 is the random bias until its line
  function frame(k, mv, t) {
    const at = Q1_A(k, mv, t), s = D.scales[si], R = mv === Q1_REST;
    Q1_head(heads, k, mv, t);
    const A = k <= 1 ? lg(0, 1) : lg(1, s), B = k === 0 ? A : k === 1 ? lg(1, s) : lg(2, s);
    const e = k === 0 ? 0 : k === 1 ? at(1, 1) : k === 2 ? at(2, 0) : 1;
    const cur = A.map((v, j) => SP.mix(v, B[j], e)); shown = cur;
    all.set(j => cur[j] || 0, D.y0);
    // the list comes out of the cells as a separate move; the cells stay, dim
    const li = at(1, 0), side = at(3, 0);
    SP.dim(allG, li, 0.3); SP.fade(lg1, li);
    SP.to(allG, SP.mix(0, -3.52, side), SP.mix(0, 1.49, side), SP.mix(1, 0.45, side));
    SP.to(lg1, SP.mix(-5.3, -6.05, side), SP.mix(1.35, 1.35, side), SP.mix(1, 0.8, side));
    SP.fade(lg1, li * SP.mix(1, 0.85, side));
    L.setV(id => cur[id] || 0);
    // the first loss: 27.88 before; with the random b2 kept, 3.81; then the loss of the W2 scale
    const fl = k === 0 ? L0 : k === 1 ? (s === 0.01 ? D.lossB2 : null) : D.loss[si];
    const showL = k >= 2 && ownLoss !== null && s === 0.01 ? ownLoss : fl;
    firstT.textContent = showL === null ? '' : k === 3 ? '' : showL.toFixed(2);
    SP.fade(firstT, k === 0 ? 1 : k === 1 ? at(1, 2) : at(2, 1));
    firstL.textContent = k === 3 ? '' : k === 0 ? 'first loss' : k === 1 ? 'b2 still random' : 'first loss';
    SP.fade(firstL, k === 1 ? at(1, 2) : 1);
    SP.to(lossG, 2.0, 0.4);
    // step 3: the axes, the old curve, then the new one
    SP.fade(ax, k === 3 ? at(3, 1) : 0);
    const eo = k === 3 ? at(3, 2) : 0, en = k === 3 ? at(3, 3) : 0, so = eo * D.steps, sn = en * D.steps, three = k === 3 && (mv >= 2 || R);
    rawP.setAttribute('d', eo > 0 ? pathOf(RAW, so) : ''); fixP.setAttribute('d', en > 0 ? pathOf(FIX, sn) : ''); SP.fade(fixP, s === 0.01 ? 1 : 0.3);
    SP.fade(rawP, 1 - 0.4 * en);
    const vo = valAt(RAW, so), vn = valAt(FIX, sn);
    rawD.setAttribute('cx', cx(so)); rawD.setAttribute('cy', -cy(vo)); SP.fade(rawD, three && eo > 0 ? 1 : 0);
    fixD.setAttribute('cx', cx(sn)); fixD.setAttribute('cy', -cy(vn)); SP.fade(fixD, three && en > 0 && s === 0.01 ? 1 : 0);
    rawT.textContent = vo.toFixed(2); rawT.setAttribute('x', Math.min(cx(so) + 0.12, CX1 - 0.3)); rawT.setAttribute('y', -(cy(vo) + 0.3)); SP.fade(rawT, three && eo > 0 ? 1 : 0);
    fixT.textContent = vn.toFixed(2); fixT.setAttribute('x', Math.min(cx(sn) + 0.12, CX1 - 0.3)); fixT.setAttribute('y', -(cy(vn) - 0.3)); SP.fade(fixT, three && en > 0 && s === 0.01 ? 1 : 0);
    SP.fade(raw0T, k === 3 ? at(3, 2, [0, 0.2]) : 0);
    fix0T.textContent = (showL === null ? D.loss[2] : showL).toFixed(2); fix0T.setAttribute('fill', C_.R); SP.fade(fix0T, k === 3 ? at(3, 3, [0, 0.2]) : 0);
    const bad = ownB2 && ownB2.some(v => v !== 0);
    src.textContent = ownLoss === null && !ownB2 ? 'reference: 2000 steps, not 200,000' : 'your first loss ' + (ownLoss === null ? '?' : ownLoss.toFixed(4)) + (ownB2 ? (bad ? ', b2 is not all 0' : ', b2 all 0') : '');
    src.setAttribute('fill', bad ? C_.R : C_.G);
  }
  function own() { const b = SP.vals(Q1_run(n, 'b3') && ownName(n, 'b3', 'b2')); ownB2 = b && b.length === 27 ? b : null; ownLoss = Q1_one(n, 'b3', 'loss'); }
  const pl = Q1_plays(P, frame, {1: [[900, 0, 500], [1200, 1, 400], [500, 2]], 2: [[1000, 0, 400], [600, 1]], 3: [[800, 0, 300], [600, 1, 400], [1500, 2, 700], [1800, 3]]});
  Q1_cycle(P, D.scales.map(s => 'W2 × ' + s), 2, i => {
    si = i; clearTimeout(P.timer); frame(Math.max(P.at, 2), Q1_REST, 1);
    P.say('W2 × ' + D.scales[i] + ', b2 × 0: first loss <em>' + D.loss[i].toFixed(4) + '</em>' + (i === 3 ? '. Every output weight equal: no symmetry breaking.' : i === 2 ? '' : '. The code keeps 0.01.'));
  });
  const read = e => {
    const h = e.target.closest && e.target.closest('[data-h]'), d = e.target.dataset && e.target.dataset.c, j = h ? +h.dataset.h.slice(1) : d ? +d.split(':')[1] : null;
    if (j !== null) { P.say("logits[0, '" + Q1_ITOS[j] + "'] = <em>" + SP.sgn(shown[j] || 0, 3) + '</em>'); return; }
    const r = P.svg.getBoundingClientRect(), x = -7.111 + (e.clientX - r.left) / r.width * 14.222, st = Math.round((x - CX0) / (CX1 - CX0) * D.steps);
    if (P.at !== 3 || st < 0 || st > D.steps) { P.say(null); return; }
    const i = Math.min(D.raw.length - 1, Math.max(0, Math.floor(st / D.every)));
    P.say('step ' + st + ': before <em>' + D.raw[i].toFixed(2) + '</em>, after <em>' + D.fix[i].toFixed(2) + '</em> (mean of ' + D.every + ')');
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, Q1_REST, 1);
  LIVE_UPD.push(() => { own(); pl.rest(); });
  return P.box;
};
const Q1_SCALED = v => new RegExp('\\b' + v + '\\s*=\\s*(.*randn\\(.*\\)\\s*[*/]|[\\d.e-]+\\s*\\*\\s*torch|torch\\s*\\.\\s*zeros)|\\b' + v + '\\s*(\\*=|\\/=)');
UNLOCK['4:b3'] = {beats: [[Q1_SCALED('W2')], [Q1_SCALED('b2')], [Q1_SCALED('b2')]],
  show: ['W2 = torch.randn((n_hidden, vocab_size), generator=g) * 0.01', 'b2 = torch.randn(vocab_size, generator=g) * 0', 'b2 = torch.randn(vocab_size, generator=g) * 0'], checks: [2, 1, 3]};

// ---------- c1 · Shrink W1 and b1 so tanh is not saturated (0:24:33) ----------
// Idea: the pre-activations are too wide, so tanh pushes most of h to -1 or 1. There its slope is about 0, so the
// gradient through it dies. Scale W1 by 0.2 and b1 by 0.01: hpreact gets std 1 and the map goes dark.
// Quote: "most the values by far take on value of netive one and one" (0:14:25); "we are killing the gradient" (0:16:20).
// Picture: the histogram of h with piles at -1 and 1, the histogram of hpreact, and the white map of h.abs() > 0.99
// (0:14:15, 0:14:38, 0:18:40); after the fix, a calm histogram and no white (0:25:11).
// Moves: M23 (the tanh curve squishes hpreact onto h), M29 (a ghost of the wide hpreact), M22 (white is the number),
// M28 (the W1 scale redraws all three pictures).
STEPVIS['4:c1'] = n => {
  const C_ = Q1_C, RAW = Q1_D.raw, MID = Q1_D.mid, ST = (Q1_D.c1 || {}).st || [], SC = (Q1_D.c1 || {}).scales || [1, 0.5, 0.2, 0.1];
  const P = stepPanel(['W1 * 0.2', 'b1 * 0.01', 'h.abs() > 0.99'], 'Point at the map to read it.', k => pl.go(k));
  P.zero = true;
  const src = Q1_map(P, '@W1+b1');
  let si = 2, ownSat = null, drawn = 0;
  const heads = Q1_heads(P, [
    [['W1 = torch.randn((30, 200))', C_.D]],
    [['W1 = torch.randn((30, 200)) ', C_.W], ['* 0.2', C_.Y]],
    [['b1 = torch.randn(200) ', C_.W], ['* 0.01', C_.Y]],
    [['h = torch.tanh(hpreact)', C_.Y]]]);
  const W = Q1_hidden(P);
  function frame(k, mv, t) {
    if (!RAW || !ST.length) return;
    const S = ST[si], at = Q1_A(k, mv, t), first = si === 2 ? MID : S; drawn = k;
    Q1_head(heads, k, mv, t);
    const hp = k === 0 ? [RAW, RAW, 1] : k === 1 ? [RAW, first, at(1, 0)] : k === 2 ? [first, S, at(2, 0)] : [S, S, 1];
    W.set({hp, h: [RAW, S, at(3, 2)], map: [RAW, S, at(3, 5)], ghost: k ? RAW : null, warn: true,
      vis: {cv: at(3, 0), h: at(3, 1), mf: at(3, 3), px: at(3, 4), sat: at(3, 6)}});
    W.satL.textContent = 'W1 × ' + SC[si] + ', was ' + Q1_pct(RAW.sat);
    src.textContent = ownSat === null ? 'reference run: the batch of seed 2147483647' : 'yours: ' + Q1_pct(ownSat) + ' white' + (ownSat < 0.05 ? ', under 5%' : ', check: under 5%');
    src.setAttribute('fill', ownSat !== null && ownSat >= 0.05 ? C_.R : C_.G);
  }
  function own() {   // a run whose share matches one of the scales shows that scale's pictures
    const v = Q1_printed(n, 'c1'); ownSat = v && v.length ? v[v.length - 1] : null;
    const j = ownSat === null ? -1 : ST.findIndex(S => Math.abs(S.sat - ownSat) < 2e-4);
    if (j >= 0 && cyc) { si = j; cyc.to(j); }
  }
  const pl = Q1_plays(P, frame, {1: [[1100, 0]], 2: [[1100, 0]], 3: [[600, 0, 400], [700, 1, 600], [1100, 2, 800], [500, 3, 300], [700, 4, 600], [1100, 5, 500], [500, 6]]});
  const cyc = Q1_cycle(P, SC.map(s => 'W1 × ' + s), 2, i => {
    si = i; clearTimeout(P.timer); frame(Math.max(P.at, 3), Q1_REST, 1);
    const S = ST[i]; P.say('W1 × ' + SC[i] + ': hpreact std <em>' + S.std.toFixed(2) + '</em>, white <em>' + Q1_pct(S.sat) + '</em>' + (i === 2 ? '' : '. The code keeps 0.2.'));
  });
  const read = e => {
    const r = P.svg.getBoundingClientRect(), x = -7.111 + (e.clientX - r.left) / r.width * 14.222, y = 4 - (e.clientY - r.top) / r.height * 8, M = W.map;
    if (drawn < 3 || x < M.x0 || x > M.x1 || y < M.y0 || y > M.y1) { P.say(null); return; }
    const c = Math.floor((x - M.x0) / (M.x1 - M.x0) * 200), row = Math.floor((M.y1 - y) / (M.y1 - M.y0) * 32), S = ST[si];
    const bits = Q1_bits(S.map), col = [...Array(32)].reduce((a, _, i) => a + bits[i * 200 + c], 0);
    P.say('example ' + row + ', neuron ' + c + ': <em>' + (bits[row * 200 + c] ? 'saturated' : 'not saturated') + '</em>; neuron ' + c + ' is white in ' + col + ' of 32' + (col === 32 ? ': dead' : ''));
  };
  P.svg.addEventListener('click', read); P.svg.addEventListener('pointermove', read);
  own(); P.press(0); frame(0, Q1_REST, 1);
  LIVE_UPD.push(() => { own(); pl.rest(); });
  return P.box;
};
UNLOCK['4:c1'] = {beats: [[Q1_SCALED('W1')], [Q1_SCALED('b1')], [Q1_SCALED('b1')]],
  show: ['W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * 0.2', 'b1 = torch.randn(n_hidden, generator=g) * 0.01', 'b1 = torch.randn(n_hidden, generator=g) * 0.01'], checks: [1, 3]};

// ---------- d1 · Keep the std at 1 through a matmul (0:30:59) ----------
// Idea: x @ w adds up 10 products, so a unit Gaussian comes out with std about 3 (√10). Divide w by √10, the square
// root of the fan-in, and y keeps the std of x.
// Quote: "the standard deviation has expanded to three" (0:29:27); "divide by the square root of the fan in" (0:30:48).
// Picture: two histograms, x narrow and y wide (0:29:19); then they match (0:31:09). Beside them, one output y[0, 0]
// as its 10 products laid end to end: they add up past the band of x; divided by √10 they stay inside it.
// Moves: M29 (a ghost of the wide y stays), M26 (blue x, yellow y, in the code and in the picture), M28 (the divisor).
STEPVIS['4:d1'] = n => {
  const C_ = Q1_C, D = Q1_D.d1 || {x: [], y: [[], [], []], xstd: 1, ystd: [3.16, 1, 0.32], div: ['1', '√10', '10'], prod: []};
  const P = stepPanel(['w = w / 10**0.5'], 'Point at a bar to read it.', k => pl.go(k));
  P.zero = true;
  const T = Q1_T(P), src = Q1_map(P, '@W1+b1');
  let di = 1, own = null, mine = false, drawn = 0;   // mine: draw the learner's y (its std matched no divisor)
  const heads = Q1_heads(P, [
    [['y', C_.Y], [' = ', C_.W], ['x', C_.B], [' @ w', C_.W]],
    [['w = w ', C_.W], ['/ 10**0.5', C_.Y]]]);
  // the histograms fill their band: the tallest bar shown reaches the top
  const X0 = -6.4, X1 = 2.0, B0 = -2.9, HH = 5.2, xa = v => X0 + (v + 10) / 20 * (X1 - X0), BW = (X1 - X0) / 60;
  const dens = (a, tot) => a.map(c => c / tot / (20 / 60));
  P.el('line', {x1: X0, x2: X1, y1: -B0, y2: -B0, stroke: C_.D, 'stroke-width': 0.02});
  [-10, -5, 0, 5, 10].forEach(v => T(String(v).replace('-', '−'), xa(v), B0 - 0.28, 24, C_.G, 'middle'));
  const mk = (fill, op, stroke) => [...Array(60)].map((_, i) => { const r = Q1_rect(P, X0 + i * BW, B0, BW, 0, {fill, 'fill-opacity': op, stroke: stroke || 'none', 'stroke-width': 0.015}); r.dataset.i = i; return r; });
  const ghostB = mk('none', 0, C_.D), yB = mk(C_.Y, 0.45), xB = mk(C_.B, 0.55);
  const yLab = T('', X0, 2.65, 28, C_.G, 'start');
  const xT = T('', 2.55, 2.65, 36, C_.B, 'start'), yT = T('', 2.55, 2.0, 36, C_.Y, 'start');
  // one output, y[0, 0]: the 10 products x[0, j] * w[j, 0] laid end to end on a number line. It enters with the divide.
  const AX0 = 2.55, AX1 = 6.75, AY = -2.75, aa = v => (AX0 + AX1) / 2 + v * (AX1 - AX0) / 9, lad = P.group();   // -4.5 .. 4.5
  const lt = T('', AX0, 1.2, 28, C_.W, 'start', lad); Q1_set(lt, [['y[0, 0]', C_.Y], [' = sum of 10 ', C_.W], ['x', C_.B], ['·w', C_.W]]);
  Q1_rect(P, aa(-1), AY + 3.45, aa(1) - aa(-1), 3.45, {fill: C_.B, 'fill-opacity': 0.12}, lad);
  P.el('line', {x1: AX0, x2: AX1, y1: -AY, y2: -AY, stroke: C_.D, 'stroke-width': 0.02}, lad);
  [-4, -2, 0, 2, 4].forEach(v => T(String(v).replace('-', '−'), aa(v), AY - 0.27, 24, C_.G, 'middle', lad));
  T('x: ±1', aa(1) + 0.08, AY + 3.2, 24, C_.B, 'start', lad);
  const PR = D.prod || [], arrows = PR.map(() => P.el('line', {'stroke-width': 0.06, 'stroke-linecap': 'round'}, lad));
  const endDot = P.el('circle', {r: 0.09, fill: C_.Y}, lad), endLine = P.el('line', {stroke: C_.Y, 'stroke-width': 0.025, 'stroke-dasharray': '0.06 0.05'}, lad);
  const NX = 10000, NY = 200000;
  // the y histogram for a std that is not one of the divisors: the w / 1 histogram, stretched (y scales with w)
  const stretch = (d0, s) => d0.map((_, i) => { const v = -10 + (i + 0.5) / 3, u = (v / s + 10) * 3 - 0.5, j = Math.floor(u), f = u - j;
    const at = q => q <= 0 || q >= 59 ? 0 : d0[q]; return (at(j) * (1 - f) + at(j + 1) * f) / s; });
  function frame(k, mv, t) {
    const at = Q1_A(k, mv, t); drawn = k;
    Q1_head(heads, k, mv, t);
    const ox = own && own.length >= 2 ? own[own.length - 2] : null, oy = own && own.length >= 2 ? own[own.length - 1] : null;
    // cause first: the arrows shorten. Effect after a hold: the histogram narrows and y.std() counts
    const cause = at(1, 1), e = at(1, 2);
    const d0 = dens(D.y[0] || [], NY), dx = dens(D.x, NX);
    const sT = mine ? oy / D.ystd[0] : D.ystd[di] / D.ystd[0];   // the scale of w the picture shows
    const dt = mine ? stretch(d0, sT) : dens(D.y[di] || [], NY), dy = k === 0 ? d0 : d0.map((v, i) => SP.mix(v, dt[i], e));
    const m = Math.max(...dx, ...dy, 1e-9), H = (bars, a) => bars.forEach((r, i) => Q1_bar(r, null, B0, B0 + a[i] / m * HH));
    H(xB, dx); H(yB, dy); H(ghostB, d0); ghostB.forEach(r => r.setAttribute('opacity', k ? 0.9 : 0));
    yLab.textContent = mine && k ? 'your run' : k ? 'grey: y before' : ''; yLab.setAttribute('fill', mine && k ? C_.R : C_.G);
    const ys = k === 0 ? D.ystd[0] : SP.mix(D.ystd[0], mine ? oy : D.ystd[di], e);
    xT.textContent = 'x.std() ' + (ox !== null ? ox : D.xstd).toFixed(2);
    yT.textContent = 'y.std() ' + ys.toFixed(2);
    const okY = oy === null || Math.abs(oy - ox) < 0.05;
    yT.setAttribute('fill', k && !okY ? C_.R : C_.Y);
    // the 10 products
    SP.fade(lad, at(1, 0));
    const sc = k === 0 ? 1 : SP.mix(1, sT, cause);
    let c = 0;
    arrows.forEach((a, i) => {
      const v = PR[i] * sc, y = AY + 3.1 - i * 0.27;
      Q1_seg(a, aa(c), y, aa(c + v), y); a.setAttribute('stroke', v >= 0 ? C_.B : C_.R);
      c += v;
    });
    const out = Math.abs(c) > 1;
    endDot.setAttribute('cx', aa(c)); endDot.setAttribute('cy', -AY); endDot.setAttribute('fill', out ? C_.R : C_.Y);
    Q1_seg(endLine, aa(c), AY, aa(c), AY + 3.1 - 9 * 0.27);
    src.textContent = oy === null ? 'reference: x and w from the generator gd' : 'yours: x.std() ' + ox.toFixed(4) + ', y.std() ' + oy.toFixed(4) + (mine ? ' (the w / 1 shape, stretched)' : '');
    src.setAttribute('fill', okY ? C_.G : C_.R);
  }
  function ownRead() {   // a run whose y.std() matches a divisor shows that divisor; another std is drawn stretched
    own = Q1_printed(n, 'd1'); const oy = own && own.length >= 2 ? own[own.length - 1] : null;
    const j = oy === null ? -1 : D.ystd.findIndex(v => Math.abs(v - oy) < 2e-3);
    mine = oy !== null && j < 0; if (j >= 0 && cyc) { di = j; cyc.to(j); }
  }
  const pl = Q1_plays(P, frame, {1: [[700, 0, 500], [1100, 1, 800], [1100, 2]]});
  const cyc = Q1_cycle(P, D.div.map(s => 'w / ' + s), 1, i => {
    di = i; mine = false; clearTimeout(P.timer); frame(Math.max(P.at, 1), Q1_REST, 1);
    P.say('w / ' + D.div[i] + ': y.std() <em>' + D.ystd[i].toFixed(2) + '</em>' + (i === 1 ? ', the same as x' : i === 0 ? ': too wide' : ': too narrow'));
  });
  const read = e => {
    const i = e.target.dataset && e.target.dataset.i; if (i === undefined) { P.say(null); return; }
    const lo = -10 + i * 20 / 60; P.say('from ' + lo.toFixed(2) + ' to ' + (lo + 1 / 3).toFixed(2) + ': x <em>' + (D.x[i] || 0) + '</em> of 10,000' + (mine ? '' : ', y <em>' + ((drawn ? D.y[di] : D.y[0])[i] || 0) + '</em> of 200,000'));
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  ownRead(); P.press(0); frame(0, Q1_REST, 1);
  LIVE_UPD.push(() => { ownRead(); pl.rest(); });
  return P.box;
};
const Q1_D1 = /\bw\s*(=\s*w\s*[\/*]|\/=|\*=)/;
UNLOCK['4:d1'] = {beats: [[Q1_D1]], show: ['w = w / 10**0.5'], checks: [1]};

// ---------- d2 · Kaiming init for W1: gain 5/3 (0:39:18) ----------
// Idea: replace the magic 0.2 with a rule: std of W1 = gain / √fan_in. The fan-in of W1 is 30. Tanh squeezes the tails
// in, so the gain 5/3 makes the weights a little bigger to keep the spread.
// Quote: "10 just like reu is a contractive uh transformation" (0:35:20); "we did not have to introduce any um magic
// numbers" (0:40:20).
// Picture: the docs table of gains, 5/3 for tanh (0:34:52), and fan-in 30, so 0.30 and not 0.2 (0:38:58). Drawn: c1's
// widget again: / √30 sets hpreact to std 0.91, × 5/3 widens it to 1.52, and tanh leaves 8% white. Under the map, the
// why: the spread of h through 5 tanh layers (a reference stack, 100 neurons): with gain 1 tanh squeezes it a little
// more in each layer (0.60 to 0.32); with 5/3 it holds (0.66). The price is shown too: white goes from 1% to 8%.
// Moves: M26 (5/3 yellow and √30 blue in the line and in the readout), M23 (tanh squeezes), M28 (the gain).
STEPVIS['4:d2'] = n => {
  const C_ = Q1_C, ST = (Q1_D.d2 || {}).st || [], GN = (Q1_D.d2 || {}).gains || ['0.5', '1', '5/3', '3'], C02 = ((Q1_D.c1 || {}).st || [])[2];
  const P = stepPanel(['/ √30', '× 5/3', 'h = tanh'], 'Point at the map to read it.', k => pl.go(k));
  P.zero = true;
  const T = Q1_T(P), src = Q1_map(P, '@W1+b1');
  let gi = 2, ownStd = null, drawn = 0, mine = false;   // mine: the run's std matches no gain
  const heads = Q1_heads(P, [
    [['W1 = torch.randn((30, 200)) ', C_.D], ['* 0.2', C_.R]],
    [['W1 = torch.randn((30, 200)) * (5/3)', C_.D], [' / (n_embd * block_size)**0.5', C_.B]],
    [['W1 = torch.randn((30, 200)) * ', C_.W], ['(5/3)', C_.Y], [' / (n_embd * block_size)**0.5', C_.B]],
    [['h = torch.tanh(hpreact)', C_.Y]]]);
  const W = Q1_hidden(P);
  const scT = T('', -4.15, 2.65, 36, C_.W, 'start');
  const refT = T('yours', -6.45, 2.65, 32, C_.R, 'start');
  // why the gain: the std of h after each of 5 tanh layers, gain 1 (grey) and this gain (yellow). It comes last.
  const DEEP = (Q1_D.d2 || {}).deep || [], IX = L => 2.45 + L * 0.7, IY = v => -3.35 + v * 1.2, plot = P.group();
  P.el('line', {x1: 2.25, x2: 5.3, y1: -IY(0), y2: -IY(0), stroke: C_.D, 'stroke-width': 0.02}, plot);
  // the y axis: what the lines measure, and which shape is good
  P.el('line', {x1: 2.25, x2: 2.25, y1: -IY(0), y2: -IY(0.9), stroke: C_.D, 'stroke-width': 0.02}, plot);
  P.el('line', {x1: 2.18, x2: 2.25, y1: -IY(0.5), y2: -IY(0.5), stroke: C_.D, 'stroke-width': 0.02}, plot);
  T('0', 2.17, IY(0) - 0.07, 20, C_.G, 'end', plot); T('0.5', 2.17, IY(0.5) - 0.07, 20, C_.G, 'end', plot);
  T('std of h: flat = the signal holds', 2.25, -2.02, 22, C_.G, 'start', plot);
  [0, 4].forEach(L => T(String(L + 1), IX(L), IY(0) - 0.24, 24, C_.G, 'middle', plot));
  T('tanh layer', IX(2), IY(0) - 0.24, 24, C_.G, 'middle', plot);
  const line1 = P.el('polyline', {fill: 'none', stroke: C_.D, 'stroke-width': 0.04}, plot), lineG = P.el('polyline', {fill: 'none', stroke: C_.Y, 'stroke-width': 0.05}, plot);
  const t1 = T('', 5.2, 0, 28, C_.G, 'start', plot), tG = T('', 5.2, 0, 28, C_.Y, 'start', plot);
  const pts = (row, e) => (row || []).map((v, L) => IX(L).toFixed(3) + ',' + (-IY(SP.mix(row[0], v, e))).toFixed(3)).join(' ');
  function frame(k, mv, t) {
    if (!C02 || !ST.length) return;
    const S = ST[gi], at = Q1_A(k, mv, t), G1 = ST[1]; drawn = k;
    Q1_head(heads, k, mv, t);
    const hp = k === 0 ? [C02, C02, 1] : k === 1 ? [C02, G1, at(1, 0)] : k === 2 ? [G1, S, at(2, 0)] : [S, S, 1];
    W.set({hp, h: [C02, S, at(3, 2)], map: [C02, S, at(3, 5)], ghost: k ? C02 : null,
      vis: {cv: at(3, 0), h: at(3, 1), mf: at(3, 3), px: at(3, 4), sat: at(3, 6)}});
    // the cost of the gain: more of h is white than with c1's 0.2
    W.satL.textContent = 'cost: ' + Q1_pct(C02.sat) + ' → ' + Q1_pct(S.sat);
    W.satL.setAttribute('fill', S.sat > C02.sat ? C_.R : C_.G);
    const gv = [0.5, 1, 5 / 3, 3][gi], sc = k === 0 ? 0.2 : k === 1 ? 1 / Math.sqrt(30) : gv / Math.sqrt(30);
    if (mine && k) Q1_set(scT, [['≈ ' + (ownStd / ST[2].std * (5 / 3) / Math.sqrt(30)).toFixed(3), C_.R]]);
    else Q1_set(scT, k === 0 ? [['× 0.2', C_.R]] : k === 1 ? [['1/√30', C_.B], [' = ' + sc.toFixed(3), C_.W]] : [[GN[gi], C_.Y], [' / ', C_.W], ['√30', C_.B], [' = ' + sc.toFixed(3), C_.W]]);
    // a run that matches no gain: the pictures are the reference, dimmed and marked
    W.g.setAttribute('opacity', mine && k ? 0.35 : 1);
    SP.fade(refT, mine && k ? 1 : 0);
    // the why: gain 1 first (the spread falls layer by layer), then this gain (it holds)
    const e1 = at(3, 8), e2 = at(3, 9), R1 = DEEP[1], RG = DEEP[gi];
    SP.fade(plot, at(3, 7));
    line1.setAttribute('points', pts(R1, e1)); lineG.setAttribute('points', pts(RG, e2)); SP.fade(lineG, gi !== 1 && e2 > 0 ? 1 : 0);
    if (R1) { t1.textContent = 'gain 1: ' + R1[4].toFixed(2); t1.setAttribute('y', -(IY(SP.mix(R1[0], R1[4], e1)))); SP.fade(t1, e1); }
    if (RG) { tG.textContent = GN[gi] + ': ' + RG[4].toFixed(2); tG.setAttribute('y', -(IY(SP.mix(RG[0], RG[4], e2)))); SP.fade(tG, gi !== 1 ? e2 : 0); }
    const ok = ownStd === null || Math.abs(ownStd - 1.5237) < 1e-3;
    src.textContent = ownStd === null ? 'reference run: the batch of seed 2147483647' : 'your hpreact.std(): ' + ownStd.toFixed(4) + (ok ? ', as the reference' : ', check: 1.5237');
    src.setAttribute('fill', ok ? C_.G : C_.R);
  }
  function own() {   // a run whose std matches one of the gains shows that gain's pictures
    const v = Q1_printed(n, 'd2'); ownStd = v && v.length ? v[v.length - 1] : null;
    const j = ownStd === null ? -1 : ST.findIndex(S => Math.abs(S.std - ownStd) < 2e-4);
    mine = ownStd !== null && j < 0; if (j >= 0 && cyc) { gi = j; cyc.to(j); }
  }
  const pl = Q1_plays(P, frame, {1: [[1100, 0]], 2: [[1100, 0]], 3: [[600, 0, 400], [700, 1, 600], [1100, 2, 800], [500, 3, 300], [700, 4, 600], [1100, 5, 500], [500, 6, 800], [500, 7, 300], [900, 8, 700], [900, 9]]});
  const cyc = Q1_cycle(P, GN.map(s => 'gain ' + s), 2, i => {
    gi = i; mine = false; clearTimeout(P.timer); frame(Math.max(P.at, 3), Q1_REST, 1);
    const S = ST[i]; P.say('gain ' + GN[i] + ': hpreact std <em>' + S.std.toFixed(2) + '</em>, white <em>' + Q1_pct(S.sat) + '</em>' + (i === 2 ? ', the tanh gain' : '. The code keeps 5/3.'));
  });
  const read = e => {
    const r = P.svg.getBoundingClientRect(), x = -7.111 + (e.clientX - r.left) / r.width * 14.222, y = 4 - (e.clientY - r.top) / r.height * 8, M = W.map;
    if (drawn < 3 || x < M.x0 || x > M.x1 || y < M.y0 || y > M.y1) { P.say(null); return; }
    const c = Math.floor((x - M.x0) / (M.x1 - M.x0) * 200), bits = Q1_bits(ST[gi].map);
    const col = [...Array(32)].reduce((a, _, i) => a + bits[i * 200 + c], 0);
    P.say('neuron ' + c + ': white in <em>' + col + '</em> of 32 examples' + (col === 32 ? ': dead' : ''));
  };
  P.svg.addEventListener('click', read); P.svg.addEventListener('pointermove', read);
  own(); P.press(0); frame(0, Q1_REST, 1);
  LIVE_UPD.push(() => { own(); pl.rest(); });
  return P.box;
};
// the root: **0.5, **-0.5 or sqrt( in the W1 line; the gain: a lone * (not **) before a number, or a number times torch
const Q1_ROOT = /\bW1\s*=.*(\*\*\s*\(?\s*-?\s*0?\.5|sqrt\()/, Q1_GAIN = /\bW1\s*=(.*(?<!\*)\*(?!\*)\s*\(?\s*\d|\s*\(?\s*[\d.]+\s*(\/\s*[\d.]+\s*)?\)?\s*\*\s*torch)/;
UNLOCK['4:d2'] = {beats: [[Q1_ROOT], [Q1_GAIN], [new RegExp('(?=.*' + Q1_ROOT.source + ')' + Q1_GAIN.source)]],
  show: ['W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) / ((n_embd * block_size)**0.5)', 'W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * (5/3)', 'W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * (5/3)/((n_embd * block_size)**0.5)'],
  get checks() { const b = Q1_d2Blame(); return [b, b]; }};
// the d2 step at fault after a failed run: the root step when the W1 line has a root of the wrong fan-in, else the gain step
function Q1_d2Blame() {
  const r = Q1_run(4, 'd2'), l = r && codeOnly(String(r.code || '')).split('\n').find(x => /\bW1\s*=/.test(x));
  if (!l || !Q1_ROOT.test(l) || !/5\s*\/\s*3|1\.6[67]/.test(l)) return 2;
  const m = l.match(/([\w.\[\] *]+?)\s*\)?\s*\*\*\s*\(?\s*-?\s*0?\.5/) || l.match(/sqrt\(\s*(?:torch\s*\.\s*tensor\()?\s*([^)]*)/);   // the base of the root
  return m && !/^(n_embd\s*\*\s*block_size|block_size\s*\*\s*n_embd|30(\.0*)?|.*shape\[0\])$/.test(m[1].trim()) ? 1 : 2;
}
