// ---------- group q2: Video 4 part E (e1, e2, e3, e4) and part G (g1), built 3 Nov after the 3b1b harvest ----------
// The look follows group q1 (panels/v4-q1.js): a code head line at the top, a strip of the net above the canvas with the
// source of the numbers in it (6 Nov redo), blue/red cells and bars, yellow for the part in focus, greys for context.
// Part E has one more colour: the std is green (#83C167, Manim GREEN), the mean is yellow, in the code and the picture.
// One series: the same batch (seed 2147483647, Kaiming W1, no b1) in e1 and e2, and the same neuron 3 in e1 to e4.
// Reference numbers: panels/v4-q2.json (PANELDATA['q2']), made with PyTorch by scratchpad redo-q2/q2_data.py under
// the torch lock. Its checks: hpreact std 1.585; neuron 3: batch mean 1.370, std 1.229; all training rows 0.700, 1.477.
// Every step here runs on the Mac. No tensor of these steps fits in 64 values, so the own values are the shapes the
// run sends back (keepdim matters) and, for g1, the length of the layers list.
const Q2_C = {B: '#58C4DD', Y: '#FFFF00', R: '#FC6255', N: '#83C167', W: '#FFFFFF', G: '#BBBBBB', D: '#888888', K: '#444444'};
const Q2_D = PANELDATA['q2'] || {};
const Q2_f = (v, d) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d === undefined ? 2 : d);
const Q2_pct = v => (100 * v).toFixed(v < 0.1 ? 1 : 0) + '%';
function Q2_line(P, parts, x, y, fs, parent, anchor) {
  const t = P.text('', x, y, fs, Q2_C.W, SP.MONO, anchor || 'start', parent);
  parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; });
  return t;
}
const Q2_heads = (P, list) => list.map(parts => { const g = P.group(); Q2_line(P, parts, -6.66, 3.45, 30, g); return g; });
const Q2_rect = (P, x, top, w, h, a, parent) => P.el('rect', Object.assign({x, y: -top, width: Math.max(w, 0), height: Math.max(h, 0)}, a || {}), parent);
const Q2_bar = (r, y0, y1) => { r.setAttribute('y', -Math.max(y0, y1)); r.setAttribute('height', Math.abs(y1 - y0)); };
const Q2_button = (P, label, f) => { const b = el('button', null, label); b.type = 'button'; b.addEventListener('click', f); P.bar.appendChild(b); return b; };
// the Mac run of this step when it ran without an error; the shape of a name it set, as '(1, 200)'
const Q2_run = (n, id) => { const r = typeof RES !== 'undefined' && RES[n] && RES[n].steps && RES[n].steps[id]; return r && !r.error ? r : null; };
const Q2_shape = (n, id, name) => { if (!Q2_run(n, id)) return null; const x = ownName(n, id, name), m = x && String(x[1]).match(/^tensor \(([\d, ]*)\)/); return m ? '(' + m[1] + ')' : x ? '?' : 'missing'; };
// the shapes of some names, as the source line: green when all are 1 x 200, red when one is not
function Q2_shapes(P, src, n, id, names, ref) {
  const s = Q2_run(n, id) ? names.map(x => Q2_shape(n, id, x)) : null;
  const ok = !s || s.every(x => x === '(1, 200)');
  const long = s && 'yours: ' + names.map((x, i) => x + ' ' + s[i]).join(', ');   // the names, when they fit beside the strip
  src.textContent = !s ? ref : long.length <= 42 ? long : 'your shapes: ' + s.join(', ');
  src.setAttribute('fill', ok ? Q2_C.G : Q2_C.R);
}
// a cycling control; to(i) moves it without a press
function Q2_cycle(P, labels, start, f) {
  let i = start;
  const show = () => { b.textContent = labels[i]; b.setAttribute('aria-pressed', String(i !== start)); };
  const b = Q2_button(P, labels[start], () => { i = (i + 1) % labels.length; show(); f(i); });
  return {b, to: j => { i = j; show(); }};
}
// a pointer position in the panel's units
const Q2_xy = (P, e) => { const r = P.svg.getBoundingClientRect(); return [-7.111 + (e.clientX - r.left) / r.width * 14.222, 4 - (e.clientY - r.top) / r.height * 8]; };

// the pipeline map above the canvas with the source note in it (as Q1_map); the batchnorm is this part's piece
function Q2_map(P, parts, now) {
  const s = SP.strip(P, parts || [['C[Xb]', 'data'], ['@W1', 'learned'], ['batchnorm', 'recipe'], ['tanh', 'recipe'], ['@W2', 'learned'], ['loss', 'recipe']], now || 'batchnorm'), e = s.el.querySelector('.note');
  return {set textContent(x) { s.note(x); }, setAttribute(a, v) { if (a === 'fill') e.style.color = v === Q2_C.R ? v : ''; }};
}

// ---------- e1 · The mean and std of each neuron (0:42:47) ----------
// Idea: BatchNorm starts with a wish: make each hidden neuron roughly Gaussian over the batch. So measure the mean and
// the std of every neuron, down dimension 0. A neuron is a column; each column becomes one cell of a 1 x 200 row.
// Quote: "why not take the hidden States and uh just normalize them to be Gan" (0:41:42);
// "keep them as true so that we can easily broadcast this" (0:43:04).
// Picture: the grid hpreact, 32 examples by 200 neurons (16 drawn), the mean and the std as rows of cells under it,
// and one neuron's 32 values on a number line with its mean and its spread.
// Moves: M35 (the other columns dim), M26 (yellow mean, green std, in the code and the picture), M22 (a cell's
// brightness is its number). Control: click a column to pick the neuron.
STEPVIS['4:e1'] = n => {
  const C_ = Q2_C, E = Q2_D.e || {hp: [], mean: [], std: [], j: 3}, H = E.hp200 || {sc: 1, b: '', mean: [], std: []}, WH = SP.WHITE;
  const P = stepPanel(['bnmeani = mean(0)', 'bnstdi = std(0)'], 'Click a column to pick a neuron.', k => pl.go(k));
  P.zero = true;
  const T = Q1_T(P), src = Q2_map(P);
  let j = E.j || 0, picked = false;
  const raw = atob(H.b || ''), val = (r, c) => { const q = raw.charCodeAt(r * 200 + c); return (q > 127 ? q - 256 : q) * H.sc; };
  const heads = Q2_heads(P, [
    [['hpreact', C_.B]],
    [['bnmeani = hpreact.', C_.W], ['mean(0', C_.Y], [', keepdim=True)', C_.W]],
    [['bnstdi = hpreact.', C_.W], ['std(0', C_.N], [', keepdim=True)', C_.W]]]);
  // left: hpreact, whole: 32 examples x 200 neurons, drawn as one picture; then the empty mean and std rows
  const GX = -5.3, CW = 0.028, GW = 200 * CW, GT = 2.3, RH = 0.1, GH = 32 * RH, GB = GT - GH, MT = GB - 0.42, ST = MT - 0.62, RW = 0.34;
  const img = (w, h, fn, x, top, wid, hei, par) => { const c = document.createElement('canvas'); c.width = w; c.height = h; const g = c.getContext('2d'); for (let y = 0; y < h; y++) for (let i = 0; i < w; i++) { g.fillStyle = fn(y, i); g.fillRect(i, y, 1, 1); }
    const im = P.el('image', {x, y: -top, width: wid, height: hei, preserveAspectRatio: 'none', href: c.toDataURL()}, par); im.style.imageRendering = 'pixelated'; return im; };
  img(200, 32, (r, c) => SP.vc(val(r, c), 4), GX, GT, GW, GH);
  SP.brace(P, GX + GW, GT + 0.06, GX, GT + 0.06, '200 neurons', {fs: 28, depth: 0.14, gap: 0.2});
  SP.brace(P, GX - 0.07, GT, GX - 0.07, GB, '32', {fs: 28, depth: 0.14, gap: 0.14, anchor: 'end'});
  T('examples', GX - 0.3, (GT + GB) / 2 - 0.3, 24, WH, 'end');
  // the other columns dim; the picked column has a thin yellow box
  const dimL = SP.rect(P, GX, GT, 0, GH, {fill: '#000', opacity: 0.68}), dimR = SP.rect(P, GX, GT, 0, GH, {fill: '#000', opacity: 0.68});
  const colBox = SP.box(P, [GX, GT + 0.04, CW + 0.08, GH + 0.08]);
  const sweep = P.el('line', {stroke: C_.Y, 'stroke-width': 0.05});
  const rows = [[MT, H.mean, c => SP.vc(H.mean[c] || 0, 2), 'bnmeani', C_.Y], [ST, H.std, c => { const a = Math.min(1, (H.std[c] || 0) / 2.2); return 'rgb(' + [0x83, 0xC1, 0x67].map(v => Math.round(v * (0.2 + 0.8 * a))).join(',') + ')'; }, 'bnstdi', C_.N]].map(([y, v, col, name, c]) => {
    const g = P.group(), out = SP.rect(P, GX - 0.02, y + 0.02, GW + 0.04, RW + 0.04, {fill: 'none', stroke: C_.D, 'stroke-width': 0.02, 'stroke-dasharray': '0.06 0.05'}, g);
    const im = img(200, 1, (_, x) => col(x), GX, y, GW, RW, g), cov = SP.rect(P, GX, y, GW, RW, {fill: '#000'}, g), copy = SP.rect(P, GX, y, CW + 0.05, RW, {fill: c}, g), box = SP.box(P, [GX, y + 0.03, CW + 0.08, RW + 0.06], g, c);
    const lab = T(name, GX - 0.15, y - RW / 2, 28, c, 'end', g);
    return {g, cov, copy, box, lab, y};
  });
  // right: the 32 values of the picked neuron, stacked by value; its mean and its spread
  const AX0 = 1.7, AX1 = 6.7, AY = -0.9, px = v => AX0 + (Math.max(-4, Math.min(4, v)) + 4) / 8 * (AX1 - AX0), nl = P.group();
  P.el('line', {x1: AX0, x2: AX1, y1: -AY, y2: -AY, stroke: C_.D, 'stroke-width': 0.02}, nl);
  [-4, -2, 0, 2, 4].forEach(v => T(String(v).replace('-', '−'), px(v), AY - 0.3, 24, C_.G, 'middle', nl));
  const nT = T('', AX0, 2.55, 30, C_.G, 'start', nl);
  const dots = [...Array(32)].map(() => P.el('circle', {r: 0.075}, nl));
  const mLine = P.el('line', {stroke: C_.Y, 'stroke-width': 0.045}, nl), mT = T('', 0, 0, 30, C_.Y, 'middle', nl);
  const sBar = P.el('line', {stroke: C_.N, 'stroke-width': 0.06}, nl), sEnds = [0, 1].map(() => P.el('line', {stroke: C_.N, 'stroke-width': 0.04}, nl)), sT = T('', 0, 0, 30, C_.N, 'start', nl);
  function frame(k, mv, t) {
    const at = Q1_A(k, mv, t), m = H.mean[j] || 0, s = H.std[j] || 1, xj = GX + j * CW;
    Q1_head(heads, k, mv, t);
    // beat 1 opens: the box on the column, then the other columns dim. Lookup B: the dim stays
    const on = picked || k >= 1, d = k === 0 ? 0 : at(1, 0);
    SP.fade(colBox, on ? 1 : 0); colBox.setAttribute('x', xj - 0.04);
    dimL.setAttribute('width', j * CW); dimR.setAttribute('x', xj + CW); dimR.setAttribute('width', (199 - j) * CW);
    SP.fade(dimL, 0.68 * d); SP.fade(dimR, 0.68 * d);
    // a line sweeps down the column into the empty row: the result is copied, then the row fills left to right
    const s1 = at(1, 1), s2 = at(2, 0), lineOn = (k === 1 && mv === 1) || (k === 2 && mv === 0), syEnd = k === 1 ? MT : ST, sy = GT + (syEnd - GT) * (k === 1 ? s1 : s2);
    Q1_seg(sweep, xj, sy, xj + CW, sy); SP.fade(sweep, lineOn ? 1 : 0);
    [[1, 2, s1, 0], [2, 1, s2, 1]].forEach(([b, fm, e, i]) => {
      const R = rows[i], f = at(b, fm); SP.fade(R.g, k >= b ? 1 : 0);
      R.cov.setAttribute('x', GX + GW * f); R.cov.setAttribute('width', GW * (1 - f));
      R.copy.setAttribute('x', xj - 0.01); SP.fade(R.copy, e >= 1 && f < 1 ? 1 : 0);
      R.box.setAttribute('x', xj - 0.04); SP.fade(R.box, f >= 1 ? 1 : 0);
    });
    // the number line comes after the mean row; then the mean line; beat 2 adds the spread bar
    SP.fade(nl, at(1, 3));
    nT.textContent = 'neuron ' + j + ': its 32 values';
    const stack = {};
    dots.forEach((c, r) => { const v = val(r, j), b = Math.round(v * 4); stack[b] = (stack[b] || 0) + 1;
      c.setAttribute('cx', px(b / 4)); c.setAttribute('cy', -(AY + 0.1 + (stack[b] - 1) * 0.16)); c.setAttribute('fill', v >= 0 ? C_.B : C_.R); });
    const top = AY + 0.2 + Math.max(...Object.values(stack)) * 0.16, e1 = at(1, 4);
    Q1_seg(mLine, px(m), AY, px(m), AY + (top + 0.3 - AY) * e1); SP.fade(mLine, k >= 1 ? 1 : 0);
    mT.setAttribute('x', px(m)); mT.setAttribute('y', -(top + 0.85)); mT.textContent = 'mean ' + Q2_f(m); SP.fade(mT, e1);
    const e2 = at(2, 2), by = top + 0.3;
    Q1_seg(sBar, px(m - s * e2), by, px(m + s * e2), by); SP.fade(sBar, e2 > 0 ? 1 : 0);
    sEnds.forEach((l, i) => { const x = px(m + (i ? 1 : -1) * s * e2); Q1_seg(l, x, by - 0.12, x, by + 0.12); SP.fade(l, e2 > 0 ? 1 : 0); });
    const right = px(m + s) + 1.7 < AX1 + 0.1;
    sT.setAttribute('x', right ? px(m + s) + 0.12 : px(m - s) - 0.12); sT.setAttribute('text-anchor', right ? 'start' : 'end'); sT.setAttribute('y', -by); sT.textContent = '± std ' + s.toFixed(2); SP.fade(sT, e2);
    Q2_shapes(P, src, n, 'e1', ['bnmeani', 'bnstdi'], 'reference: the batch of seed 2147483647');
  }
  const pl = Q1_plays(P, frame, {1: [[500, 0, 300], [800, 1, 500], [800, 2, 500], [600, 3, 300], [600, 4]], 2: [[800, 0, 500], [800, 1, 500], [700, 2]]});
  const where = ev => {
    const [x, y] = Q2_xy(P, ev), c = Math.floor((x - GX) / CW);
    if (x < GX || x >= GX + GW) return null;
    if (y <= GT && y >= GB) return ['g', Math.floor((GT - y) / RH), c];
    if (y <= MT && y >= MT - RW) return ['m', 0, c];
    if (y <= ST && y >= ST - RW) return ['s', 0, c];
    return null;
  };
  const read = ev => {
    const w = where(ev); if (!w) return;
    if (w[0] === 'g') P.say('hpreact[' + w[1] + ', ' + w[2] + '] = <em>' + Q2_f(val(w[1], w[2])) + '</em>');
    else if (w[0] === 'm' && P.at >= 1) P.say('bnmeani[0, ' + w[2] + '] = <em>' + Q2_f(H.mean[w[2]], 3) + '</em>');
    else if (w[0] === 's' && P.at >= 2) P.say('bnstdi[0, ' + w[2] + '] = <em>' + (H.std[w[2]] || 0).toFixed(3) + '</em>');
  };
  P.svg.addEventListener('pointermove', read);
  P.svg.addEventListener('click', ev => {
    const w = where(ev); if (!w) return;
    j = w[2]; picked = true; pl.rest();
    P.say('Neuron ' + j + ': mean <em>' + Q2_f(H.mean[j], 3) + '</em>, std <em>' + (H.std[j] || 0).toFixed(3) + '</em>');
  });
  P.press(0); frame(0, Q1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['4:e1'] = {beats: [
  [/\bbnmeani\s*=\s*(hpreact\s*\.\s*(mean|sum)\(|torch\s*\.\s*(mean|sum)\(\s*hpreact)/],
  [/\bbnstdi\s*=\s*(hpreact\s*\.\s*(std|var)\(|torch\s*\.\s*(std|var)\(\s*hpreact|torch\s*\.\s*sqrt\(\s*hpreact)/]],
  show: ['bnmeani = hpreact.mean(0, keepdim=True)', 'bnstdi = hpreact.std(0, keepdim=True)'], checks: [1, 1, 2]};

// ---------- e2 · Normalize, then scale and shift (0:46:19) ----------
// Idea: subtract each neuron's mean and divide by its std: every neuron is now exactly unit Gaussian on this batch.
// Only at the start: a gain (ones) and a bias (zeros) let backprop move and scale it back. A bias before the batchnorm
// does nothing, since the mean takes it out again.
// Quote: "scaling them by some gain and offsetting them by some bias" (0:46:09);
// "whatever bias you add here is going to get subtracted right here" (1:01:56).
// Picture: 8 neurons as 8 lanes of 32 ticks. The third line slides each lane to 0, then squeezes it to std 1; a ghost
// of the start stays. Right: all 200 neurons in one histogram; red where tanh is flat (|x| > 2.65, |h| > 0.99).
// Moves: M31 (one move, then another), M29 (the ghost), M26 (yellow mean, green std), M28 (gain and bias change the
// histogram and the flat share: "trigger happy" neurons). Controls: bngain, bnbias, and "+ b1".
STEPVIS['4:e2'] = n => {
  const C_ = Q2_C, E = Q2_D.e || {hp: [], mean: [], std: [], b1: [], all: {h: [], std: 1}, xhat: [], allb1: []}, NL = 8, WH = SP.WHITE;
  const GAINS = [1, 0.5, 2, 3], BIAS = [0, 1, -1], FLAT = 2.65;
  const P = stepPanel(['bngain = ones', 'bnbias = zeros', '− mean, / std'], 'Point at a lane to read it.', k => pl.go(k));
  P.zero = true;
  const T = Q1_T(P), src = Q2_map(P);
  let gi = 0, bi = 0, b1on = false;
  const heads = Q2_heads(P, [
    [['hpreact', C_.B]],
    [['bngain = torch.ones((1, n_hidden))', C_.W]],
    [['bnbias = torch.zeros((1, n_hidden))', C_.W]],
    [['hpreact = bngain * (hpreact - ', C_.W], ['bnmeani', C_.Y], [') / ', C_.W], ['bnstdi', C_.N], [' + bnbias', C_.W]]]);
  // left: 8 neurons as lanes, values -5..5, dots, and a brace for the 200
  const LX0 = -6.15, LX1 = 0.45, lx = v => LX0 + (Math.max(-5, Math.min(5, v)) + 5) / 10 * (LX1 - LX0), ly = i => 2.6 - i * 0.58, lanesG = P.group(), lb = ly(NL) - 0.05;
  P.el('line', {x1: lx(0), x2: lx(0), y1: -2.95, y2: -lb, stroke: C_.D, 'stroke-width': 0.02, 'stroke-dasharray': '0.06 0.06'}, lanesG);
  [-1, 1].forEach(v => P.el('line', {x1: lx(v), x2: lx(v), y1: -2.95, y2: -lb, stroke: C_.K, 'stroke-width': 0.02, 'stroke-dasharray': '0.04 0.08'}, lanesG));
  [-4, -2, 0, 2, 4].forEach(v => T(String(v).replace('-', '−'), lx(v), lb - 0.28, 24, C_.G, 'middle', lanesG));
  const lanes = [...Array(NL)].map((_, i) => {
    const g = P.el('g', {}, lanesG); g.dataset.l = i;
    P.el('line', {x1: LX0, x2: LX1, y1: -ly(i), y2: -ly(i), stroke: C_.K, 'stroke-width': 0.02}, g);
    T(String(i), LX0 - 0.2, ly(i), 24, C_.G, 'end', g);
    const ghost = [...Array(32)].map(() => P.el('line', {stroke: C_.D, 'stroke-width': 0.02, opacity: 0}, g));
    const ticks = [...Array(32)].map(() => P.el('line', {stroke: C_.B, 'stroke-width': 0.025, opacity: 0.8}, g));
    const mk = P.el('line', {stroke: C_.Y, 'stroke-width': 0.05}, g), sd = P.el('line', {stroke: C_.N, 'stroke-width': 0.05, opacity: 0}, g);
    const hit = Q2_rect(P, LX0, ly(i) + 0.28, LX1 - LX0, 0.56, {fill: 'transparent'}, g); hit.dataset.l = i;
    return {ghost, ticks, mk, sd};
  });
  SP.vdots(P, lx(0), ly(NL), lanesG);
  SP.brace(P, LX1 + 0.12, lb + 0.2, LX1 + 0.12, ly(0) + 0.28, '200', {parent: lanesG, fs: 28, depth: 0.14, gap: 0.14, anchor: 'start'});
  T('neurons', LX1 + 0.4, (lb + 0.2 + ly(0) + 0.28) / 2 - 0.3, 24, WH, 'start', lanesG);
  // right: bngain and bnbias, one bracket row each: empty, then entries
  const gb = P.group(), Row = (name, y, par) => { T(name, 0, y + 0.55, 32, WH, 'start', par); const M = SP.matrix(P, [''], ['', '', '', '', null, ''], {parent: par, pitch: 0.5, colw: 0.56, fs: 32, fmt: v => String(v)}); SP.to(M.g, 0, y); return M; };
  const gM = Row('bngain', 1.0, gb), bM = Row('bnbias', -0.5, gb);
  const sz = [1.0, -0.5].map(y => T('1 × 200', gM.W + 0.2, y, 32, C_.G, 'start', gb));
  // then all 200 neurons, 72 bins on -6..6, red where tanh is flat. It enters when the lanes are done.
  const HX0 = 2.75, HX1 = 6.8, HB = -2.55, HH = 2.3, hx = v => HX0 + (v + 6) / 12 * (HX1 - HX0), BW = (HX1 - HX0) / 72, hg = P.group();
  [-1, 1].forEach(s => Q2_rect(P, s < 0 ? HX0 : hx(FLAT), HB + HH + 0.4, hx(-FLAT) - HX0, HH + 0.4, {fill: C_.R, 'fill-opacity': 0.08}, hg));
  const hB = [...Array(72)].map((_, i) => { const c = -6 + (i + 0.5) / 6; return Q2_rect(P, HX0 + i * BW + 0.004, HB, BW - 0.008, 0, {fill: Math.abs(c) > FLAT ? C_.R : C_.B, 'fill-opacity': 0.85}, hg); });
  P.el('line', {x1: HX0, x2: HX1, y1: -HB, y2: -HB, stroke: C_.D, 'stroke-width': 0.02}, hg);
  [-6, -3, 0, 3, 6].forEach(v => T(String(v).replace('-', '−'), hx(v), HB - 0.26, 24, C_.G, 'middle', hg));
  T('all 200 neurons', HX0, HB + HH + 0.62, 26, C_.G, 'start', hg); T('tanh flat', HX1, HB + HH + 0.62, 26, C_.R, 'end', hg);
  const stdT = T('', HX0, HB - 0.72, 32, C_.B, 'start', hg), satT = T('', HX1, HB - 0.72, 32, C_.R, 'end', hg);
  const ovT = [HX0 + 0.05, HX1 - 0.05].map((x, i) => T('', x, HB + HH + 0.12, 24, C_.R, i ? 'end' : 'start', hg));
  const xhatTot = (E.xhat || []).reduce((a, b) => a + b, 0) || 1, PEAK = Math.max(...(E.xhat || [1]), 1);
  // the xhat histogram after gain g and bias b: each bin moves to g * c + b
  // (a bin's count spreads over the bins its moved interval covers, so a gain of 2 leaves no gaps)
  const moved = (g, b) => {
    const o = Array(72).fill(0); let flat = 0, L = 0, R = 0;   // L, R: the values beyond -6 and 6, counted, not piled on the end bars
    (E.xhat || []).forEach((v, i) => {
      const c = g * (-6 + (i + 0.5) / 6) + b, a0 = (g * (-6 + i / 6) + b + 6) * 6, a1 = (g * (-6 + (i + 1) / 6) + b + 6) * 6;
      if (Math.abs(c) > FLAT) flat += v;
      for (let q = Math.floor(a0); q < a1; q++) { const w = v * (Math.min(a1, q + 1) - Math.max(a0, q)) / (a1 - a0); if (q < 0) L += w; else if (q > 71) R += w; else o[q] += w; }
    });
    return {h: o, flat: flat / xhatTot, L, R};
  };
  const flatOf = h => { const tot = h.reduce((a, b) => a + b, 0) || 1; return h.reduce((a, v, i) => a + (Math.abs(-6 + (i + 0.5) / 6) > FLAT ? v : 0), 0) / tot; };
  function frame(k, mv, t) {
    const at = Q1_A(k, mv, t), g = GAINS[gi], b = BIAS[bi], bo = b1on ? 1 : 0;
    Q1_head(heads, k, mv, t);
    // one move, a hold, then the other: subtract the mean; divide by the std. Gain and bias apply after.
    const ea = at(3, 0), eb = at(3, 1), ec = k >= 3 && (mv >= 2) ? 1 : 0;
    lanes.forEach((L, i) => {
      const m = (E.mean[i] || 0) + bo * (E.b1[i] || 0), s = E.std[i] || 1;
      const pos = v => { const x = (v - ea * m) / SP.mix(1, s, eb); return ec ? g * x + b : x; };
      L.ticks.forEach((l, r) => { const v = ((E.hp[r] || [])[i] || 0) + bo * (E.b1[i] || 0), x = lx(pos(v)); Q1_seg(l, x, ly(i) - 0.17, x, ly(i) + 0.17); l.setAttribute('stroke', Math.abs(pos(v)) > FLAT && ec ? C_.R : C_.B); });
      L.ghost.forEach((l, r) => { const x = lx(((E.hp[r] || [])[i] || 0) + bo * (E.b1[i] || 0)); Q1_seg(l, x, ly(i) - 0.12, x, ly(i) + 0.12); SP.fade(l, k >= 3 ? 0.35 : 0); });
      const mx = lx(pos(m)); Q1_seg(L.mk, mx, ly(i) - 0.26, mx, ly(i) + 0.26);
      const sw = (ec ? g : 1) * (s / SP.mix(1, s, eb));
      Q1_seg(L.sd, lx(pos(m) - sw), ly(i) - 0.26, lx(pos(m) + sw), ly(i) - 0.26); SP.fade(L.sd, k >= 3 && (mv >= 1) ? 1 : 0);
    });
    // the bracket rows: empty, then entries; they move up and shrink when the histogram enters. The lanes dim then.
    const en = at(3, 2);
    SP.to(gb, SP.mix(2.3, 2.75, en), SP.mix(0, 1.72, en), SP.mix(1, 0.62, en));
    SP.dim(lanesG, en, 0.55);
    const fill = (M, b_, val, chg) => { M.set(() => val); M.dash(k === b_ && mv === 0); M.cell[0].forEach((x, c) => { if (!x) return; SP.fade(x, at(b_, 1, [c * 0.1, c * 0.1 + 0.5])); x.setAttribute('fill', chg ? C_.Y : WH); }); };
    fill(gM, 1, k >= 3 && ec ? g : 1, ec && g !== 1); fill(bM, 2, k >= 3 && ec ? b : 0, ec && b !== 0);
    SP.fade(gM.g, at(1, 0)); SP.fade(bM.g, at(2, 0));
    gb.querySelectorAll('text').forEach(x => { if (x.textContent === 'bngain') SP.fade(x, at(1, 0)); if (x.textContent === 'bnbias') SP.fade(x, at(2, 0)); });
    SP.fade(sz[0], at(1, 1)); SP.fade(sz[1], at(2, 1));
    // the histogram: hpreact (with b1, when on) morphs to the normalized values, then gain and bias move it
    SP.fade(hg, en);
    const raw = b1on ? E.allb1 : E.all.h, mv1 = moved(g, b), w2 = at(3, 3), after = mv1.h;
    hB.forEach((r, i) => Q2_bar(r, HB, HB + Math.min(HH + 0.4, SP.mix(raw[i] || 0, after[i] || 0, w2) / PEAK * HH)));
    stdT.textContent = 'std ' + SP.mix(E.all.std, g, w2).toFixed(2);
    [mv1.L, mv1.R].forEach((c, i) => { const v = Math.round(c * w2); ovT[i].textContent = v ? (i ? v + ' →' : '← ' + v) : ''; });
    satT.textContent = Q2_pct(w2 >= 1 ? mv1.flat : flatOf(raw));
    Q2_shapes(P, src, n, 'e2', ['bngain', 'bnbias'], 'reference: 8 neurons of the e1 batch');
  }
  const pl = Q1_plays(P, frame, {1: [[400, 0, 200], [700, 1]], 2: [[400, 0, 200], [700, 1]], 3: [[1200, 0, 700], [1200, 1, 700], [800, 2, 400], [1100, 3]]});
  const redraw = () => { clearTimeout(P.timer); frame(Math.max(P.at, 3), Q1_REST, 1); };
  Q2_cycle(P, GAINS.map(v => 'bngain ' + v), 0, i => { gi = i; redraw(); P.say('bngain ' + GAINS[i] + ': std <em>' + GAINS[i] + '</em>, tanh flat <em>' + Q2_pct(moved(GAINS[i], BIAS[bi]).flat) + '</em>' + (i ? '. The code starts at 1.' : '')); });
  Q2_cycle(P, BIAS.map(v => 'bnbias ' + v), 0, i => { bi = i; redraw(); P.say('bnbias ' + BIAS[i] + ': mean <em>' + BIAS[i] + '</em>, tanh flat <em>' + Q2_pct(moved(GAINS[gi], BIAS[i]).flat) + '</em>' + (i ? '. The code starts at 0.' : '')); });
  const b1B = Q2_button(P, '+ b1: off', () => {
    b1on = !b1on; b1B.textContent = '+ b1: ' + (b1on ? 'on' : 'off'); b1B.setAttribute('aria-pressed', String(b1on));
    if (P.at >= 3) pl.go(3); else pl.rest();
    P.say(b1on ? '+ b1 moves each lane. <em>− mean</em> takes it out again.' : 'No b1, as in the code.');
  });
  const read = ev => {
    const i = ev.target.dataset && ev.target.dataset.l; if (i === undefined) return;
    P.say('neuron ' + i + ': mean <em>' + Q2_f(E.mean[i]) + '</em>, std <em>' + (E.std[i] || 0).toFixed(2) + '</em>' + (P.at >= 3 ? ' → mean <em>' + BIAS[bi] + '</em>, std <em>' + GAINS[gi] + '</em>' : ''));
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  P.press(0); frame(0, Q1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['4:e2'] = {beats: [
  [/\bbngain\s*=\s*torch\s*\.\s*ones(_like)?\(/],
  [/\bbnbias\s*=\s*torch\s*\.\s*zeros(_like)?\(/],
  [/\bhpreact\s*=(?=.*\bbnmeani\b)(?=.*\bbnstdi\b)/]],
  show: ['bngain = torch.ones((1, n_hidden))', 'bnbias = torch.zeros((1, n_hidden))', 'hpreact = bngain * (hpreact - bnmeani) / bnstdi + bnbias'], checks: [1, 3, 3]};

// ---------- e3 · Calibrate the batchnorm after training (0:54:55) ----------
// Idea: batchnorm couples the examples of a batch: one example's output jitters with the other 31 (a regularizer).
// At test time there may be one example, so measure one fixed mean and std per neuron over the whole training set.
// Quote: "we are coupling these examples mathematically" (0:50:53); "we can now also forward a single example" (0:55:46).
// Picture: neuron 3 over every training row, with the batch means scattered under it; example 0 after the batchnorm
// jumps with each batch; the fixed bnmean and bnstd give it one value.
// Moves: M20 (wiggle one thing: a new batch moves the dot), M26 (yellow mean, green std). Control: "new batch".
STEPVIS['4:e3'] = n => {
  const C_ = Q2_C, D = Q2_D.e3 || {h: [], n: 1, M: 0, S: 1, x0: 0, bat: [], mb: [0, 1]}, J = (Q2_D.e || {}).j || 0;
  const BATS = [D.mb, ...D.bat];   // batch 0 is the batch of e1 and e2
  const P = stepPanel(['bnmean over Xtr', 'bnstd over Xtr'], 'Press "new batch" to draw another 31.', k => pl.go(k));
  P.zero = true;
  const T = Q1_T(P), src = Q2_map(P);
  let bi = 0, from = 0, seen = [0], opened = false;
  const heads = Q2_heads(P, [
    [['hpreact = embcat @ W1', C_.B]],
    [['bnmean = hpreact.', C_.W], ['mean(0', C_.Y], [', keepdim=True)', C_.W]],
    [['bnstd = hpreact.', C_.W], ['std(0', C_.N], [', keepdim=True)', C_.W]]]);
  // left, alone at frame 0: neuron J over all training rows, 64 bins on -6..6
  const HX0 = -6.4, HX1 = 1.9, HB = -2.3, HH = 4.2, hx = v => HX0 + (Math.max(-6, Math.min(6, v)) + 6) / 12 * (HX1 - HX0), BW = (HX1 - HX0) / 64;
  const PEAK = Math.max(...D.h, 1);
  D.h.forEach((v, i) => Q2_rect(P, HX0 + i * BW + 0.005, HB + v / PEAK * HH, BW - 0.01, v / PEAK * HH, {fill: C_.B, 'fill-opacity': 0.6}));
  P.el('line', {x1: HX0, x2: HX1, y1: -HB, y2: -HB, stroke: C_.D, 'stroke-width': 0.02});
  [-6, -3, 0, 3, 6].forEach(v => T(String(v).replace('-', '−'), hx(v), HB - 0.55, 24, C_.G, 'middle'));
  T('neuron ' + J + ', all ' + D.n.toLocaleString('en') + ' training rows', HX0, HB + HH + 0.38, 28, C_.G, 'start');
  // the batch means, as ticks under the axis; the current batch is white, with its numbers as its tag
  const bTicks = BATS.map(([m]) => P.el('line', {x1: hx(m), x2: hx(m), y1: -(HB - 0.08), y2: -(HB - 0.28), stroke: C_.D, 'stroke-width': 0.025, opacity: 0}));
  const cur = P.el('line', {stroke: C_.W, 'stroke-width': 0.05}), curT = T('', 0, HB - 0.98, 28, C_.W, 'middle');
  const mLine = P.el('line', {stroke: C_.Y, 'stroke-width': 0.05});
  const sBar = P.el('line', {stroke: C_.N, 'stroke-width': 0.06}), sEnds = [0, 1].map(() => P.el('line', {stroke: C_.N, 'stroke-width': 0.04}));
  // right: example 0 after the batchnorm, on a zoomed number line. It enters as an empty axis when the first new batch comes.
  const vals = BATS.map(([m, s]) => (D.x0 - m) / s), fixed = (D.x0 - D.M) / D.S;
  const lo = Math.floor(Math.min(...vals, fixed) * 10 - 1) / 10, hi = Math.ceil(Math.max(...vals, fixed) * 10 + 1) / 10;
  const ZX0 = 2.75, ZX1 = 6.65, ZY = 1.35, zx = v => ZX0 + (v - lo) / (hi - lo) * (ZX1 - ZX0), zG = P.group();
  T('example 0 after the batchnorm', ZX0, 2.65, 26, C_.G, 'start', zG);
  T('zoomed in', ZX1, 2.25, 24, C_.D, 'end', zG);
  P.el('line', {x1: ZX0, x2: ZX1, y1: -ZY, y2: -ZY, stroke: C_.D, 'stroke-width': 0.02}, zG);
  [lo, (lo + hi) / 2, hi].forEach(v => T(Q2_f(v), zx(v), ZY - 0.3, 24, C_.G, 'middle', zG));
  const past = P.el('g', {}, zG), dot = P.el('circle', {r: 0.11, fill: C_.W}, zG), dotT = T('', 0, ZY + 0.42, 28, C_.W, 'middle', zG);
  const fix = P.el('circle', {r: 0.12, fill: C_.Y, stroke: C_.N, 'stroke-width': 0.05}), fixT = T('', 0, ZY - 0.78, 28, C_.Y, 'middle');
  // the numbers: the fixed values of the code
  const mT = T('', ZX0, -0.45, 38, C_.Y), sT = T('', ZX0, -1.2, 38, C_.N);
  function frame(k, mv, t, jv) {
    const at = Q1_A(k, mv, t);
    // step 1: the jitter: batches 1 to 4 come by, one move each, and example 0 jumps
    if (k === 1 && mv === 0) { bi = 0; from = 0; seen = [0]; opened = false; }
    if (k === 1 && mv >= 1 && mv <= 4) { from = mv - 1; bi = mv; if (!seen.includes(bi)) seen.push(bi); opened = true; jv = SP.part([0, 1], t); }
    if (k === 0 && mv === Q1_REST && jv === undefined && !opened) { bi = 0; from = 0; seen = [0]; }
    const J1 = jv === undefined ? 1 : jv, [m, s] = BATS[bi];
    Q1_head(heads, k, mv, t);
    bTicks.forEach((l, i) => SP.fade(l, seen.includes(i) ? 0.9 : 0));
    const xm = hx(SP.mix(BATS[from][0], m, J1));
    Q1_seg(cur, xm, HB - 0.05, xm, HB - 0.32);
    const zOn = k >= 1 || opened ? (k === 1 ? at(1, 0) : 1) : 0;
    SP.fade(zG, zOn); SP.fade(cur, k >= 1 || opened ? 1 : 0.5);
    curT.setAttribute('x', Math.max(HX0 + 1.8, Math.min(HX1 - 1.8, xm))); curT.textContent = 'batch ' + bi + ': mean ' + Q2_f(m) + ', std ' + s.toFixed(2);
    const e1 = at(1, 5);
    Q1_seg(mLine, hx(D.M), HB, hx(D.M), HB + (HH + 0.1) * e1); SP.fade(mLine, e1 > 0 ? 1 : 0);
    const e2 = at(2, 0), by = HB + HH * 0.55;
    Q1_seg(sBar, hx(D.M - D.S * e2), by, hx(D.M + D.S * e2), by); SP.fade(sBar, e2 > 0 ? 1 : 0);
    sEnds.forEach((l, i) => { const x = hx(D.M + (i ? 1 : -1) * D.S * e2); Q1_seg(l, x, by - 0.15, x, by + 0.15); SP.fade(l, e2 > 0 ? 1 : 0); });
    // example 0: one value per batch (it jumps), one fixed value with bnmean and bnstd
    past.textContent = '';
    seen.forEach(i => { if (i !== bi) P.el('circle', {cx: zx(vals[i]), cy: -ZY, r: 0.06, fill: C_.D}, past); });
    const xv = zx(SP.mix(vals[from], vals[bi], J1));
    dot.setAttribute('cx', xv); dot.setAttribute('cy', -ZY); dotT.setAttribute('x', xv); dotT.textContent = Q2_f(vals[bi]);
    const ef = at(2, 1);
    fix.setAttribute('cx', zx(fixed)); fix.setAttribute('cy', -ZY); SP.fade(fix, ef);
    fixT.setAttribute('x', zx(fixed)); fixT.textContent = 'fixed ' + Q2_f(fixed); SP.fade(fixT, ef);
    mT.textContent = 'bnmean ' + Q2_f(D.M, 3); SP.fade(mT, at(1, 6));
    sT.textContent = 'bnstd ' + D.S.toFixed(3); SP.fade(sT, at(2, 2));
    Q2_shapes(P, src, n, 'e3', ['bnmean', 'bnstd'], 'reference: init weights, neuron ' + J);
  }
  const pl = Q1_plays(P, frame, {1: [[500, 0, 300], [650, 1, 350], [650, 2, 350], [650, 3, 350], [650, 4, 1000], [800, 5, 700], [500, 6]], 2: [[800, 0, 500], [800, 1, 500], [500, 2]]});
  Q2_button(P, 'new batch', () => {
    from = bi; bi = bi % (BATS.length - 1) + 1; if (!seen.includes(bi)) seen.push(bi); opened = true;
    const k = P.at; P.tween(700, t => frame(k, Q1_REST, 1, SP.smooth(t)));
    P.say('Batch ' + bi + ': example 0 → <em>' + Q2_f(vals[bi]) + '</em>' + (P.at >= 2 ? '; with bnmean and bnstd → <em>' + Q2_f(fixed) + '</em>' : ''));
  });
  P.press(0); frame(0, Q1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['4:e3'] = {beats: [
  [/\bbnmean\s*=\s*(hpreact\s*\.\s*(mean|sum)\(|torch\s*\.\s*(mean|sum)\(\s*hpreact)/],
  [/\bbnstd\s*=\s*(hpreact\s*\.\s*(std|var)\(|torch\s*\.\s*(std|var)\(\s*hpreact|torch\s*\.\s*sqrt\(\s*hpreact)/]],
  show: ['bnmean = hpreact.mean(0, keepdim=True)', 'bnstd = hpreact.std(0, keepdim=True)'], checks: [1, 2, 2]};

// ---------- e4 · Running mean and std, on the side (0:57:37) ----------
// Idea: nobody wants a second stage after training. So keep a running mean and std during training: 0.999 of the old
// value plus 0.001 of this batch's value. The update is outside backprop, so it builds no graph.
// Quote: "this update is outside and on the side of the gradient based optimization" (0:58:36).
// Picture: neuron 3's batch mean and batch std over 3000 steps as grey dots that jump; the running value settles
// through them, onto the ghost of e3's calibrated value. A side branch shows the update outside the backward pass.
// Moves: M29 (the ghost line of e3), M28 (the momentum: 0.001 settles slowly, 0.1 thrashes). Control: momentum.
STEPVIS['4:e4'] = n => {
  const C_ = Q2_C, D = Q2_D.e4 || {T: 1, m: {c: 0, sc: 1, b: ''}, s: {c: 1, sc: 1, b: ''}}, E3 = Q2_D.e3 || {M: 0, S: 1}, J = (Q2_D.e || {}).j || 0, WH = SP.WHITE;
  const MOS = [0.001, 0.01, 0.1];
  const P = stepPanel(['with torch.no_grad()', 'bnmean_running', 'bnstd_running'], 'Press the momentum to change it.', k => pl.go(k));
  P.zero = true;
  const T = Q1_T(P), src = Q2_map(P);
  let mi = 0;
  const heads = Q2_heads(P, [
    [['bnmean_running = zeros, bnstd_running = ones', C_.D]],
    [['with torch.no_grad():', C_.W]],
    [['bnmean_running = ', C_.Y], ['0.999', C_.W], [' * bnmean_running + ', C_.Y], ['0.001', C_.W], [' * bnmeani', C_.Y]],
    [['bnstd_running = ', C_.N], ['0.999', C_.W], [' * bnstd_running + ', C_.N], ['0.001', C_.W], [' * bnstdi', C_.N]]]);
  const dec = q => { const b = atob(q.b || ''), o = []; for (let i = 0; i < b.length; i++) { const c = b.charCodeAt(i); o.push(q.c + (c > 127 ? c - 256 : c) * q.sc); } return o; };
  const SER = [dec(D.m), dec(D.s)], START = [0, 1], CAL = [E3.M, E3.S], COL = [C_.Y, C_.N], T_ = SER[0].length || 1;
  // two charts: the batch mean (top) and the batch std (bottom), steps 0..T
  const X0 = -6.4, X1 = 1.5, sx = i => X0 + i / T_ * (X1 - X0), BOX = [[0.75, 2.5], [-2.95, -1.0]], chG = P.group();
  const charts = [0, 1].map(c => {
    const ys = SER[c], lo = Math.min(START[c], ...ys), hi = Math.max(START[c], ...ys), [Y0, Y1] = BOX[c], sy = v => Y0 + (v - lo) / (hi - lo) * (Y1 - Y0);
    P.el('line', {x1: X0, x2: X1, y1: -Y0, y2: -Y0, stroke: C_.D, 'stroke-width': 0.02}, chG);
    let d = ''; ys.forEach((v, i) => { d += 'M' + sx(i).toFixed(3) + ' ' + (-sy(v)).toFixed(3) + 'h0.001'; });
    P.el('path', {d, stroke: C_.D, 'stroke-width': 0.04, 'stroke-linecap': 'round', fill: 'none', opacity: 0.55}, chG);
    P.el('line', {x1: X0, x2: X1, y1: -sy(CAL[c]), y2: -sy(CAL[c]), stroke: C_.W, 'stroke-dasharray': '0.1 0.08', 'stroke-width': 0.025, opacity: 0.7}, chG);
    T('e3: ' + CAL[c].toFixed(2), X1 + 0.08, sy(CAL[c]), 24, C_.W, 'start', chG);
    const run = P.el('path', {fill: 'none', stroke: COL[c], 'stroke-width': 0.05}, chG), head = P.el('circle', {r: 0.08, fill: COL[c]}, chG), tag = T('', 0, 0, 30, COL[c], 'middle', chG);
    T(c ? 'batch std, neuron ' + J : 'batch mean, neuron ' + J, X0, Y1 + 0.28, 26, C_.G, 'start', chG);
    return {sy, run, head, tag};
  });
  [0, 1500].forEach(s => T(String(s), sx(s), BOX[1][0] - 0.28, 24, C_.G, 'middle', chG));
  T(T_ + ' steps', X1, BOX[1][0] - 0.28, 24, C_.G, 'end', chG);
  // right: boxes and arrows. bnmeani goes through norm to the loss, and the gradient comes back in red.
  const CX = 3.4, BY = [2.45, 1.0, -0.45], BW = [1.5, 0.9, 0.9], fl = P.group();
  const box = (s, x, y, w, c, par, fs) => { const g = P.el('g', {}, par); SP.rect(P, x - w / 2, y + 0.3, w, 0.6, {fill: 'none', stroke: c, 'stroke-width': 0.03, rx: 0.04}, g); T(s, x, y, fs || 30, c, 'middle', g); return g; };
  ['bnmeani', 'norm', 'loss'].forEach((s, i) => box(s, CX, BY[i], BW[i], i === 0 ? C_.Y : i === 2 ? C_.R : WH, fl));
  [0, 1].forEach(i => Q1_arrow(P, CX, BY[i] - 0.32, CX, BY[i + 1] + 0.32, WH, fl));
  P.el('line', {x1: CX + 0.45, x2: CX + 0.62, y1: -BY[2], y2: -BY[2], stroke: C_.R, 'stroke-width': 0.03}, fl);
  Q1_arrow(P, CX + 0.62, BY[2], CX + 0.62, BY[0] - 0.32, C_.R, fl);
  T('backward', CX + 0.72, 0.0, 26, C_.R, 'start', fl);
  // the side branch: a yellow dashed arrow to bnmean_running, with one word
  const side = P.group(); P.el('line', {x1: CX + 0.77, x2: 5.6, y1: -BY[0], y2: -BY[0], stroke: C_.Y, 'stroke-width': 0.03, 'stroke-dasharray': '0.09 0.07'}, side);
  Q1_arrow(P, 5.6, BY[0], 5.6, 1.33, C_.Y, side, true);
  const nog = T('no_grad', 4.9, BY[0] + 0.28, 26, C_.Y, 'middle');
  const rb = box('bnmean_running', 5.6, 1.0, 2.52, C_.Y, null, 28);
  const momT = T('', 2.65, -1.5, 34, WH);
  const runOf = (c, mo) => { const o = [START[c]]; let a = START[c]; SER[c].forEach(v => { a = (1 - mo) * a + mo * v; o.push(a); }); return o; };
  let RUN = [runOf(0, MOS[0]), runOf(1, MOS[0])];
  function frame(k, mv, t) {
    const at = Q1_A(k, mv, t);
    Q1_head(heads, k, mv, t);
    // step 1: the charts dim while the branch builds; steps 2 and 3 bring them back and dim the branch
    const d1 = at(1, 0), back = at(2, 0, [0, 0.25]);
    SP.fade(chG, SP.mix(SP.mix(1, 0.3, d1), 1, back));
    const dd = SP.mix(1, 0.45, back);
    SP.fade(fl, dd); SP.fade(side, at(1, 1) * dd); SP.fade(nog, at(1, 3) * dd); SP.fade(rb, at(1, 2) * dd);
    [0, 1].forEach(c => {
      const C = charts[c], e = at(c + 2, 0), upto = Math.round(e * T_), r = RUN[c];
      let d = ''; for (let i = 0; i <= upto; i += 5) d += (d ? 'L' : 'M') + sx(i).toFixed(3) + ' ' + (-C.sy(r[i])).toFixed(3);
      const on = k >= c + 2;
      C.run.setAttribute('d', d); SP.fade(C.run, on ? 1 : 0);
      C.head.setAttribute('cx', sx(upto)); C.head.setAttribute('cy', -C.sy(r[upto])); SP.fade(C.head, on ? 1 : 0);
      // the live number sits on the head dot
      C.tag.textContent = r[upto].toFixed(2); C.tag.setAttribute('x', Math.min(sx(upto) + 0.1, X1 - 0.35)); C.tag.setAttribute('y', -(C.sy(r[upto]) + (r[upto] >= CAL[c] ? 0.32 : -0.32))); SP.fade(C.tag, on ? 1 : 0);
    });
    momT.textContent = 'momentum ' + MOS[mi]; SP.fade(momT, k >= 2 ? 1 : 0.3);
    Q2_shapes(P, src, n, 'e4', ['bnmean_running', 'bnstd_running'], 'reference: init weights, 3000 batches');
  }
  const pl = Q1_plays(P, frame, {1: [[500, 0, 300], [700, 1, 300], [500, 2, 300], [500, 3]], 2: [[2400, 0]], 3: [[2400, 0]]});
  Q2_cycle(P, MOS.map(m => 'momentum ' + m), 0, i => {
    mi = i; RUN = [runOf(0, MOS[i]), runOf(1, MOS[i])];
    clearTimeout(P.timer); frame(Math.max(P.at, 3), Q1_REST, 1);
    P.say('momentum ' + MOS[i] + ': mean ends at <em>' + RUN[0][T_].toFixed(3) + '</em>, e3 says ' + E3.M.toFixed(3) + (i ? '. The code uses 0.001.' : ''));
  });
  P.press(0); frame(0, Q1_REST, 1);
  LIVE_UPD.push(() => pl.rest());
  return P.box;
};
UNLOCK['4:e4'] = {beats: [
  [/\bwith\s+torch\s*\.\s*no_grad\(|\.detach\(/],
  [/\bbnmean_running\s*[-+*]?=.*\bbnmeani\b|\bbnmean_running\s*\.\s*mul_\(/],
  [/\bbnstd_running\s*[-+*]?=.*\bbnstdi\b|\bbnstd_running\s*\.\s*mul_\(/]],
  show: ['with torch.no_grad():', 'bnmean_running = 0.999 * bnmean_running + 0.001 * bnmeani', 'bnstd_running = 0.999 * bnstd_running + 0.001 * bnstdi'], checks: [2, 3, 1]};

// ---------- g1 · A BatchNorm1d after every Linear (1:46:26) ----------
// Idea: put a BatchNorm after each Linear, before each Tanh. Then every layer's activations look right whatever the
// gain of the Linear weights. The Linear needs no bias (the batchnorm subtracts it and adds its own). The last layer is
// now a BatchNorm, so its gamma makes the output less confident.
// Quote: "significantly more robust to the gain of these linear layers" (1:51:08).
// Picture: the tanh histograms of the 5 layers, without batchnorm (f7) and with it, under one gain: the top row shrinks
// or saturates as the gain moves; the bottom row stays at std 0.64 and about 3% at ±1. Under them the 17 layers as
// bricks; the first and the last block arrive with their lines; gamma × 0.1 shrinks the 27 logits.
// Moves: M32 (play both and compare), M28 (a what-if gain; the code has gain 1), M24 (the brick row lights up).
STEPVIS['4:g1'] = n => {
  const C_ = Q2_C, D = Q2_D.g1 || {gains: ['0.2', '1', '5/3', '3'], no: [[], [], [], []], bn: [[], [], [], []], lg0: [], y0: 0, loss: [0, 0]}, WH = SP.WHITE;
  const P = stepPanel(['first block', 'last block', 'gamma *= 0.1'], 'Point at a histogram to read it.', k => { wv = 0; pl.go(k); });
  P.zero = true;
  const T = Q1_T(P), src = Q2_map(P, [['Linear', 'learned'], ['BatchNorm1d', 'recipe'], ['Tanh', 'recipe']], 'BatchNorm1d');
  let gi = 1, ownN = null, wv = 0;   // wv: 0 the bricks and logits; 1 the what-if view, opened by the gain control
  const heads = Q2_heads(P, [
    [['layers = [', C_.W]],
    [['Linear(', C_.W], ['30', C_.B], [', 100, bias=False), ', C_.W], ['BatchNorm1d', C_.Y], ['(100), Tanh()', C_.W]],
    [['Linear(100, ', C_.W], ['27', C_.B], [', bias=False), ', C_.W], ['BatchNorm1d', C_.Y], ['(27)', C_.W]],
    [['layers[-1].', C_.W], ['gamma', C_.Y], [' *= 0.1', C_.W]]]);
  // the 17 layers as bricks: [L B T] x 5, then [L B]. Dashed until their line is typed.
  const kinds = [...Array(5)].flatMap(() => ['L', 'B', 'T']).concat(['L', 'B']), BH = 0.62, BWd = 0.58, brG = P.group();
  let x = -6.05; const bricks = kinds.map((kd, i) => {
    const c = kd === 'B' ? C_.Y : kd === 'L' ? C_.B : C_.W, r = Q2_rect(P, x, BH / 2, BWd, BH, {fill: c, 'fill-opacity': 0.25, stroke: c, 'stroke-width': 0.03}, brG), t = T(kd, x + BWd / 2, 0, 28, WH, 'middle', brG);
    const b = {r, t, blk: Math.floor(i / 3), x}; x += BWd + 0.06 + (i % 3 === 2 ? 0.18 : 0); return b;
  });
  const BE = i => bricks[i].x + BWd;
  const b1 = SP.brace(P, BE(2), BH / 2 + 0.08, bricks[0].x, BH / 2 + 0.08, 'Linear, BatchNorm1d, Tanh', {parent: brG, fs: 28, depth: 0.14, gap: 0.2, anchor: 'start'});
  b1.words.setAttribute('x', bricks[0].x);
  const b2 = SP.brace(P, BE(16), BH / 2 + 0.08, bricks[15].x, BH / 2 + 0.08, 'Linear, BatchNorm1d', {parent: brG, fs: 28, depth: 0.14, gap: 0.2, anchor: 'end'});
  b2.words.setAttribute('x', BE(16));
  const gamT = T('γ × 0.1', BE(16), -BH / 2 - 0.3, 30, C_.Y, 'end', brG);
  // the 27 logits at their true size come with the last block; gamma shrinks them, in a list of 7 rows and dots
  const allG = P.group(), all = Q1_cells27(P, allG, -5.4, 0.4, 0, 0.34, 'g'), allN = T('logits[0]', -5.5, 0, 28, C_.B, 'end', allG);
  allN.setAttribute('x', 5.5); allN.setAttribute('text-anchor', 'start');
  const lgG = P.group(), L = Q1_list(P, Q1_rows([D.y0], 5), {parent: lgG, pitch: 0.42, colw: 1.2, fs: 28, d: 2, bw: 1.5, scale: 1.5 / 3.2, hot: D.y0}); SP.to(L.g, -3.9, 0.85);
  const lossT = T('', 2.5, -0.5, 64, C_.R), lossW = T('', 3.5, -3.25, 30, C_.R, 'start');
  // the what-if view: two rows of 5 small histograms of the tanh outputs, 40 bins on -1..1, the end bins red
  const HW = 2.3, HG = 2.62, hx = i => -6.4 + i * HG, ROW = [{b: 1.25, h: 1.2, lab: 2.78}, {b: -1.05, h: 1.2, lab: 0.48}], wg = P.group();
  T('Linear → Tanh', -6.4, ROW[0].lab, 26, C_.G, 'start', wg);
  const r2 = T('', -6.4, ROW[1].lab, 26, C_.G, 'start', wg); [['Linear → ', C_.G], ['BatchNorm1d', C_.Y], [' → Tanh', C_.G]].forEach(([s, c]) => { sv('tspan', {fill: c}, r2).textContent = s; });
  const rows = ROW.map((R, ri) => [...Array(5)].map((_, i) => {
    const g = P.el('g', {}, wg);
    P.el('line', {x1: hx(i), x2: hx(i) + HW, y1: -R.b, y2: -R.b, stroke: C_.D, 'stroke-width': 0.02}, g);
    const bars = [...Array(40)].map((_, b) => { const r = Q2_rect(P, hx(i) + b * HW / 40 + 0.004, R.b, HW / 40 - 0.008, 0, {fill: b === 0 || b === 39 ? C_.R : C_.B, 'fill-opacity': 0.85}, g); r.dataset.h = ri + ':' + i; return r; });
    const hit = Q2_rect(P, hx(i), R.b + R.h, HW, R.h, {fill: 'transparent'}, g); hit.dataset.h = ri + ':' + i;
    const sT = T('', hx(i), R.b - 0.24, 24, C_.G, 'start', g), fT = T('', hx(i) + HW, R.b - 0.24, 24, C_.R, 'end', g);
    if (ri === 0) T('tanh ' + (i + 1), hx(i) + HW, R.b + R.h + 0.1, 22, C_.G, 'end', g);
    return {g, bars, sT, fT};
  }));
  // the update:data ratio (log10) of the 6 Linear weights after one step at lr 0.1, with batchnorm: the gain moves it
  const UX0 = -3.4, UX1 = 1.9, UY = -3.4, ux = v => UX0 + (Math.max(-4, Math.min(-1, v)) + 4) / 3 * (UX1 - UX0);
  const udG = P.el('g', {}, wg);
  T('update:data', -6.4, UY, 26, C_.Y, 'start', udG);
  P.el('line', {x1: UX0, x2: UX1, y1: -UY, y2: -UY, stroke: C_.D, 'stroke-width': 0.02}, udG);
  P.el('line', {x1: ux(-3), x2: ux(-3), y1: -(UY + 0.3), y2: -(UY - 0.12), stroke: C_.W, 'stroke-width': 0.02, 'stroke-dasharray': '0.05 0.04'}, udG);
  [-3].forEach(v => T('−' + -v, ux(v) + 0.1, UY + 0.24, 24, WH, 'start', udG));
  const udT = [...Array(6)].map(() => P.el('line', {stroke: C_.Y, 'stroke-width': 0.045}, udG));
  const norm = a => { const m = Math.max(...a, 1); return a.map(v => v / m); };
  function frame(k, mv, t) {
    const at = Q1_A(k, mv, t), side = at(3, 0), w = wv;
    Q1_head(heads, k, mv, t);
    bricks.forEach(B => { const given = B.blk >= 1 && B.blk <= 4, o = given ? 1 : B.blk === 0 ? at(1, 0) : at(2, 0);
      SP.fade(B.r, 0.3 + 0.7 * o); B.r.setAttribute('stroke-dasharray', o < 1 ? '0.05 0.04' : 'none'); B.r.setAttribute('fill-opacity', 0.25 * o); SP.fade(B.t, 0.3 + 0.7 * o); });
    const a = at(1, 1), c = at(2, 1); SP.fade(b1.path, a); SP.fade(b1.words, a); SP.fade(b2.path, c); SP.fade(b2.words, c);
    SP.fade(gamT, at(3, 2));
    // the bricks: large; aside in step 3; a small dim row in the what-if view
    const bs = SP.mix(SP.mix(1, 0.6, side), 0.42, w), bx = SP.mix(SP.mix(0, -2.75, side), -3.9, w) , by = SP.mix(SP.mix(1.2, 2.55, side), -2.35, w);
    SP.to(brG, bx, by, bs); SP.fade(brG, SP.mix(SP.mix(1, 0.6, side), 0.45, w));
    b1.g.setAttribute('visibility', side > 0.5 || w > 0 ? 'hidden' : 'visible'); b2.g.setAttribute('visibility', side > 0.5 || w > 0 ? 'hidden' : 'visible');
    // gamma scales the logits; the numbers count down in place
    const eg = at(3, 2), sc = SP.mix(1, 0.1, eg), cur = id => (D.lg0[id] || 0) * sc;
    all.set(cur, D.y0, 3);
    SP.fade(allG, k < 2 ? 0 : SP.mix(SP.mix(at(2, 2), 0.32, at(3, 1)), 0.5, w));
    SP.to(allG, SP.mix(SP.mix(0, 0, side), 2.05, w), SP.mix(SP.mix(-0.9, 1.72, side), -2.35, w), SP.mix(SP.mix(1, 1, side), 0.4, w));
    L.setV(cur); SP.fade(lgG, k >= 3 ? at(3, 1) * (1 - w) : 0);
    const lv = k >= 3 ? SP.mix(D.loss[0], D.loss[1], eg) : D.loss[0];
    lossT.textContent = lv.toFixed(2); SP.fade(lossT, k >= 2 ? at(2, 2) * (1 - w) : 0);
    lossT.setAttribute('x', 2.5); lossT.setAttribute('y', k >= 3 ? 0.2 : 2.3);
    lossW.textContent = 'loss ' + lv.toFixed(2); SP.fade(lossW, k >= 2 ? w : 0);
    // the what-if view
    SP.fade(wg, w); wg.style.pointerEvents = w > 0.5 ? 'auto' : 'none';
    [D.no[gi] || [], D.bn[gi] || []].forEach((Li, ri) => rows[ri].forEach((H, i) => {
      const s = Li[i] || {h: [], std: 0, sat: 0}, nh = norm(s.h);
      H.bars.forEach((r, b) => Q2_bar(r, ROW[ri].b, ROW[ri].b + (nh[b] || 0) * ROW[ri].h));
      H.sT.textContent = 'std ' + s.std.toFixed(2); H.fT.textContent = Q2_pct(s.sat); H.fT.setAttribute('fill', s.sat > 0.05 ? C_.R : C_.G);
    }));
    udT.forEach((l, i) => { const v = ((D.ud || [])[gi] || [])[i], xx = ux(v === undefined ? -3 : v); Q1_seg(l, xx, UY - 0.12, xx, UY + 0.12); });
    src.textContent = ownN === null ? 'reference: one batch of 32, gain ' + D.gains[gi] : 'your layers: ' + ownN + (ownN === 17 ? '' : ', the check wants 17');
    src.setAttribute('fill', ownN !== null && ownN !== 17 ? C_.R : C_.G);
  }
  function own() { const x = Q2_run(n, 'g1') && ownName(n, 'g1', 'layers'), m = x && String(x[1]).match(/^list of (\d+)/); ownN = m ? +m[1] : null; }
  const pl = Q1_plays(P, frame, {1: [[600, 0, 300], [400, 1]], 2: [[600, 0, 300], [400, 1, 400], [600, 2]], 3: [[800, 0, 300], [800, 1, 600], [1100, 2]]});
  Q2_cycle(P, D.gains.map(s => 'what if gain ' + s), 1, i => {
    gi = i; const k = Math.max(P.at, 1), w0 = wv;
    P.tween(700, t => { wv = SP.mix(w0, 1, SP.smooth(t)); frame(k, Q1_REST, 1); });
    const a = D.no[i][4] || {std: 0}, b = D.bn[i][4] || {std: 0}, u = (D.ud || [])[i] || [0];
    P.say('gain ' + D.gains[i] + ', tanh 5: without <em>std ' + a.std.toFixed(2) + '</em>, with batchnorm <em>std ' + b.std.toFixed(2) + '</em>; update:data <em>' + Q2_f(u[1], 1) + '</em>' + (i === 1 ? '' : '. The code has gain 1.'));
  });
  const read = ev => {
    const d = ev.target.dataset && ev.target.dataset.h; if (!d || wv < 0.5) return;
    if (d[0] === 'L') return;
    const [ri, i] = d.split(':').map(Number), s = (ri ? D.bn : D.no)[gi][i];
    P.say('tanh ' + (i + 1) + (ri ? ' with batchnorm' : ' without') + ': std <em>' + s.std.toFixed(3) + '</em>, <em>' + Q2_pct(s.sat) + '</em> beyond ±0.97');
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, Q1_REST, 1);
  LIVE_UPD.push(() => { own(); pl.rest(); });
  return P.box;
};
UNLOCK['4:g1'] = {beats: [
  [/\bLinear\(\s*(n_embd\s*\*\s*block_size|block_size\s*\*\s*n_embd|30)\s*,.*\bBatchNorm1d\(.*\bTanh\(/],
  [/\bLinear\(\s*n_hidden\s*,\s*(vocab_size|27)\b.*\bBatchNorm1d\(\s*(vocab_size|27)\s*\)/],
  [/\blayers\s*\[\s*-\s*1\s*\]\s*\.\s*gamma\s*(\*=|=|\.\s*mul_\()/]],
  show: ['Linear(n_embd * block_size, n_hidden, bias=False), BatchNorm1d(n_hidden), Tanh(),', 'Linear(n_hidden, vocab_size, bias=False), BatchNorm1d(vocab_size),', 'layers[-1].gamma *= 0.1'],
  get checks() { return [Q2_g1Blame(), 3, 2]; }};
// the check "17 layers, no Linear has a bias" covers both blocks: blame the block whose line, in the run's code, has no bias=False
function Q2_g1Blame() {
  const r = Q2_run(4, 'g1'); if (!r) return 1;
  const lines = codeOnly(String(r.code || '')).split('\n'), B = UNLOCK['4:g1'].beats, nob = l => l && !/\bbias\s*=\s*False\b/.test(l);
  return nob(lines.find(l => B[0][0].test(l))) ? 1 : nob(lines.find(l => B[1][0].test(l))) ? 2 : 1;
}
