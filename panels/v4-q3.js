// ---------- group q3: Video 4 part F, PyTorch-style layers and diagnostics (f1 to f9), built 3 Nov after the 3b1b harvest ----------
// Redone to visuals/3b1b-panel-spec.md (6 Nov): code headline in mono, canvas in CMU Serif, the strip and source note above the
// canvas (SP.strip), a frame(k, mv, t) per panel with a plan of moves. Colours: blue is data and positive, red is negative,
// loss and saturated, yellow is the part in focus, greys are context.
// Reference numbers: panels/v4-q3.json (PANELDATA['q3']), made with PyTorch by scratchpad redo-q3/q3_data.py under the
// torch lock. It runs the given code of v04.py, so the 6-layer net and the batch are the learner's. Its checks: f7 gain 5/3
// layer 1 std 0.75 and 20% saturated; f8 loss 3.2962; f9 ud[0][1] (W1) -3.41.
// Own values: f1 to f7 define classes or change `layers`, so no number comes back; the panels show the reference and the
// check count of the learner's run. f8 shows the learner's loss and the shape of x. f9 shows the numbers of ud that come back.
const Q3_C = {B: '#58C4DD', Y: '#FFFF00', R: '#FC6255', W: '#FFFFFF', G: '#BBBBBB', D: '#888888', K: '#444444'};
const Q3_D = PANELDATA['q3'] || {};
const Q3_f = (v, d) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(d === undefined ? 2 : d);
const Q3_pct = v => (100 * v).toFixed(v < 0.1 ? 1 : 0) + '%';
function Q3_line(P, parts, x, y, fs, parent, anchor) {
  const t = P.text('', x, y, fs, Q3_C.W, SP.MONO, anchor || 'start', parent);
  parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; });
  return t;
}
const Q3_set = (t, parts) => { t.textContent = ''; parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; }); };
const Q3_heads = (P, list) => list.map(parts => { const g = P.group(); Q3_line(P, parts, -6.66, 3.45, 30, g); return g; });
const Q3_rect = (P, x, top, w, h, a, parent) => P.el('rect', Object.assign({x, y: -top, width: Math.max(w, 0), height: Math.max(h, 0)}, a || {}), parent);
const Q3_ln = (P, x1, y1, x2, y2, a, parent) => P.el('line', Object.assign({x1, y1: -y1, x2, y2: -y2, stroke: Q3_C.D, 'stroke-width': 0.02}, a || {}), parent);
const Q3_mv = (l, x1, y1, x2, y2) => { l.setAttribute('x1', x1); l.setAttribute('y1', -y1); l.setAttribute('x2', x2); l.setAttribute('y2', -y2); };
const Q3_path = pts => pts.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(3) + ' ' + (-p[1]).toFixed(3)).join('');
const Q3_button = (P, label, f) => { const b = el('button', null, label); b.type = 'button'; b.addEventListener('click', f); P.bar.appendChild(b); return b; };
const Q3_fill = (r, v, m) => { r.setAttribute('fill', v >= 0 ? Q3_C.B : Q3_C.R); r.setAttribute('fill-opacity', 0.1 + 0.9 * Math.min(1, Math.abs(v) / m)); };
// the Mac run of this step when it ran without an error; its check count; the numbers it printed; one scalar it set
const Q3_run = (n, id) => { const r = typeof RES !== 'undefined' && RES[n] && RES[n].steps && RES[n].steps[id]; return r && !r.error ? r : null; };
const Q3_code = id => { const r = Q3_run(4, id); return r ? codeOnly(String(r.code || '')) : ''; };   // the run's code, comments out
const Q3_chk = (n, id) => { const r = Q3_run(n, id); return r && r.checks && r.checks.length ? {p: r.checks.filter(c => c[1]).length, t: r.checks.length} : null; };
const Q3_printed = (n, id) => { const r = Q3_run(n, id); const m = r && String(r.out || '').match(/-?\d+(\.\d+)?(e-?\d+)?/g); return m ? m.map(Number) : null; };
const Q3_one = (n, id, name) => { if (!Q3_run(n, id)) return null; const v = SP.vals(ownName(n, id, name)); return v && v.length === 1 ? v[0] : null; };
const Q3_shape = (n, id, name) => { if (!Q3_run(n, id)) return null; const x = ownName(n, id, name), m = x && String(x[1]).match(/^tensor \(([\d, ]*)\)/); return m ? '(' + m[1].replace(/,\s*$/, '') + ')' : null; };
function Q3_cycle(P, labels, start, f) {
  let i = start;
  const show = () => { b.textContent = labels[i]; b.setAttribute('aria-pressed', String(i !== start)); };
  const b = Q3_button(P, labels[start], () => { i = (i + 1) % labels.length; show(); f(i); });
  return {b, to: j => { i = j; show(); }};
}
// the 3b1b kit: a multi-colour text in the canvas serif; the source note above the canvas (red when a check fails); the first play of a line that unlocks several beats
function Q3_tag(P, parts, x, y, fs, parent, anchor) {
  const t = P.text('', x, y, fs, SP.WHITE, SP.SERIF, anchor || 'start', parent);
  parts.forEach(([s, c]) => { sv('tspan', {fill: c}, t).textContent = s; });
  return t;
}
// a control that would show beat k says what to type while that beat is locked
const Q3_locked = (P, k) => { const b = P.bar.querySelector('button[data-k="' + k + '"]'); if (b && b.dataset.state === 'lock') { P.say(P.lockMsg ? P.lockMsg(k) : 'Type the line of step ' + k + ' first.'); return true; } return false; };
const Q3_note = (strip, s, bad) => { strip.note(s); strip.el.querySelector('.note').style.color = bad ? Q3_C.R : ''; };
const Q3_noteChk = (strip, n, id, ref) => { const c = Q3_chk(n, id); Q3_note(strip, !c ? ref : 'your run: ' + c.p + ' of ' + c.t + ' checks pass', c && c.p < c.t); };
const Q3_from = (P, played, k) => { let f = k; for (;;) { const b = P.bar.querySelector('button[data-k="' + (f - 1) + '"]'); if (f - 1 <= played || !b || b.dataset.state === 'lock') return f; f--; } };
const Q3_chain = (P, plan, rest, from, k) => { const list = []; for (let b = from; b <= k; b++) { list.push([1, () => P.press(b), 0], ...plan(b)); if (b < k) list.push([1, () => rest(b)]); } return list; };
const Q3_ST_F = [['C[Xb]', 'data'], ['Linear', 'learned'], ['Tanh', 'recipe'], ['Linear', 'learned'], ['Tanh', 'recipe'], ['…', 'recipe'], ['Linear', 'learned'], ['loss', 'target']];
const Q3_ST_G = [['C[Xb]', 'data'], ['Linear', 'learned'], ['BatchNorm1d', 'recipe'], ['Tanh', 'recipe'], ['…', 'recipe'], ['loss', 'target']];
// a panel's go(): plan(k) = its moves; the first play of a line that unlocks several beats plays them in order
function Q3_player(P, plan, frame, REST, hold) {
  let played = 0;
  return k => {
    if (!k) { played = 0; clearTimeout(P.timer); frame(0, REST, 1); return; }
    const f = Q3_from(P, played, k), list = f < k ? Q3_chain(P, plan, b => frame(b, REST, 1), f, k) : plan(k);
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => frame(k, REST, 1)]], hold === undefined ? 450 : hold);
  };
}
// a point of the svg in Manim units
const Q3_xy = (P, e) => { const r = P.svg.getBoundingClientRect(); return [-7.111 + (e.clientX - r.left) / r.width * 14.222, 4 - (e.clientY - r.top) / r.height * 8]; };
// a row of the 11 layers of the part F net, as bricks (f7, f8)
const Q3_KINDS = ['Linear', 'Tanh', 'Linear', 'Tanh', 'Linear', 'Tanh', 'Linear', 'Tanh', 'Linear', 'Tanh', 'Linear'];
function Q3_bricks(P, x0, x1, yc, h, fs, ratio) {
  const slot = (x1 - x0) / 11, w = slot * (ratio || 0.9), g = P.group();
  const box = Q3_KINDS.map((s, i) => { const r = Q3_rect(P, x0 + i * slot, yc + h / 2, w, h, {rx: 0.06, fill: '#111', stroke: Q3_C.K, 'stroke-width': 0.025}, g); r.dataset.b = i; return r; });
  const lab = Q3_KINDS.map((s, i) => { const t = P.text(s, x0 + i * slot + w / 2, yc, fs, Q3_C.D, SP.SERIF, 'middle', g); t.style.pointerEvents = 'none'; return t; });
  return {g, box, lab, cx: i => x0 + i * slot + w / 2, w, slot};
}

// ---------- f1 · Linear: the weight and the bias (1:20:02) ----------
// Idea: a layer is an object that holds a weight and a bias. The weight is a Gaussian divided by √fan_in (the rule of
// part D); the bias starts at zeros, or is None.
// Quote: "by default the bias is usually initialized to zeros" (1:20:20).
// Picture: frame 0 is the empty bracket of the weight with its size in a brace. Numbers fill it (std 1) as the histogram of
// all 6000 weights appears; hold; each number counts down to z/√fan_in, colour on the text, and the histogram narrows over
// its std-1 ghost (M29). Then a bracket row of zeros, or None.
// Moves: M26 (/ fan_in**0.5 yellow in the code and in the std), M28 (fan_in), M35.
STEPVIS['4:f1'] = n => {
  const C_ = Q3_C, D = Q3_D.f1 || {cells: [], hz: [], std: 0.183}, FI = [10, 30, 100], F = SP.SERIF, WH = SP.WHITE, REST = 9;
  const P = stepPanel(['self.weight', 'self.bias'], 'Point at a number to read it.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, Q3_ST_F, 'Linear');
  let fi = 1, bias = true;
  const heads = Q3_heads(P, [
    [['Linear(fan_in, fan_out)', C_.W]],
    [['self.weight = torch.randn((fan_in, fan_out)) ', C_.B], ['/ fan_in**0.5', C_.Y]],
    [['self.bias = torch.zeros(fan_out) if bias else None', C_.G]]]);
  // the weight, as his WeightMatrix: 6 by 8 with dots at -2; the corner of 30 × 200
  const RI = [0, 1, 2, 3, null, 5], CI = [0, 1, 2, 3, 4, 5, null, 7], GX = -6.72, GT = 2.2, PITCH = 0.42, CW = 0.82, FS = 24;
  const nameW = P.text('self.weight', GX, 2.75, 30, C_.B, F, 'start');
  const M = SP.matrix(P, RI.map(r => r === null ? null : ''), CI.map(c => c === null ? null : ''), {pitch: PITCH, colw: CW, fs: FS, max: 2, fmt: v => SP.sgn(v, 2)});
  SP.to(M.g, GX, GT);
  M.rowG[4].lastChild.remove();   // no row heads here, so no dots for them
  const braceW = SP.brace(P, GX, GT + M.bot - 0.08, GX + M.W, GT + M.bot - 0.08, '', {fs: 32});
  const hits = P.group();
  RI.forEach((r, i) => { if (r !== null) CI.forEach((c, j) => { if (c !== null) { const e = Q3_rect(P, GX + j * CW, GT + M.rowY(i) + PITCH / 2, CW, PITCH, {fill: 'transparent'}, hits); e.dataset.c = r + ':' + c; } }); });
  // the bias: a bracket row
  const BY = -1.95, biasG = P.group();
  const nameB = P.text('self.bias', GX, BY + 0.55, 30, C_.G, F, 'start');
  const B = SP.matrix(P, [''], CI.map(c => c === null ? null : ''), {pitch: PITCH, colw: CW, fs: FS, parent: biasG, fmt: () => '0', max: 1});
  SP.to(B.g, GX, BY); B.set(() => 0); B.cell[0].forEach(x => { if (x) x.setAttribute('fill', C_.G); });
  const braceB = SP.brace(P, GX, BY + B.bot - 0.08, GX + B.W, BY + B.bot - 0.08, '200', {fs: 32, parent: biasG});
  const noneT = P.text('self.bias = None', GX, BY, 32, C_.G, F, 'start');
  // the histogram of all the weights, -3 to 3
  const HX0 = 0.6, HX1 = 6.7, HB = -1.45, HT = 2.5, xa = v => HX0 + (v + 3) / 6 * (HX1 - HX0);
  Q3_ln(P, HX0, HB, HX1, HB);
  [-3, -2, -1, 0, 1, 2, 3].forEach(v => P.text(String(v).replace('-', '−'), xa(v), HB - 0.33, 28, C_.D, F, 'middle'));
  const HZ = D.hz || [], MX = Math.max(1, ...HZ);
  const mk = a => HZ.map(() => Q3_rect(P, 0, 0, 0, 0, a));
  const ghost = mk({fill: 'none', stroke: C_.D, 'stroke-width': 0.012}), bars = mk({fill: C_.B, 'fill-opacity': 0.8});
  const place = (list, s) => list.forEach((r, i) => {
    const lo = (-4 + i / 6) * s, hi = (-4 + (i + 1) / 6) * s;
    if (hi < -3 || lo > 3) { r.setAttribute('width', 0); return; }
    SP.put(r, [xa(Math.max(lo, -3)), HB, xa(Math.min(hi, 3)) - xa(Math.max(lo, -3)), HZ[i] / MX * (HT - HB)]);
  });
  const ghostT = P.text('randn: std 1', xa(1.45), HB + 1.9, 28, C_.D, F, 'start');
  const stdT = P.text('', HX0, -2.75, 40, WH, F, 'start');
  const S = () => 1 / Math.sqrt(FI[fi]);
  function frame(k, mv, t) {
    const at = SP.at(mv, t), Q = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]), s = S(), FIN = FI[fi];
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    // beat 1: the numbers fill the empty bracket (std 1), then count down to z / √fan_in
    const e0 = Q(1, 0), e1 = Q(1, 1), cur = Math.exp(SP.mix(0, Math.log(s), e1));
    M.dash(k === 0); braceW.words.textContent = FIN + ' × 200';
    M.set((i, j) => (((D.cells || [])[RI[i]] || [])[CI[j]] || 0) * cur);
    RI.forEach((r, i) => { if (r !== null) CI.forEach((c, j) => { if (c !== null) SP.fade(M.cell[i][j], k > 1 ? 1 : Q(1, 0, [i * 0.08 + j * 0.03, i * 0.08 + j * 0.03 + 0.4])); }); else SP.fade(M.rowG[i], e0); });
    M.g.querySelectorAll('circle').forEach(x => SP.fade(x, e0));
    place(bars, cur); bars.forEach(r => SP.fade(r, e0));
    place(ghost, 1); ghost.forEach(r => SP.fade(r, e1 > 0 ? 0.9 : 0)); SP.fade(ghostT, e1);
    Q3_set(stdT, !k ? [['std ?', C_.D]] : e1 > 0 ? [['std ', C_.B], ['1/√' + FIN, C_.Y], [' = ' + s.toFixed(3), WH]] : [['std ', C_.B], ['1', WH]]);
    SP.fade(stdT, k === 1 && mv === 0 ? 0.3 + 0.7 * e0 : 1);
    // beat 2: the bias, a bracket row of zeros, then its size; or None
    const e2 = Q(2, 0), e3 = Q(2, 1);
    SP.fade(biasG, bias ? e2 : 0); SP.fade(braceB.path, e3); SP.fade(braceB.words, e3);
    SP.fade(nameB, bias ? e2 : 0); SP.fade(noneT, bias ? 0 : e2);
    Q3_noteChk(strip, n, 'f1', 'reference: Linear(30, 200)');
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[1200, m(1, 0), 700], [1200, m(1, 1)]],
    2: [[800, m(2, 0), 300], [500, m(2, 1)]]})[k];
  const go = Q3_player(P, plan, frame, REST);
  const to = k => { if (P.at < k) P.press(k); clearTimeout(P.timer); frame(P.at, REST, 1); };
  Q3_cycle(P, FI.map(v => 'fan_in = ' + v), 1, i => { fi = i; if (Q3_locked(P, 1)) return; to(1); P.say('fan_in ' + FI[i] + ': std <em>1/√' + FI[i] + ' = ' + S().toFixed(3) + '</em>' + (i === 1 ? '' : '. The checks use 30.')); });
  Q3_cycle(P, ['bias=True', 'bias=False'], 0, i => { bias = !i; if (Q3_locked(P, 2)) return; to(2); P.say(bias ? 'bias=True: <em>200 zeros</em>' : 'bias=False: <em>self.bias = None</em>, no bias at all'); });
  const read = e => {
    const d = e.target.dataset && e.target.dataset.c;
    if (!d || !P.at) { P.say(null); return; }
    const [r, c] = d.split(':').map(Number), z = ((D.cells || [])[r] || [])[c] || 0;
    P.say('weight[' + r + ', ' + c + '] = ' + Q3_f(z, 2) + ' / √' + FI[fi] + ' = <em>' + Q3_f(z * S(), 3) + '</em>');
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { clearTimeout(P.timer); frame(P.at, REST, 1); });
  return P.box;
};
UNLOCK['4:f1'] = {beats: [[/^self\.weight\s*=.*\b(randn|normal_?|empty)\b/m], [/\bself\.bias\s*=(?!=)/]],
  show: ['self.weight = torch.randn((fan_in, fan_out), generator=g) / fan_in**0.5', 'self.bias = torch.zeros(fan_out) if bias else None'], checks: [1, 2, 2]};

// ---------- f2 · Linear: the forward pass and parameters() (1:20:18) ----------
// Idea: calling the layer computes x @ W, plus b if there is one; it keeps the result in self.out (to plot later) and
// returns it. parameters() lists the tensors backprop trains.
// Quote: "this will basically calculate W * X plus b if you have a b" (1:20:25).
// Picture: a toy Linear(4, 4), Karpathy's row x @ weight. "=" and an empty bracket; for each column of the weight, yellow boxes
// build along x and down that column on linear time, and the result counts up in place (his matrix times vector). The bias
// row adds in place. The numbers copy into the .out box while x and the weight dim. parameters() lists 2 tensors, or 1.
// Moves: M24 (yellow boxes), M26 (x blue, weight white, bias grey in the names), M28 (the bias switch).
STEPVIS['4:f2'] = n => {
  const C_ = Q3_C, X = [1.0, -0.5, 0.8, 0.2], B = [0.3, -0.4, 0.2, 0.0], F = SP.SERIF, WH = SP.WHITE, REST = 9;
  const W = [[0.5, -0.3, 0.2, 0.1], [0.4, 0.6, -0.5, 0.3], [-0.2, 0.1, 0.7, -0.6], [0.3, -0.4, 0.2, 0.5]];
  const XW = [0, 1, 2, 3].map(j => X.reduce((a, x, i) => a + x * W[i][j], 0));
  const P = stepPanel(['x @ weight', '+= bias', 'return self.out', 'parameters()'], 'Point at a number to read it.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, Q3_ST_F, 'Linear');
  let bias = true;
  const heads = Q3_heads(P, [
    [['Linear(4, 4)', C_.W]],
    [['self.out = ', C_.Y], ['x', C_.B], [' @ self.weight', C_.W]],
    [['if self.bias is not None: ', C_.D], ['self.out += self.bias', C_.G]],
    [['return self.out', C_.Y]],
    [['return [self.weight] + ([] if self.bias is None else [self.bias])', C_.W]]]);
  const CW = 0.95, PITCH = 0.5, FS = 32, Y0 = 2.3, YC = Y0 - 1.5 * PITCH, XX = -6.75, WX = -2.32, RX = 2.2, BY = 0.15;
  const blank = a => a.map(() => '');
  const opts = o => Object.assign({pitch: PITCH, colw: CW, fs: FS, max: 1.2}, o);
  const leftG = P.group(), wG = P.el('g', {}, leftG), xG = P.el('g', {}, leftG);
  const Mx = SP.matrix(P, [''], blank(X), opts({parent: xG})); SP.to(Mx.g, XX, YC); Mx.set((r, c) => X[c]);
  const Mw = SP.matrix(P, blank(W), blank(X), opts({parent: wG})); SP.to(Mw.g, WX, Y0); Mw.set((r, c) => W[r][c]);
  P.text('x', XX + 2 * CW, YC + 0.55, 32, C_.B, F, 'middle', xG);
  P.text('self.weight', WX + 2 * CW, Y0 + 0.55, 32, WH, F, 'middle', wG);
  const opAt = P.text('@', (XX + 4 * CW + WX) / 2, YC, 38, WH, F, 'middle', leftG), opEq = P.text('=', (WX + 4 * CW + RX) / 2, YC, 38, WH, F, 'middle');
  const Mr = SP.matrix(P, [''], blank(X), opts({fs: 28, fmt: v => SP.sgn(v, 2)})); SP.to(Mr.g, RX, YC);
  const nameR = P.text('self.out', RX + 2 * CW, YC + 0.55, 32, C_.Y, F, 'middle');
  // the boxes of the product, one per number
  const boxG = P.group();
  const cellBox = (x, y) => SP.box(P, [x + 0.04, y + PITCH / 2 - 0.02, CW - 0.08, PITCH - 0.04], boxG);
  const xb = X.map((_, i) => cellBox(XX + i * CW, YC)), wb = W.map((row, i) => row.map((_, j) => cellBox(WX + j * CW, Y0 - i * PITCH))), rb = X.map((_, j) => cellBox(RX + j * CW, YC));
  // the bias row
  const biasG = P.group();
  const Mb = SP.matrix(P, [''], blank(B), opts({parent: biasG})); SP.to(Mb.g, RX, BY); Mb.set((r, c) => B[c]);
  const opPl = P.text('+', (WX + 4 * CW + RX) / 2, BY, 38, WH, F, 'middle', biasG);
  P.text('self.bias', (WX + 4 * CW + RX) / 2 - 0.3, BY, 30, C_.G, F, 'end', biasG);
  const bBox = SP.box(P, [RX + 0.04, BY + PITCH / 2 - 0.02, 4 * CW - 0.08, PITCH - 0.04]);
  const noneT = P.text('self.bias is None', RX, BY, 30, C_.D, F, 'start');
  // .out: a copy of the result in a box, the arrow on; parameters() at the bottom
  const OY = -1.25, outG = P.group();
  Q3_rect(P, RX - 0.05, OY + 0.42, 4 * CW + 0.1, 0.84, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.03, rx: 0.08}, outG);
  P.text('self.out', RX, OY + 0.72, 30, C_.Y, F, 'start', outG);
  const Mo = SP.matrix(P, [''], blank(X), opts({fs: 28, fmt: v => SP.sgn(v, 2)})); SP.to(Mo.g, RX, YC); Mo.g.style.pointerEvents = 'none';
  const arrow = P.group();
  P.el('path', {d: 'M' + (RX - 0.15) + ' ' + -OY + 'H' + (RX - 1.15) + 'M' + (RX - 1.0) + ' ' + (-OY - 0.085) + 'L' + (RX - 1.15) + ' ' + -OY + 'L' + (RX - 1.0) + ' ' + (-OY + 0.085), fill: 'none', stroke: C_.Y, 'stroke-width': 0.03}, arrow);
  P.text('return', RX - 0.65, OY + 0.28, 28, C_.Y, F, 'middle', arrow);
  P.text('next layer', RX - 1.3, OY, 28, C_.G, F, 'end', arrow);
  const PY = -2.85, wBox = SP.box(P, [WX - 0.02, Y0 + PITCH / 2 + 0.04, 4 * CW + 0.04, 4 * PITCH + 0.08]);
  const parT = P.text('parameters()', XX, PY, 34, WH, F, 'start');
  const chipG = P.group();
  const chip = (s, x, w, c) => { const g = P.el('g', {}, chipG); Q3_rect(P, x, PY + 0.32, w, 0.64, {fill: 'none', stroke: c, 'stroke-width': 0.025, rx: 0.08}, g); P.text(s, x + w / 2, PY, 32, c, F, 'middle', g); return g; };
  const lb = P.text('[', -3.75, PY, 44, WH, F, 'middle', chipG), chipW = chip('self.weight', -3.5, 2.2, WH), chipB = chip('self.bias', -1.1, 1.85, C_.G), rb2 = P.text(']', 0, PY, 44, WH, F, 'middle', chipG);
  const nT = P.text('', 1.1, PY, 34, C_.G, F, 'start');
  // hover targets
  const hits = P.group(), hit = (x, y, d) => { const e = Q3_rect(P, x, y + PITCH / 2, CW, PITCH, {fill: 'transparent'}, hits); Object.assign(e.dataset, d); return e; };
  X.forEach((v, i) => hit(XX + i * CW, YC, {v: 'x[' + i + '] = ' + v}));
  W.forEach((row, i) => row.forEach((v, j) => hit(WX + j * CW, Y0 - i * PITCH, {v: 'weight[' + i + ', ' + j + '] = ' + v})));
  const hb = B.map((v, j) => hit(RX + j * CW, BY, {v: 'bias[' + j + '] = ' + v}));
  X.forEach((_, j) => hit(RX + j * CW, YC, {o: j}));
  const LIN = 4000;   // beat 1: four columns on linear time
  function frame(k, mv, t) {
    const at = SP.at(mv, t), Q = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    // beat 1: "=" and the empty bracket; then column by column
    const e0 = Q(1, 0); SP.fade(opEq, e0); SP.fade(Mr.g, e0);
    const u = k > 1 ? 4 : k < 1 || mv < 1 ? 0 : mv > 1 ? 4 : t * 4, col = Math.floor(u), fr = (u - col) * 4, upto = Math.floor(fr);
    xb.forEach((b, i) => SP.fade(b, col < 4 && u > 0 && i <= upto ? 1 : 0));
    wb.forEach((row, i) => row.forEach((b, j) => SP.fade(b, j === col && u > 0 && i <= upto ? 1 : 0)));
    rb.forEach((b, j) => SP.fade(b, j === col && u > 0 ? 1 : 0));
    const part = j => j < col ? XW[j] : j > col ? null : X.reduce((a, x, i) => i <= upto ? a + x * W[i][j] : a, 0);
    const eb = bias ? Q(2, 1) : 0;
    const val = j => (part(j) === null ? 0 : part(j)) + (bias ? B[j] * eb : 0);
    Mr.set((r, c) => val(c)); Mr.cell[0].forEach((x, j) => SP.fade(x, part(j) === null || u === 0 ? 0 : 1));
    SP.fade(nameR, Q(1, 2));
    // beat 2: the bias row, then the result adds it in place
    SP.fade(biasG, bias ? Q(2, 0) : 0); SP.fade(noneT, !bias && k >= 2 ? Q(2, 0) : 0);
    hb.forEach(e => { e.style.pointerEvents = bias && k >= 2 ? 'auto' : 'none'; });
    SP.fade(bBox, bias && k === 2 && mv >= 0 && mv < REST ? Q(2, 0) : 0);
    // beat 3: the left dims; a copy of the result goes into the box. Beat 4: the box dims, the two tensors light.
    const dim3 = Q(3, 0), fly = Q(3, 1), dim4 = Q(4, 0);
    SP.dim(xG, dim3); SP.dim(opAt, dim3); SP.dim(opEq, dim3, 0.3, e0);
    SP.dim(wG, k === 4 ? 0 : dim3); SP.dim(biasG, k === 4 ? 0 : dim3, 0.3, bias ? Q(2, 0) : 0);
    SP.fade(wBox, dim4); SP.fade(outG, k >= 3 ? dim3 * SP.mix(1, 0.3, dim4) : 0);
    SP.to(Mo.g, RX, SP.mix(YC, OY, fly)); Mo.set((r, c) => XW[c] + (bias ? B[c] : 0));
    SP.fade(Mo.g, (fly > 0 ? 1 : 0) * SP.mix(1, 0.3, dim4));
    SP.fade(arrow, Q(3, 2) * SP.mix(1, 0.3, dim4));
    // beat 4
    SP.fade(parT, Q(4, 0)); SP.fade(lb, 1); SP.fade(rb2, 1);
    SP.fade(chipG, Q(4, 0)); SP.fade(chipW, Q(4, 1)); SP.fade(chipB, bias ? Q(4, 2) : 0);
    rb2.setAttribute('x', bias ? 1.0 : -1.05);
    nT.setAttribute('x', bias ? 1.35 : -0.6);
    nT.textContent = bias ? '2 tensors' : '1 tensor'; SP.fade(nT, Q(4, 3));
    Q3_noteChk(strip, n, 'f2', 'toy numbers');
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[600, m(1, 0), 300], [LIN, m(1, 1), 300], [500, m(1, 2)]],
    2: [[800, m(2, 0), 400], [1000, m(2, 1)]],
    3: [[800, m(3, 0), 300], [1000, m(3, 1), 300], [600, m(3, 2)]],
    4: [[700, m(4, 0), 300], [500, m(4, 1), 200], [500, m(4, 2), 200], [400, m(4, 3)]]})[k];
  const go = Q3_player(P, plan, frame, REST);
  Q3_cycle(P, ['bias=True', 'bias=False'], 0, i => { bias = !i; if (Q3_locked(P, 2)) return; if (P.at < 2) P.press(2); clearTimeout(P.timer); frame(P.at, REST, 1); P.say(bias ? 'bias=True: <em>x @ W + b</em>, 2 parameters' : 'bias=False: <em>x @ W</em> only, 1 parameter'); });
  const read = e => {
    const d = e.target.dataset || {};
    if (d.v) P.say('<em>' + d.v + '</em>');
    else if (d.o !== undefined) { if (!P.at) { P.say(null); return; } const j = +d.o; P.say('out[' + j + '] = x · column ' + j + ' = <em>' + Q3_f(XW[j], 2) + '</em>' + (bias && P.at >= 2 ? ' + ' + Q3_f(B[j], 1) + ' = <em>' + Q3_f(XW[j] + B[j], 2) + '</em>' : '')); }
    else P.say(null);
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { clearTimeout(P.timer); frame(P.at, REST, 1); });
  return P.box;
};
UNLOCK['4:f2'] = {beats: [
  [/^self\.out\s*=.*(@|\bmatmul\(|\.mm\()/m],
  [/^self\.out\s*(\+=|=\s*self\.out\s*\+)|\+\s*self\.bias\b|\badd\(\s*self\.bias/m],
  [/^return\s+self\.out\b/m],
  [/^return\s*\[\s*self\.weight|^\w+\s*=\s*\[\s*self\.weight\s*\]/m]],
  show: ['self.out = x @ self.weight', 'self.out += self.bias', 'return self.out', 'return [self.weight] + ([] if self.bias is None else [self.bias])'],
  // x @ W + b fails: the bias step when the run has no `+ self.bias`, else the x @ weight step
  get checks() { return [/\+=?\s*self\.bias\b/.test(Q3_code('f2')) ? 1 : 2, 3, 4]; }};

// ---------- f3 · BatchNorm1d: batch stats or running stats (1:22:55) ----------
// Idea: BatchNorm acts differently in training and in eval. In training it takes the mean and the variance of this
// batch, as the paper does; in eval it uses the stored running buffers.
// Quote: "during inference we are using the running mean and running variance" (1:21:58).
// Picture: frame 0 is the whole batch as a grid, 32 rows by the 8 neurons kept here. Beat 1 shortens it to a bracket of numbers,
// then the switch forks. In training a yellow box walks the columns and each mean, then each variance, fills an empty bracket
// under it; then xhat over the ghost of x. In eval the two buffers (2 and 9, as the eval check sets them) fill the same rows.
// Moves: M32 (the same input, both modes, one switch), M35 (the unused path dims), the reduce of attn 001635 and 001652.
STEPVIS['4:f3'] = n => {
  const C_ = Q3_C, D = Q3_D.f3 || {x: [], mean: [], var: []}, F4 = Q3_D.f4 || {hh: [], xm: 2.04, xs: 3.04}, F = SP.SERIF, WH = SP.WHITE, REST = 9;
  const P = stepPanel(['if self.training', 'xmean', 'xvar', 'else: running'], 'Point at a number to read it.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, Q3_ST_G, 'BatchNorm1d');
  let train = true;
  const heads = Q3_heads(P, [
    [['x = torch.randn(32, 100) * 3 + 2', C_.B]],
    [['if self.training:', C_.Y]],
    [['xmean = x.mean(0, keepdim=True)', C_.Y], ['  # batch mean', C_.D]],
    [['xvar = x.var(0, keepdim=True)', C_.Y], ['  # batch variance', C_.D]],
    [['else: ', C_.D], ['xmean = self.running_mean', C_.W], ['; xvar = ...', C_.D]]]);
  const NR = (D.x || []).length || 32, RI = [0, 1, 2, 3, 4, null, NR - 1], CI = [0, 1, 2, 3, 4, 5, null, 7];
  const GX = -6.72, GT = 2.3, PITCH = 0.42, CW = 0.72, FS = 26, cv = (r, c) => ((D.x || [])[r] || [])[c] || 0;
  const blankC = CI.map(c => c === null ? null : '');
  // frame 0: the whole batch, one cell per number
  const gridG = P.group(), RH = 0.105, GW = 8 * CW;
  [...Array(NR)].forEach((_, r) => [...Array(8)].forEach((_, c) => { const e = Q3_rect(P, GX + c * CW + 0.02, GT + 0.2 - r * RH, CW - 0.04, RH - 0.012, {}, gridG); Q3_fill(e, cv(r, c), 8); e.dataset.c = 'x[' + r + ', ' + c + '] = ' + Q3_f(cv(r, c), 1); }));
  const braceG = SP.brace(P, GX + GW, GT + 0.3, GX, GT + 0.3, '32 × 100, 8 shown', {fs: 28, gap: 0.16});
  // then the same batch as a bracket of numbers, with row and column dots
  const M = SP.matrix(P, RI.map(r => r === null ? null : ''), blankC, {pitch: PITCH, colw: CW, fs: FS, max: 8, fmt: v => SP.sgn(v, 1)}); SP.to(M.g, GX, GT);
  M.rowG[5].lastChild.remove();
  M.set((i, j) => cv(RI[i], CI[j]));
  const hits = P.group();
  RI.forEach((r, i) => { if (r !== null) CI.forEach((c, j) => { if (c !== null) { const e = Q3_rect(P, GX + j * CW, GT + M.rowY(i) + PITCH / 2, CW, PITCH, {fill: 'transparent'}, hits); e.dataset.c = 'x[' + r + ', ' + c + '] = ' + Q3_f(cv(r, c), 1); } }); });
  const colBox = SP.box(P, [0, GT + PITCH / 2, CW, 7 * PITCH]);
  // the two result rows, in the columns of x
  const ROW = [-0.95, -1.75], NAMES = ['xmean', 'xvar'], rowM = ROW.map((y, m) => { const R = SP.matrix(P, [''], blankC, {pitch: 0.5, colw: CW, fs: FS, fmt: v => v}); SP.to(R.g, GX, y); return R; });
  const rowL = ROW.map((y, m) => P.text(NAMES[m], GX + GW + 0.15, y, 30, C_.Y, F, 'start'));
  const rowHits = ROW.map((y, m) => CI.map((c, j) => { if (c === null) return null; return Q3_rect(P, GX + j * CW, y + 0.25, CW, 0.5, {fill: 'transparent'}); }));
  const rowBox = ROW.map((y, m) => SP.box(P, [GX + 0.03, y + 0.25, GW - 0.06, 0.5]));
  // right: the switch, the fork, the two buffers
  const SX = 0.95, SY = 2.5, swT = P.text('', SX, SY, 36, C_.Y, F, 'start');
  const arrow = (x1, y1, x2, y2, parent) => { const a = Math.atan2(y2 - y1, x2 - x1), h = 0.17, s = 0.45, g = P.el('path', {d: 'M' + x1 + ' ' + -y1 + 'L' + x2 + ' ' + -y2 + 'M' + (x2 - h * Math.cos(a - s)) + ' ' + -(y2 - h * Math.sin(a - s)) + 'L' + x2 + ' ' + -y2 + 'L' + (x2 - h * Math.cos(a + s)) + ' ' + -(y2 - h * Math.sin(a + s)), fill: 'none', 'stroke-width': 0.035}, parent); return g; };
  const forkT = arrow(SX - 0.1, SY - 0.1, GX + GW + 0.15, 1.75), forkF = arrow(SX + 2, SY - 0.3, SX + 2, 1.5);
  const lT = P.text('True', -0.12, 2.52, 28, C_.Y, F, 'middle'), lF = P.text('False', SX + 2.15, 1.95, 28, C_.Y, F, 'start');
  const BX = 2.95, BCW = 0.52, BY = [1.1, 0.5], BN = ['running_mean', 'running_var'], RV = [2, 9];
  const bufG = P.group();
  const bufNames = BY.map((y, m) => P.text('self.' + BN[m], BX - 0.15, y, 28, WH, F, 'end', bufG));
  const bufM = BY.map((y, m) => { const R = SP.matrix(P, [''], blankC, {pitch: 0.5, colw: BCW, fs: 26, parent: bufG, fmt: () => String(RV[m]), max: 1}); SP.to(R.g, BX, y); R.set(() => 0); R.cell[0].forEach(x => { if (x) x.setAttribute('fill', WH); }); return R; });
  const evalA = arrow(0.5, 0.15, GX + GW + 1.25, ROW[0] + 0.05);
  evalA.setAttribute('stroke', WH); evalA.setAttribute('stroke-dasharray', '0.1 0.07');
  // the result: xhat over the ghost of x, on f4's axis
  const HX0 = 0.75, HX1 = 6.72, HB = -3.25, HT = -0.55, LO = -8, HI = 12, xa = v => HX0 + (v - LO) / (HI - LO) * (HX1 - HX0);
  const resG = P.group();
  Q3_ln(P, HX0, HB, HX1, HB, {}, resG);
  [-8, 0, 2, 12].forEach(v => P.text(String(v).replace('-', '−'), xa(v), HB - 0.3, 26, C_.D, F, 'middle', resG));
  const HH = F4.hh || [], MX = Math.max(1, ...HH);
  const mk = a => HH.map(() => Q3_rect(P, 0, 0, 0, 0, a, resG));
  const ghost = mk({fill: 'none', stroke: C_.B, 'stroke-width': 0.012, 'stroke-opacity': 0.7}), bars = mk({fill: C_.Y, 'fill-opacity': 0.85});
  const place = (list, c, w) => list.forEach((r, i) => { const lo = c + w * (-4 + i / 6), hi = c + w * (-4 + (i + 1) / 6); SP.put(r, [xa(lo), HB, Math.max(xa(hi) - xa(lo) - 0.004, 0), HH[i] / MX * (HT - HB)]); });
  place(ghost, F4.xm, F4.xs);
  const xL = P.text('x', xa(F4.xm + 1.7 * F4.xs), HB + 0.55, 30, C_.B, F, 'start', resG);
  const hL = P.text('', 2.95, -0.35, 28, C_.Y, F, 'start', resG);
  // the effect, at the else beat: one example, x = 6.7, in three batches and alone. The example never moves; the ruler it
  // is measured with does. Training: each batch's own mean and std, so the output jumps; alone, the variance is nan.
  // Eval: the buffers 2 and 9 for every row, so the output holds at (6.7 - 2) / 3.
  const TK = D.track || {ex: 0, batches: [], eval: 0}, TR = [...(TK.batches || []), {x: [TK.ex], mean: TK.ex, var: NaN, xhat: NaN}];
  const SX0 = 1.15, SX1 = 4.95, sxa = v => SX0 + (v + 8) / 20 * (SX1 - SX0), SYR = TR.map((_, i) => -1.35 - i * 0.68);
  const stripG = P.group();
  P.text('the same x = ' + TK.ex + ' in 3 batches, then alone', SX0 - 0.35, -0.72, 28, C_.G, F, 'start', stripG);
  const rows = TR.map((B, i) => {
    const y = SYR[i], g = P.el('g', {}, stripG);
    Q3_ln(P, SX0, y, SX1, y, {}, g);
    P.text(i < 3 ? 'batch ' + (i + 1) : 'alone', SX0 - 0.12, y - 0.1, 28, C_.G, F, 'end', g);
    B.x.slice(1).forEach(v => Q3_ln(P, sxa(v), y - 0.11, sxa(v), y + 0.11, {stroke: C_.G, 'stroke-width': 0.025}, g));
    const br = Q3_ln(P, 0, y - 0.2, 0, y - 0.2, {stroke: C_.B, 'stroke-width': 0.04}, g), mk = Q3_ln(P, 0, y - 0.28, 0, y + 0.2, {stroke: C_.B, 'stroke-width': 0.045}, g);
    P.el('circle', {cx: sxa(TK.ex), cy: -y, r: 0.12, fill: C_.Y}, g);
    const out = P.text('', SX1 + 0.2, y - 0.12, 32, C_.Y, F, 'start', g);
    const hit = Q3_rect(P, SX0 - 1.3, y + 0.3, SX1 - SX0 + 3.2, 0.6, {fill: 'transparent'}, g);
    return {br, mk, out, hit};
  });
  P.text('blue: the mean ± std in use', (SX0 + SX1) / 2, SYR[3] - 0.5, 24, C_.B, F, 'middle', stripG);
  let tw = null;   // the toggle's tween: 0 = training rulers, 1 = eval rulers
  function stripAt(e) {
    TR.forEach((B, i) => {
      const S = rows[i], y = SYR[i], m = SP.mix(B.mean, 2, e), sd = Math.sqrt(isNaN(B.var) ? 9 : SP.mix(B.var, 9, e));
      const lone = isNaN(B.var) && e < 0.5, xh = e < 0.5 ? B.xhat : TK.eval;
      S.mk.setAttribute('x1', sxa(m)); S.mk.setAttribute('x2', sxa(m));
      S.br.setAttribute('x1', sxa(m - sd)); S.br.setAttribute('x2', sxa(m + sd)); SP.fade(S.br, isNaN(B.var) ? e : 1);
      Q3_set(S.out, lone ? [['→ nan', C_.R]] : [['→ ', C_.D], [Q3_f(xh, 2), C_.Y]]);
      S.hit.dataset.c = (e < 0.5 ? (lone ? 'one example alone: x.var() of one number is nan' : 'batch ' + (i + 1) + ': mean ' + Q3_f(B.mean, 2) + ', var ' + Q3_f(B.var, 2) + ', so xhat = ' + Q3_f(B.xhat, 2))
        : 'buffers: mean 2, var 9, so xhat = (6.7 - 2) / 3 = ' + Q3_f(TK.eval, 2));
    });
  }
  function frame(k, mv, t) {
    const at = SP.at(mv, t), Q = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]), tr = k >= 4 ? train : true;
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    // beat 1: the grid shortens to numbers, then the switch and the fork
    const sh = Q(1, 0), sw = Q(1, 1), fk = Q(1, 2);
    const dimX = k >= 1 ? (tr ? 1 : 0.35) : 1;
    SP.fade(gridG, 1 - sh); gridG.style.pointerEvents = sh > 0.5 ? 'none' : 'auto';
    SP.fade(M.g, sh * dimX); hits.style.pointerEvents = sh > 0.5 ? 'auto' : 'none';
    braceG.words.setAttribute('x', GX + GW / 2);
    Q3_set(swT, [['self.training = ', WH], [tr ? 'True' : 'False', tr ? C_.Y : C_.R]]); SP.fade(swT, sw);
    // the fork: the path in use is yellow and solid, the other grey and dashed
    [[forkT, lT, tr], [forkF, lF, !tr]].forEach(([p, l, on]) => {
      p.setAttribute('stroke', on ? C_.Y : C_.D); if (on) p.removeAttribute('stroke-dasharray'); else p.setAttribute('stroke-dasharray', '0.08 0.08');
      l.setAttribute('fill', on ? C_.Y : C_.D); [p, l].forEach(x => SP.fade(x, fk * (on ? 1 : 0.6)));
    });
    // the buffers: empty brackets from beat 1, filled at the else beat
    const fill4 = Q(4, 1);
    bufM.forEach(R => { R.dash(k < 4); R.cell[0].forEach(x => { if (x) SP.fade(x, fill4); }); R.g.querySelectorAll('circle').forEach(x => SP.fade(x, fill4)); });
    SP.fade(bufG, fk * (k < 4 ? 0.45 : tr ? SP.mix(1, 0.45, Q(4, 2)) : 1));
    SP.fade(evalA, !tr ? Q(4, 2) : 0);
    // beats 2 and 3: an empty bracket, then a yellow box walks the columns and each entry fills
    const shown = (m, j) => { const b = m + 2; if (k >= 4 || k > b) return 1; if (k < b) return 0; return mv > 1 ? 1 : mv < 1 ? 0 : Math.min(1, Math.max(0, t * 8 - j)); };
    const lin = (k === 2 || k === 3) && mv === 1 ? Math.min(7.999, t * 8) : -1;
    colBox.setAttribute('x', GX + Math.floor(Math.max(lin, 0)) * CW + 0.03); colBox.setAttribute('width', CW - 0.06); SP.fade(colBox, lin >= 0 ? 1 : 0);
    rowM.forEach((R, m) => {
      const b = m + 2, e0 = Q(b, 0), refill = k === 4 ? Q(4, 2) : 1;
      SP.fade(R.g, e0); R.dash(k === b && mv === 0);
      CI.forEach((c, j) => {
        if (c === null) { R.g.querySelectorAll('circle').forEach(x => SP.fade(x, shown(m, 6))); return; }
        const x = R.cell[0][j], v = tr ? (m ? D.var : D.mean)[c] || 0 : RV[m], use = k === 4 && !train && refill < 0.5 ? (m ? D.var : D.mean)[c] || 0 : v;
        x.textContent = !tr && refill >= 0.5 ? String(RV[m]) : Q3_f(use, 1); x.setAttribute('fill', SP.vc(use, m ? 12 : 4)); SP.fade(x, shown(m, j));
        const h = rowHits[m][j]; h.dataset.c = NAMES[m] + '[' + c + '] = ' + Q3_f(v, 2) + (tr ? ' (batch)' : ' (buffer)'); h.style.pointerEvents = shown(m, j) > 0.5 ? 'auto' : 'none';
      });
      SP.fade(rowBox[m], k === 4 && !tr && mv === 2 ? 1 : 0);
      SP.fade(rowL[m], e0);
    });
    // xhat, at the end of beat 3; in eval the buffers (2, 9) give (x - 2) / 3
    const c = tr ? 0 : (F4.xm - 2) / Math.sqrt(9 + 1e-5), w = tr ? 1 : F4.xs / Math.sqrt(9 + 1e-5), e3 = Q(3, 3);
    const back = k === 4 ? Q(4, 2) : 1, c0 = 0, w0 = 1, cc = k === 4 ? SP.mix(tr ? c : c0, c, back) : SP.mix(F4.xm, c, e3), ww = k === 4 ? SP.mix(tr ? w : w0, w, back) : SP.mix(F4.xs, w, e3);
    place(bars, cc, ww); bars.forEach(r => SP.fade(r, e3 > 0 ? 1 : 0));
    SP.fade(resG, k < 4 ? Q(3, 2) : 1 - Q(4, 0));
    SP.fade(stripG, k === 4 ? Q(4, 0) : 0); stripG.style.pointerEvents = k === 4 ? 'auto' : 'none';
    stripAt(tw !== null ? tw : train ? 0 : Q(4, 3));
    hL.textContent = 'xhat: mean ' + Q3_f(c, 2) + ', std ' + w.toFixed(2); SP.fade(hL, e3);
    Q3_noteChk(strip, n, 'f3', 'reference: seeded x');
  }
  const mm = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[1, () => { train = true; cyc.to(0); }, 0], [1000, mm(1, 0), 500], [500, mm(1, 1), 300], [700, mm(1, 2)]],
    2: [[1, () => { train = true; cyc.to(0); }, 0], [500, mm(2, 0), 200], [2200, mm(2, 1)]],
    3: [[1, () => { train = true; cyc.to(0); }, 0], [500, mm(3, 0), 200], [2200, mm(3, 1), 500], [600, mm(3, 2), 400], [1000, mm(3, 3)]],
    4: [[1, () => { train = false; tw = null; cyc.to(1); }, 0], [700, mm(4, 0), 300], [600, mm(4, 1), 400], [1100, mm(4, 2), 1200], [1300, mm(4, 3)]]})[k];
  const go = Q3_player(P, plan, frame, REST);
  const cyc = Q3_cycle(P, ['training = True', 'training = False'], 0, i => {
    train = !i; if (Q3_locked(P, 4)) return; if (P.at < 4) P.press(4); clearTimeout(P.timer);
    const a = train ? 1 : 0, b = 1 - a, t0 = performance.now(), step = () => { const u = Math.min(1, (performance.now() - t0) / 900); tw = SP.mix(a, b, u * u * (3 - 2 * u)); frame(P.at, REST, 1); if (u < 1) P.timer = setTimeout(step, 16); else tw = null; };
    step();
    P.say(train ? 'Training: <em>the mean and the variance of this batch</em>' : 'Eval: <em>the stored running_mean and running_var</em>');
  });
  const read = e => { const d = e.target.dataset && e.target.dataset.c; P.say(d ? '<em>' + d + '</em>' : null); };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { clearTimeout(P.timer); frame(P.at, REST, 1); });
  return P.box;
};
UNLOCK['4:f3'] = {beats: [
  [/^if\s+(not\s+)?self\.training(\s*(is|==)\s*(True|False))?\s*:\s*\n(?!with\b)|^xmean\s*=.*\bif\s+(not\s+)?self\.training\b/m],
  [/^xmean\s*(,\s*xvar\s*)?=\s*(x\s*\.\s*mean\(|torch\s*\.\s*mean\(\s*x)/m],
  [/^xvar\s*=\s*(x\s*\.\s*(var|std)\(|torch\s*\.\s*(var|std)\(\s*x)|^xmean\s*,\s*xvar\s*=.*\.var\(/m],
  [/^xmean\s*(,\s*xvar\s*)?=\s*self\.running_mean|^xmean\s*=.*\belse\s+self\.running_mean/m]],
  show: ['if self.training:', 'xmean = x.mean(0, keepdim=True)', 'xvar = x.var(0, keepdim=True)', 'xmean = self.running_mean'], checks: [3, 4]};

// ---------- f4 · BatchNorm1d: normalize, then gamma and beta (1:23:34) ----------
// Idea: the formula of part E as a layer: subtract the mean, divide by the root of (variance + eps), then scale by
// gamma and shift by beta. eps sits inside the root, so a column with variance 0 cannot divide by zero.
// Quote: "it's basically preventing a division by zero" (1:01:08).
// Picture: the histogram of x (mean 2, std 3) slides to 0, holds, narrows to std 1 (xhat), holds; then the eps box; then
// gamma stretches it, holds, and beta shifts it. A ghost of x stays (M29).
// Moves: M31 (one move, then another), M29, M28 (gamma and beta).
STEPVIS['4:f4'] = n => {
  const C_ = Q3_C, D = Q3_D.f4 || {hh: [], xm: 2.04, xs: 3.04}, GA = [2, 1, 0.5], BE = [0.5, 0, -1], F = SP.SERIF, WH = SP.WHITE, REST = 9;
  const P = stepPanel(['xhat', 'gamma * xhat + beta'], 'Point at the axis to read it.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, Q3_ST_G, 'BatchNorm1d');
  let gi = 0, bi = 0;
  const heads = Q3_heads(P, [
    [['x', C_.B]],
    [['xhat', C_.Y], [' = (', C_.W], ['x', C_.B], [' - xmean) / torch.sqrt(xvar + ', C_.W], ['self.eps', C_.R], [')', C_.W]],
    [['self.out = ', C_.W], ['self.gamma', C_.W], [' * ', C_.W], ['xhat', C_.Y], [' + ', C_.W], ['self.beta', C_.W]]]);
  const X0 = -6.5, X1 = 1.5, HB = -3.0, HT = 2.5, LO = -8, HI = 12, xa = v => X0 + (v - LO) / (HI - LO) * (X1 - X0);
  Q3_ln(P, X0, HB, X1, HB);
  [-8, -4, 0, 4, 8, 12].forEach(v => P.text(String(v).replace('-', '−'), xa(v), HB - 0.33, 28, C_.D, F, 'middle'));
  Q3_ln(P, xa(0), HB, xa(0), HT - 0.3, {stroke: C_.K, 'stroke-dasharray': '0.06 0.06'});
  const HH = D.hh || [], MX = Math.max(1, ...HH);
  const mk = a => HH.map(() => Q3_rect(P, 0, 0, 0, 0, a));
  const ghost = mk({fill: 'none', stroke: C_.B, 'stroke-width': 0.012, 'stroke-opacity': 0.6}), bars = mk({'fill-opacity': 0.85});
  // a state = [centre, width]: bin i of xhat (-4 + i/6) maps to c + w * v
  const place = (list, c, w) => list.forEach((r, i) => { const lo = c + w * (-4 + i / 6), hi = c + w * (-4 + (i + 1) / 6); SP.put(r, [xa(lo), HB, Math.max(xa(hi) - xa(lo) - 0.004, 0), HH[i] / MX * (HT - HB)]); });
  const RX = 2.05;
  const mT = P.text('', RX, 2.3, 38, WH, F, 'start'), sT = P.text('', RX, 1.6, 38, WH, F, 'start');
  const gbT = P.text('', RX, 0.85, 30, C_.G, F, 'start');
  // the eps box
  const epsG = P.group();
  Q3_rect(P, RX - 0.1, 0.2, 4.85, 2.85, {fill: 'none', stroke: C_.K, 'stroke-width': 0.022, rx: 0.08}, epsG);
  P.text('xvar = 0', RX + 0.1, -0.2, 30, C_.G, F, 'start', epsG);
  Q3_tag(P, [['√(0 + ', WH], ['eps', C_.R], [') = 0.0032', WH]], RX + 0.1, -0.85, 32, epsG);
  Q3_tag(P, [['√0 = 0  →  ÷ 0 = nan', C_.R]], RX + 0.1, -1.5, 32, epsG);
  P.text('eps = 1e-5', RX + 0.1, -2.15, 28, C_.D, F, 'start', epsG);
  function frame(k, mv, t) {
    const at = SP.at(mv, t), Q = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]), G = GA[gi], Bt = BE[bi];
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    const e1 = Q(1, 0), e1b = Q(1, 1), e2 = Q(2, 0), e3 = Q(2, 1);
    // centre and width: x (mean 2, std 3) slides, then narrows; then gamma, then beta
    const c = k <= 1 ? SP.mix(D.xm, 0, e1) : SP.mix(0, Bt, e3), w = k <= 1 ? SP.mix(D.xs, 1, e1b) : SP.mix(1, G, e2);
    place(bars, c, w); place(ghost, D.xm, D.xs);
    const col = k === 0 ? C_.B : k === 1 ? (e1b < 1 ? SP.rgb(e1b) : C_.Y) : (e2 > 0 ? C_.W : C_.Y);
    bars.forEach(r => r.setAttribute('fill', col)); ghost.forEach(r => SP.fade(r, e1 > 0 ? 1 : 0));
    Q3_set(mT, [['mean ', C_.D], [Q3_f(c, 2), col]]); Q3_set(sT, [['std  ', C_.D], [w.toFixed(2), col]]);
    gbT.textContent = k >= 2 ? 'gamma ' + G + ', beta ' + Bt : ''; SP.fade(gbT, e2);
    SP.fade(epsG, Q(1, 2));
    Q3_noteChk(strip, n, 'f4', 'reference: seeded x');
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[1000, m(1, 0), 600], [1000, m(1, 1), 600], [700, m(1, 2)]],
    2: [[1000, m(2, 0), 600], [1000, m(2, 1)]]})[k];
  const go = Q3_player(P, plan, frame, REST);
  const msg = () => 'gamma ' + GA[gi] + ', beta ' + BE[bi] + ': out has mean <em>' + BE[bi] + '</em>, std <em>' + GA[gi] + '</em>' + (gi || bi ? '. The checks use 2 and 0.5.' : '');
  const to2 = () => { if (Q3_locked(P, 2)) return; if (P.at < 2) P.press(2); clearTimeout(P.timer); frame(P.at, REST, 1); P.say(msg()); };
  Q3_cycle(P, GA.map(v => 'gamma ' + v), 0, i => { gi = i; to2(); });
  Q3_cycle(P, BE.map(v => 'beta ' + v), 0, i => { bi = i; to2(); });
  const read = e => { const [x, y] = Q3_xy(P, e); if (x < X0 || x > X1 || y < HB - 0.5 || y > HT) { P.say(null); return; } P.say('value <em>' + Q3_f(LO + (x - X0) / (X1 - X0) * (HI - LO), 2) + '</em>'); };
  P.svg.addEventListener('pointermove', read);
  P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { clearTimeout(P.timer); frame(P.at, REST, 1); });
  return P.box;
};
UNLOCK['4:f4'] = {beats: [
  [/^xhat\s*=.*(sqrt\(|\*\*\s*\(?\s*0?\.5|rsqrt\()/m, /^xhat\s*=.*\bxmean\b/m],
  [/^self\.out\s*=.*\b(gamma|beta)\b/m]],
  show: ['xhat = (x - xmean) / torch.sqrt(xvar + self.eps)', 'self.out = self.gamma * xhat + self.beta'], checks: [2, 2]};

// ---------- f5 · BatchNorm1d: update the running buffers (1:24:05) ----------
// Idea: in training, nudge the running mean and variance toward this batch: keep 1 - momentum of the old value, add
// momentum of the new. Do it under torch.no_grad(), so no graph is built for the buffers.
// Quote: "these buffers are trained using exponential moving average" (1:22:26).
// Picture: one neuron over 300 batches: grey dots are the batch means and variances, the yellow line is the buffer.
// With momentum 0.1 it settles near the true value and jitters; 0.001 is slow; 0.5 follows every batch. Beat 1 dims the
// plots and draws the no_grad diagram: an arrow from xmean to the buffer, a dashed red grad arrow back, a cross on it.
// Moves: M28 (the momentum redraws the lines), M24 (the line draws in its beat), M35.
STEPVIS['4:f5'] = n => {
  const C_ = Q3_C, D = Q3_D.f5 || {m: [], v: []}, MO = [0.1, 0.001, 0.5], N = (D.m || []).length || 300, F = SP.SERIF, WH = SP.WHITE, REST = 9;
  const P = stepPanel(['no_grad', 'running_mean', 'running_var'], 'Point at the plot to read it.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, Q3_ST_G, 'BatchNorm1d');
  let mi = 0;
  const heads = Q3_heads(P, [
    [['xmean', C_.G], [', ', C_.D], ['xvar', C_.G]],
    [['with torch.no_grad():', C_.Y]],
    [['self.running_mean', C_.Y], [' = (1 - m) * self.running_mean + m * ', C_.W], ['xmean', C_.G]],
    [['self.running_var', C_.Y], [' = (1 - m) * self.running_var + m * ', C_.W], ['xvar', C_.G]]]);
  const X0 = -6.1, X1 = 2.5, xs = i => X0 + i / (N - 1) * (X1 - X0);
  const PL = [{y0: 0.4, y1: 2.8, lo: -0.5, hi: 4, true: 2, data: D.m || [], start: 0, name: 'running_mean', tick: [0, 2, 4]},
              {y0: -3.2, y1: -0.3, lo: 0, hi: 18, true: 9, data: D.v || [], start: 1, name: 'running_var', tick: [0, 9, 18]}];
  PL.forEach(p => { p.ya = v => p.y0 + (Math.min(p.hi, Math.max(p.lo, v)) - p.lo) / (p.hi - p.lo) * (p.y1 - p.y0); });
  const plots = P.group();
  PL.forEach(p => {
    Q3_ln(P, X0, p.y0, X1, p.y0, {}, plots); Q3_ln(P, X0, p.y0, X0, p.y1, {}, plots);
    p.tick.forEach(v => P.text(String(v), X0 - 0.12, p.ya(v), 26, C_.D, F, 'end', plots));
    Q3_ln(P, X0, p.ya(p.true), X1, p.ya(p.true), {stroke: C_.G, 'stroke-dasharray': '0.08 0.08', 'stroke-width': 0.015}, plots);
    let d = ''; p.data.forEach((v, i) => { d += 'M' + xs(i).toFixed(3) + ' ' + (-p.ya(v)).toFixed(3) + 'h0.001'; });
    P.el('path', {d, stroke: C_.D, 'stroke-width': 0.05, 'stroke-linecap': 'round', fill: 'none'}, plots);
    p.line = P.el('path', {fill: 'none', stroke: C_.Y, 'stroke-width': 0.04}, plots);
    p.lab = P.text('', X1 + 0.12, p.ya(p.true), 26, C_.Y, F, 'start', plots);
    p.dot = P.el('circle', {r: 0.07, fill: C_.Y, cx: X0, cy: -p.ya(p.start)}, plots);
  });
  [0, 150].forEach(i => P.text(String(i), xs(i), -3.5, 26, C_.D, F, 'middle', plots));
  P.text('300 batches', X1, -3.5, 26, C_.D, F, 'end', plots);
  // the no_grad graph, top right: the value goes down the white arrow; the red arrow back has a cross on it
  const GX = 3.6, gG = P.group(), AX = GX + 0.45;
  const xmT = P.text('xmean', GX, 2.65, 30, C_.G, F, 'start', gG), rmT = P.text('running_mean', GX, 1.25, 30, C_.Y, F, 'start', gG);
  const fwd = P.el('path', {d: 'M' + AX + ' ' + -2.35 + 'V' + -1.55 + 'M' + (AX - 0.085) + ' ' + -1.7 + 'L' + AX + ' ' + -1.55 + 'L' + (AX + 0.085) + ' ' + -1.7, fill: 'none', stroke: WH, 'stroke-width': 0.03}, gG);
  const BXR = GX + 1.45, back = P.el('g', {}, gG);
  P.el('path', {d: 'M' + BXR + ' ' + -1.55 + 'V' + -2.35 + 'M' + (BXR - 0.085) + ' ' + -2.2 + 'L' + BXR + ' ' + -2.35 + 'L' + (BXR + 0.085) + ' ' + -2.2, fill: 'none', stroke: C_.R, 'stroke-width': 0.03, 'stroke-dasharray': '0.08 0.06'}, back);
  P.text('grad', BXR + 0.32, 1.95, 26, C_.R, F, 'start', back);
  const cross = P.el('path', {d: 'M' + (BXR - 0.2) + ' ' + -2.15 + 'L' + (BXR + 0.2) + ' ' + -1.75 + 'M' + (BXR - 0.2) + ' ' + -1.75 + 'L' + (BXR + 0.2) + ' ' + -2.15, fill: 'none', stroke: C_.R, 'stroke-width': 0.05}, gG);
  const ngT = P.text('requires_grad: False', GX, 0.6, 26, C_.G, F, 'start', gG);
  const momT = P.text('', GX, -0.6, 34, WH, F, 'start');
  const endT = [P.text('', GX, -1.3, 26, C_.G, F, 'start'), P.text('', GX, -1.8, 26, C_.G, F, 'start')];
  const ema = (p, m) => { let r = p.start; return p.data.map(v => (r = (1 - m) * r + m * v)); };
  function frame(k, mv, t) {
    const at = SP.at(mv, t), Q = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]), m = MO[mi];
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    // beat 1: the plots dim, the diagram builds. Beat 2: the plots return, the diagram dims and stays.
    const e0 = Q(1, 0), back2 = Q(2, 0, [0, 0.25]);
    SP.dim(plots, e0 * (1 - back2));
    SP.dim(gG, back2, 0.4, k >= 1 ? 1 : 0);
    [xmT, rmT].forEach(x => SP.fade(x, e0)); SP.fade(fwd, Q(1, 1)); SP.fade(back, Q(1, 2)); SP.fade(cross, Q(1, 3)); SP.fade(ngT, Q(1, 3));
    PL.forEach((p, j) => {
      const b = j + 2, e = k > b ? 1 : k < b ? 0 : mv === 0 ? Math.min(1, t) : 1, r = ema(p, m), upto = Math.round(e * (N - 1));
      p.line.setAttribute('d', e > 0 ? Q3_path(r.slice(0, upto + 1).map((v, i) => [xs(i), p.ya(v)])) : '');
      p.dot.setAttribute('cx', xs(upto)); p.dot.setAttribute('cy', -p.ya(e > 0 ? r[upto] : p.start));
      p.lab.textContent = e >= 1 ? r[N - 1].toFixed(2) : ''; p.lab.setAttribute('y', -p.ya(r[N - 1]));
      endT[j].textContent = e >= 1 ? p.name + ' ' + r[N - 1].toFixed(2) + ' (' + p.true + ')' : '';
    });
    Q3_set(momT, [['momentum ', C_.G], [String(m), C_.Y]]);
    Q3_noteChk(strip, n, 'f5', 'reference: one neuron');
  }
  const mo = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[700, mo(1, 0), 300], [600, mo(1, 1), 500], [600, mo(1, 2), 400], [500, mo(1, 3)]],
    2: [[2600, mo(2, 0)]],
    3: [[2600, mo(3, 0)]]})[k];
  const go = Q3_player(P, plan, frame, REST);
  Q3_cycle(P, MO.map(v => 'momentum ' + v), 0, i => {
    mi = i; if (Q3_locked(P, 3)) return; if (P.at < 3) P.press(3); clearTimeout(P.timer); frame(P.at, REST, 1);
    P.say(['0.1, the default: <em>settles fast, jitters with each batch</em>', '0.001, as in part E: <em>far too slow for 300 batches</em>', '0.5: <em>follows every batch</em>, no average left'][i]);
  });
  const read = e => {
    const [x] = Q3_xy(P, e), i = Math.round((x - X0) / (X1 - X0) * (N - 1));
    if (i < 0 || i >= N || P.at < 2) { P.say(null); return; }
    const a = ema(PL[0], MO[mi]), b = ema(PL[1], MO[mi]);
    P.say('batch ' + i + ': mean ' + (D.m[i] || 0).toFixed(2) + ' → buffer <em>' + a[i].toFixed(2) + '</em>, var ' + (D.v[i] || 0).toFixed(2) + ' → buffer <em>' + b[i].toFixed(2) + '</em>');
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { clearTimeout(P.timer); frame(P.at, REST, 1); });
  return P.box;
};
UNLOCK['4:f5'] = {beats: [
  [/^with\s+torch\s*\.\s*(no_grad|inference_mode)\(\s*\)/m, /^self\.running_(mean|var)\s*=.*\.detach\(\)/m],
  [/^self\.running_mean\s*(\+=|=.*\bmomentum\b|\.\s*(mul_|lerp_|add_|copy_)\()/m],
  [/^self\.running_var\s*(\+=|=.*\bmomentum\b|\.\s*(mul_|lerp_|add_|copy_)\()/m]],
  show: ['with torch.no_grad():', 'self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * xmean', 'self.running_var = (1 - self.momentum) * self.running_var + self.momentum * xvar'], checks: [2, 3, 1]};

// ---------- f6 · Tanh as a layer (1:24:48) ----------
// Idea: tanh is a layer too: it squashes every value into -1..1, keeps it in .out, and has no parameters. Now a layer is
// anything with a call and a parameters list, so the layers stack.
// Quote: "there's no parameters in this layer" (1:25:00).
// Picture: the axes and 5 input dots; the tanh curve draws; the dots rise to it, hold, then slide onto the output axis
// (M23, squish the number line); the outputs copy into .out while the curve dims; parameters() is an empty list beside
// Linear's two tensors.
// Moves: M23, M28 (drag the yellow dot; its slope shows the flat tails of part C), M26.
STEPVIS['4:f6'] = n => {
  const C_ = Q3_C, XS = [-3, -1.2, 0.3, 0.9, 2.2], F = SP.SERIF, WH = SP.WHITE, REST = 9;
  const P = stepPanel(['self.out = tanh(x)', 'return self.out', 'return []'], 'Drag along the x axis to move the yellow dot.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, Q3_ST_F, 'Tanh');
  let dragged = false;
  const heads = Q3_heads(P, [
    [['x', C_.B]],
    [['self.out = ', C_.Y], ['torch.tanh(', C_.W], ['x', C_.B], [')', C_.W]],
    [['return self.out', C_.Y]],
    [['def parameters(self): ', C_.D], ['return []', C_.W]]]);
  const X0 = -6.4, X1 = 0.3, Y0 = -3.1, Y1 = 2.5, xa = v => X0 + (v + 4) / 8 * (X1 - X0), ya = v => Y0 + (v + 1) / 2 * (Y1 - Y0), YM = ya(0), XM = xa(0);
  const chart = P.group();
  Q3_ln(P, X0, YM, X1, YM, {}, chart); Q3_ln(P, XM, Y0, XM, Y1, {}, chart);
  [-4, -2, 2, 4].forEach(v => P.text(String(v).replace('-', '−'), xa(v), YM - 0.3, 26, C_.D, F, 'middle', chart));
  [-1, 1].forEach(v => { P.text(v > 0 ? '1' : '−1', XM - 0.12, ya(v) - 0.2, 26, C_.D, F, 'end', chart); Q3_ln(P, X0, ya(v), X1, ya(v), {stroke: C_.K, 'stroke-dasharray': '0.06 0.06'}, chart); });
  let d = ''; for (let v = -4; v <= 4.001; v += 0.08) d += (d ? 'L' : 'M') + xa(v).toFixed(3) + ' ' + (-ya(Math.tanh(v))).toFixed(3);
  const curve = P.el('path', {d, fill: 'none', stroke: C_.W, 'stroke-width': 0.035, pathLength: 1, 'stroke-dasharray': '1 1'}, chart);
  const curveT = P.text('tanh', xa(2.55), ya(0.5), 32, C_.W, F, 'start', chart);
  P.text('x', X1 + 0.12, YM, 30, C_.B, F, 'start', chart);
  const outL = P.text('out', XM + 0.15, Y1 + 0.12, 30, C_.Y, F, 'start', chart);
  const pts = XS.map((v, i) => {
    const last = i === XS.length - 1, c = last ? C_.Y : C_.B, g = last ? P.group() : chart;
    return {up: Q3_ln(P, 0, 0, 0, 0, {stroke: c, 'stroke-dasharray': '0.06 0.05', 'stroke-width': 0.02}, g),
      ac: Q3_ln(P, 0, 0, 0, 0, {stroke: c, 'stroke-dasharray': '0.06 0.05', 'stroke-width': 0.02}, g),
      dot: P.el('circle', {r: last ? 0.11 : 0.08, fill: c}, g), out: P.el('circle', {r: 0.07, fill: C_.Y, 'fill-opacity': 0.9}, g), c};
  });
  // right: .out, the readout of the yellow dot, parameters()
  const BX = 1.15, BW = 5.65, BT = 2.55, outG = P.group();
  Q3_rect(P, BX, BT, BW, 1.05, {fill: 'none', stroke: C_.Y, 'stroke-width': 0.03, rx: 0.08}, outG);
  P.text('self.out', BX, BT + 0.28, 30, C_.Y, F, 'start', outG);
  const oT = XS.map((_, i) => P.text('', BX + 0.6 + i * 1.11, BT - 0.52, 30, C_.Y, F, 'middle', outG));
  const rdT = P.text('', BX, 0.75, 36, C_.W, F, 'start'), slT = P.text('', BX, 0.1, 28, C_.G, F, 'start');
  const parG = P.group();
  Q3_tag(P, [['Tanh().parameters()   ', WH], ['[  ]', C_.Y]], BX, -1.3, 32, parG);
  Q3_tag(P, [['Linear(...).parameters()   [weight, bias]', C_.D]], BX, -2.05, 26, parG);
  function frame(k, mv, t) {
    const at = SP.at(mv, t), Q = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    // beat 1: the curve draws, the dots rise, then they slide; a copy stays on the x axis
    const ec = Q(1, 0), e1 = Q(1, 1), e2 = Q(1, 2);
    curve.setAttribute('stroke-dashoffset', 1 - ec); SP.fade(curveT, Q(1, 0, [0.6, 1]));
    SP.fade(outL, e2);
    XS.forEach((v, i) => {
      const p = pts[i], y = Math.tanh(v), yc = SP.mix(YM, ya(y), e1);
      p.dot.setAttribute('cx', xa(v)); p.dot.setAttribute('cy', -yc);
      Q3_mv(p.up, xa(v), YM, xa(v), yc); SP.fade(p.up, e1 > 0 ? 1 : 0);
      Q3_mv(p.ac, xa(v), ya(y), SP.mix(xa(v), XM, e2), ya(y)); SP.fade(p.ac, e2 > 0 ? 1 : 0);
      p.out.setAttribute('cx', SP.mix(xa(v), XM, e2)); p.out.setAttribute('cy', -ya(y)); SP.fade(p.out, e2 > 0 ? 1 : 0);
      oT[i].textContent = Q3_f(y, 2); oT[i].setAttribute('fill', p.c === C_.Y ? C_.Y : C_.B);
    });
    // beat 2: the outputs go into .out, the curve dims. A drag lights it again.
    const e3 = Q(2, 0), dimC = dragged ? 0 : e3;
    SP.dim(chart, dimC);
    SP.fade(outG, k >= 2 ? e3 : 0); oT.forEach((x, i) => SP.fade(x, k >= 2 ? Q(2, 0, [0.3 + i * 0.1, 0.5 + i * 0.1]) : 0));
    // beat 3
    SP.fade(parG, Q(3, 0));
    const v = XS[XS.length - 1], y = Math.tanh(v), sl = 1 - y * y;
    Q3_set(rdT, [['tanh(', WH], [Q3_f(v, 1), C_.Y], [') = ', WH], [Q3_f(y, 3), C_.Y]]);
    slT.textContent = 'slope 1 − out² = ' + sl.toFixed(3) + (Math.abs(y) > 0.97 ? ': flat tail' : '');
    slT.setAttribute('fill', Math.abs(y) > 0.97 ? C_.R : C_.G);
    const ro = Q(1, 3); SP.fade(rdT, ro); SP.fade(slT, ro);
    Q3_noteChk(strip, n, 'f6', 'toy numbers');
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[800, m(1, 0), 500], [1000, m(1, 1), 700], [1000, m(1, 2), 500], [500, m(1, 3)]],
    2: [[1200, m(2, 0)]],
    3: [[900, m(3, 0)]]})[k];
  const play = Q3_player(P, plan, frame, REST);
  const go = k => { dragged = false; play(k); };
  let drag = false;
  const move = e => {
    const [x, y] = Q3_xy(P, e);
    if (x < X0 || x > X1 || y < Y0 - 0.4 || y > Y1 || Q3_locked(P, 1)) return;
    XS[XS.length - 1] = Math.round(((x - X0) / (X1 - X0) * 8 - 4) * 10) / 10; dragged = true;
    clearTimeout(P.timer); frame(Math.max(P.at, 1), REST, 1);
    const v = XS[XS.length - 1], o = Math.tanh(v);
    P.say('tanh(<em>' + Q3_f(v, 1) + '</em>) = <em>' + Q3_f(o, 3) + '</em>' + (Math.abs(o) > 0.97 ? ': the flat tail, a tiny gradient' : ''));
  };
  P.svg.addEventListener('pointerdown', e => { drag = true; move(e); });
  P.svg.addEventListener('pointermove', e => { if (drag) move(e); });
  ['pointerup', 'pointerleave'].forEach(s => P.svg.addEventListener(s, () => { drag = false; }));
  P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { clearTimeout(P.timer); frame(P.at, REST, 1); });
  return P.box;
};
UNLOCK['4:f6'] = {beats: [
  [/^self\.out\s*=\s*(torch\s*\.\s*tanh\(|x\s*\.\s*tanh\(|F\s*\.\s*tanh\(|torch\s*\.\s*nn\s*\.\s*functional\s*\.\s*tanh\()/m],
  [/^return\s+self\.out\b/m],
  [/^return\s*(\[|\(\s*\)|list\(|tuple\()/m]],
  show: ['self.out = torch.tanh(x)', 'return self.out', 'return []'], checks: [1, 2, 3]};

// ---------- f7 · Init the 6-layer net: 0.1 and gain 5/3 (1:25:24) ----------
// Idea: in a stack of Linear and Tanh layers the gain decides if the activations survive. Gain 1: the spread shrinks
// layer by layer. Gain 3: tanh saturates. Gain 5/3: the layers settle near std 0.65, about 5% saturated.
// Quote: "5 over3 is a good setting for a sandwich of linear layers" (1:30:08).
// Picture: Karpathy's plot (1:27:23): the histogram of each Tanh layer's output, one line per layer, named at its end; std and
// saturation (|t| > 0.97) in a small bracket table. Above it the 11 bricks: the loop over layers[:-1], isinstance, the gain.
// At the gain beat the bricks dim and the curves take the focus.
// Moves: M28 (the gain dial redraws all 5 histograms), M35 (click a table row to light one layer), M29 (step 0 is the
// net as given, gain 1).
STEPVIS['4:f7'] = n => {
  const C_ = Q3_C, D = Q3_D.f7 || {gains: ['0.5', '1', '5/3', '3'], st: [], w0: []}, GV = [0.5, 1, 5 / 3, 3], F = SP.SERIF, WH = SP.WHITE, REST = 9;
  const P = stepPanel(['last × 0.1', 'layers[:-1]', 'isinstance', '× 5/3'], 'Click a table row to light one layer.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, [], '');
  let gi = 2, focus = -1, mineAll = false, mineG = null;
  const heads = Q3_heads(P, [
    [['layers', C_.W]],
    [['layers[-1].weight *= 0.1', C_.Y]],
    [['for layer in layers[:-1]:', C_.Y]],
    [['if isinstance(layer, Linear):', C_.Y]],
    [['layer.weight *= ', C_.W], ['5/3', C_.Y]]]);
  const BR = Q3_bricks(P, -6.72, 6.8, 2.6, 0.55, 26);
  const wG = P.group(), wT = Q3_KINDS.map((s, i) => P.text('', BR.cx(i), 2.08, 24, C_.G, F, 'middle', wG));
  const loopT = P.text('', BR.cx(10), 3.08, 26, C_.R, F, 'middle', BR.g);
  // the histograms of the 5 Tanh outputs
  const X0 = -6.45, X1 = 1.1, HB = -3.25, HT = 1.45, xa = v => X0 + (v + 1) / 2 * (X1 - X0);
  Q3_ln(P, X0, HB, X1, HB);
  [-1, -0.5, 0, 0.5, 1].forEach(v => P.text(String(v).replace('-', '−'), xa(v), HB - 0.3, 26, C_.D, F, 'middle'));
  [-0.97, 0.97].forEach(v => Q3_ln(P, xa(v), HB, xa(v), HT, {stroke: C_.R, 'stroke-dasharray': '0.06 0.06', 'stroke-width': 0.015, opacity: 0.6}));
  const LC = ['#58C4DD', '#5CD0B3', '#83C167', '#C4B600', '#FFFF00'];
  const curve = LC.map(c => P.el('path', {fill: 'none', stroke: c, 'stroke-width': 0.035}));
  const tip = LC.map(c => P.text('', X1 + 0.1, 0, 28, c, F, 'start'));
  // the table: one row per layer
  const IDS = (((D.st || [])[1] || {}).lay || []).map(L => String(L.i));
  const TX = 3.15, TY = 1.0, Tb = SP.matrix(P, IDS, ['std', 'sat'], {pitch: 0.54, colw: 1.6, fs: 32, hit: 'l'}); SP.to(Tb.g, TX, TY);
  Tb.rowG.forEach((g, i) => { g.querySelector('text').setAttribute('fill', LC[i]); });
  const gT = P.text('', 2.75, -2.2, 50, C_.Y, F, 'start');
  P.text('saturated: |t| > 0.97', 2.75, -3.0, 28, C_.D, F, 'start');
  const ptsOf = (st, li) => { const L = (st.lay || [])[li] || {h: []}, mx = Math.max(1, ...(st.lay || []).map(l => Math.max(...l.h))); return L.h.map((c, j) => [xa(-1 + (j + 0.5) / 20), HB + c / mx * (HT - HB)]); };
  function frame(k, mv, t) {
    const at = SP.at(mv, t), Q = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]), ST = D.st || [], A = ST[1], Bs = ST[gi];
    if (!A || !Bs) return;
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    // the bricks: beat 1 the last, beat 2 a wave over layers[:-1], beat 3 the Linear ones stay lit, beat 4 they dim
    const e1 = Q(1, 0), dim = Q(4, 0), e4 = Q(4, 1), wave = k === 2 && mv === 0;
    SP.dim(BR.g, dim); SP.dim(wG, dim, 0.7);   // the new stds are this line's result
    BR.box.forEach((r, i) => {
      const lin = Q3_KINDS[i] === 'Linear', last = i === 10;
      let s = C_.K;
      if (k === 1 && last) s = C_.Y;
      if (k === 2 && (!last || mineAll)) s = !wave || (t * 10 >= i && t * 10 < i + 1.5) ? C_.Y : C_.K;
      if (k >= 3 && (!last || mineAll) && lin) s = C_.Y;
      if (last && mineAll && k >= 2) s = C_.R;
      r.setAttribute('stroke', s); BR.lab[i].setAttribute('fill', s === C_.Y ? C_.Y : lin ? C_.B : C_.D);
      if (!lin) { wT[i].textContent = ''; return; }
      const w0 = (D.w0 || [])[i] || 0, wA = (A.w || [])[i] || 0, wB = (Bs.w || [])[i] || 0;
      let v = last ? (k >= 1 ? SP.mix(w0, (Bs.w || [])[i], e1) : w0) : k >= 4 ? SP.mix(wA, wB, e4) : w0;
      if (last && mineAll && k >= 4) v = SP.mix(v, v * GV[gi], e4);   // your loop: the last weight gets the gain too
      wT[i].textContent = 'std ' + v.toFixed(3); wT[i].setAttribute('fill', last && mineAll && k >= 4 ? C_.R : (k === 1 && last) || (k === 4 && !last) ? C_.Y : C_.G);
    });
    loopT.textContent = mineAll ? 'yours: not skipped' : 'skipped'; SP.fade(loopT, mineAll ? (k >= 2 ? 1 : 0) : k === 2 || k === 3 ? 1 : 0);
    if (mineAll) { loopT.setAttribute('text-anchor', 'end'); loopT.setAttribute('x', 6.8); }
    // the curves: gain 1 until beat 4, then the dial's gain; each named at its end, the names kept apart
    const ends = curve.map((p, li) => {
      const a = ptsOf(A, li), b = ptsOf(Bs, li), pts = a.map((q, j) => [q[0], SP.mix(q[1], (b[j] || q)[1], k >= 4 ? e4 : 0)]);
      p.setAttribute('d', Q3_path(pts)); SP.fade(p, focus < 0 || focus === li ? 1 : 0.15);
      return {li, y: pts.length ? pts[pts.length - 1][1] : HB};
    }).sort((a, b) => a.y - b.y);
    const GAP = 0.34; let low = HB + 0.1;
    ends.forEach(e => { e.y = Math.max(e.y, low); low = e.y + GAP; });
    const over = Math.max(0, low - GAP - HT); ends.forEach(e => { e.y -= over; });
    const S = k >= 4 && e4 >= 0.5 ? Bs : A;
    ends.forEach(e => { const x = tip[e.li]; x.setAttribute('y', -e.y); x.textContent = ((S.lay || [])[e.li] || {}).i; SP.fade(x, focus < 0 || focus === e.li ? 1 : 0.15); });
    (S.lay || []).forEach((L, li) => {
      Tb.cell[li][0].textContent = L.std.toFixed(2); Tb.cell[li][0].setAttribute('fill', WH);
      Tb.cell[li][1].textContent = Q3_pct(L.sat); Tb.cell[li][1].setAttribute('fill', L.sat > 0.1 ? C_.R : C_.G);
      SP.fade(Tb.rowG[li], focus < 0 || focus === li ? 1 : 0.33);
    });
    gT.textContent = 'gain ' + (k >= 4 && e4 >= 0.5 ? D.gains[gi] : '1');
    const c = Q3_chk(n, 'f7');
    Q3_note(strip, !c ? 'reference run: the batch of seed 2147483647' : 'your run: ' + c.p + ' of ' + c.t + ' checks pass' + (c.p === c.t ? ': gain 5/3, last × 0.1' : mineAll ? ': the last weight got × 0.1, then × ' + D.gains[gi] : '') + (mineG === -1 ? '; your gain is not on the dial, curves: reference' : ''), c && c.p < c.t);
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[1200, m(1, 0)]],
    2: [[2000, m(2, 0)]],
    3: [[900, m(3, 0)]],
    4: [[700, m(4, 0), 300], [1600, m(4, 1)]]})[k];
  const go = Q3_player(P, plan, frame, REST);
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  const cyc = Q3_cycle(P, D.gains.map(s => 'gain ' + s), 2, i => {
    gi = i; if (Q3_locked(P, 4)) return; P.press(4); rest();
    const L = ((D.st[i] || {}).lay || []);
    P.say('gain ' + D.gains[i] + ': layer 1 std <em>' + (L[0] || {}).std + '</em>, layer 9 std <em>' + (L[4] || {}).std + '</em>' + ['. The spread shrinks to 0.', '. It still shrinks, layer by layer.', ': the layers settle.', '. Too much: tanh saturates.'][i]);
  });
  P.svg.addEventListener('click', e => {
    const h = e.target.closest && e.target.closest('[data-h]'), l = h ? +h.dataset.h.slice(1) : -1;
    focus = l < 0 || l === focus ? -1 : l; rest();
    if (focus >= 0) { const L = ((D.st[P.at >= 4 ? gi : 1] || {}).lay || [])[focus]; P.say('layer ' + L.i + ' (Tanh): mean <em>' + L.mean + '</em>, std <em>' + L.std + '</em>, saturated <em>' + Q3_pct(L.sat) + '</em>'); }
  });
  P.press(0); frame(0, REST, 1);
  // the run's own code: the loop over all layers, and the gain it multiplies by (the dial moves there)
  function own() {
    const c = Q3_code('f7'); mineAll = Q3_F7ALL.test(c); mineG = null;
    const m = c.match(/^\w+\s*\.\s*weight\s*(?:\*=|\.\s*mul_\()\s*\(?\s*([\d.]+)\s*(?:\/\s*([\d.]+))?/m);
    if (m) { const g = +m[1] / (m[2] ? +m[2] : 1), j = GV.findIndex(v => Math.abs(v - g) / v < 0.02); mineG = j; if (j >= 0) { gi = j; cyc.to(j); } }
  }
  own();
  LIVE_UPD.push(() => { own(); rest(); });
  return P.box;
};
UNLOCK['4:f7'] = {beats: [
  [/^layers\s*\[\s*(-\s*1|10|len\(\s*layers\s*\)\s*-\s*1)\s*\]\s*\.\s*weight\s*(\*=|=.*\*|\.\s*(data\s*\.\s*)?mul_\()/m],
  [/^for\s+\w+\s+in\s+layers\b/m],
  [/^if\s+(isinstance\(\s*\w+\s*,\s*Linear\s*\)|hasattr\(\s*\w+\s*,\s*['"]weight['"]\s*\)|\w+\s*\.\s*__class__\s*(is|==)\s*Linear|type\(\s*\w+\s*\)\s*(is|==)\s*Linear)/m],
  [/^\w+\s*\.\s*weight\s*(\*=|=\s*\w+\s*\.\s*weight\s*\*|\.\s*(data\s*\.\s*)?mul_\()/m]],
  show: ['layers[-1].weight *= 0.1', 'for layer in layers[:-1]:', 'if isinstance(layer, Linear):', 'layer.weight *= 5/3'],
  // the last std fails: the loop step when the loop runs over all layers (the last weight gets the gain too), else step 1
  get checks() { return [Q3_F7ALL.test(Q3_code('f7')) ? 2 : 1, 4, 4]; }};
const Q3_F7ALL = /^for\s+\w+\s+in\s+layers\s*:/m;

// ---------- f8 · The forward pass is a loop over layers (1:26:10) ----------
// Idea: with layers as objects, the forward pass is a loop; the output of one layer is the input of the next, and each
// layer keeps its output in .out, so every layer's activations can be looked at afterwards.
// Quote: "the forward pass now is just the linear application of all the layers" (1:26:18).
// Picture: the row of 11 bricks with real arrows between them; a yellow pointer walks the loop, and each brick shows the
// histogram and std of its .out as x passes (M24). At the end the red loss, 3.30 as in part B.
// Moves: M24 (yellow wave), M16 (the loss is one red number), M37 ("next layer" walks one brick at a time).
STEPVIS['4:f8'] = n => {
  const C_ = Q3_C, D = Q3_D.f8 || {br: [], loss: 3.2962, in: 0.96}, F = SP.SERIF, WH = SP.WHITE, REST = 9;
  const P = stepPanel(['for layer in layers', 'x = layer(x)'], 'Click a brick to read it.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, [], '');
  let man = -1, ownLoss = null, ownShape = null;
  const heads = Q3_heads(P, [
    [['x = emb.view(emb.shape[0], -1)', C_.B]],
    [['for layer in layers:', C_.Y]],
    [['x = layer(x)', C_.Y]]]);
  const YB = 1.75, BR = Q3_bricks(P, -6.1, 6.95, YB, 0.6, 21, 0.64);
  P.text('x', -6.72, YB, 34, C_.B, F, 'start');
  // an arrow into each brick: the output of one layer is the input of the next
  const arrows = BR.box.map((_, i) => { const x1 = i ? BR.cx(i - 1) + BR.w / 2 + 0.03 : -6.45, x2 = BR.cx(i) - BR.w / 2 - 0.03, g = P.group();
    Q3_ln(P, x1, YB, x2 - 0.1, YB, {stroke: C_.D, 'stroke-width': 0.03}, g);
    P.el('path', {d: Q3_path([[x2 - 0.14, YB + 0.085], [x2, YB], [x2 - 0.14, YB - 0.085]]) + 'Z', fill: C_.D}, g); return g; });
  const ptr = P.el('path', {d: Q3_path([[-0.1, 2.45], [0.1, 2.45], [0, 2.25]]) + 'Z', fill: C_.Y}), ptrT = P.text('layer', 0, 2.72, 28, C_.Y, F, 'middle');
  const HB = -0.75, HT = 1.05;
  const hist = (D.br || []).map((b, i) => {
    const g = P.group(), w = BR.w, x0 = BR.cx(i) - w / 2, mx = Math.max(1, ...b.h);
    Q3_ln(P, x0, HB, x0 + w, HB, {stroke: C_.K}, g);
    b.h.forEach((c, j) => Q3_rect(P, x0 + j * w / 20, HB + c / mx * (HT - HB), w / 20 - 0.004, c / mx * (HT - HB), {fill: b.k === 'Tanh' ? C_.Y : C_.B, 'fill-opacity': 0.85}, g));
    P.text(b.std.toFixed(2), BR.cx(i), HB - 0.3, 26, C_.G, F, 'middle', g);
    return {g};
  });
  const cap = P.group();
  P.text('.out', -6.72, 0.15, 28, C_.D, F, 'start', cap); P.text('std', -6.72, HB - 0.3, 28, C_.D, F, 'start', cap);
  const lossT = P.text('', -6.6, -2.3, 64, C_.R, F, 'start');
  const xT = P.text('', -6.6, -3.2, 32, C_.G, F, 'start');
  function frame(k, mv, t) {
    const at = SP.at(mv, t), Q = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]), NB = BR.box.length;
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    // how many layers x has passed
    const walking = k === 2 && mv === 0, wt = walking ? t : k === 2 ? 1 : 0, passed = man >= 0 ? man : k === 2 ? Math.min(NB, Math.floor(wt * (NB + 0.999))) : 0;
    const cur = man >= 0 ? man - 1 : walking && t < 1 ? passed : k === 1 ? 0 : -1;
    arrows.forEach((a, i) => { const lit = i === cur; a.querySelectorAll('line').forEach(l => l.setAttribute('stroke', lit ? C_.Y : i <= passed ? C_.B : C_.K)); a.querySelector('path').setAttribute('fill', lit ? C_.Y : i <= passed ? C_.B : C_.K); });
    BR.box.forEach((r, i) => { r.setAttribute('stroke', i === cur ? C_.Y : i < passed ? C_.B : k >= 1 ? C_.D : C_.K); });
    BR.lab.forEach((x, i) => x.setAttribute('fill', i === cur ? C_.Y : Q3_KINDS[i] === 'Linear' ? C_.B : C_.D));
    hist.forEach((h, i) => SP.fade(h.g, i < passed ? 1 : 0));
    const pi = Math.max(0, Math.min(NB - 1, cur));
    ptr.setAttribute('transform', 'translate(' + BR.cx(pi) + ' 0)'); ptrT.setAttribute('x', BR.cx(pi));
    const po = k >= 1 && cur >= 0 ? 1 : 0; SP.fade(ptr, po); SP.fade(ptrT, po);
    SP.fade(cap, k >= 2 || man >= 0 ? 1 : 0);
    const L = ownLoss === null ? D.loss : ownLoss;
    lossT.textContent = 'loss ' + L.toFixed(2); SP.fade(lossT, man >= 0 ? (man >= NB ? 1 : 0) : Q(2, 1));
    xT.textContent = 'x is layers[-1].out: ' + (ownShape || '(32, 27)'); SP.fade(xT, man >= 0 ? (man >= NB ? 1 : 0) : Q(2, 2));
    Q3_note(strip, ownLoss === null ? 'reference: seed 2147483647, loss ' + D.loss.toFixed(4) : 'your loss ' + ownLoss.toFixed(4) + (Math.abs(ownLoss - D.loss) < 1e-3 ? ', the same as the reference' : ', the reference is ' + D.loss.toFixed(4)), ownLoss !== null && Math.abs(ownLoss - D.loss) >= 1e-3);
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[800, m(1, 0)]],
    2: [[5500, m(2, 0), 500], [700, m(2, 1), 400], [500, m(2, 2)]]})[k];
  const play = Q3_player(P, plan, frame, REST);
  const go = k => { man = -1; nb.textContent = 'next layer'; play(k); };
  const rest = () => { clearTimeout(P.timer); frame(P.at, REST, 1); };
  const nb = Q3_button(P, 'next layer', () => {
    if (Q3_locked(P, 2)) return;
    const NB = BR.box.length; man = man < 0 || man >= NB ? 1 : man + 1;
    nb.textContent = man >= NB ? 'start again' : 'next layer';
    if (P.at < 2) P.press(2); rest();
    const b = (D.br || [])[man - 1];
    if (b) P.say('layer ' + (man - 1) + ', ' + b.k + ': .out ' + '(' + b.shape.join(', ') + '), std <em>' + b.std.toFixed(3) + '</em>, range ±' + b.lim + (man >= NB ? '. Then the loss.' : ''));
  });
  P.svg.addEventListener('click', e => {
    const i = e.target.dataset && e.target.dataset.b; if (i === undefined) { P.say(null); return; }
    const b = (D.br || [])[+i]; if (b) P.say('layers[' + i + '] = ' + b.k + ': .out (' + b.shape.join(', ') + '), std <em>' + b.std.toFixed(3) + '</em>, range ±' + b.lim);
  });
  function own() { const v = Q3_printed(n, 'f8'); ownLoss = v && v.length ? v[v.length - 1] : Q3_one(n, 'f8', 'loss'); ownShape = Q3_shape(n, 'f8', 'x'); }
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own(); rest(); });
  return P.box;
};
const Q3_F8 = /^x\s*=\s*(\w+\s*\(\s*x\s*\)|layers\s*\[\s*\w+\s*\]\s*\(\s*x\s*\)|\w+\s*\.\s*__call__\(\s*x\s*\))/m;
UNLOCK['4:f8'] = {beats: [[/^for\s+\w+\s+in\s+(layers\b|range\(\s*len\(\s*layers\s*\)\s*\))/m], [Q3_F8]],
  show: ['for layer in layers:', 'x = layer(x)'],
  // shape and loss fail: the loop step when the loop is not over all the layers, else the call step
  get checks() { const b = /^for\s+\w+\s+in\s+(layers\s*:|range\(\s*len\(\s*layers\s*\)\s*\)\s*:)/m.test(Q3_code('f8')) ? 2 : 1; return [b, b, b]; }};

// ---------- f9 · Track the update:data ratio (1:40:21) ----------
// Idea: what matters is how much a parameter moves in one step compared with its size: std(lr * grad) / std(data),
// as a log10. About -3 is good: each step moves a weight by a thousandth of its size.
// Quote: "that is the amount by which we will actually change the data" (1:40:10); "the parameters are not trained fast
// enough" (1:43:33).
// Picture: first only W1's data and update, each histogram on its own axis, and their std ratio. Then they shrink aside and W1's
// log10 lands on the -3 guide. Then all 13 points land. Then the strip dims, the 7 weight points fly to the start of Karpathy's
// plot (1:42:00) and draw on as lines over 1000 steps, each named at its end. Like him, it plots only p.ndim == 2. The biases
// started at 0, so after the one update in the given code they hold -lr * grad: their ratio is 1, the log10 0 (hollow points).
// Moves: M34 (pick a learning rate, the lines redraw), M26 (lr * grad yellow, data blue), M35.
STEPVIS['4:f9'] = n => {
  const C_ = Q3_C, D = Q3_D.f9 || {lrs: ['0.001', '0.01', '0.1', '1'], first: [], series: [], w1: {hd: [], hu: [], ds: 0.31, us: 1e-4}, nd: [], every: 10, steps: 1000}, F = SP.SERIF, WH = SP.WHITE, REST = 9;
  const NM = ['C', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'W4', 'b4', 'W5', 'b5', 'W6', 'b6'];
  const P = stepPanel(['std(lr·grad) / std(data)', '.log10()', 'for p in parameters'], 'Point at a point or a line to read it.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, [], '');
  let li = 2, own = null, ownCut = false, lineT = null;
  const heads = Q3_heads(P, [
    [['p.data += -lr * p.grad', C_.W]],
    [['(', C_.W], ['(lr*p.grad)', C_.Y], ['.std() / ', C_.W], ['p.data', C_.B], ['.std())', C_.W]],
    [['(...)', C_.W], ['.log10()', C_.Y], ['.item()', C_.W]],
    [['ud.append([... ', C_.W], ['for p in parameters', C_.Y], ['])', C_.W]]]);
  const W1 = D.w1 || {hd: [], hu: [], ds: 0.31, us: 1e-4}, LRV = D.lrs.map(Number);
  // the two histograms of W1, in a group that later shrinks aside. Local x 0..8; y 0 is the base of the data.
  const hG = P.group(), HW = 8, HH = 1.5;
  const mkH = (a, base, col, parent) => { const mx = Math.max(1, ...a), w = HW / a.length; Q3_ln(P, 0, base, HW, base, {}, parent); return a.map((c, i) => Q3_rect(P, i * w, base + c / mx * HH, w - 0.005, c / mx * HH, {fill: col, 'fill-opacity': 0.85}, parent)); };
  const dG = P.el('g', {}, hG), uG = P.el('g', {}, hG), rG0 = P.el('g', {}, hG);
  mkH(W1.hd || [], 0, C_.B, dG); mkH(W1.hu || [], -2.5, C_.Y, uG);
  const dN = P.text('', 0, HH + 0.3, 34, C_.B, F, 'start', dG), dS = P.text('', HW, HH + 0.3, 34, C_.B, F, 'end', dG);
  const uN = P.text('', 0, -2.5 + HH + 0.3, 34, C_.Y, F, 'start', uG), uS = P.text('', HW, -2.5 + HH + 0.3, 34, C_.Y, F, 'end', uG);
  const ratT = P.text('', 0, -3.2, 38, WH, F, 'start', rG0);
  // lower left: one point per parameter, log10 ratio, -6 to 1
  const BX0 = -6.1, BX1 = -0.45, BY0 = -3.35, BY1 = -0.55, by = v => BY0 + (Math.max(-6, Math.min(1, v)) + 6) / 7 * (BY1 - BY0), bx = i => BX0 + (i + 0.5) / 13 * (BX1 - BX0);
  const bG = P.group();
  Q3_ln(P, BX0, by(-6), BX1, by(-6), {}, bG);
  [-6, -3, 0].forEach(v => P.text(String(v).replace('-', '−'), BX0 - 0.1, by(v), 26, v === -3 ? WH : C_.D, F, 'end', bG));
  Q3_ln(P, BX0, by(-3), BX1, by(-3), {stroke: C_.W, 'stroke-dasharray': '0.1 0.07', 'stroke-width': 0.02}, bG);
  Q3_ln(P, BX0, by(0), BX1, by(0), {stroke: C_.K, 'stroke-width': 0.015}, bG);
  const W2D = (D.nd || []).map((d, i) => d === 2 ? i : -1).filter(i => i >= 0);
  const PAL = ['#58C4DD', '#5CD0B3', '#83C167', '#A6CF8C', '#C4B600', '#E8D800', '#FFFF00'];
  const LCOL = i => PAL[W2D.indexOf(i)];
  const stem = NM.map((s, i) => (D.nd || [])[i] === 2 ? Q3_ln(P, bx(i), by(-6), bx(i), by(-6), {stroke: LCOL(i), 'stroke-width': 0.03}, bG) : null);
  const pt = NM.map((s, i) => { const two = (D.nd || [])[i] === 2; const c = P.el('circle', {r: 0.1, fill: two ? LCOL(i) : 'none', stroke: two ? 'none' : C_.D, 'stroke-width': 0.025}, bG); c.dataset.p = i; return c; });
  const ownC = NM.map(() => P.el('circle', {r: 0.16, fill: 'none', stroke: C_.Y, 'stroke-width': 0.03}, bG));
  const nmT = NM.map((s, i) => P.text(s, bx(i), BY0 - 0.27, 20, (D.nd || [])[i] === 2 ? C_.G : C_.D, F, 'middle', bG));
  // right: the lines over 1000 steps
  const RX0 = 0.8, RX1 = 5.85, RY0 = -3.3, RY1 = 2.65, ry = v => RY0 + (Math.max(-6, Math.min(1, v)) + 6) / 7 * (RY1 - RY0), rx = s => RX0 + s / D.steps * (RX1 - RX0);
  const rG = P.group();
  Q3_ln(P, RX0, RY0, RX1, RY0, {}, rG); Q3_ln(P, RX0, RY0, RX0, RY1, {}, rG);
  [-6, -5, -4, -3, -2, -1, 0, 1].forEach(v => P.text(String(v).replace('-', '−'), RX0 - 0.1, ry(v), 26, v === -3 ? WH : C_.D, F, 'end', rG));
  [0, 500, 1000].forEach(s => P.text(String(s), rx(s), RY0 - 0.3, 26, C_.D, F, 'middle', rG));
  const lines = W2D.map(i => { const p = P.el('path', {fill: 'none', stroke: LCOL(i), 'stroke-width': 0.03}, rG); p.dataset.p = i; return p; });
  Q3_ln(P, RX0, ry(-3), RX1, ry(-3), {stroke: C_.W, 'stroke-dasharray': '0.12 0.08', 'stroke-width': 0.025}, rG);
  const tips = W2D.map(i => P.text(NM[i], RX1 + 0.1, 0, 26, LCOL(i), F, 'start', rG));
  const lrT = P.text('', RX1, RY1 + 0.25, 32, C_.Y, F, 'end', rG), ndT = P.text('p.ndim == 2', RX0 + 0.1, RY1 + 0.25, 28, C_.D, F, 'start', rG);
  const fly = W2D.map(i => P.el('circle', {r: 0.09, fill: LCOL(i)}));
  fly.forEach(c => { c.style.pointerEvents = 'none'; });
  const first = () => (D.first || [])[li] || [];
  function frame(k, mv, t) {
    const at = SP.at(mv, t), Q = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]), F1 = first(), lr = LRV[li], us = W1.us * lr / 0.1;
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    // frame 0 and beat 1: p.data, then the update, then their ratio
    SP.fade(uG, Q(1, 0)); SP.fade(rG0, Q(1, 1));
    dN.textContent = 'p.data  ±1.2'; dS.textContent = 'std ' + W1.ds.toFixed(3);
    uN.textContent = 'lr * p.grad  ±' + (4 * us).toExponential(0); uS.textContent = 'std ' + us.toExponential(1);
    const r = Math.pow(10, F1[1] === undefined ? -3 : F1[1]);
    Q3_set(ratT, [[us.toExponential(1), C_.Y], [' / ', WH], [W1.ds.toFixed(3), C_.B], [' = ' + r.toPrecision(2), WH], [k >= 2 ? '   log10 → ' + Q3_f(F1[1] || 0, 2) : '', C_.Y]]);
    // beat 2: they shrink aside; the strip's axis, then W1's point on the -3 guide
    const sh = Q(2, 0), s = SP.mix(1, 0.58, sh);
    SP.to(hG, SP.mix(-4, -6.7, sh), SP.mix(0.95, 1.85, sh), s);
    SP.fade(hG, SP.mix(1, 0.55, Q(3, 1)));
    const bo = Q(2, 1); SP.fade(bG, bo * SP.mix(1, 0.4, Q(3, 1)));
    pt.forEach((c, i) => {
      const v = F1[i] === undefined ? 0 : F1[i], show = i === 1 ? Q(2, 2) : Q(3, 0, [i * 0.05, 0.3 + i * 0.05]);
      c.setAttribute('cx', bx(i)); c.setAttribute('cy', -SP.mix(by(-6), by(v), show)); SP.fade(c, show > 0 ? 1 : 0);
      if (stem[i]) { stem[i].setAttribute('y2', -SP.mix(by(-6), by(v), show)); SP.fade(stem[i], show > 0 ? 1 : 0); }
      const o = own && li === 2 && i < own.length ? own[i] : null;
      ownC[i].setAttribute('cx', bx(i)); ownC[i].setAttribute('cy', -by(o === null ? v : o));
      ownC[i].setAttribute('stroke', o !== null && Math.abs(o - v) > 0.01 ? C_.R : C_.Y); SP.fade(ownC[i], o !== null && k >= 3 ? 1 : 0);
      SP.fade(nmT[i], show > 0 ? 1 : 0);
    });
    // beat 3: the strip dims, the chart's axes, the 7 points fly to step 0, the lines draw, each named at its end
    SP.fade(rG, Q(3, 1));
    const fl = Q(3, 2), rows = (D.series || [])[li] || [], e4 = lineT !== null ? lineT : k > 3 ? 1 : k < 3 ? 0 : mv < 3 ? 0 : mv > 3 ? 1 : t, upto = Math.floor(e4 * rows.length);
    fly.forEach((c, j) => { const i = W2D[j], v = F1[i] === undefined ? 0 : F1[i], y0 = rows[0] && rows[0][j] !== null ? rows[0][j] : v; c.setAttribute('cx', SP.mix(bx(i), RX0, fl)); c.setAttribute('cy', -SP.mix(by(v), ry(y0), fl)); SP.fade(c, k === 3 && fl > 0 && e4 < 0.02 ? 1 : 0); });
    lines.forEach((p, j) => p.setAttribute('d', upto > 1 ? Q3_path(rows.slice(0, upto).map((row, st) => [rx(st * D.every), ry(row[j] === null ? 1 : row[j])])) : ''));
    const lastR = rows[rows.length - 1] || [], ends = W2D.map((_, j) => ({j, y: ry(lastR[j] === null || lastR[j] === undefined ? 1 : lastR[j])})).sort((a, b) => a.y - b.y);
    const GAP = 0.33; let low = RY0 + 0.1; ends.forEach(e => { e.y = Math.max(e.y, low); low = e.y + GAP; });
    const over = Math.max(0, low - GAP - RY1); ends.forEach(e => { e.y -= over; });
    const to = lineT !== null ? (lineT >= 1 ? 1 : 0) : Q(3, 4);
    ends.forEach(e => { tips[e.j].setAttribute('y', -e.y); SP.fade(tips[e.j], to); });
    lrT.textContent = 'lr ' + D.lrs[li];
    if (!own) Q3_note(strip, 'reference run: the given net; lines: 1000 steps of training', false);
    else {
      const bad = own.some((v, i) => Math.abs(v - (D.first[2] || [])[i]) > 0.01);
      Q3_note(strip, 'yours: ' + own.length + ' of 13' + (ownCut ? ' (list cut at 100 chars)' : '') + (bad ? ', some differ' : ', the same'), bad);
    }
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[900, m(1, 0), 500], [700, m(1, 1)]],
    2: [[1000, m(2, 0), 300], [500, m(2, 1), 300], [800, m(2, 2)]],
    3: [[1400, m(3, 0), 500], [800, m(3, 1), 300], [1000, m(3, 2), 200], [3000, m(3, 3), 200], [500, m(3, 4)]]})[k];
  const play = Q3_player(P, plan, frame, REST);
  const go = k => { lineT = null; play(k); };
  const ORDER = [2, 0, 1, 3];
  Q3_cycle(P, ORDER.map(j => 'lr ' + D.lrs[j]), 0, i => {
    li = ORDER[i]; if (Q3_locked(P, 3)) return; if (P.at < 3) P.press(3);
    P.tween(2400, t => { lineT = t; frame(P.at, REST, 1); if (t >= 1) lineT = null; });
    const last = ((D.series || [])[li] || []).slice(-10), all = [].concat(...last).filter(v => v !== null), mid = all.reduce((a, v) => a + v, 0) / Math.max(1, all.length);
    P.say('lr ' + D.lrs[li] + ': guess where the lines land. They end near <em>' + Q3_f(mid, 1) + '</em>' + (mid < -4 ? ': far below −3, <em>not trained fast enough</em>.' : mid > -2 ? ': far above −3, <em>steps too big</em>.' : '.'));
  });
  const read = e => {
    const p = e.target.dataset && e.target.dataset.p; if (p === undefined) { P.say(null); return; }
    const i = +p, v = first()[i], o = own && i < own.length ? own[i] : null;
    P.say(NM[i] + ' ' + JSON.stringify((D.shapes || [])[i] || []) + ': log10 ratio <em>' + Q3_f(v, 2) + '</em> after one step' + (o !== null && li === 2 ? ', yours <em>' + Q3_f(o, 2) + '</em>' : '') + ((D.nd || [])[i] === 1 ? ': a bias, it started at 0' : ''));
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  function ownRead() {
    own = null; ownCut = false;
    if (!Q3_run(n, 'f9')) return;
    const x = ownName(n, 'f9', 'ud'), pr = Q3_printed(n, 'f9');
    if (pr && pr.length >= 13) { own = pr.slice(-13); return; }
    if (!x) return;
    const s = String(x[1]), m = s.match(/-?\d+(\.\d+)?(e-?\d+)?/g);
    if (!m) return;
    ownCut = /\.\.\.$/.test(s);
    own = (ownCut ? m.slice(0, -1) : m).map(Number).slice(0, 13);
    if (!own.length) own = null;
  }
  ownRead(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { ownRead(); clearTimeout(P.timer); frame(P.at, REST, 1); });
  return P.box;
};
const Q3_F9 = /(?=[\s\S]*\bud\s*(\.\s*append\(|\+=|\.\s*extend\())[\s\S]*\bfor\s+\w+\s+in\s+parameters\b/;
UNLOCK['4:f9'] = {beats: [
  [/grad[^\n]*\.\s*std\(\s*\)\s*\/\s*[\w.]*\.\s*std\(|torch\s*\.\s*std\([^\n]*grad[^\n]*\)\s*\/\s*torch\s*\.\s*std\(/],
  [/log10\(|\blog\([^\n]*\/\s*math\s*\.\s*log\(\s*10\s*\)|\.\s*std\(\s*\)\s*\)\s*\.\s*item\(/],
  [Q3_F9]],
  show: ['((lr*p.grad).std() / p.data.std())', '((lr*p.grad).std() / p.data.std()).log10().item()', 'ud.append([((lr*p.grad).std() / p.data.std()).log10().item() for p in parameters])'],
  // the two ratio checks fail: the log10 step when the run has no log, else the ratio step
  get checks() { const b = /log10\(|\blog\(/.test(Q3_code('f9')) ? 1 : 2; return [3, b, b]; }};
