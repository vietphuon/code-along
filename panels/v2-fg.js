// Video 2 panels F1, F2, G1 and G2, redone after the 3b1b harvest (2 Nov). Group fg.
// Data: DG (visuals/partDG-data.json), SAMPLING, and PANELDATA['fg'] (panels/v2-fg.json: W after the 20 steps of G1
// for each regularisation strength, made by scratchpad redo-fg/fg_data.py under the torch lock).
const FG_C = {B: '#58C4DD', Y: '#FFFF00', R: '#FC6255', W: '#FFFFFF', G: '#BBBBBB', D: '#888888'};
const FG_clamp = x => Math.min(1, Math.max(0, x));
// one text line in code font, each part in its own colour (M26: a term has the colour of its part of the picture)
const FG_line = (P, parts, x, y, fs, parent, anchor) => {
  const t = P.text('', x, y, fs, FG_C.W, SP.MONO, anchor || 'start', parent);
  parts.forEach(([s, c]) => { const ts = sv('tspan', {fill: c}, t); ts.textContent = s; });
  return t;
};
// one title per state 0..n; FG_show puts up the title of state k
const FG_heads = (P, list) => list.map(parts => { const g = P.group(); FG_line(P, parts, -6.66, 3.45, 34, g); return g; });
const FG_show = (list, k, t) => list.forEach((g, i) => g.setAttribute('opacity', i === k ? SP.part([0, 0.3], t) : 0));
const FG_soft = row => { const m = Math.max(...row), c = row.map(v => Math.exp(v - m)), s = c.reduce((a, b) => a + b, 0); return c.map(v => v / s); };
const FG_heat = (r, v, scale) => { r.setAttribute('fill', v > 0 ? FG_C.B : FG_C.R); r.setAttribute('fill-opacity', Math.min(1, Math.abs(v) / scale)); };

// ---------- F1 · The loss in one line (1:37:29) ----------
// Idea: from each row take the right label's probability, log it, average, flip the sign: D1's loss in one line.
// Quote: "this is a vectorized form of that expression" (1:38:22). Picture: his per-example slide (p, log, nll).
// Moves: M01 (the ringed cell flies out and becomes a bar), M26 (arange(5) white = row numbers, ys yellow = rings),
// M35 (the other cells dim), M16 (the loss is one red number).
STEPVIS['2:f1'] = n => {
  const C_ = FG_C, ITOS = SAMPLING.itos, PR = DG.probs5, XS = [0, 5, 13, 13, 1], YS = [5, 13, 13, 1, 0], LOSS = DG.loss5, REST = 99, F = SP.SERIF, WH = SP.WHITE;
  const C = 0.4, GX = -5.6, GT = 2.3, RH = 0.46, maxP = Math.max(...PR), SX0 = -4.9, CS = 0.8, SLOT = [0, 1, null, 5, null, 13, null, 26];
  const pv = YS.map((y, i) => PR[i * 27 + y]), lg = pv.map(Math.log), maxp = Math.max(...pv);
  const P = stepPanel(['probs[arange(5), ys]', '.log()', '-.mean()'], 'Point at a cell or a bar to read it.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, [['xs', 'data'], ['xenc', 'data'], ['W', 'learned'], ['exp, normalise', 'recipe'], ['ys', 'target']], 'ys', {plainRecipe: true});
  const heads = FG_heads(P, [
    [['probs', C_.B], [' # 5 rows, 27 columns', C_.D]],
    [['probs[', C_.B], ['torch.arange(5)', C_.W], [', ', C_.B], ['ys', C_.Y], [']', C_.B]],
    [['probs[torch.arange(5), ys]', C_.Y], ['.log()', C_.B]],
    [['loss = -', C_.R], ['probs[torch.arange(5), ys].log()', C_.B], ['.mean()', C_.R]]]);
  // probs: first its true size, 5 x 27, then it shortens to the columns the labels use, with numbers and dots
  const rowY = i => GT - i * RH - 0.2, shown = j => SLOT.includes(j);
  const sx = j => { let s = SLOT.indexOf(j); if (s < 0) s = j < 5 ? 2 : j < 13 ? 4 : 6; return SX0 + s * CS + CS / 2; }, cx = (j, e) => SP.mix(GX + j * C + (C - 0.04) / 2, sx(j), e);
  const letters = ITOS.map(c => P.text(c, 0, GT + 0.27, 24, C_.G, F, 'middle'));
  const nums = XS.map((x, i) => P.text(String(i), 0, rowY(i), 30, WH, F, 'end'));
  const inL = XS.map((x, i) => P.text(ITOS[x], 0, rowY(i), 30, C_.G, F, 'end'));
  const grid = P.group(), cells = [], tx = [];
  for (let i = 0; i < 5; i++) for (let j = 0; j < 27; j++) {
    const r = P.el('rect', {y: -(GT - i * RH), width: C - 0.04, height: C - 0.04, fill: C_.B, 'fill-opacity': 0.06 + 0.85 * Math.sqrt(PR[i * 27 + j] / maxP)}, grid); r.dataset.c = i * 27 + j; cells.push(r);
    if (shown(j)) { const t = P.text(PR[i * 27 + j].toFixed(2), sx(j), rowY(i), 30, YS[i] === j ? C_.Y : '#BBBBBB', F, 'middle'); t.style.pointerEvents = 'none'; tx.push({t, one: YS[i] === j}); }
  }
  const dotsR = [2, 4, 6].map(s => { const g = P.group(); for (let i = 0; i < 5; i++) SP.hdots(P, SX0 + s * CS + CS / 2, rowY(i), g); g.style.pointerEvents = 'none'; return g; });
  const boxes = YS.map((y, i) => { const b = SP.box(P, [sx(y) - 0.37, rowY(i) + 0.21, 0.74, 0.42]); b.style.pointerEvents = 'none'; return b; });
  const ysT = YS.map((y, i) => { const t = P.text('ys = ' + ITOS[y], SX0 + 8 * CS + 0.2, rowY(i), 30, C_.Y, F); t.style.pointerEvents = 'none'; return t; });
  // the five bars: p, then log p hanging below 0, then flipped up: -log p; the dashed line is their mean
  const BX = i => -5.4 + i * 1.1, PB = -3.3, LB = -0.9, LS = 0.5, VY = -0.45;
  const pairT = YS.map((y, i) => P.text(ITOS[XS[i]] + ITOS[y], BX(i) + 0.35, PB - 0.3, 30, WH, F, 'middle'));
  const base = P.el('line', {x1: BX(0) - 0.15, x2: BX(4) + 0.85, stroke: C_.D, 'stroke-width': 0.03});
  const zero = P.text('0', BX(0) - 0.3, 0, 26, C_.D, F, 'end');
  const bars = pv.map((_, i) => { const r = P.el('rect', {'fill-opacity': 0.9}); r.dataset.i = i; return r; });
  const vrow = pv.map((_, i) => P.text('', BX(i) + 0.35, VY, 32, WH, F, 'middle'));
  const vname = P.text('', BX(0) - 0.3, VY, 30, WH, F, 'end');
  const mline = P.el('line', {x1: BX(0) - 0.15, x2: 0.5, y1: -(PB + LOSS * LS), y2: -(PB + LOSS * LS), stroke: C_.R, 'stroke-width': 0.04, 'stroke-dasharray': '0.15 0.1'});
  const big = P.text('loss = ' + LOSS.toFixed(2), 0.65, PB + LOSS * LS, 48, C_.R, F); big.dataset.big = 1;
  [...vrow, vname, ...pairT, base, zero, mline].forEach(x => { x.style.pointerEvents = 'none'; });
  const cell = i => [sx(YS[i]) - 0.2, rowY(i) - 0.2, 0.4, 0.4, 0];
  const geo = k => pv.map((p, i) => k === 0 ? cell(i) : k === 1 ? [BX(i), PB, 0.7, p / maxp * 1.6, 1]
    : k === 2 ? [BX(i), LB + lg[i] * LS, 0.7, -lg[i] * LS, 1] : [BX(i), PB, 0.7, -lg[i] * LS, 1]);
  const m1 = v => v.toFixed(2).replace('-', '−');
  const COL = [C_.Y, C_.Y, C_.B, C_.R], VAL = [null, i => pv[i].toFixed(2), i => m1(lg[i]), i => m1(-lg[i])], VN = ['', 'p', 'log p', '−log p'];
  function frame(k, mv, t) {
    const at = SP.at(mv, t), Q = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    const e = Q(1, 0), ring = Q(1, 1), fly = Q(1, 2);
    const dim = SP.mix(1, 0.35, fly);
    letters.forEach((x, j) => { x.setAttribute('x', cx(j, e)); x.setAttribute('font-size', SP.mix(24, 30, e) * 0.0115); SP.fade(x, (shown(j) ? 1 : 1 - e) * SP.mix(1, 0.45, ring)); });
    nums.forEach(x => { x.setAttribute('x', SP.mix(GX - 0.65, SX0 - 0.6, e)); SP.fade(x, SP.mix(0.45, 1, ring)); });
    inL.forEach(x => { x.setAttribute('x', SP.mix(GX - 0.15, SX0 - 0.1, e)); SP.fade(x, SP.mix(1, 0.45, ring)); });
    cells.forEach((r, q) => { const j = q % 27; r.setAttribute('x', cx(j, e) - (C - 0.04) / 2); SP.fade(r, (shown(j) ? 1 - e : 1 - e)); r.style.pointerEvents = !shown(j) && e > 0.5 ? 'none' : 'auto'; });
    tx.forEach(({t: x, one}) => SP.fade(x, e * (one ? 1 : dim)));
    dotsR.forEach(g => SP.fade(g, e * dim));
    // his pointer: thin yellow boxes, one row after another, on linear time
    const lin = i => k > 1 ? 1 : k < 1 || mv < 1 ? 0 : mv > 1 ? 1 : Math.max(0, Math.min(1, (t - i * 0.18) / 0.18));
    boxes.forEach((b, i) => { SP.fade(b, lin(i) > 0 ? 1 : 0); }); ysT.forEach((x, i) => SP.fade(x, lin(i)));
    // the boxed number goes down and becomes a bar; the source stays
    const A = geo(k === 0 ? 0 : k - 1), B = geo(k);
    bars.forEach((r, i) => {
      const mo = k === 1 ? 2 : 0, w = k === 1 ? [i * 0.12, 0.5 + i * 0.12] : [i * 0.05, 0.75 + i * 0.05], ee = mv > mo ? 1 : mv < mo ? 0 : SP.part(w, t), g = SP.mixG(A[i], B[i], k ? ee : 0);
      SP.put(r, g); SP.fade(r, g[4]); r.setAttribute('fill', COL[k]); r.style.pointerEvents = g[4] > 0.5 ? 'auto' : 'none';
    });
    const by = k === 2 ? SP.mix(PB, LB, mv > 0 ? 1 : at(0, [0, 0.4])) : k === 3 ? SP.mix(LB, PB, mv > 0 ? 1 : at(0, [0, 0.4])) : PB;
    base.setAttribute('y1', -by); base.setAttribute('y2', -by); zero.setAttribute('y', -by);
    const bo = k === 1 ? fly : k > 1 ? 1 : 0; SP.fade(base, bo); SP.fade(zero, bo);
    const vo = k === 1 ? Q(1, 2, [0.5, 1]) : k === 0 ? 0 : mv === 0 ? 0 : mv === 1 ? SP.part([0, 1], t) : 1;
    vrow.forEach((x, i) => { x.textContent = k ? VAL[k](i) : ''; x.setAttribute('fill', COL[k]); SP.fade(x, vo); });
    vname.textContent = VN[k]; vname.setAttribute('fill', COL[k]); SP.fade(vname, vo);
    SP.fade(mline, Q(3, 2)); SP.fade(big, Q(3, 3));
    pairT.forEach(x => SP.fade(x, bo));
  }
  function own() {
    const v = SP.vals(ownName(n, 'f1', 'loss'));
    strip.note(v ? 'your loss: ' + v[0].toFixed(4) + (Math.abs(v[0] - LOSS) < 1e-3 ? ', the same' : ', the reference is ' + LOSS.toFixed(4)) : 'reference W, seed 2147483647');
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[1000, m(1, 0), 500], [1300, m(1, 1), 500], [1300, m(1, 2)]],
    2: [[1100, m(2, 0), 300], [350, m(2, 1)]],
    3: [[1100, m(3, 0), 300], [350, m(3, 1), 500], [600, m(3, 2), 500], [500, m(3, 3)]],
  })[k];
  let played = 0;
  function go(k) {
    if (!k) { played = 0; clearTimeout(P.timer); frame(0, REST, 1); return; }
    const f = DE_from(P, played, k), list = f < k ? DE_chain(P, plan, b => frame(b, REST, 1), f, k) : plan(k);   // the whole line unlocks all 3 beats: the first play shows them in order
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => frame(k, REST, 1)]], 450);
  }
  const read = e => {
    const d = e.target.dataset || {};
    if (d.c !== undefined) { const i = Math.floor(d.c / 27), j = d.c % 27; P.say('row ' + i + ' (input "' + ITOS[XS[i]] + '"), "' + ITOS[j] + '" next: <em>' + PR[+d.c].toFixed(4) + '</em>' + (YS[i] === j ? ', the right label' : '')); }
    else if (d.i !== undefined) { const i = +d.i; P.say('<em>' + ITOS[XS[i]] + ITOS[YS[i]] + '</em>: p = ' + pv[i].toFixed(4) + ', log p = ' + lg[i].toFixed(4) + ', −log p = <em>' + (-lg[i]).toFixed(4) + '</em>'); }
    else if (d.big !== undefined && P.at >= 3) P.say('loss = <em>' + LOSS.toFixed(4) + '</em>');
    else P.say(null);
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(own);
  return P.box;
};
UNLOCK['2:f1'] = {beats: [[/probs\[\s*(torch\.arange|range|list\(\s*range)\(/], [/probs\[.*\]\s*\.log\(\)|torch\.log\(\s*probs\[/], [/\bloss\s*=\s*-.*\.mean\(\)|\.mean\(\)\s*\*\s*-\s*1/]],
  show: ['probs[torch.arange(5), ys]', 'probs[torch.arange(5), ys].log()', 'loss = -probs[torch.arange(5), ys].log().mean()']};

// ---------- F2 · Backward and update, 10 times (1:41:37) ----------
// Idea: loss.backward() fills W.grad; each number is how much that weight pushes the loss up. Step each weight
// a little the other way, and repeat: the loss falls.
// Quote: "nudged in the opposite direction of the gradient" (1:35:21). Picture: he reads the sign of W.grad[0,0],
// then prints loss.item() each step: 3.76, 3.74, 3.72.
// Moves: M19 (read the gradient as sign and size: six cells, a number, an arrow, a bar), M16 (one red number that falls).
STEPVIS['2:f2'] = n => {
  const C_ = FG_C, ITOS = SAMPLING.itos, L = DG.f2_losses, G = DG.grad0, W = DG.W0, gm = Math.max(...G.map(Math.abs)), REST = 99, F = SP.SERIF, WH = SP.WHITE;
  const P = stepPanel(['W.grad = None', 'loss.backward()', 'W.data += -0.1 * W.grad', '10 steps'], 'Point at a cell, a box or a dot to read it.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, [['xs', 'data'], ['xenc', 'data'], ['W', 'learned'], ['exp, normalise', 'recipe'], ['ys', 'target']], 'W', {plainRecipe: true});
  const heads = FG_heads(P, [
    [['loss = -probs[torch.arange(5), ys].log().mean()', C_.R]],
    [['W.grad = None', C_.G]],
    [['loss.backward()', C_.W], [' # fills W.grad', C_.D]],
    [['W.data += ', C_.Y], ['-0.1 * W.grad', C_.Y]],
    [['for k in range(10):', C_.Y], [' # forward, backward, update', C_.D]]]);
  // W and W.grad stay whole 27 x 27 pictures (owner's mark on the Huge sheet)
  const C = 0.15, GX = -6.75, GT = 2.3, rc = x => '"' + ITOS[Math.floor(x / 27)] + '" then "' + ITOS[x % 27] + '"';
  const hm = [P.group(), P.group()], hT = P.text('', GX + 13.5 * C, GT + 0.3, 34, WH, F, 'middle');
  for (let i = 0; i < 27; i++) for (let j = 0; j < 27; j++) [W, G].forEach((M, h) => {
    const v = M[i * 27 + j], r = P.el('rect', {x: GX + j * C, y: -(GT - i * C), width: C - 0.012, height: C - 0.012, fill: v > 0 ? C_.B : C_.R, 'fill-opacity': h ? 0.04 + 0.96 * Math.sqrt(Math.abs(v) / gm) : Math.min(1, Math.abs(v) / 3)}, hm[h]);   // sqrt: most of the gradient is small
    r.dataset[h ? 'g' : 'w'] = i * 27 + j;
  });
  const none = P.group();
  P.el('rect', {x: GX, y: -GT, width: 27 * C, height: 27 * C, fill: 'none', stroke: C_.D, 'stroke-width': 0.025, 'stroke-dasharray': '0.12 0.08'}, none);
  P.text('None', GX + 13.5 * C, GT - 13.5 * C, 44, C_.D, F, 'middle', none);
  none.style.pointerEvents = 'none';
  const brace = SP.brace(P, GX, GT - 27 * C - 0.06, GX + 27 * C, GT - 27 * C - 0.06, '27 × 27', {fs: 32, gap: 0.2, depth: 0.16}); brace.g.style.pointerEvents = 'none';
  // M19: the 5 right labels of emma. A click on a box reads its gradient and the step; one of them is read out on the canvas
  const CELLS = [[0, 5], [5, 13], [13, 13], [13, 1], [1, 0]].map(([a, b]) => a * 27 + b);
  const rings = CELLS.map(x => { const r = SP.rect(P, GX + (x % 27) * C - 0.025, GT - Math.floor(x / 27) * C + 0.025, C + 0.038, C + 0.038, {fill: 'transparent', stroke: C_.Y, 'stroke-width': 0.03}); r.dataset.m = x; return r; });
  const r0 = W.slice(0, 27), w0 = r0[5], g05 = G[5], WS = 1.2, CXc = 0.1, CHW = 1.5, CH = 3.5, CB = -2.1;
  const tag = P.text('W.grad[0, 5] = ' + SP.sgn(g05, 4), GX, GT - 27 * C - 1.0, 32, C_.Y, F); tag.style.pointerEvents = 'none';
  // M17 for one weight, W[0, 5] (.e): the loss along it, the slope = W.grad < 0, so raising it lowers the loss: step right
  const lp = w => { const r = r0.slice(); r[5] = w; const mx = Math.max(...r), z = r.reduce((a, v) => a + Math.exp(v - mx), 0); return r[5] - mx - Math.log(z); };
  const Lw = w => L[0] + (lp(w0) - lp(w)) / 5, ws = Array.from({length: 41}, (_, i) => w0 - WS + 2 * WS * i / 40), lv = ws.map(Lw);
  const lmin = Math.min(...lv), lmax = Math.max(...lv), cxw = w => CXc + (w - w0) / WS * CHW, cyl = v => CB + (v - lmin) / (lmax - lmin) * CH;
  const curveG = P.group(), axisG = P.el('g', {}, curveG), spotG = P.el('g', {}, curveG);
  curveG.style.pointerEvents = 'none';
  P.text('loss along W[0, 5]', cxw(w0 - WS), CB + CH + 0.42, 30, C_.G, F, 'start', axisG);
  P.el('polyline', {fill: 'none', stroke: C_.R, 'stroke-width': 0.035, points: ws.map((w, i) => cxw(w) + ',' + -cyl(lv[i])).join(' ')}, axisG);
  P.el('line', {x1: cxw(w0 - WS), x2: cxw(w0 + WS), y1: -(CB - 0.2), y2: -(CB - 0.2), stroke: C_.D, 'stroke-width': 0.02}, axisG);
  P.text('W[0, 5]', cxw(w0 + WS), CB - 0.5, 28, C_.G, F, 'end', axisG);
  const sl = g05 * (CH / (lmax - lmin)) / (CHW / WS), TL = 0.7;   // the slope on screen
  P.el('line', {x1: cxw(w0) - TL, x2: cxw(w0) + TL, y1: -(cyl(Lw(w0)) - sl * TL), y2: -(cyl(Lw(w0)) + sl * TL), stroke: WH, 'stroke-width': 0.03}, spotG);
  P.text('slope ' + SP.sgn(g05, 2), cxw(w0) - 0.25, cyl(Lw(w0)) - 0.4, 28, WH, F, 'end', spotG);
  const ball = P.el('circle', {r: 0.1, fill: C_.Y}), arrow = P.el('polyline', {fill: 'none', stroke: C_.Y, 'stroke-width': 0.035, 'stroke-linejoin': 'round'}), arrT = P.text('step', 0, 0, 28, C_.Y, F);
  [ball, arrow, arrT].forEach(x => { x.style.pointerEvents = 'none'; });
  // M16: the loss is one red number that changes in place; the dots are its history
  const AX = 2.75, sx = i => AX + i * 0.42, Y = v => -2.1 + (v - 3.55) / 0.25 * 3.5, chart = P.group();
  P.el('line', {x1: AX - 0.2, x2: sx(9) + 0.2, y1: 2.1, y2: 2.1, stroke: C_.D, 'stroke-width': 0.03}, chart);
  P.el('line', {x1: AX - 0.2, x2: AX - 0.2, y1: 2.1, y2: -1.5, stroke: C_.D, 'stroke-width': 0.03}, chart);
  [3.6, 3.7, 3.8].forEach(v => P.text(v.toFixed(1), AX - 0.33, Y(v), 28, C_.G, F, 'end', chart));
  [0, 4, 9].forEach(i => P.text(String(i + 1), sx(i), -2.45, 28, C_.G, F, 'middle', chart));
  P.text('step', sx(4.5), -2.85, 28, C_.D, F, 'middle', chart);
  const line = P.el('polyline', {fill: 'none', stroke: C_.R, 'stroke-width': 0.035}, chart); line.style.pointerEvents = 'none';
  const dots = L.map((v, i) => { const c = P.el('circle', {cx: sx(i), cy: -Y(v), r: 0.09, fill: C_.R}, chart); c.dataset.d = i; return c; });
  const big = P.text('', AX - 0.2, 2.1, 52, C_.R, F); big.style.pointerEvents = 'none';
  function frame(k, mv, t) {
    const at = SP.at(mv, t), Q = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    const nOn = Q(1, 0), gOn = Q(2, 0), dimG = Q(3, 0), cOn = Q(3, 1), spot = Q(3, 2), aOn = Q(3, 3), st1 = Q(3, 4), chOn = Q(4, 0);
    SP.fade(hm[0], k > 1 ? 0 : 1 - nOn); hm[0].style.pointerEvents = k <= 1 ? 'auto' : 'none';
    SP.fade(none, k === 1 ? nOn : k === 2 ? 1 - gOn : 0);
    SP.fade(hm[1], gOn * SP.mix(1, 0.35, dimG)); hm[1].style.pointerEvents = k >= 2 ? 'auto' : 'none';
    hT.textContent = k === 0 || (k === 1 && nOn < 0.5) ? 'W' : 'W.grad'; 
    rings.forEach((r, i) => { SP.fade(r, Q(2, 1, [i * 0.15, 0.4 + i * 0.15])); r.style.pointerEvents = k >= 2 ? 'auto' : 'none'; });
    SP.fade(tag, Q(2, 2));
    // beat 3 the curve, then the step. Beat 4 the chart, with the curve dimmed: 2 steps one by one, then 8 at a quick pace
    SP.fade(curveG, cOn * SP.mix(1, 0.35, chOn)); SP.fade(spotG, spot);
    const s1 = Q(4, 1), s2 = Q(4, 2), rest = k > 4 ? 1 : k < 4 ? 0 : mv > 3 ? 1 : mv < 3 ? 0 : t;
    const m = k < 4 ? 0 : 1 + s2 + 8 * rest, steps = k < 3 ? 0 : k === 3 ? st1 : Math.max(1, m - 1), last = k === 3 ? (st1 > 0.5 ? 1 : 0) : k < 3 ? 0 : Math.max(1, Math.min(9, Math.ceil(m - 0.001) - 1));
    SP.fade(chart, chOn); chart.style.pointerEvents = k >= 4 ? 'auto' : 'none';
    dots.forEach((d, i) => { SP.fade(d, i === 0 ? s1 : Math.max(0, Math.min(1, m - i))); d.style.pointerEvents = k >= 4 ? 'auto' : 'none'; });
    line.setAttribute('points', L.slice(0, k === 4 ? Math.max(1, Math.ceil(m - 0.001)) : 0).map((v, i) => sx(i) + ',' + -Y(v)).join(' '));
    big.textContent = 'loss ' + L[last].toFixed(4);
    const w = w0 - 0.1 * g05 * steps, bx = cxw(w), by = cyl(Lw(w));
    ball.setAttribute('cx', bx); ball.setAttribute('cy', -by); SP.fade(ball, spot);
    const ax0 = bx + 0.15, ax1 = bx + 0.15 + 0.7 * Math.sign(-g05), ao = aOn * SP.mix(1, 0.35, chOn);
    arrow.setAttribute('points', ax0 + ',' + -(by + 0.24) + ' ' + ax1 + ',' + -(by + 0.24) + ' ' + (ax1 - 0.13) + ',' + -(by + 0.34) + ' ' + ax1 + ',' + -(by + 0.24) + ' ' + (ax1 - 0.13) + ',' + -(by + 0.14));
    SP.fade(arrow, ao); SP.fade(arrT, ao); arrT.setAttribute('x', ax1 + 0.08); arrT.setAttribute('y', -(by + 0.24));
  }
  function own() {
    const v = SP.vals(ownName(n, 'f2', 'loss'));
    strip.note(v ? 'yours: ' + v[0].toFixed(4) + (Math.abs(v[0] - L[9]) < 1e-3 ? ', the same' : ', not ' + L[9].toFixed(4)) : 'reference W, seed 2147483647');
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[900, m(1, 0)]],
    2: [[900, m(2, 0), 400], [900, m(2, 1), 400], [400, m(2, 2)]],
    3: [[600, m(3, 0), 300], [800, m(3, 1), 400], [600, m(3, 2), 700], [400, m(3, 3), 300], [1000, m(3, 4)]],
    4: [[800, m(4, 0), 400], [500, m(4, 1), 500], [900, m(4, 2), 500], [1800, m(4, 3)]],
  })[k];
  let played = 0;
  function go(k) {
    if (!k) { played = 0; clearTimeout(P.timer); frame(0, REST, 1); return; }
    const f = DE_from(P, played, k), list = f < k ? DE_chain(P, plan, b => frame(b, REST, 1), f, k) : plan(k);   // the update line unlocks beats 3 and 4 together: the first play shows beat 3 first
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => frame(k, REST, 1)]], 450);
  }
  const read = e => {
    const d = e.target.dataset || {};
    if (d.w !== undefined) P.say('W ' + rc(+d.w) + ': <em>' + SP.sgn(W[+d.w], 4) + '</em>');
    else if (d.g !== undefined) P.say('W.grad ' + rc(+d.g) + ': <em>' + SP.sgn(G[+d.g], 4) + '</em>' + (G[+d.g] ? ', so this weight moves ' + SP.sgn(-0.1 * G[+d.g], 5) : ''));
    else if (d.m !== undefined) { const x = +d.m, v = G[x]; P.say('W.grad[' + Math.floor(x / 27) + ', ' + (x % 27) + '] = <em>' + SP.sgn(v, 4) + '</em>: the loss goes ' + (v > 0 ? 'up' : 'down') + ' if this weight goes up, so it moves <em>' + SP.sgn(-0.1 * v, 5) + '</em>'); }
    else if (d.d !== undefined) P.say('step ' + (+d.d + 1) + ': loss = <em>' + L[+d.d].toFixed(4) + '</em>');
    else P.say(null);
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(own);
  return P.box;
};
UNLOCK['2:f2'] = {beats: [[/\bW\.grad\s*=\s*None\b/], [/\bloss\.backward\(\)/], [/\bW(\.data)?\s*(\+=\s*-|-=)|\bW\.data\.add_\(|\bW\.data\s*=\s*W\.data\s*-/], [/\bW(\.data)?\s*(\+=\s*-|-=)|\bW\.data\.add_\(|\bW\.data\s*=\s*W\.data\s*-/]],
  show: ['W.grad = None', 'loss.backward()', 'W.data += -0.1 * W.grad', 'W.data += -0.1 * W.grad'], checks: [2, 3]};

// ---------- G1 · The loss with regularisation (1:53:02) ----------
// Idea: pulling W toward 0 is smoothing. W = 0 gives logits 0, counts 1, uniform rows. The term 0.01*(W**2).mean()
// is a spring to 0; the data pulls the rows toward the counts, the spring toward uniform, like D2's fake counts.
// Quote: "the strength of this regularization is exactly controlling the amount of counts" (1:53:47).
// Moves: M21 (W as a coloured grid that fades toward 0), M17 idea as a spring between W and the all-0 grid,
// M28 (the reg buttons redraw the curves, the grid and the row), M29 (the counts P[j] of part C stay as outlines).
STEPVIS['2:g1'] = n => {
  const C_ = FG_C, D = DG.g1, FD = PANELDATA['fg'], REGS = ['0.0', '0.01', '0.1', '1.0'], ITOS = SAMPLING.itos, J = ITOS.indexOf('j'), REST = 99, F = SP.SERIF, WH = SP.WHITE;
  const W0 = DG.W0, PJ = rowP(SAMPLING.N)[J];
  let reg = '0.01';
  const P = stepPanel(['the data loss', '+ reg * (W**2).mean()', 'after 20 steps'], 'Point at a dot, a cell or a bar to read it.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, [['xs', 'data'], ['xenc', 'data'], ['W', 'learned'], ['exp, normalise', 'recipe'], ['ys', 'target']], 'W', {plainRecipe: true});
  const heads = [0, 1, 2, 3].map(() => P.group());
  const headFill = () => {
    const r = String(+reg);
    [[['W = torch.randn((27, 27), generator=g)', C_.G]],
     [['nll = -probs[torch.arange(num), ys].log().mean()', C_.B]],
     [['loss = ', C_.W], ['nll', C_.B], [' + ' + r + '*(W**2).mean()', C_.Y]],
     [['W.data += -50 * W.grad', C_.W], [' # 20 times', C_.D]]].forEach((parts, i) => { heads[i].textContent = ''; FG_line(P, parts, -6.66, 3.45, 34, heads[i]); });
  };
  // left: the two loss curves over 20 steps; the yellow band between them is the term
  const left = P.group(), axes = P.el('g', {}, left), AX = -6.0, sx = i => AX + i * 0.27, Y = v => -2.6 + (v - 2.4) / 2.4 * 5.0;
  P.el('line', {x1: AX - 0.15, x2: sx(19) + 0.15, y1: 2.6, y2: 2.6, stroke: C_.D, 'stroke-width': 0.03}, axes);
  P.el('line', {x1: AX - 0.15, x2: AX - 0.15, y1: 2.6, y2: -2.4, stroke: C_.D, 'stroke-width': 0.03}, axes);
  [2.5, 3.0, 3.5, 4.0, 4.5].forEach(v => P.text(v.toFixed(1), AX - 0.3, Y(v), 26, C_.G, F, 'end', axes));
  [0, 9, 19].forEach(i => P.text(String(i + 1), sx(i), -2.9, 26, C_.G, F, 'middle', axes));
  P.text('step', AX - 0.3, -2.9, 26, C_.D, F, 'end', axes);
  const gap = P.el('polygon', {fill: C_.Y, 'fill-opacity': 0.18}, left);
  const lines = [0, 1].map(h => P.el('polyline', {fill: 'none', stroke: h ? C_.Y : C_.B, 'stroke-width': 0.035}, left));
  const dots = ['nll', 'loss'].map((key, h) => D[reg][key].map((_, i) => { const c = P.el('circle', {r: 0.055, fill: h ? C_.Y : C_.B}, left); c.dataset.d = key + ':' + i; return c; }));
  const yours = P.el('circle', {r: 0.16, fill: 'none', stroke: WH, 'stroke-width': 0.035}, left); yours.style.pointerEvents = 'none';
  const endT = [P.text('', -6.3, -3.4, 30, C_.B, F, 'start', left), P.text('', -3.3, -3.4, 30, C_.Y, F, 'start', left), P.text('', -6.3, -3.8, 30, C_.Y, F, 'start', left)];
  // right top: W (the whole picture), a spring, and W = 0, which is one flat picture
  const HC = 0.1, HX = 0.2, HT = 2.8, ZX = 4.1;
  P.text('W', HX + 13.5 * HC, HT + 0.28, 34, WH, F, 'middle');
  const cells = [];
  for (let i = 0; i < 27; i++) for (let j = 0; j < 27; j++) { const r = P.el('rect', {x: HX + j * HC, y: -(HT - i * HC), width: HC - 0.008, height: HC - 0.008}); r.dataset.w = i * 27 + j; cells.push(r); }
  const jrow = SP.box(P, [HX - 0.03, HT - J * HC + 0.03, 27 * HC + 0.05, HC + 0.05]); jrow.style.pointerEvents = 'none';
  const wb = SP.brace(P, HX, HT - 27 * HC - 0.05, HX + 27 * HC, HT - 27 * HC - 0.05, '27 × 27', {fs: 28, gap: 0.16, depth: 0.14}); wb.g.style.pointerEvents = 'none';
  const zeroG = P.group();
  SP.rect(P, ZX, HT, 27 * HC, 27 * HC, {fill: '#1c1c1c', stroke: '#555555', 'stroke-width': 0.015}, zeroG);
  P.text('W = 0', ZX + 13.5 * HC, HT + 0.28, 34, C_.G, F, 'middle', zeroG);
  const SPX = [HX + 27 * HC + 0.05, ZX - 0.05], SPY = HT - 13.5 * HC;
  const spring = P.el('polyline', {fill: 'none', stroke: C_.Y, 'stroke-linejoin': 'round', points: Array.from({length: 13}, (_, i) => {
    const x = SP.mix(SPX[0], SPX[1], i / 12), y = i === 0 || i === 12 ? SPY : SPY + (i % 2 ? 0.16 : -0.16); return x + ',' + -y; }).join(' ')}, zeroG);
  const sprT = P.text('', (SPX[0] + SPX[1]) / 2, SPY - 0.45, 30, C_.Y, F, 'middle', zeroG);
  zeroG.style.pointerEvents = 'none';
  const w2T = P.text('', 6.85, HT - 27 * HC - 0.3, 30, C_.Y, F, 'end'); w2T.style.pointerEvents = 'none';
  // right bottom: row j of the net (bars), the counts P[j] (outlines), and uniform (the spring's pull: W = 0)
  const rowG = P.group(), BX = i => 0.3 + i * 0.245, BB = -3.3, S = 3.5;
  P.text('after j', BX(0), -0.72, 32, WH, F, 'start', rowG);
  P.text('outlines: counts P[j]', 6.8, -0.72, 28, C_.G, F, 'end', rowG);
  ITOS.forEach((c, i) => P.text(c, BX(i) + 0.085, BB - 0.27, 24, WH, F, 'middle', rowG));
  const bars = ITOS.map((_, i) => { const r = P.el('rect', {x: BX(i), width: 0.17, fill: C_.B, 'fill-opacity': 0.85}, rowG); r.dataset.b = i; return r; });
  ITOS.forEach((_, i) => { const o = P.el('rect', {x: BX(i) - 0.02, y: -(BB + PJ[i] * S), width: 0.21, height: PJ[i] * S, fill: 'none', stroke: C_.G, 'stroke-width': 0.02}, rowG); o.style.pointerEvents = 'none'; });
  const uni = P.el('line', {x1: BX(0) - 0.05, x2: BX(26) + 0.22, y1: -(BB + S / 27), y2: -(BB + S / 27), stroke: C_.Y, 'stroke-width': 0.03, 'stroke-dasharray': '0.1 0.07'}, rowG); uni.style.pointerEvents = 'none';
  const uniT = P.text('W = 0', BX(26) + 0.22, BB + S / 27 + 0.22, 24, C_.Y, F, 'end', rowG); uniT.style.pointerEvents = 'none';
  let shownW = W0.slice(), shownB = W0.slice(J * 27, J * 27 + 27), over = null;
  const pts = (a, m) => a.slice(0, m).map((v, i) => sx(i) + ',' + -Y(v));
  function frame(k, mv, t) {
    const d = D[reg], at = SP.at(mv, t), Q = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    const m1 = Math.round(20 * Q(1, 1)), m2 = Math.round(20 * Q(2, 2));
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    SP.fade(left, SP.mix(1, 0.35, Q(3, 0))); SP.fade(axes, Q(1, 0));
    left.style.pointerEvents = k >= 1 ? 'auto' : 'none';
    lines[0].setAttribute('points', pts(d.nll, m1).join(' ')); lines[1].setAttribute('points', pts(d.loss, m2).join(' '));
    gap.setAttribute('points', m2 > 1 ? pts(d.loss, m2).concat(pts(d.nll, m2).reverse()).join(' ') : '');
    dots.forEach((ds, h) => ds.forEach((c, i) => { const v = d[h ? 'loss' : 'nll'][i]; c.setAttribute('cx', sx(i)); c.setAttribute('cy', -Y(v)); SP.fade(c, i < (h ? m2 : m1) ? 1 : 0); c.style.pointerEvents = i < (h ? m2 : m1) ? 'auto' : 'none'; }));
    // one nll at a time: at step 20 (before its update) in steps 1 and 2; of the trained W (after 20 updates) in step 3
    endT[0].textContent = k === 3 ? 'nll after 20 updates ' + d.final_nll.toFixed(4) : m1 >= 20 ? 'nll ' + d.nll[19].toFixed(4) : '';
    endT[1].textContent = m2 >= 20 && k < 3 ? 'loss ' + d.loss[19].toFixed(4) : '';
    endT[2].textContent = k === 3 ? 'loss at step 20 ' + d.loss[19].toFixed(4) : '';
    // the spring: none at reg 0, thicker for a stronger pull
    const r = +reg;
    SP.fade(zeroG, Q(2, 0));
    spring.setAttribute('stroke-width', r ? 0.02 + 0.016 * (Math.log10(r) + 3) : 0.015);
    spring.setAttribute('stroke-dasharray', r ? 'none' : '0.06 0.06'); spring.setAttribute('stroke', r ? C_.Y : C_.D);
    sprT.textContent = r ? String(r) : 'no spring';
    // W: random until step 3, then the W that 20 steps leave at this strength. A reg button moves the bars first, then the grid
    const tgt = k === 3 ? FD.W20[reg] : W0, tgtB = tgt.slice(J * 27, J * 27 + 27), e = Q(3, 1);
    const curW = over ? over.W.map((v, i) => SP.mix(v, tgt[i], over.eG)) : W0.map((v, i) => SP.mix(v, tgt[i], k === 3 ? e : 1));
    const curB = over ? over.B.map((v, i) => SP.mix(v, tgtB[i], over.eB)) : curW.slice(J * 27, J * 27 + 27);
    shownW = curW; shownB = curB;
    cells.forEach((c, i) => FG_heat(c, curW[i], 3));
    w2T.textContent = '(W**2).mean() = ' + (curW.reduce((a, v) => a + v * v, 0) / 729).toFixed(2); SP.fade(w2T, Q(2, 1));
    SP.fade(jrow, Q(3, 2)); SP.fade(rowG, Q(3, 3)); rowG.style.pointerEvents = k >= 3 ? 'auto' : 'none';
    const p = FG_soft(curB);
    bars.forEach((b, i) => { const h = p[i] * S * Q(3, 3); b.setAttribute('y', -(BB + h)); b.setAttribute('height', h); });
    own(m2 >= 20);
  }
  function own(show) {
    const v = SP.vals(ownName(n, 'g1', 'loss'));
    strip.note(!v ? 'reference W, seed 2147483647' : reg === '0.01' ? 'your loss at step 20: ' + v[0].toFixed(4) + ' (white ring)' : 'your run uses reg 0.01; this is reg ' + (+reg));
    SP.fade(yours, v && show && reg === '0.01' ? 1 : 0);
    if (v) { yours.setAttribute('cx', sx(19)); yours.setAttribute('cy', -Y(v[0])); }
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[500, m(1, 0), 300], [1500, m(1, 1)]],
    2: [[700, m(2, 0), 400], [400, m(2, 1), 400], [1500, m(2, 2)]],
    3: [[500, m(3, 0), 300], [1300, m(3, 1), 500], [300, m(3, 2), 300], [1000, m(3, 3)]],
  })[k];
  let played = 0;
  function go(k) {
    over = null;
    if (!k) { played = 0; clearTimeout(P.timer); frame(0, REST, 1); return; }
    const f = DE_from(P, played, k), list = f < k ? DE_chain(P, plan, b => frame(b, REST, 1), f, k) : plan(k);   // the term line unlocks beats 2 and 3 together: the first play shows them in order
    played = Math.max(played, k);
    SP.moves(P, [...list, [1, () => frame(k, REST, 1)]], 450);
  }
  REGS.forEach(r => {
    const b = el('button', null, 'reg ' + (+r)); b.type = 'button'; b.dataset.reg = r; b.setAttribute('aria-pressed', String(r === reg));
    b.addEventListener('click', () => {
      reg = r; P.bar.querySelectorAll('[data-reg]').forEach(x => x.setAttribute('aria-pressed', String(x === b))); headFill();
      over = {W: shownW.slice(), B: shownB.slice(), eG: 0, eB: 0};
      const k = P.at, pt = () => frame(k, REST, 1);
      SP.moves(P, [[800, t => { over.eB = SP.smooth(t); pt(); }, 500], [800, t => { over.eG = SP.smooth(t); pt(); }], [1, () => { over = null; pt(); }]]);
    });
    P.bar.appendChild(b);
  });
  const read = e => {
    const d = e.target.dataset || {};
    if (d.d !== undefined) { const [key, i] = d.d.split(':'), v = D[reg][key][+i]; P.say('step ' + (+i + 1) + ', reg ' + (+reg) + ': ' + key + ' = <em>' + v.toFixed(4) + '</em>' + (key === 'loss' ? ', of which the term is ' + (v - D[reg].nll[+i]).toFixed(4) : '')); }
    else if (d.w !== undefined) { const i = Math.floor(d.w / 27), j = d.w % 27; P.say('W[' + i + ', ' + j + '] ("' + ITOS[i] + '" then "' + ITOS[j] + '") = <em>' + SP.sgn(shownW[+d.w], 2) + '</em>'); }
    else if (d.b !== undefined) { const i = +d.b, p = FG_soft(shownB); P.say('"j" then <em>' + ITOS[i] + '</em>: net p = <em>' + p[i].toFixed(4) + '</em>, counts P = ' + PJ[i].toFixed(4) + ', uniform = 0.0370'); }
    else P.say(null);
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  headFill(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => frame(P.at, REST, 1));
  return P.box;
};
UNLOCK['2:g1'] = {beats: [[/\bloss\s*=\s*-?\s*(probs\[|torch\.log\(|-)/], [/\(\s*W\s*\*\*\s*2\s*\)\s*\.mean\(|\bW\.pow\(\s*2\s*\)\.mean\(|torch\.mean\(\s*W\s*\*\*\s*2/], [/\(\s*W\s*\*\*\s*2\s*\)\s*\.mean\(|\bW\.pow\(\s*2\s*\)\.mean\(|torch\.mean\(\s*W\s*\*\*\s*2/]],
  show: ['loss = -probs[torch.arange(num), ys].log().mean()', '+ 0.01*(W**2).mean()', '+ 0.01*(W**2).mean()'], checks: [2, 3]};

// ---------- G2 · Sample names from the net (1:54:33) ----------
// Idea: the same sampling loop; only p changes. One-hot the letter, xenc @ W plucks row ix of W, exp, normalise.
// The net is the count table in another form, so it gives the same names.
// Quotes: "really just plucks out the row of W corresponding to IX" (1:55:25); "these are identical models" (1:55:58).
// Moves: M24 (a yellow line runs from the lit one-hot cell to its row of W), M01 (that row lifts out and becomes the
// bars), M09 (Next letter: a yellow box hops over the bars and lands), M29 (the counts P of part C as outlines),
// and the net's names beside the count table's names (1:55:47), equal ones marked.
STEPVIS['2:g2'] = n => {
  const C_ = FG_C, ITOS = SAMPLING.itos, W = DG.W20, PN = rowP(SAMPLING.N), names = DG.g2_names, cnames = SAMPLING.names.map(x => x.name), REST = 99, F = SP.SERIF, WH = SP.WHITE, TEAL = '#52B6A4';
  const P = stepPanel(['xenc = one_hot([ix])', 'logits = xenc @ W', 'counts = logits.exp()', 'p = counts / sum'], 'Click Next letter. Point at a row to read it.', k => go(k));
  P.zero = true;
  const strip = SP.strip(P, [['xs', 'data'], ['xenc', 'data'], ['W', 'learned'], ['exp, normalise', 'recipe'], ['ys', 'target']], 'W', {plainRecipe: true});
  const heads = FG_heads(P, [
    [['W', C_.W], [' # the net trained in G1 (reg 0.01)', C_.D]],
    [['xenc = F.one_hot(torch.tensor([ix]), 27).float()', C_.W]],
    [['logits = ', TEAL], ['xenc', C_.W], [' @ ', C_.W], ['W', C_.B]],
    [['counts', C_.B], [' = logits.exp()', C_.W]],
    [['p', C_.Y], [' = counts / counts.sum(1, keepdims=True)', C_.W]]]);
  const clamp = FG_clamp, Y0 = 2.2, PITCH = 0.46, LX = -6.95, GC = 0.13, MX = -4.25, GT = 2.35, BS = 1.6, BARL = 4.9;
  const SLOTC = [0, 1, 2, 3, 4, 5, 6, 7].map(s => { const A = SP_HEX('#3A8EA8'), B = SP_HEX('#C4B600'); return 'rgb(' + A.map((c, j) => Math.round(SP.mix(c, B[j], s / 7))).join(',') + ')'; });
  // xenc on the left, as in Karpathy's line
  const layL = P.group(); layL.style.pointerEvents = 'none';
  const xName = P.text('', LX, Y0 + 0.55, 32, WH, F, 'start'), opAt = P.text('@', MX - 0.36, 0, 34, WH, F, 'middle'), opEq = P.text('=', -0.42, 0, 36, WH, F, 'middle');
  [xName, opAt, opEq].forEach(x => { x.style.pointerEvents = 'none'; });
  // W stays a whole 27 x 27 picture
  const wName = P.text('W', MX + 13.5 * GC, GT + 0.3, 34, WH, F, 'middle'), rowMid = i => GT - i * GC - GC / 2;
  const wrows = ITOS.map(() => P.group());
  for (let i = 0; i < 27; i++) for (let j = 0; j < 27; j++) { const r = P.el('rect', {x: MX + j * GC, y: -(GT - i * GC), width: GC - 0.01, height: GC - 0.01}, wrows[i]); FG_heat(r, W[i * 27 + j], 3); r.dataset.w = i * 27 + j; }
  const wb = SP.brace(P, MX, GT - 27 * GC - 0.05, MX + 27 * GC, GT - 27 * GC - 0.05, '27 × 27', {fs: 28, gap: 0.16, depth: 0.14}); wb.g.style.pointerEvents = 'none';
  const rowBox = SP.box(P, [MX - 0.03, 0, 27 * GC + 0.05, GC + 0.04]); rowBox.style.pointerEvents = 'none';
  // the result: first the 27 numbers in letter order, then sorted, then shortened to 7 rows and dots
  const list = DE_list(P, {top: 2.45, lx: 0.12, zx: BS, vx: 1.0, bu: 1, y0: Y0, pitch: PITCH, outline: true, hit: 'b'});
  const brk = [0, 1].map(() => P.el('path', {fill: 'none', stroke: WH, 'stroke-width': 0.03})); brk.forEach(b => { b.style.pointerEvents = 'none'; });
  const axisL = P.el('line', {stroke: C_.D, 'stroke-width': 0.02}); axisL.style.pointerEvents = 'none';
  const lb = SP.brace(P, 0.55, Y0 - 7 * PITCH - 0.32, 1.45, Y0 - 7 * PITCH - 0.32, '27', {fs: 28, gap: 0.14, depth: 0.12}); lb.g.style.pointerEvents = 'none';
  const sumT = P.text('', BS, Y0 - 7 * PITCH - 0.62, 32, C_.B, F); sumT.style.pointerEvents = 'none';
  const nameL = P.text('Logits', 0.0, Y0 + 0.55, 34, TEAL, F), nameC = P.text('counts', 0.0, Y0 + 0.55, 34, C_.B, F), nameP = P.text('Probabilities', 0.0, Y0 + 0.55, 34, C_.Y, F), legT = P.text('outlines: counts P', 6.9, Y0 + 0.55, 28, C_.G, F, 'end');
  [nameL, nameC, nameP, legT].forEach(x => { x.style.pointerEvents = 'none'; });
  const hopB = SP.box(P, [-0.1, 0, 6.7, PITCH - 0.03]); hopB.style.pointerEvents = 'none';
  // bottom: the net's names beside the count table's names (part C), equal ones marked. They arrive at the first Next letter
  const CW = 0.17, NY = -2.4, KY = -3.0, cols = [], botG = P.group();
  { let x = -5.2; names.forEach((s, i) => { cols.push(x); x += Math.max(s.length, cnames[i].length) * CW + 0.35; }); }
  botG.style.pointerEvents = 'none';
  P.text('net', -6.66, NY, 30, C_.B, F, 'start', botG); P.text('counts', -6.66, KY, 30, C_.G, F, 'start', botG);
  const netT = names.map((_, i) => P.text('', cols[i], NY, 30, WH, F, 'start', botG));
  const cntT = cnames.map((s, i) => P.text(s, cols[i], KY, 30, C_.G, F, 'start', botG));
  const eqT = names.map((_, i) => P.text('', cols[i] + Math.min(names[i].length, cnames[i].length) * CW / 2, (NY + KY) / 2, 28, C_.Y, F, 'middle', botG));
  const cur = P.el('rect', {height: 0.44, fill: 'none', stroke: C_.Y, 'stroke-width': 0.025, rx: 0.05}, botG);
  const noteT = P.text('', -6.66, -3.55, 28, C_.G, F, 'start', botG);
  let ni = 0, si = 0, from = 0, hit = -1, hopAt = -1, botOn = 0, swap = 1, L, hot = 0, V, kNow = 0;
  const walk = () => { const w = []; let a = 0; for (const ch of names[ni] || '') { const b = ITOS.indexOf(ch); w.push([a, b]); a = b; } return w; };
  // the row of W for this letter, its numbers, and which rows of the list stay: the top 4, the letter drawn next, the last
  function setIx(ix) {
    from = ix;
    const l = W.slice(ix * 27, ix * 27 + 27), c = l.map(Math.exp), s = c.reduce((a, b) => a + b, 0), p = c.map(v => v / s);
    const {order, rank} = DE_sortRank(l), w = walk(), keep = si < w.length && w[si][0] === ix ? w[si][1] : order[5];
    const rest = order.filter(i => i !== keep), named = [...rest.slice(0, 4), keep, rest[rest.length - 1]].sort((a, b) => rank[a] - rank[b]);
    const lo = Math.min(0, ...l), hi = Math.max(0, ...l), bu = BARL / (hi - lo);
    V = {l, c, s, p, cm: Math.max(...c), pm: Math.max(...p, ...PN[ix]), rank, plan: DE_plan(rank, named), bu, ax: BS - lo * bu};
    list.rows.forEach((r, i) => r.t.setAttribute('fill', '#BBBBBB'));
    layL.textContent = '';
    const rows = [0, 1, 2, 3, 4, ix <= 5 || ix === 26 ? 5 : ix, null, 26]; hot = rows.indexOf(ix);
    L = SP.onehot(P, rows.map(v => v === null ? null : ITOS[v]), hot, {parent: layL, pitch: PITCH, fs: 30, axis: 0.7}); SP.to(L.g, LX, Y0);
    L.box = SP.box(P, L.hotBox, L.g);
    xName.textContent = "xenc = one_hot('" + esc(ITOS[ix]) + "')";
    rowBox.setAttribute('y', -(GT - ix * GC + 0.015));
    opAt.setAttribute('y', -(Y0 - hot * PITCH)); opEq.setAttribute('y', -rowMid(ix));
  }
  function frame(k, mv, t) {
    kNow = k;
    const at = SP.at(mv, t), Q = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    const lin = (b, i, x, z) => k > b ? 1 : k < b ? 0 : mv > i ? 1 : mv < i ? 0 : clamp((t - x) / (z - x));
    heads.forEach((g, i) => SP.fade(g, i === k ? (k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    const obj = Q(1, 0), nm = Q(1, 1), empty = Q(2, 0), vB = lin(2, 1, 0, 0.33), rB = lin(2, 1, 0.33, 1), dimR = Q(2, 2), srt = Q(2, 3), sh = Q(2, 4), nmL = Q(2, 5), ex = Q(3, 0), d1 = Q(4, 0), d2 = Q(4, 1), pr = Q(4, 2);
    const growAt = i => k > 2 ? 1 : k < 2 ? 0 : mv > 2 ? 1 : mv < 2 ? 0 : SP.smooth(clamp((t - i / 27 * 0.6) / 0.4));
    SP.fade(layL, obj * swap); SP.fade(xName, nm * swap); SP.fade(opAt, empty * swap); SP.fade(opEq, empty * swap);
    L.rowG.forEach((g, r) => SP.fade(g, r === hot ? 1 : SP.mix(1, 0.3, dimR)));
    SP.fade(L.box, vB > 0 ? 1 : 0);
    // the row stays bright and the rest dim: W dims as a whole once the row has left
    const wDim = SP.mix(1, 0.6, ex);
    wrows.forEach((g, i) => SP.fade(g, (i === from ? 1 : SP.mix(1, 0.3, dimR)) * wDim));
    rowBox.setAttribute('width', (27 * GC + 0.05) * rB); SP.fade(rowBox, rB > 0 ? swap : 0);
    // the list
    const S = V.plan;
    SP.fade(list.g, empty > 0 ? swap : 0); list.g.style.pointerEvents = k >= 2 ? 'auto' : 'none';
    const fmt = (v, i) => ex === 0 ? SP.sgn(V.l[i]) : d1 === 0 ? (ex < 1 ? SP.mix(V.l[i], V.c[i], ex).toFixed(2).replace('-', '−') : V.c[i].toFixed(2)) : SP.mix(V.c[i], V.p[i], d1).toFixed(2);
    list.set(V.l, S, srt, sh, 1, fmt, null, null);
    list.rows.forEach((r, i) => {
      const g = growAt(i), l = V.l[i], wL = Math.abs(l) * V.bu * g, xL = l >= 0 ? V.ax : V.ax + l * V.bu, wC = V.c[i] / V.cm * BARL, w1 = V.p[i] / V.cm * BARL, w2 = V.p[i] / V.pm * BARL;
      const w = ex < 1 ? SP.mix(wL, wC, ex) : d2 > 0 ? SP.mix(w1, w2, d2) : SP.mix(wC, w1, d1);
      r.bar.setAttribute('x', SP.mix(xL, BS, ex)); r.bar.setAttribute('width', Math.max(0, w));
      const slot = S.named.indexOf(i), sc = slot < 0 ? C_.B : SLOTC[S.slot(slot)];
      r.bar.setAttribute('fill', i === hit ? C_.Y : pr > 0.5 ? sc : ex > 0.5 || l >= 0 ? C_.B : C_.R);
      r.out.setAttribute('x', BS); r.out.setAttribute('width', PN[from][i] / V.pm * BARL); SP.fade(r.out, pr);
      r.t.setAttribute('fill', i === hit ? C_.Y : '#BBBBBB');
      if (r.v) r.v.setAttribute('fill', ex === 0 ? SP.vc(l, 2) : i === hit ? C_.Y : WH);
    });
    // the bracket: empty first, round the whole list; it closes round the numbers when the list shortens
    const x0 = SP.mix(-0.05, 0.55, sh), x1 = SP.mix(6.7, 1.45, sh), yT = SP.mix(2.62, Y0 + 0.25, sh), yB = SP.mix(-2.2, Y0 - 7 * PITCH - 0.25, sh);
    brk[0].setAttribute('d', 'M' + (x0 + 0.1) + ' ' + -yT + 'H' + x0 + 'V' + -yB + 'H' + (x0 + 0.1)); brk[1].setAttribute('d', 'M' + (x1 - 0.1) + ' ' + -yT + 'H' + x1 + 'V' + -yB + 'H' + (x1 - 0.1));
    brk.forEach(b => SP.fade(b, empty * swap));
    axisL.setAttribute('x1', V.ax); axisL.setAttribute('x2', V.ax); axisL.setAttribute('y1', -SP.mix(2.55, Y0 + 0.25, sh)); axisL.setAttribute('y2', -SP.mix(-2.1, Y0 - 7 * PITCH - 0.25, sh)); SP.fade(axisL, (k >= 2 && (mv > 1 || k > 2) ? 1 : 0) * (1 - ex) * swap);
    SP.fade(lb.g, sh * swap);
    const sv = d1 === 0 ? V.s : SP.mix(V.s, 1, d1);
    sumT.textContent = 'sum = ' + sv.toFixed(2); sumT.setAttribute('fill', d1 > 0.5 ? C_.Y : C_.B); SP.fade(sumT, ex * swap);
    SP.fade(nameL, nmL * (1 - ex) * swap); SP.fade(nameC, ex * (1 - d1) * swap); SP.fade(nameP, pr * swap); SP.fade(legT, pr * swap);
    if (hopAt >= 0 && S.named.includes(hopAt)) { hopB.setAttribute('y', -(Y0 - S.slot(S.named.indexOf(hopAt)) * PITCH + (PITCH - 0.03) / 2)); SP.fade(hopB, 1); } else SP.fade(hopB, 0);
    SP.fade(botG, botOn);
  }
  function labels() {
    const w = walk();
    netT.forEach((t, i) => { t.textContent = i < ni ? names[i] : i === ni ? w.slice(0, si).map(x => ITOS[x[1]]).join('') : ''; t.setAttribute('fill', i === ni ? C_.Y : WH); });
    eqT.forEach((t, i) => { t.textContent = i < ni ? (names[i] === cnames[i] ? '=' : '≠') : ''; t.setAttribute('fill', names[i] === cnames[i] ? C_.Y : C_.D); });
    cntT.forEach((t, i) => t.setAttribute('fill', i < ni && names[i] === cnames[i] ? WH : C_.G));
    SP.fade(cur, ni < names.length ? 1 : 0);
    if (ni < names.length) { cur.setAttribute('x', cols[ni] - 0.08); cur.setAttribute('y', -(NY + 0.22)); cur.setAttribute('width', Math.max(names[ni].length, 2) * CW + 0.16); }
    const eq = names.slice(0, ni).filter((s, i) => s === cnames[i]).length;
    noteT.textContent = ni ? eq + ' of ' + ni + ' the same as the counts. 20 steps: close, not yet equal' : 'net: 20 steps of G1 (reg 0.01)';
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[500, m(1, 0), 300], [300, m(1, 1)]],
    2: [[500, m(2, 0), 300], [1200, m(2, 1), 400], [1200, m(2, 2), 900], [1000, m(2, 3), 700], [1000, m(2, 4), 300], [400, m(2, 5)]],
    3: [[1100, m(3, 0)]],
    4: [[900, m(4, 0), 500], [900, m(4, 1), 500], [500, m(4, 2)]],
  })[k];
  let played = 0;
  function go(k) {
    hit = -1; hopAt = -1; swap = 1; setIx(from);
    if (!k) { played = 0; clearTimeout(P.timer); frame(0, REST, 1); return; }
    const f = DE_from(P, played, k), list2 = f < k ? DE_chain(P, plan, b => frame(b, REST, 1), f, k) : plan(k);   // the answer unlocks all 4 beats: the first play shows them in order
    played = Math.max(played, k);
    SP.moves(P, [...list2, [1, () => frame(k, REST, 1)]], 450);
  }
  const locked = () => { const b = P.bar.querySelector('button[data-k="4"]'); if (b && b.dataset.state === 'lock') { P.say(P.lockMsg ? P.lockMsg(4) : 'Type the 4 lines first.'); return true; } return false; };
  const swapTo = ix => [[250, t => { swap = 1 - t; frame(4, REST, 1); }, 0], [1, () => { setIx(ix); hit = -1; hopAt = -1; frame(4, REST, 1); }, 0], [350, t => { swap = t; frame(4, REST, 1); }]];
  function next() {
    const w = walk();
    if (si >= w.length) { newName(); return; }
    const [a, b] = w[si], s0 = si;
    if (P.at !== 4) P.press(4);
    if (!botOn) { botOn = 1; labels(); }
    swap = 1; hit = -1; hopAt = -1; setIx(a);
    const p = V.p, drawn = V.plan.named, ws = drawn.map(i => p[i]), tot = ws.reduce((x, y) => x + y, 0);
    // M09: about 10 hops over the drawn rows, by weight, that slow down and land on the letter the reference run drew
    const hops = Array.from({length: 9}, () => { let r = Math.random() * tot, j = 0; while (j < drawn.length - 1 && (r -= ws[j]) > 0) j++; return drawn[j]; }).concat([b]);
    const say = 'From "' + esc(ITOS[a]) + '" the net drew <em>' + esc(ITOS[b]) + '</em>: p = ' + p[b].toFixed(4) + ' (counts P: ' + PN[a][b].toFixed(4) + ')' + (b === 0 ? '. The . ends the name.' : '');
    frame(4, REST, 1);
    const list2 = [[1500, t => { hopAt = hops[Math.min(9, Math.floor(10 * Math.sqrt(t)))]; frame(4, REST, 1); }, 200],
      [300, t => { if (t >= 1) { hit = b; si = s0 + 1; labels(); P.say(say); } frame(4, REST, 1); }, b ? 700 : 0]];
    SP.moves(P, b ? [...list2, ...swapTo(b)] : list2);
  }
  // the current name is finished at once (it shows in full), and the next one starts
  function newName() { ni = ni >= names.length ? 0 : ni + 1; si = 0; botOn = 1; hit = -1; hopAt = -1; if (P.at !== 4) P.press(4); labels(); SP.moves(P, swapTo(0)); P.say(null); }
  const mk = (label, f) => { const b = el('button', null, label); b.type = 'button'; b.addEventListener('click', () => { if (!locked()) f(); }); P.bar.appendChild(b); };
  mk('Next letter', () => { if (ni >= names.length) newName(); else next(); });
  mk('Next name', newName);
  function own() {   // a Mac run sends the list as "list of 5: 'cexza.', ..., ...": the first 3 names
    const x = ownName(n, 'g2', 'samples'), got = x ? [...String(x[1]).matchAll(/'([a-z]*\.)'/g)].map(m2 => m2[1]) : [];
    strip.note(!got.length ? 'reference W: the net of G1' : 'your run: ' + got.join(', ') + (got.every((s, i) => s === names[i]) ? ', the same as this net' : ', not the same as this net'));
  }
  const read = e => {
    const d = e.target.dataset || {}, h = e.target.closest && e.target.closest('[data-h]'), hh = h ? h.dataset.h : '';
    if (hh && P.at >= 2) { const j = +hh.slice(1); P.say('"' + esc(ITOS[from]) + '" then <em>' + esc(ITOS[j]) + '</em>: logit ' + SP.sgn(V.l[j], 4) + ', count ' + V.c[j].toFixed(4) + ', net p = <em>' + V.p[j].toFixed(4) + '</em>, counts P = ' + PN[from][j].toFixed(4)); }
    else if (d.w !== undefined) { const i = Math.floor(d.w / 27), j = d.w % 27; P.say('W[' + i + ', ' + j + '] ("' + esc(ITOS[i]) + '" then "' + esc(ITOS[j]) + '") = <em>' + SP.sgn(W[+d.w], 4) + '</em>'); }
    else P.say(null);
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  own(); labels(); setIx(0); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(own);
  return P.box;
};
UNLOCK['2:g2'] = {beats: [[/\bxenc\s*=\s*.*one_hot\(/], [/\blogits\s*=\s*(xenc\s*@\s*W\b|torch\.matmul\(\s*xenc\s*,\s*W\s*\)|xenc\.(matmul|mm)\(\s*W\s*\)|W\[\s*ix\s*\])/],
  [/\bcounts\s*=\s*(logits\.exp\(\s*\)|torch\.exp\(\s*logits\s*\))/], [ROWSUM('p')]],
  show: ['xenc = F.one_hot(torch.tensor([ix]), num_classes=27).float()', 'logits = xenc @ W', 'counts = logits.exp()', 'p = counts / counts.sum(1, keepdims=True)']};
