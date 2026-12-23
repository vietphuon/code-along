// Video 2 part C (C1 to C4) and D1, redone after the 3b1b harvest (2 Nov 2026). Group cd.
// Each STEPVIS and UNLOCK entry here replaces the old one in visuals.py.

// a dtype badge: a small box with "int32" or "float32" in it; set(s, flash) changes the text, flash 0..1 lights the box
function CD_badge(P, x, y) {
  const g = P.group(), r = P.el('rect', {x: x, y: -(y + 0.24), width: 1.8, height: 0.48, fill: 'none', stroke: '#888888', 'stroke-width': 0.03}, g);
  const t = P.text('', x + 0.9, y, 30, '#BBBBBB', SP.SERIF, 'middle', g);
  return {g, set: (s, flash) => { t.textContent = s; r.setAttribute('stroke', flash > 0 ? SP.rgb(1) : '#888888'); r.setAttribute('stroke-width', 0.03 + 0.01 * (flash || 0)); t.setAttribute('fill', flash > 0 ? '#FFFF00' : '#BBBBBB'); }};
}
// a 27 x 27 grid of counts, brightness = count; returns the group and its cells
function CD_grid(P, N, gx, gt, c, parent) {
  const g = P.el('g', {}, parent), mx = Math.max(...N.flat()), cells = [];
  for (let i = 0; i < 27; i++) for (let j = 0; j < 27; j++) {
    const f = Math.sqrt(N[i][j] / mx);
    cells.push(P.el('rect', {x: gx + j * c, y: -(gt - i * c), width: c - 0.012, height: c - 0.012, fill: '#58C4DD', 'fill-opacity': f * 0.92 + (N[i][j] ? 0.08 : 0)}, g));
  }
  return {g, cells};
}

// C1 · Karpathy: row 0 counts first letters; divide by the sum so the 27 numbers add up to 1.
// "we actually have to convert this to probabilities" (0:25:35). "the sum of p now is one" (0:26:15).
// Step 0: the grid N that the given code made, row 0 boxed. Step 1 plucks row 0 out as bars (M11, M35).
STEPVIS['2:c1'] = n => {
  const D = SAMPLING, ITOS = D.itos, W = 0.36, GAP = 0.08, H = 4.2, X0 = -5.2, Y0 = -2.4, L = 12, SY = 0.1, REST = 9, F = SP.SERIF;
  const P = stepPanel(['N[0]: counts', '.float()', 'p / p.sum()', 'sums to 1'], 'Drag a bar up or down in steps 1 to 3. Point at a bar to read it.', k => go(k));
  P.zero = true;
  const counts0 = D.row0.slice(), top = Math.max(...counts0);   // the count axis stays fixed while you drag
  let counts = counts0.slice(), dragged = false, own = false, total, p, S, pTop;
  function data() {
    const x = ownName(n, 'c1', 'p'), v = x && x[2];
    own = !dragged && !!(v && v.length === 27);
    total = counts.reduce((a, b) => a + b, 0);
    p = own ? v : counts.map(c => total ? c / total : 0);
    S = p.reduce((a, b) => a + b, 0); pTop = Math.max(...p) || 1;
  }
  const head = (segs) => { const g = P.group(); return [g, AB_line(P, segs, -6.66, 3.45, 34, g)]; };
  const [h0] = head([['N', '#58C4DD']]);
  const [h1] = head([['N[0]', '#58C4DD']]);
  const [h2] = head([['N[0].float()', '#58C4DD']]);
  const [h3, h3t] = head([['p = p / p.sum()', '#FFFF00']]);
  const sumT = P.el('tspan', {fill: '#FFFF00', 'font-family': F, dx: 0.35}, h3t);   // the divisor, a number
  const hs = [h0, h1, h2, h3];
  const badge = CD_badge(P, 5.0, 3.45);
  const src = P.text('', 6.81, -3.72, 24, '#BBBBBB', F, 'end');
  // step 0: the grid N, with row 0 in a yellow box. In step 1 the row lifts out as bars, and N shrinks to the corner and stays.
  const GC = 0.2, GX = -2.7, GT = 2.6, CXs = 4.55, CYs = 2.75, Sm = 0.38;
  const gridG = P.group(), grid = CD_grid(P, D.N, 0, 0, GC, gridG).g, rowBox = SP.rect(P, -0.04, 0.04, 27 * GC + 0.06, GC + 0.06, {fill: 'none', stroke: '#FFFF00'}, gridG);
  gridG.style.pointerEvents = 'none';
  const rowLab = P.text('N[0]', 0, 0, 30, '#FFFF00', F, 'end'); rowLab.style.pointerEvents = 'none';
  const base = P.el('line', {x1: X0 - 0.3, y1: -Y0, x2: X0 + 27 * (W + GAP), y2: -Y0, stroke: '#888888', 'stroke-width': 0.026});
  const tickC = P.group(), tickP = P.group(), tp = [];
  for (let k = 1; k <= 4; k++) {
    P.text(String(Math.round(top * k / 4)), X0 - 0.35, Y0 + H * k / 4, 28, '#BBBBBB', F, 'end', tickC);
    tp.push(P.text('', X0 - 0.35, Y0 + H * k / 4, 28, '#BBBBBB', F, 'end', tickP));
  }
  const letters = P.group();
  ITOS.forEach((c, i) => P.text(c, X0 + i * (W + GAP), Y0 - 0.32, 30, SP.WHITE, F, 'middle', letters));
  const bars = counts.map((_, i) => { const r = P.el('rect', {'fill-opacity': 0.85}); r.dataset.i = i; r.style.cursor = 'ns-resize'; return r; });
  const tags = [0, 1, 2].map(() => { const t = P.text('', 0, 0, 26, SP.WHITE, F, 'middle'); t.style.pointerEvents = 'none'; return t; });   // live numbers on the 3 tallest bars
  const live = P.text('', 3.0, 0.75, 34, '#FFFF00', F, 'middle'); live.style.pointerEvents = 'none';
  const end = P.group();
  P.text('0', -L / 2, SY + 0.5, 32, '#BBBBBB', F, 'middle', end);
  const endOne = P.text('1', L / 2, SY + 0.5, 32, '#BBBBBB', F, 'middle', end);
  // step 4: each letter on its piece where it fits, else under it (skipped where it would hit its neighbour)
  const stripL = P.group(), sl = ITOS.map(c => P.text(c, 0, SY, 30, '#000000', F, 'middle', stripL));
  function placeStrip() {
    const span = Math.abs(S - 1) < 1e-3 || !S ? 1 : S;
    let x = -L / 2, lastBelow = -99;
    sl.forEach((t, i) => {
      const w = p[i] / span * L, c = x + w / 2; x += w;
      t.setAttribute('x', c);
      if (w > 0.3) { t.setAttribute('y', -SY); t.setAttribute('fill', '#000000'); t.setAttribute('opacity', 1); return; }
      const ok = w > 0.001 && c - lastBelow > 0.4; if (ok) lastBelow = c;
      t.setAttribute('y', -(SY - 0.55)); t.setAttribute('fill', '#BBBBBB'); t.setAttribute('opacity', ok ? 1 : 0);
    });
  }
  const note = P.text('', 0, SY - 1.2, 38, '#FFFF00', F, 'middle', end);
  const fmt = v => v >= 10 ? String(Math.round(v)) : v.toFixed(3);
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    hs.forEach((g, i) => SP.fade(g, Math.min(k, 3) === i ? (k && k < 4 && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    SP.fade(src, k >= 1 ? 1 : 0); src.textContent = dragged ? 'your dragged counts' : k >= 3 && own ? 'your p (C1 run on the Mac)' : 'reference counts (names.txt)';
    // N: the row is boxed; then N shrinks to the corner and stays, dim
    const lift = B(1, 0), aside = B(1, 1), s = SP.mix(1, Sm, aside), gx = SP.mix(GX, CXs, aside), gy = SP.mix(GT, CYs, aside);
    SP.to(gridG, gx, gy, s); SP.fade(grid, SP.mix(1, 0.45, lift)); rowBox.setAttribute('stroke-width', 0.035 / s);
    rowLab.setAttribute('x', gx - 0.12); rowLab.setAttribute('y', -(gy - GC * s / 2));
    const axes = B(1, 1); [base, letters].forEach(g => SP.fade(g, k >= 4 ? 1 - B(4, 0, [0, 0.3]) : axes));
    const c2p = B(3, 1), sliver = B(3, 0);
    SP.fade(tickC, k >= 4 ? 0 : axes * (1 - c2p)); SP.fade(tickP, k >= 4 ? 1 - B(4, 0, [0, 0.3]) : c2p);
    // .float(): the badge flips from int32 to float32
    const f = B(2, 0), flash = k === 2 && mv === 0 ? 1 - SP.part([0.6, 1], t) : 0;
    badge.set(f >= 0.5 ? 'float32' : 'int32', flash); SP.fade(badge.g, k <= 3 ? 1 : 0);
    // the bars. Beat 3 is two moves: divide on the counts axis, so they drop to a sliver; hold; then the axis rescales to p
    let x = -L / 2; const span = Math.abs(S - 1) < 1e-3 || !S ? 1 : S, sp = B(4, 0);
    bars.forEach((r, i) => {
      const c = counts[i], bx = X0 + i * (W + GAP) - W / 2, h0 = Math.max(c / top * H, 0.004), hS = Math.max(p[i] / top * H, 0.006), hP = Math.max(p[i] / pTop * H, 0.004);
      let g = k === 0 ? [GX + i * GC, GT - GC, GC, GC] : [bx, Y0, W, k < 3 ? h0 : SP.mix(SP.mix(h0, hS, sliver), hP, c2p)];
      if (k === 1 && mv === 0) { const e = SP.part([i * 0.014, 0.6 + i * 0.014], t); g = [SP.mix(GX + i * GC, bx, e), SP.mix(GT - GC, Y0, e), SP.mix(GC, W, e), SP.mix(GC, h0, e)]; }
      if (k === 4) { const w = Math.max(p[i] / span * L - 0.02, 0.002), e = mv === 0 ? SP.part([i * 0.012, 0.6 + i * 0.012], t) : 1; g = SP.mixG(g, [x + 0.01, SY - 0.275, w, 0.55], e); x += p[i] / span * L; }
      SP.put(r, g); r.setAttribute('fill', SP.rgb(c2p)); SP.fade(r, k === 0 ? 0 : 1);
      r.setAttribute('fill-opacity', k === 4 && i % 2 ? SP.mix(0.85, 0.62, sp) : 0.85); r.style.pointerEvents = k ? 'auto' : 'none';
    });
    const big = counts.map((c, i) => [c, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
    tags.forEach((q, j) => {
      const [c, i] = big[j], d = k < 3 ? c : c2p > 0 ? p[i] : c / SP.mix(1, own || !total ? 1 : total, sliver);
      const hh = k < 3 ? c / top * H : SP.mix(SP.mix(c / top * H, p[i] / top * H, sliver), p[i] / pTop * H, c2p);
      q.textContent = fmt(d); q.setAttribute('x', X0 + i * (W + GAP)); q.setAttribute('y', -(Y0 + hh + 0.2));
      SP.fade(q, k >= 4 ? 1 - B(4, 0, [0, 0.3]) : k >= 2 ? 1 : axes);
    });
    // p.sum(), live, while the bars divide
    const one = Math.abs(S - 1) < 1e-3;
    live.textContent = 'p.sum() = ' + (sliver < 1 ? Math.round(SP.mix(total, 1, sliver)) : +S.toPrecision(5));
    SP.fade(live, k === 3 ? B(3, 0, [0, 0.15]) : 0); live.setAttribute('fill', one ? '#FFFF00' : '#FC6255');
    SP.fade(end, B(4, 1)); SP.fade(stripL, B(4, 1));
  }
  function labels() {
    tp.forEach((t, j) => { t.textContent = (pTop * (j + 1) / 4).toFixed(3); });
    const one = Math.abs(S - 1) < 1e-3;
    sumT.textContent = own && !one ? '' : '÷ ' + total;   // a p of your own that does not add up to 1 was not divided by this total
    endOne.textContent = one ? '1' : +S.toPrecision(5);
    note.textContent = 'p.sum() = ' + (one ? '1' : +S.toPrecision(5));
    note.setAttribute('fill', one ? '#FFFF00' : '#FC6255');
    placeStrip();
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[1100, m(1, 0), 400], [800, m(1, 1)]],
    2: [[900, m(2, 0)]],
    3: [[1200, m(3, 0), 700], [1100, m(3, 1)]],
    4: [[1500, m(4, 0), 300], [600, m(4, 1)]],
  })[k];
  const {go, rest} = AB_player(P, plan, frame, REST);
  const reset = el('button', null, 'Reset counts'); reset.type = 'button';
  reset.addEventListener('click', () => { counts = counts0.slice(); dragged = false; data(); labels(); rest(); P.say(null); });
  P.bar.appendChild(reset);
  // hover, tap and drag
  const say = i => '<em>' + ITOS[i] + '</em>: ' + counts[i] + ' names start with it, p = <em>' + p[i].toFixed(4) + '</em>';
  let drag = -1;
  const svgY = e => { const ctm = P.svg.getScreenCTM(); if (!ctm) return null; const m = ctm.inverse(); return -(e.clientX * m.b + e.clientY * m.d + m.f); };
  const barAt = e => { const i = e.target.dataset && e.target.dataset.i; return i === undefined ? -1 : +i; };
  P.svg.addEventListener('pointerdown', e => {
    const i = barAt(e); if (i < 0) return;
    P.say(say(i));
    if (P.at === 4) return;   // the strip is not draggable: drag in beats 1 to 3
    drag = i; P.svg.setPointerCapture(e.pointerId); e.preventDefault();
  });
  P.svg.addEventListener('pointermove', e => {
    if (drag < 0) { const i = barAt(e); P.say(i < 0 ? null : say(i)); return; }
    const sy = svgY(e); if (sy === null) return;
    counts[drag] = Math.max(0, Math.min(top, Math.round((sy - Y0) / H * top)));
    dragged = true; data(); labels(); rest(); P.say(say(drag));
  });
  // on a phone, a touch on a bar drags the bar; a touch anywhere else still scrolls the page
  P.svg.addEventListener('touchstart', e => { if (barAt(e) >= 0 && P.at !== 4) e.preventDefault(); }, {passive: false});
  const up = () => { drag = -1; };
  P.svg.addEventListener('pointerup', up); P.svg.addEventListener('pointercancel', up);
  P.svg.addEventListener('pointerleave', e => { if (drag < 0 && e.pointerType === 'mouse') P.say(null); });   // a lifted finger keeps its readout
  // start at step 0, the grid; a Mac run of C1 brings the owner's own p
  data(); labels(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { data(); labels(); rest(); });
  return P.box;
};
UNLOCK['2:c1'] = {beats: [[/\bp\s*=\s*N\[\s*0\b/], [/\bp\s*=\s*N\[[^\]]*\]\s*\.(float|to|type|double)\(/, /\bp\s*=\s*p\s*\.(float|to|type|double)\(/],
  [/\bp\s*(\/=|=\s*p\s*\/)/], [/\bp\s*(\/=|=\s*p\s*\/)/]],
  show: ['p = N[0]', 'p = N[0].float()', 'p = p / p.sum()', 'p = p / p.sum()'], checks: [4, 3]};

// C2 · Karpathy: multinomial takes probabilities and gives back an index; wide pieces win more often.
// "you give me probabilities and I will give you integers" (0:26:43). "we'd expect 60% of them to be zero" (0:29:04).
// New: .item() shrinks the tensor box to a plain int; "Draw 100 times" piles the draws under the pieces (M09, M10).
STEPVIS['2:c2'] = n => {
  const D = SAMPLING, ITOS = D.itos, L = 12, SY = 0.55, SH = 0.75, NY = 2.3, RY = -1.55, REST = 9, F = SP.SERIF;
  const P = stepPanel(['p: 27 pieces', 'g: the seed', 'multinomial', '.item()'], 'Point at a piece to read it.', k => play(k));
  P.zero = true;
  let p, own1, ownIx, ix, free = false, edges = [], many = null, manyA = null, HK = 1, manyE = 1;   // many: draws per letter, or null
  function data() {
    const x = ownName(n, 'c1', 'p'), v = x && x[2];
    own1 = !!(v && v.length === 27 && Math.abs(v.reduce((a, b) => a + b, 0) - 1) < 1e-3);   // the strip needs a p that adds up to 1
    p = own1 ? v : D.p0;
    const y = ownName(n, 'c2', 'ix'), yv = y && (y[2] && y[2].length === 1 ? y[2][0] : /^\d+$/.test(y[1]) ? +y[1] : null);   // .item() gives digits, a tensor gives values
    ownIx = Number.isInteger(yv) && yv >= 0 && yv < 27 ? yv : null;
    if (!free) ix = ownIx !== null ? ownIx : D.c2_ix;
    let acc = 0; edges = p.map(v => { const e = [acc, acc + v]; acc += v; return e; });
    HK = 2.3 / Math.max(...p);
  }
  const code = (s, color, fs) => { const g = P.group(); P.text(s, -6.66, 3.45, fs || 32, color, SP.MONO, 'start', g); return g; };
  const codes = [code('p', '#58C4DD'), code('g = torch.Generator().manual_seed(2147483647)', '#58C4DD'),
    code('torch.multinomial(p, num_samples=1, replacement=True, generator=g)', '#FFFF00', 28), code('ix = torch.multinomial(...).item()', '#FFFF00')];
  const codeMany = code('torch.multinomial(p, num_samples=100, replacement=True)', '#FFFF00');
  const strip = P.group(), pieces = ITOS.map((c, i) => { const r = P.el('rect', {height: SH, y: -(SY + SH)}, strip); r.dataset.i = i; return r; });
  const marks = ITOS.map(c => { const t = P.text(c, 0, SY + SH / 2, 28, '#000000', F, 'middle', strip); t.style.pointerEvents = 'none'; return t; });
  P.text('0', -L / 2 - 0.12, SY + SH / 2, 30, '#BBBBBB', F, 'end', strip); P.text('1', L / 2 + 0.12, SY + SH / 2, 30, '#BBBBBB', F, 'start', strip);
  // each letter on its piece where it fits, else under it (skipped where it would hit its neighbour): the rule of C1's strip
  function placeMarks(M) {
    let lastBelow = -99;
    marks.forEach((t, i) => {
      const w = p[i] * L, c = -L / 2 + (edges[i][0] + edges[i][1]) / 2 * L; t.setAttribute('x', c);
      if (w > 0.32) { t.setAttribute('y', -(SY + SH / 2)); t.setAttribute('fill', '#000000'); SP.fade(t, 1); return; }
      const ok = w > 0.001 && c - lastBelow > 0.36 && !M; if (ok) lastBelow = c;
      t.setAttribute('y', -(SY - 0.28)); t.setAttribute('fill', '#BBBBBB'); SP.fade(t, ok ? 1 : 0);
    });
  }
  const needle = P.group();
  P.el('polygon', {points: '-0.2,-0.42 0.2,-0.42 0,0', fill: '#FFFF00'}, needle);
  P.el('line', {x1: 0, x2: 0, y1: -0.42, y2: -0.85, stroke: '#FFFF00', 'stroke-width': 0.037}, needle);
  const gTag = P.text('g', 0.3, 0.7, 32, '#58C4DD', F, 'start', needle);
  gTag.setAttribute('y', -0.7);
  // the result: a tensor in a box, then .item() shrinks the box away and leaves the plain int
  const tbox = P.el('rect', {y: -(RY + 0.42), height: 0.84, rx: 0.05, fill: 'none', stroke: '#FFFF00', 'stroke-width': 0.035});
  const res3 = P.text('', 0, RY, 48, '#FFFF00', F, 'middle'), res4 = P.text('', 0, RY, 48, '#FFFF00', F, 'middle');
  const letter = P.text('', 0, RY - 1.05, 42, '#BBBBBB', F, 'middle');
  const src = P.text('', 6.81, -3.72, 24, '#BBBBBB', F, 'end');
  // many draws: one pile per piece, hanging under the strip; the dashed outline is p
  const hist = P.group(), cols = ITOS.map((c, i) => { const r = P.el('rect', {fill: '#FFFF00', 'fill-opacity': 0.85}, hist); r.dataset.i = i; return r; });
  const ghosts = ITOS.map(() => { const r = P.el('rect', {fill: 'none', stroke: '#BBBBBB', 'stroke-width': 0.025, 'stroke-dasharray': '0.07 0.05'}, hist); r.style.pointerEvents = 'none'; return r; });
  const manyT = P.text('', -6.66, -3.2, 32, '#FFFF00', F, 'start', hist);
  P.text('dashed = p', -6.66, -3.72, 26, '#BBBBBB', F, 'start', hist);
  const cx = i => -L / 2 + (edges[i][0] + edges[i][1]) / 2 * L;
  const share = (m, i) => { const t = m ? m.reduce((a, b) => a + b, 0) : 0; return t ? m[i] / t : 0; };
  // the whole picture at beat k, move mv, time t of that move. Slide, hold, drop, hold, then the piece lights and the box appears.
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]), M = !!many;
    codes.forEach((g, i) => SP.fade(g, !M && k === i + 1 ? (mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    SP.fade(codeMany, +M);
    SP.fade(strip, B(1, 0));
    pieces.forEach((r, i) => {
      const w = p[i] * L, hl = i === ix && !M ? B(3, 2, [0, 0.4]) : 0;
      r.setAttribute('x', -L / 2 + edges[i][0] * L); r.setAttribute('width', Math.max(w - 0.02, 0));
      r.setAttribute('fill', hl > 0.5 ? '#FFFF00' : i % 2 ? '#3d8fa6' : '#58C4DD');
    });
    placeMarks(M);
    const mx = SP.mix(0, cx(ix), B(3, 0)), my = SP.mix(NY, SY + SH + 0.04, B(3, 1));
    needle.setAttribute('transform', 'translate(' + mx + ' ' + -my + ')'); SP.fade(needle, M ? 0 : B(2, 0));
    SP.fade(gTag, 1 - B(3, 0, [0, 0.5]));
    res3.textContent = 'tensor([' + ix + '])'; res4.textContent = String(ix);
    const shrink = B(4, 0, [0, 0.7]), bw = SP.mix(3.9, 0.8, shrink), box = B(3, 2, [0.3, 1]);
    tbox.setAttribute('x', -bw / 2); tbox.setAttribute('width', bw);
    SP.fade(tbox, M ? 0 : box * (1 - B(4, 0, [0.6, 1])));
    SP.fade(res3, M ? 0 : box * (1 - B(4, 0, [0, 0.45]))); SP.fade(res4, M ? 0 : B(4, 0, [0.3, 0.8]));
    letter.textContent = 'itos[' + ix + "] = '" + ITOS[ix] + "'";
    letter.setAttribute('fill', free ? '#FC6255' : '#BBBBBB');
    SP.fade(letter, M ? 0 : k >= 4 ? B(4, 1) : free ? B(3, 2, [0.5, 1]) : 0);
    src.textContent = (own1 ? 'your p from C1' : 'reference p (names.txt)') + (ownIx !== null && !free && !M ? ', your ix from C2' : '') + (M || free ? ', Math.random' : '');
    SP.fade(src, k >= 1 ? 1 : 0);
    SP.fade(hist, +M); hist.style.pointerEvents = M ? 'auto' : 'none';
    if (M) ITOS.forEach((c, i) => {
      const x = -L / 2 + edges[i][0] * L, w = Math.max(p[i] * L - 0.02, 0), top = SY - 0.1;
      const h = Math.min(SP.mix(share(manyA, i), share(many, i), SP.smooth(manyE)) * HK, 3.0);
      SP.put(cols[i], [x, top - h, w, h]); SP.put(ghosts[i], [x, top - p[i] * HK, w, p[i] * HK]);
    });
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[900, m(1, 0)]],
    2: [[800, m(2, 0)]],
    3: [[900, m(3, 0), 500], [700, m(3, 1), 450], [800, m(3, 2)]],
    4: [[1000, m(4, 0), 400], [600, m(4, 1)]],
  })[k];
  const {go, rest} = AB_player(P, plan, frame, REST);
  function play(k) { free = false; many = null; data(); go(k); }
  const any = el('button', null, 'Draw without the seed'); any.type = 'button';
  any.addEventListener('click', () => {
    let u = Math.random(), i = 0; while (i < 26 && u >= p[i]) { u -= p[i]; i++; }
    free = true; many = null; ix = i; P.press(3);
    SP.moves(P, [...plan(3), [1, () => frame(3, REST, 1)]], 450);
    P.say('This draw gave <em>' + ITOS[i] + '</em> (p = ' + p[i].toFixed(4) + '). Wide pieces win more often.');
  });
  const hundred = el('button', null, 'Draw 100 times'); hundred.type = 'button';
  hundred.addEventListener('click', () => {
    manyA = many ? many.slice() : new Array(27).fill(0);
    many = manyA.slice();
    for (let d = 0; d < 100; d++) { let u = Math.random(), i = 0; while (i < 26 && u >= p[i]) { u -= p[i]; i++; } many[i]++; }
    const tot = many.reduce((a, b) => a + b, 0), top = many.indexOf(Math.max(...many));
    manyT.textContent = tot + ' draws';
    P.press(3); P.tween(900, t => { manyE = t; frame(3, REST, 1); });
    P.say('<em>' + tot + '</em> draws: <em>' + ITOS[top] + '</em> came ' + many[top] + ' times (' + (100 * share(many, top)).toFixed(1) + '%, p = ' + (100 * p[top]).toFixed(1) + '%)');
  });
  P.bar.append(any, hundred);
  const read = e => {
    const i = e.target.dataset && e.target.dataset.i;
    if (i === undefined) { P.say(null); return; }
    P.say('<em>' + ITOS[+i] + '</em>: p = ' + p[+i].toFixed(4) + (many ? ', drawn ' + many[+i] + ' of ' + many.reduce((a, b) => a + b, 0) : ', the piece from ' + edges[+i][0].toFixed(4) + ' to ' + edges[+i][1].toFixed(4)));
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);   // a tap reads a piece too
  data(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { free = false; many = null; data(); rest(); });
  return P.box;
};
UNLOCK['2:c2'] = {beats: [[ANY], [ANY], [/torch\.multinomial\(/], [/\bix\s*=\s*(.*\.item\(\)|int\(\s*torch\.multinomial)/]],
  show: ['p', 'g', 'ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g)', 'ix = torch.multinomial(...).item()'], checks: [4, 3]};

// C3 · Karpathy: the model is a loop. Take the row of the last letter, draw the next letter, stop at the dot.
// "think through it from the model's eyes" (0:34:43). It only sees the last letter (ix); the uniform p gives garbage (0:35:42).
// Steps follow the three lines: the row N[ix] lights in the grid, the draw hops over the bars (M09), the letter joins out.
STEPVIS['2:c3'] = n => {
  const N = C3REF.N, ITOS = SAMPLING.itos, BW = 0.25, BS = 0.32, H = 3.0, X0 = -2.0, Y0 = -1.45, GC = 0.13, GX = -6.5, GT = 1.85, REST = 9, F = SP.SERIF;
  const OY = -2.75, OX = -5.5, OC = 0.4;
  const P = stepPanel(['p = N[ix]', 'random.choices', 'out.append'], 'Click Next letter. Point at a bar to read it.', k => play(k));
  P.zero = true;
  let names, own = false, ni = 0, cur = 0, walk = [], uni = false, uniNames = [], hops = [], hNow = new Array(27).fill(0), hFrom = hNow;
  function data() {
    const x = ownLocal(n, 'c3', 'names'), got = x ? [...String(x[1]).matchAll(/'([a-z]*\.)'/g)].map(m => m[1]) : [];
    own = got.length > 0; names = own ? got : C3REF.names;
  }
  const toWalk = name => { const w = []; let a = 0; for (const ch of name) { const b = ITOS.indexOf(ch); w.push([a, b]); a = b; } return w; };
  const pick = a => { const r = uni ? new Array(27).fill(1) : N[a], tot = r.reduce((x, y) => x + y, 0); let u = Math.random() * tot, b = 0; while (b < 26 && u >= r[b]) { u -= r[b]; b++; } return b; };
  const randWalk = () => { const w = []; let a = 0; do { const b = pick(a); w.push([a, b]); a = b; } while (a !== 0 && w.length < 30); return w; };
  const heads = SP.heads(P, [['N', '#58C4DD'], ['p = N[ix]', '#58C4DD'], ['ix = random.choices(range(27), weights=p)[0]', '#FFFF00'], ['out.append(itos[ix])', '#FFFF00']]);
  const headU = SP.heads(P, [['p = torch.ones(27) / 27', '#FC6255']])[0];
  const listT = P.text('', -6.66, 2.72, 26, '#888888', F);   // the names made so far stay, dim
  // the grid N stays whole; the row ix is boxed, and a short straight arrow points from it to the bars
  const grid = CD_grid(P, N, GX, GT, GC);
  const rowBox = SP.box(P, [GX - 0.03, 0, 27 * GC + 0.05, GC + 0.05]);
  const rowLab = P.text('', GX - 0.08, 0, 26, '#FFFF00', F, 'end');
  const arrow = P.group(), AX0 = GX + 27 * GC + 0.1, AX1 = X0 - BW / 2 - 0.1;
  P.el('line', {x1: AX0, x2: AX1 - 0.1, y1: 0, y2: 0, stroke: '#FFFF00', 'stroke-width': 0.03}, arrow);
  P.el('polygon', {points: AX1 + ',0 ' + (AX1 - 0.17) + ',-0.085 ' + (AX1 - 0.17) + ',0.085', fill: '#FFFF00'}, arrow);
  // a copy of the row lifts out of the grid and lands on the feet of the bars; the row itself stays (M01)
  const liftG = P.group(), lift = ITOS.map(() => P.el('rect', {fill: '#58C4DD'}, liftG)); liftG.style.pointerEvents = 'none';
  const bars = ITOS.map((c, i) => {
    P.text(c, X0 + i * BS, Y0 - 0.3, 28, SP.WHITE, F, 'middle');
    const r = P.el('rect', {x: X0 + i * BS - BW / 2, width: BW, 'fill-opacity': 0.85}); r.dataset.i = i; return r;
  });
  const needle = P.el('polygon', {points: '-0.17,-0.34 0.17,-0.34 0,0', fill: '#FFFF00'});
  // out: one cell per letter; the last letter is yellow, the ones before it are grey, and ix sits under the yellow one
  P.text('out', -6.66, OY, 32, '#BBBBBB', F);
  const cells = Array.from({length: 31}, () => P.text('', 0, OY, 42, '#BBBBBB', F, 'middle'));
  const fly = P.text('', 0, 0, 42, '#FFFF00', F, 'middle');
  const ixT = P.text('', 0, OY - 0.55, 28, '#FFFF00', F, 'middle');
  const src = P.text('', 6.81, -3.72, 24, '#BBBBBB', F, 'end');
  const rowH = a => { if (uni) return new Array(27).fill(H * 0.6); const r = N[a], m = Math.max(...r) || 1; return r.map(v => v / m * H); };
  const barX = i => X0 + i * BS, cellX = j => OX + j * OC;
  function makeHops() {   // about seven hops by weight, slowing down, landing on the drawn letter
    const b = (walk[cur] || [0, 0])[1]; hops = [];
    for (let j = 0; j < 7; j++) hops.push(pick((walk[cur] || [0, 0])[0]));
    hops.push(b);
  }
  // the picture of draw cur at time t of beat k; the beats before k are done
  function frame(k, t) {
    const [a, b] = walk[cur] || [0, 0], hs = rowH(a);
    heads.forEach((g, i) => SP.fade(g, i === k && !(uni && k === 1) ? (k ? SP.part([0, 0.3], t) : 1) : 0));
    SP.fade(headU, uni && k === 1 ? SP.part([0, 0.3], t) : 0);
    const done = names.slice(0, ni + (k === 3 && b === 0 && !uni && walk === nameWalk ? 1 : 0));
    const q = s => "'" + (s.length > 10 ? s.slice(0, 9) + '…' : s) + "'";   // a long name is cut, so the list stays on screen
    listT.textContent = uni ? 'uniform: [' + uniNames.map(q).join(', ') + ']' : 'names = [' + done.map(q).join(', ') + (done.length < names.length ? (done.length ? ', ' : '') + '...' : '') + ']';
    // the row ix in the grid, and the arrow to the bars
    const ry = GT - a * GC, rowO = k >= 1 && !uni ? (k === 1 ? SP.part([0, 0.25], t) : 1) : 0;
    rowBox.setAttribute('y', -(ry + 0.025)); SP.fade(rowBox, rowO);
    rowLab.textContent = ITOS[a]; rowLab.setAttribute('y', -(ry - GC / 2)); SP.fade(rowLab, rowO);
    SP.fade(grid.g, uni ? 0.25 : k === 2 ? SP.mix(1, 0.3, SP.part([0, 0.2], t)) : k === 3 ? 0.3 : 1);
    arrow.setAttribute('transform', 'translate(0 ' + -(ry - GC / 2) + ')'); SP.fade(arrow, k >= 1 && !uni ? (k === 1 ? SP.part([0.15, 0.4], t) : 1) : 0);
    // the copy of the row flies, then the bars of row ix grow from its place
    const fl = k === 1 && !uni ? SP.part([0.15, 0.6], t) : 1, grow = k === 1 ? SP.part([0.5, 1], t) : 1, m = Math.max(...N[a]) || 1;
    lift.forEach((r, i) => { SP.put(r, [SP.mix(GX + i * GC, barX(i) - BW / 2, fl), SP.mix(ry - GC, Y0, fl), SP.mix(GC - 0.012, BW, fl), SP.mix(GC - 0.012, 0.03, fl)]); r.setAttribute('fill-opacity', Math.sqrt(N[a][i] / m) * 0.92 + 0.08); });
    SP.fade(liftG, k === 1 && !uni && t > 0.12 && fl < 1 ? 1 : 0);
    // the bars of row ix
    hNow = k === 0 ? hFrom.map(h => SP.mix(h, 0, SP.smooth(t))) : k === 1 ? hFrom.map((h, i) => SP.mix(h, hs[i], grow)) : hs;
    let hop = -1, landed = false;
    if (k === 2) { const T = hops.map((_, j) => 0.85 * (1 - Math.pow(1 - (j + 1) / hops.length, 1.6))); hop = 0; T.forEach((x, j) => { if (t >= x) hop = Math.min(j + 1, hops.length - 1); }); hop = hops[hop]; landed = t >= T[T.length - 1]; }
    if (k === 3) { hop = b; landed = true; }
    bars.forEach((r, i) => { SP.put(r, [barX(i) - BW / 2, Y0, BW, hNow[i]]); r.setAttribute('fill', i === hop && landed ? '#FFFF00' : i === hop ? '#c8e9f2' : '#58C4DD'); });
    SP.fade(needle, hop >= 0 ? 1 : 0);
    if (hop >= 0) needle.setAttribute('transform', 'translate(' + barX(hop) + ' ' + -(Y0 + hNow[hop] + 0.06) + ')');
    // out, with the letter of this draw flying in on beat 3
    const prev = walk.slice(0, cur).map(w => ITOS[w[1]]), f = k === 3 ? SP.part([0, 0.8], t) : 0, inOut = k === 3 && f >= 1;
    const shown = inOut ? prev.concat(ITOS[b]) : prev, last = shown.length - 1;
    cells.forEach((c, j) => { c.textContent = shown[j] || ''; c.setAttribute('x', cellX(j)); c.setAttribute('fill', j === last && !uni ? '#FFFF00' : '#888888'); });
    fly.textContent = ITOS[b]; SP.fade(fly, k === 3 && f < 1 ? 1 : 0);
    fly.setAttribute('x', SP.mix(barX(b), cellX(prev.length), f)); fly.setAttribute('y', -SP.mix(Y0 + hs[b] + 0.4, OY, f));
    const ixNow = inOut ? b : a, right = last < 0 || cellX(last) < 3.5;   // ix sits right of the last letter, or under it near the edge
    ixT.textContent = (right ? '← ' : '') + 'ix = ' + ixNow + (last < 0 ? ' (.)' : '');
    ixT.setAttribute('x', last < 0 ? cellX(0) - 0.2 : right ? cellX(last) + 0.3 : cellX(last));
    ixT.setAttribute('y', -(right ? OY : OY - 0.55)); ixT.setAttribute('text-anchor', right ? 'start' : 'middle');
    SP.fade(ixT, uni ? 0 : 1);   // a uniform p uses no letter at all
    src.textContent = uni ? 'uniform p: every letter 1/27, Math.random' : walk !== nameWalk ? 'counts of the 40 names, Math.random' : own ? 'your names (C3 run in this page)' : "reference names (CPython's random, seed 2147483647)";
  }
  let nameWalk = [];
  const setWalk = w => { walk = w; cur = 0; };
  const startName = () => { if (uni) { setWalk(randWalk()); } else { nameWalk = toWalk(names[ni]); setWalk(nameWalk); } };
  const F1 = t => frame(1, t), F2 = t => frame(2, t), F3 = t => frame(3, t), from = () => { hFrom = hNow.slice(); };
  const plan = k => ({
    1: [[1, from, 0], [1400, F1]],
    2: [[1, makeHops, 0], [2000, F2]],
    3: [[1000, F3]],
  })[k];
  const {go, rest} = AB_player(P, plan, (k, mv, t) => frame(k, t), REST);
  function play(k) { if (!k) { cur = 0; hFrom = hNow.slice(); } go(k); }
  const toRow = () => SP.moves(P, plan(1));
  // one draw from start to end: the row lights, hold, the hops, hold, the letter flies to out
  function draw() {
    from(); makeHops(); P.press(3);
    SP.moves(P, [[1000, F1, 500], [1700, F2, 400], [800, F3]]);
    const [a, b] = walk[cur], tot = uni ? 27 : N[a].reduce((x, y) => x + y, 0);
    P.say('From <em>' + ITOS[a] + '</em> the draw gave <em>' + ITOS[b] + '</em>: ' + (uni ? '1 of 27' : N[a][b] + ' of ' + tot) + (b === 0 ? '. The . ends the name.' : '.'));
  }
  const mk = (label, f) => { const b = el('button', null, label); b.type = 'button'; b.addEventListener('click', () => { clearTimeout(P.timer); f(b); }); P.bar.appendChild(b); return b; };
  mk('Next letter', () => {
    if (P.at === 3) {
      if (walk[cur][1] === 0 || cur === walk.length - 1) {   // the name is done (a . or the 30-letter cap): start the next one
        if (uni) uniNames = uniNames.concat(walk.map(w => ITOS[w[1]]).join('')).slice(-3); else ni = (ni + 1) % names.length;
        startName();
      } else cur++;
    }
    draw();
  });
  mk('Next name', () => {
    if (!uni && walk === nameWalk) ni = (ni + 1) % names.length;
    startName(); P.press(1); toRow(); P.say(null);
  });
  mk('A name without the seed', () => { setWalk(randWalk()); P.press(1); toRow(); P.say('This name uses Math.random, not the seed. Click Next letter.'); });
  const uBtn = mk('Uniform p', b => {
    uni = !uni; b.setAttribute('aria-pressed', String(uni)); startName(); P.press(1); toRow();
    P.say(uni ? 'Every letter 1/27: no counts. Click Next letter.' : null);
  });
  uBtn.setAttribute('aria-pressed', 'false');
  const read3 = e => {
    const i = e.target.dataset && e.target.dataset.i, a = walk[cur] ? walk[cur][0] : 0, r = N[a];
    P.say(i === undefined ? null : uni ? '<em>' + ITOS[+i] + '</em>: 1/27 = 0.037' : '<em>' + ITOS[+i] + '</em>: ' + r[+i] + ' of ' + r.reduce((x, y) => x + y, 0) + ' pairs after ' + ITOS[a] + ' in the 40 names');
  };
  P.svg.addEventListener('pointermove', read3); P.svg.addEventListener('click', read3);   // a tap reads a bar too
  data(); startName(); makeHops(); P.press(0); frame(0, 1);
  LIVE_UPD.push(() => { data(); ni = 0; if (!uni) startName(); makeHops(); clearTimeout(P.timer); hFrom = hNow.slice(); rest(); });
  return P.box;
};
UNLOCK['2:c3'] = {beats: [[/\b\w+\s*=\s*N\[\s*ix\b/, /weights\s*=\s*N\[/, /random\.choices\([^)\n]*N\[\s*ix\b/], [/random\.choices\(/],
  [/\bout\s*(\.append\(|\+=|\.extend\()|\bout\s*=\s*out\s*\+/]],
  show: ['p = N[ix]', 'ix = random.choices(range(27), weights=p)[0]', 'out.append(itos[ix])'], checks: [3, 2]};

// C4 · Karpathy: divide each row by its own sum; keepdim makes the sums a (27, 1) column that is copied 27 times.
// "divide all the rows by their respective sums" (0:38:23). Without keepdim, "normalizing the columns instead" (0:48:04).
// The shape sentences became shape glyphs; beat 3 shows the copies of the sums sliding over the grid before the divide.
STEPVIS['2:c4'] = n => {
  const N = SAMPLING.N, ITOS = SAMPLING.itos, C = 0.19, GX = -6.6, GT = 2.35, RX = GX + 27 * C + 0.12, OX = RX + 0.4, TX = OX + 0.5, REST = 9, F = SP.SERIF;
  const P = stepPanel(['N.float()', 'P.sum(1, ...)', 'P /= ...', 'rows add up'], 'Point at a cell to read it.', k => go(k));
  P.zero = true;
  let keep = true;
  const rs = N.map(r => r.reduce((a, b) => a + b, 0)), maxN = Math.max(...N.flat()), maxR = Math.max(...rs);
  const div = (i, j) => keep ? rs[i] : rs[j];   // keepdims=False: the (27,) sums line up as a row, so column j gets row j's sum
  const Pm = () => N.map((r, i) => r.map((v, j) => v / div(i, j)));
  let PV = Pm(), maxP = Math.max(...PV.flat()), sums = PV.map(r => r.reduce((a, b) => a + b, 0));
  const cells = [], grid = P.group();
  for (let i = 0; i < 27; i++) for (let j = 0; j < 27; j++) {
    const r = P.el('rect', {x: GX + j * C, y: -(GT - i * C), width: C - 0.015, height: C - 0.015}, grid); r.dataset.c = i * 27 + j; cells.push(r);
  }
  const sumCells = [], sumG = P.group(), outCells = [], outG = P.group();
  for (let i = 0; i < 27; i++) {
    const s = P.el('rect', {width: C - 0.015, height: C - 0.015, fill: '#FFFF00'}, sumG); s.dataset.s = i; sumCells.push(s);
    const o = P.el('rect', {x: OX, y: -(GT - i * C), width: C - 0.015, height: C - 0.015}, outG); o.dataset.o = i; outCells.push(o);
  }
  // his matrix shows about 3 items, dots, then the last (gpt 003134): 3 copies of the sums slide, then dots and the last, then the whole grid recolours at once
  const copyG = P.group(), CP = [0, 1, 2, 26], copies = CP.map(() => P.el('rect', {fill: '#FFFF00', 'fill-opacity': 0.3, stroke: '#FFFF00', 'stroke-width': 0.012}, copyG)); copyG.style.pointerEvents = 'none';
  const dotsH = SP.hdots(P, GX + 14.5 * C, GT - 13.5 * C, copyG, '#FFFF00'), dotsV = SP.vdots(P, GX + 13.5 * C, GT - 14.5 * C, copyG, '#FFFF00');
  const head = P.text('', -6.66, 3.45, 34, '#58C4DD', SP.MONO);
  // the shape of what the line makes, as a picture: a square, a column, a row, or copies
  const GXg = TX + 0.1, GYg = 2.3, GS = 1.6, NG = 8;
  const glyph = P.group(), gl = Array.from({length: NG}, () => P.el('rect', {fill: '#FFFF00', 'fill-opacity': 0.55, stroke: '#FFFF00', 'stroke-width': 0.02}, glyph));
  const sq = P.el('rect', {x: GXg, y: -GYg, width: GS, height: GS, fill: 'none', stroke: '#58C4DD', 'stroke-width': 0.035}, glyph);
  const shapeT = P.text('', GXg + GS + 0.35, GYg - GS / 2, 34, '#BBBBBB', F, 'start', glyph);
  const badge = CD_badge(P, GXg + GS + 0.35, GYg - GS / 2 - 0.7);
  const cap = P.text('', TX, 0.15, 36, '#BBBBBB', F);
  const src = P.text('reference N (names.txt); your P has 729 values, not sent back', 6.81, -3.72, 24, '#BBBBBB', F, 'end');
  const LINE = {true: ['N', 'P = N.float()', 'P.sum(1, keepdims=True)', 'P /= P.sum(1, keepdims=True)', 'P.sum(1)'], false: ['N', 'P = N.float()', 'P.sum(1)', 'P /= P.sum(1)', 'P.sum(1)']};
  const row0 = () => sums[0];
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    head.textContent = LINE[keep][k]; SP.fade(head, k && mv === 0 ? SP.part([0, 0.3], t) : 1);
    head.setAttribute('fill', k >= 3 ? '#FFFF00' : '#58C4DD');
    // the copies: keepdims=True slides a column over the grid's columns, False slides a row over its rows
    const land = j => j === 0 ? B(3, 0) : j < 3 ? B(3, 1, [(j - 1) * 0.4, (j - 1) * 0.4 + 0.6]) : B(3, 2), on = k === 3 && mv < 3;
    copies.forEach((r, q) => {
      const j = CP[q], e = land(j);
      if (keep) SP.put(r, [SP.mix(RX, GX + j * C, e), GT - 26 * C - C + 0.015, C - 0.015, 27 * C - 0.015]);
      else SP.put(r, [GX, SP.mix(GT + 0.08, GT - j * C - C + 0.015, e), 27 * C - 0.015, C - 0.015]);
      SP.fade(r, on && e > 0 ? 1 : 0);
    });
    const dd = on ? B(3, 2) : k === 3 && mv === 3 ? 1 - SP.smooth(t) : 0; SP.fade(dotsH, keep ? dd : 0); SP.fade(dotsV, keep ? 0 : dd);
    const rc = B(3, 3);   // the divide: the whole grid at once
    for (let i = 0; i < 27; i++) for (let j = 0; j < 27; j++) {
      const c = cells[i * 27 + j], f = SP.mix(Math.sqrt(N[i][j] / maxN), Math.sqrt(PV[i][j] / maxP), rc);
      c.setAttribute('fill', SP.rgb(rc)); c.setAttribute('fill-opacity', f * 0.92 + (N[i][j] ? 0.08 : 0));
    }
    // the sums: a column right of the grid, or a row above it
    sumCells.forEach((s, i) => {
      if (keep) { s.setAttribute('x', RX); s.setAttribute('y', -(GT - i * C)); } else { s.setAttribute('x', GX + i * C); s.setAttribute('y', -(GT + C + 0.08)); }
      const e = k > 2 ? 1 : k < 2 ? 0 : mv === 0 ? SP.part([i * 0.02, 0.4 + i * 0.02], t) : 1;
      s.setAttribute('fill-opacity', Math.sqrt(rs[i] / maxR) * e * (k === 4 ? SP.mix(1, 0.4, B(4, 0)) : 1));
    });
    outCells.forEach((o, i) => {
      const ok = Math.abs(sums[i] - 1) < 1e-3, e = k > 4 ? 1 : k < 4 ? 0 : mv === 0 ? SP.part([i * 0.015, 0.4 + i * 0.015], t) : 1;
      o.setAttribute('fill', ok ? '#FFFF00' : '#FC6255'); o.setAttribute('fill-opacity', 0.85 * e);
    });
    // the glyph: (27, 27) for N and P, the sums as a column or a row, then their copies fill the square
    const e3 = k > 3 ? 1 : k < 3 ? 0 : mv === 0 ? 0.25 * SP.smooth(t) : mv === 1 ? 0.25 + 0.25 * SP.smooth(t) : mv === 2 ? 0.5 + 0.5 * SP.smooth(t) : 1, thin = GS / NG;
    gl.forEach((r, j) => {
      const sh = j * thin * e3;
      if (keep) SP.put(r, [GXg + sh, GYg - GS, thin - 0.02, GS]); else SP.put(r, [GXg, GYg - thin - sh, GS, thin - 0.02]);
      SP.fade(r, k === 2 || k === 3 ? (j === 0 ? (k === 2 && mv === 0 ? SP.part([0, 0.4], t) : 1) : k === 3 ? (e3 * NG > j ? 1 : 0) : 0) : 0);
    });
    SP.fade(sq, k <= 1 ? 1 : k === 3 ? e3 : 0);
    const full = k <= 1 || (k === 3 && e3 >= 1);
    shapeT.textContent = full ? '(27, 27)' : k === 2 || k === 3 ? (keep ? '(27, 1)' : '(27,)') : '';
    shapeT.setAttribute('x', GXg + (full || !keep || k === 3 ? GS : thin) + 0.35); shapeT.setAttribute('y', -(full || keep ? GYg - GS / 2 : GYg - thin / 2));
    SP.fade(glyph, k <= 3 ? 1 : 0);
    const f = B(1, 0, [0.25, 0.5]);
    badge.set(f >= 0.5 ? 'float32' : 'int32', k === 1 && mv === 0 ? 1 - SP.part([0.6, 1], t) : 0);
    SP.fade(badge.g, k <= 1 ? 1 : 0);
    const CAP = [['', ''], ['', ''], ['one sum per row', 'lines up as a row'], ['copied across', 'copied down'],
      ['every row = 1', 'P[0].sum() = ' + row0().toFixed(2)]];
    cap.textContent = CAP[k][keep ? 0 : 1];
    cap.setAttribute('fill', k === 4 ? (keep ? '#FFFF00' : '#FC6255') : '#BBBBBB');
    SP.fade(cap, k && mv === 0 ? SP.part([0.3, 0.6], t) : k ? 1 : 0);
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[1000, m(1, 0)]],
    2: [[1300, m(2, 0)]],
    3: [[800, m(3, 0), 300], [800, m(3, 1), 300], [600, m(3, 2), 400], [1000, m(3, 3)]],
    4: [[1400, m(4, 0)]],
  })[k];
  const {go, rest} = AB_player(P, plan, frame, REST);
  [true, false].forEach(v => {
    const b = el('button', null, 'keepdims=' + (v ? 'True' : 'False')); b.type = 'button'; b.dataset.kd = v;
    b.setAttribute('aria-pressed', String(v === keep));
    b.addEventListener('click', () => {
      keep = v; PV = Pm(); maxP = Math.max(...PV.flat()); sums = PV.map(r => r.reduce((a, c) => a + c, 0));
      P.bar.querySelectorAll('[data-kd]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      const k = Math.max(P.at, 3); P.press(k);
      SP.moves(P, [...plan(k), [1, () => frame(k, REST, 1)]], 450);
    });
    P.bar.appendChild(b);
  });
  const read4 = e => {
    const d = e.target.dataset || {};
    if (d.c !== undefined) { const i = Math.floor(d.c / 27), j = d.c % 27, s = ITOS[i] + ITOS[j];
      P.say('<em>' + s + '</em>: N = ' + N[i][j] + (P.at >= 3 ? ', P = <em>' + PV[i][j].toFixed(4) + '</em> (divided by ' + div(i, j) + ')' : '')); }
    else if (d.s !== undefined) P.say('sum of row <em>' + ITOS[+d.s] + '</em> = ' + rs[+d.s]);
    else if (d.o !== undefined) P.say('row <em>' + ITOS[+d.o] + '</em> of P adds up to <em>' + sums[+d.o].toFixed(4) + '</em>');
    else P.say(null);
  };
  P.svg.addEventListener('pointermove', read4); P.svg.addEventListener('click', read4);   // a tap reads a cell too
  P.press(0); frame(0, REST, 1);
  return P.box;
};
UNLOCK['2:c4'] = {beats: [[/\bP\s*=\s*(N\s*\.\s*(float|to|type|double)\(|\(\s*N\s*\+\s*0)/],
  [/\bP\.sum\(|torch\.sum\(\s*P\b/, /\.sum\(\s*((dim|axis)\s*=\s*)?-?1\b/],
  [/\bP\s*(\/=|=\s*P\s*\/)/, /\bP\s*=\s*[^\n]*\/[^\n]*sum\(/], [/\bP\s*(\/=|=\s*P\s*\/)/, /\bP\s*=\s*[^\n]*\/[^\n]*sum\(/]],
  show: ['P = N.float()', 'P.sum(1, keepdims=True)', 'P /= P.sum(1, keepdims=True)', 'P /= P.sum(1, keepdims=True)'], checks: [4, 3]};

// D1 · Karpathy: a good model gives the real pairs high probability. The product of 16 probabilities is tiny,
// so add logs instead; log 1 = 0 and log near 0 falls to minus infinity; flip the sign so low is good, then average.
// "your product of these probabilities will be a very tiny number" (0:53:55). "probability 1 gets you log probability of 0" (0:54:28).
// Moves: the 1/27 stick on the P bars, the log curve beside the flipped bars at the same height (M13, M26), the product
// against the sum (M14), a pointer that lights one pair on the curve (M15), and the loss as one red number (M16).
STEPVIS['2:d1'] = n => {
  const ITOS = SAMPLING.itos, IX = c => ITOS.indexOf(c), PN = rowP(SAMPLING.N), REST = 9, F = SP.SERIF;
  const PR = pairsOf(['emma', 'olivia', 'ava']).map(([a, b]) => [a + b, PN[IX(a)][IX(b)]]);
  const LG = PR.map(p => Math.log(p[1])), NLL = -LG.reduce((a, b) => a + b, 0), LOSS = NLL / PR.length, NP = PR.length;
  const P = stepPanel(['P[ix1, ix2]', 'torch.log', 'log_likelihood +=', 'n += 1'], 'Point at a bar to read it.', k => go(k));
  P.zero = true;
  const X0 = -6.3, BW = 0.5, BS = 0.63, BASE = 0.9, PS = 2.0 / Math.max(...PR.map(p => p[1])), LS = 0.42, HY = -2.35, HS = 6.2 / NLL;
  const CX0 = 4.4, CW = 2.3, cx = p => CX0 + p * CW, cy = l => BASE + l * LS, RY = -3.35, U4 = 6.2 / 4, UNI = Math.log(27);
  const RED = [0xfc, 0x62, 0x55], col = c => c <= 1 ? SP.rgb(c) : '#' + SP.BLUE.map((v, j) => Math.round(SP.mix(v, RED[j], c - 1)).toString(16).padStart(2, '0')).join('');
  const heads = SP.heads(P, [['words[:3]: emma, olivia, ava', '#58C4DD'], ['prob = P[ix1, ix2]', '#FFFF00'], ['logprob = torch.log(prob)', '#58C4DD'],
    ['log_likelihood += logprob', '#58C4DD'], ['n += 1', '#FFFFFF']]);
  const head4 = SP.heads(P, [['nll = -log_likelihood', '#FC6255'], ['loss = nll/n', '#FC6255']]);
  const src = P.text('', 6.81, 2.75, 26, '#BBBBBB', F, 'end');
  const base = P.el('line', {x1: X0 - 0.2, x2: X0 + NP * BS, y1: -BASE, y2: -BASE, stroke: '#888888', 'stroke-width': 0.026});
  // the measuring stick: a uniform model gives every pair 1/27
  const stick = P.group(), SY = BASE + PS / 27;
  P.el('line', {x1: X0 - 0.2, x2: X0 + NP * BS, y1: -SY, y2: -SY, stroke: '#BBBBBB', 'stroke-width': 0.026, 'stroke-dasharray': '0.12 0.08'}, stick);
  P.text('1/27 ≈ 4%', X0 + NP * BS + 0.12, SY, 30, '#BBBBBB', F, 'start', stick);
  const labs = P.group();
  PR.forEach((p, i) => P.text(p[0], X0 + i * BS + BW / 2, 0, 30, SP.WHITE, F, 'middle', labs));
  const bars = PR.map((p, i) => { const r = P.el('rect', {'fill-opacity': 0.85}); r.dataset.i = i; return r; });
  // the log curve, on the same baseline and the same scale as the flipped bars
  const curve = P.group(); let d = '';
  for (let j = 0; j <= 60; j++) { const p = 0.006 * Math.pow(1 / 0.006, j / 60); d += (j ? ' L' : 'M') + cx(p).toFixed(3) + ' ' + (-cy(Math.log(p))).toFixed(3); }
  P.el('line', {x1: CX0, x2: CX0 + CW + 0.15, y1: -BASE, y2: -BASE, stroke: '#888888', 'stroke-width': 0.026}, curve);
  P.el('line', {x1: CX0, x2: CX0, y1: -(BASE + 0.3), y2: -cy(Math.log(0.006)), stroke: '#888888', 'stroke-width': 0.026}, curve);
  P.el('path', {d, fill: 'none', stroke: '#58C4DD', 'stroke-width': 0.04}, curve);
  P.text('0', CX0, BASE + 0.3, 28, '#BBBBBB', F, 'middle', curve);
  P.text('1', CX0 + CW, BASE + 0.3, 28, '#BBBBBB', F, 'middle', curve);
  P.text('log 1 = 0', CX0 + CW, BASE + 0.75, 28, '#58C4DD', F, 'end', curve);
  P.text('→ −∞', CX0 + 0.12, cy(Math.log(0.006)) - 0.05, 28, '#58C4DD', F, 'start', curve);
  const dots = PR.map(() => P.el('circle', {r: 0.07, fill: '#58C4DD'}));
  // the sum line: 0 in the middle; logs stack to the left, then flip to the right
  const axis = P.el('line', {x1: -6.45, x2: 6.45, y1: -HY, y2: -HY, stroke: '#888888', 'stroke-width': 0.026});
  const ticks = [0, 1, 2, 3, 4].map(v => P.text(String(v), 0, HY - 0.3, 28, '#BBBBBB', F, 'middle'));
  const leftT = P.text('', -NLL * HS, HY - 0.3, 28, '#58C4DD', F, 'middle');
  const uni = P.group();
  P.el('line', {x1: UNI * U4, x2: UNI * U4, y1: -(HY - 0.05), y2: -(HY + 0.7), stroke: '#BBBBBB', 'stroke-width': 0.026, 'stroke-dasharray': '0.08 0.06'}, uni);
  P.text('1/27 → ' + UNI.toFixed(2), UNI * U4, HY + 0.95, 28, '#BBBBBB', F, 'middle', uni);
  const big = P.text('', 0, -0.2, 60, '#FC6255', F, 'middle'), low = P.text('low is good', 0, -1.0, 30, '#BBBBBB', F, 'middle');
  big.dataset.l = 1;
  // readouts: the product, the running sum, the count
  const prodT = P.text('', -6.66, RY, 30, '#FFFF00', F), llT = P.text('', -0.7, RY, 30, '#58C4DD', F), nT = P.text('', 5.1, RY, 30, SP.WHITE, F);
  const acc = [0]; LG.forEach(l => acc.push(acc[acc.length - 1] - l));
  const prod = c => PR.slice(0, c).reduce((a, p) => a * p[1], 1), fmt = v => v === 1 ? '1' : v < 1e-3 ? v.toExponential(1) : v.toFixed(4);
  let ownLL = null, ownN = null, ownLoss = null, hl = -1, dotBase = 1;
  const geo = k => PR.map((p, i) => {
    const x = X0 + i * BS;
    if (k === 0) return [x, BASE, BW, 0, 1];
    if (k === 1) return [x, BASE, BW, p[1] * PS, 1];
    if (k === 2) return [x, BASE + LG[i] * LS, BW, -LG[i] * LS, 0];
    return [-acc[i + 1] * HS, HY, -LG[i] * HS - 0.012, 0.4, 0];
  });
  const W = [i => [0.05 + i * 0.035, 0.3 + i * 0.035], i => [i * 0.03, 0.3 + i * 0.03], i => [i * 0.04, 0.35 + i * 0.04]];
  const paintDots = () => dots.forEach((c, j) => { c.setAttribute('fill', hl === j ? '#FFFF00' : '#58C4DD'); c.setAttribute('r', hl === j ? 0.11 : 0.07); c.setAttribute('opacity', dotBase === 0 ? 0 : (hl < 0 || hl === j ? 1 : 0.3) * dotBase); });
  function frame(k, mv, t) {
    const at = SP.at(mv, t), B = (b, i, w) => k > b ? 1 : k < b ? 0 : at(i, w || [0, 1]);
    // one idea per move in beat 4: count; flip the sign; divide by n; zoom, with the 1/27 mark; then the red loss, last
    const cntE = B(4, 0), mE = B(4, 1), dv = B(4, 2), zm = B(4, 3), lossE = B(4, 4);
    heads.forEach((g, i) => SP.fade(g, i === k ? (k === 4 ? (mv === 0 ? 1 : 0) : k && mv === 0 ? SP.part([0, 0.3], t) : 1) : 0));
    SP.fade(head4[0], k === 4 && mv === 1 ? 1 : 0); SP.fade(head4[1], k === 4 && mv >= 2 ? 1 : 0);   // each part of the step's code shows with its piece
    const cOpen = B(2, 1), low2 = SP.mix(1, 0.35, cOpen), onLine = B(3, 0);
    SP.fade(stick, k === 1 ? B(1, 1) : 0);
    SP.fade(base, (1 - onLine) * (k === 2 ? low2 : 1));
    labs.setAttribute('transform', 'translate(0 ' + -SP.mix(BASE - 0.32, -1.75, B(2, 0, [0, 0.5])) + ')');
    SP.fade(labs, k >= 2 ? SP.mix(low2, 0.25, onLine) : 1);
    // the bars: P, then its log, then end to end
    const Sc = SP.mix(HS, U4, zm), Uk = SP.mix(1, 1 / NP, dv) * Sc, cnt = k === 4 ? (mv === 0 ? Math.min(NP, Math.floor(SP.part([0, 1], t) * NP + 1e-9)) : NP) : 0;
    if (k <= 3) {
      const A = geo(Math.max(k - 1, 0)), B1 = geo(k), mvB = k === 1 ? mv === 0 : k === 2 ? mv === 0 : k === 3 ? mv === 0 : false;
      bars.forEach((r, i) => { const g = SP.mixG(A[i], B1[i], k && mvB ? SP.part(W[k - 1](i), t) : 1); SP.put(r, g); r.setAttribute('fill', col(g[4])); SP.fade(r, k === 2 ? low2 : 1); });
    } else bars.forEach((r, i) => {
      const lo = SP.mix(-acc[i + 1], acc[i], mE), hi = SP.mix(-acc[i], acc[i + 1], mE), w = Math.abs(hi - lo) * Uk;
      SP.put(r, [Math.min(lo, hi) * Uk, HY, w > 0.04 ? w - 0.012 : w, 0.4]); SP.fade(r, 1);
      r.setAttribute('fill', i === cnt - 1 && mE === 0 && mv === 0 ? '#FFFFFF' : col(mE ? 1 + mE : 0));
    });
    // the log curve and its 16 dots, which slide in from the tips of the flipped bars. After beat 2 they stay, dim.
    SP.fade(curve, k === 2 ? cOpen : k > 2 ? SP.mix(1, 0.25, onLine) * (1 - zm) : 0);
    dotBase = k === 2 ? (mv >= 2 ? 1 : 0) : k > 2 ? SP.mix(1, 0.25, onLine) * (1 - zm) : 0;
    dots.forEach((c, i) => {
      const e = B(2, 2) === 1 ? 1 : k === 2 && mv === 2 ? SP.part([i * 0.04, i * 0.04 + 0.4], t) : 0, y = cy(LG[i]);
      c.setAttribute('cx', SP.mix(X0 + i * BS + BW / 2, cx(PR[i][1]), e)); c.setAttribute('cy', -y);
    });
    paintDots();
    // the sum line
    SP.fade(axis, onLine);
    ticks.forEach((tx, v) => { tx.setAttribute('x', v * (k === 4 ? Sc : HS)); SP.fade(tx, v === 0 ? onLine : zm); });
    // the sign flip: the end label rides with the far end of the stack from -38.79 over to nll = 38.79
    const LLv = ownLL !== null ? ownLL : -NLL;
    leftT.textContent = mE < 0.5 ? LLv.toFixed(2).replace('-', '−') : 'nll = ' + (-LLv).toFixed(2);
    leftT.setAttribute('x', SP.mix(-NLL, NLL, mE) * HS); leftT.setAttribute('fill', mE < 0.5 ? '#58C4DD' : '#FC6255');
    leftT.setAttribute('text-anchor', mE < 0.5 ? 'middle' : 'end'); leftT.setAttribute('font-size', (mE > 0 ? 34 : 28) * 0.0115);
    SP.fade(leftT, k === 3 ? B(3, 1) : k === 4 ? 1 - dv : 0);
    SP.fade(uni, zm);
    const L = ownLoss !== null ? ownLoss : LOSS, ll = ownLL !== null ? ownLL : -NLL;
    big.textContent = 'loss = ' + (Number.isFinite(L) ? L.toFixed(2) : String(L));   // the total at 2 decimals (nn2 000972); 4 on a click
    SP.fade(big, lossE); SP.fade(low, lossE); big.style.pointerEvents = lossE > 0.5 ? 'auto' : 'none';
    // readouts
    const risen = k === 1 ? (mv === 0 ? PR.filter((_, i) => SP.part(W[0](i), t) >= 0.5).length : NP) : k > 1 ? NP : 0;
    prodT.textContent = 'prob × … × prob = ' + fmt(prod(risen));
    SP.fade(prodT, k >= 1 ? low2 : 0);
    const landed = k === 3 ? (mv === 0 ? PR.filter((_, i) => SP.part(W[2](i), t) >= 1).length : NP) : k > 3 ? NP : 0;
    llT.textContent = 'log_likelihood = ' + (landed === NP ? ll.toFixed(2) : landed ? (-acc[landed]).toFixed(2) : '0.0').replace('-', '−');
    nT.textContent = 'n = ' + (k === 4 && mv > 4 && ownN !== null ? ownN : cnt);
  }
  function own() {
    const v = SP.vals(ownName(n, 'd1', 'loss')), ll = SP.vals(ownName(n, 'd1', 'log_likelihood')), nn = ownName(n, 'd1', 'n');
    ownLoss = v ? v[0] : null; ownLL = ll ? ll[0] : null;
    const ni = nn ? SP.ints(nn[1]) : []; ownN = ni.length === 1 ? ni[0] : null;
    src.textContent = 'P from names.txt';   // solid steps already say the numbers are your run
  }
  const m = (k, i) => t => frame(k, i, t);
  const plan = k => ({
    1: [[1800, m(1, 0), 400], [500, m(1, 1)]],
    2: [[1600, m(2, 0), 400], [700, m(2, 1), 300], [1100, m(2, 2)]],
    3: [[2400, m(3, 0), 300], [400, m(3, 1)]],
    4: [[1300, m(4, 0), 450], [1000, m(4, 1), 450], [1000, m(4, 2), 450], [1000, m(4, 3), 450], [700, m(4, 4)]],
  })[k];
  const {go, rest} = AB_player(P, plan, frame, REST);
  const read = e => {
    const dd = e.target.dataset || {}, i = dd.i;
    hl = i === undefined ? -1 : +i;
    paintDots();
    if (dd.l !== undefined) { const L = ownLoss !== null ? ownLoss : LOSS; P.say('loss = <em>' + (Number.isFinite(L) ? L.toFixed(4) : String(L)) + '</em>'); return; }
    P.say(hl < 0 ? null : '<em>' + PR[hl][0] + '</em>: P = <em>' + PR[hl][1].toFixed(4) + '</em>, log = <em>' + LG[hl].toFixed(4).replace('-', '−') + '</em>' + (PR[hl][1] > 1 / 27 ? ', above 1/27' : ', below 1/27'));
  };
  P.svg.addEventListener('pointermove', read); P.svg.addEventListener('click', read);
  P.svg.addEventListener('pointerleave', e => { if (e.pointerType === 'mouse') { hl = -1; read({target: {}}); } });
  own(); P.press(0); frame(0, REST, 1);
  LIVE_UPD.push(() => { own(); rest(); });
  return P.box;
};
UNLOCK['2:d1'] = {beats: [[/\bprob\s*=\s*P\[/, /\bP\[\s*(ix1|stoi\[)/], [/\b(torch|math)\.log\(|\.log\(\s*\)/],
  [/\blog_likelihood\s*(\+=|=\s*log_likelihood\s*\+)/], [/\bn\s*(\+=\s*1\b|=\s*n\s*\+\s*1\b)/]],
  show: ['prob = P[ix1, ix2]', 'logprob = torch.log(prob)', 'log_likelihood += logprob', 'n += 1'], checks: [4, 3]};
